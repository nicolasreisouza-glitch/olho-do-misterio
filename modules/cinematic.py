"""Renderizador cinematográfico: cenas com vídeos/fotos reais (ou imagens de IA).

Reaproveita do Modelo B as legendas palavra a palavra, os destaques, a vinheta,
a granulação e as transições, e acrescenta:
- câmera contínua sobre a mídia (Ken Burns em fotos, zoom/pan suave em vídeos);
- correção de cor única ("dark cinematic") para o vídeo inteiro parecer uma peça só;
- vídeos normalizados pelo FFmpeg (9:16, 30 fps, com loop se o clipe for curto).
"""
from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .animator import Renderizador, ease
from .config import Config
from .logger import ShortsError, get_logger

log = get_logger("cinema")
MARGEM = 1.18  # mídia preparada maior que a tela, para a câmera ter espaço


@dataclass
class CenaCine:
    indice: int
    inicio: float
    fim: float
    tipo: str            # video | imagem
    arquivo: Path        # vídeo normalizado ou imagem preparada
    camera: str
    destaque: str
    credito: str = ""
    cena: int = -1       # cena do roteiro a que o plano pertence (-1 = a mesma do índice; >1 plano por cena)


def preparar_video(cfg: Config, entrada: Path, duracao: float, saida: Path, inicio: float = 0.0) -> Path:
    W, H = int(cfg.width * MARGEM) // 2 * 2, int(cfg.height * MARGEM) // 2 * 2
    # só a faixa de vídeo: trilhas de timecode/dados (comuns em vídeos de banco) quebram a leitura do MoviePy
    cmd = [cfg.ffmpeg, "-y", "-loglevel", "error", "-stream_loop", "-1", "-ss", f"{inicio:.2f}", "-i", str(entrada),
           "-t", f"{duracao + 0.8:.2f}", "-map", "0:v:0", "-an", "-sn", "-dn", "-map_metadata", "-1",
           "-write_tmcd", "0",
           "-vf", f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={cfg.fps},format=yuv420p",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", str(saida)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if r.returncode != 0 or not saida.exists():
        raise ShortsError(f"Não consegui preparar o vídeo {entrada.name}: {r.stderr[-300:]}")
    return saida


def preparar_imagem(cfg: Config, entrada: Path, saida: Path) -> Path:
    W, H = int(cfg.width * MARGEM * 1.06), int(cfg.height * MARGEM * 1.06)
    img = ImageOps.exif_transpose(Image.open(entrada)).convert("RGB")
    img = ImageOps.fit(img, (W, H), Image.LANCZOS, centering=(0.5, 0.42))
    # exposição automática: fotos escuras somem depois da correção de cor "dark"
    img = ImageOps.autocontrast(img, cutoff=1)
    media = float(np.asarray(img.convert("L")).mean())
    if media < 95:
        gama = max(0.55, min(1.0, np.log(110 / 255) / np.log(max(media, 8) / 255)))
        img = img.point([int(255 * (i / 255) ** gama) for i in range(256)] * 3)
    img.save(saida, quality=94)
    return saida


def _lut_cinema() -> list[int]:
    """Curva em S + sombras levemente azuladas e altas luzes quentes (look 'dark cinematic')."""
    x = np.linspace(0, 1, 256)
    s = x + 0.28 * x * (1 - x) * (x - 0.5) * 4          # contraste em S
    s = 0.015 + s * 0.975                                 # pretos levemente levantados (filme)
    r = np.clip(s * 1.02 + 0.02 * x, 0, 1)
    g = np.clip(s * 0.99, 0, 1)
    b = np.clip(s * 0.97 + 0.05 * (1 - x) ** 2, 0, 1)
    escurecer = 0.95
    return [int(v * 255 * escurecer) for canal in (r, g, b) for v in canal]


class RenderizadorCine(Renderizador):
    def __init__(self, cfg: Config, cenas: list[CenaCine], palavras, duracao: float, cor_destaque: str = "#FFE14D"):
        super().__init__(cfg, cenas, palavras, np.zeros(1, dtype=np.float32), duracao, cor_destaque)
        self._lut = _lut_cinema()
        self._clips: dict[int, object] = {}
        self._imagens: dict[int, Image.Image] = {}

    # ----------------------------------------------------------------- fonte
    def _fonte(self, cena: CenaCine, tl: float) -> Image.Image:
        if cena.tipo == "imagem":
            img = self._imagens.get(cena.indice)
            if img is None:
                img = Image.open(cena.arquivo).convert("RGB")
                self._imagens[cena.indice] = img
            return img
        clip = self._clips.get(cena.indice)
        if clip is None:
            from moviepy import VideoFileClip
            try:
                clip = VideoFileClip(str(cena.arquivo), audio=False)
            except Exception as exc:  # noqa: BLE001 - vídeo ilegível: a cena vira foto (1º quadro) em vez de quebrar
                log.warning(f"Vídeo da cena {cena.indice + 1} ilegível ({str(exc)[:80]}); usando um quadro parado.")
                cena.tipo = "imagem"
                cena.arquivo = self._quadro_parado(cena.arquivo)
                return self._fonte(cena, tl)
            self._clips[cena.indice] = clip
            for k in [k for k in self._clips if k < cena.indice - 1]:  # libera cenas que já passaram
                self._clips.pop(k).close()
        t = min(max(0.0, tl), clip.duration - 1.0 / self.fps)
        return Image.fromarray(clip.get_frame(t))

    def _quadro_parado(self, video: Path) -> Path:
        destino = Path(video).with_suffix(".quadro.jpg")
        if not destino.exists():
            subprocess.run([self.cfg.ffmpeg, "-y", "-v", "error", "-i", str(video), "-frames:v", "1", str(destino)],
                           check=False)
        if not destino.exists():
            Image.new("RGB", (int(self.W * MARGEM), int(self.H * MARGEM)), (10, 10, 14)).save(destino)
        return destino

    # ---------------------------------------------------------------- câmera
    def _caixa(self, cena: CenaCine, t: float, largura: int, altura: int) -> tuple[float, float, float, float]:
        dur = max(0.5, cena.fim - cena.inicio)
        tl = t - cena.inicio
        e = ease(tl / dur)
        forca = 1.0 if cena.tipo == "imagem" else 0.6  # fotos pedem mais movimento que vídeos
        z, dx, dy = 1.0, 0.0, 0.0
        tipo = cena.camera
        if tipo == "zoom_out":
            z = 1.0 + 0.14 * forca * (1 - e)
        elif tipo == "pan_esquerda":
            z, dx = 1.06, 0.5 - e
        elif tipo == "pan_direita":
            z, dx = 1.06, e - 0.5
        elif tipo == "subir":
            z, dy = 1.06, 0.5 - e
        elif tipo == "descer":
            z, dy = 1.06, e - 0.5
        elif tipo == "orbita":
            z = 1.05 + 0.05 * math.sin(math.pi * e)
            dx, dy = 0.45 * math.sin(2 * math.pi * 0.7 * e), 0.3 * math.cos(2 * math.pi * 0.7 * e)
        else:  # zoom_in e tremor
            z = 1.0 + 0.14 * forca * e
        z += 0.035 * math.exp(-tl / 0.22)  # "punch-in" no começo da cena
        # a janela mínima é a tela (W x H) dentro da mídia preparada com margem
        base = min(largura / self.W, altura / self.H)
        vw, vh = self.W * base / z, self.H * base / z
        folga_x, folga_y = (largura - vw) / 2, (altura - vh) / 2
        cx = largura / 2 + dx * folga_x * forca
        cy = altura / 2 + dy * folga_y * forca
        if tipo == "tremor" or cena.indice == 0:
            amp = 14 * math.exp(-tl / 0.6) + (2.5 if tipo == "tremor" else 0)
            cx += amp * math.sin(t * 59)
            cy += amp * math.sin(t * 43 + 1)
        cx = min(max(cx, vw / 2), largura - vw / 2)
        cy = min(max(cy, vh / 2), altura - vh / 2)
        return cx - vw / 2, cy - vh / 2, cx + vw / 2, cy + vh / 2

    def _quadro_cena(self, cena: CenaCine, t: float, indice_quadro: int) -> Image.Image:
        tl = t - cena.inicio
        fonte = self._fonte(cena, tl)
        caixa = self._caixa(cena, t, fonte.width, fonte.height)
        quadro = fonte.resize((self.W, self.H), Image.BILINEAR, box=caixa)
        return quadro.point(self._lut)

    def fechar(self) -> None:
        for clip in self._clips.values():
            try:
                clip.close()
            except Exception:  # noqa: BLE001
                pass
        self._clips.clear()


def renderizar_cine(cfg: Config, cenas: list[CenaCine], palavras, audio_mix: Path, duracao: float, saida: Path,
                    miniatura: Path | None = None) -> Path:
    from .render import gravar
    r = RenderizadorCine(cfg, cenas, palavras, duracao)
    try:
        if miniatura:
            r.quadro(min(0.6, duracao * 0.05)).save(miniatura, quality=92)
        return gravar(cfg, r, duracao, audio_mix, saida)
    finally:
        r.fechar()
