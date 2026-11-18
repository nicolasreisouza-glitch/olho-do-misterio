"""Modelo A: edição dos Shorts de ranking com FFmpeg (+ Pillow para os textos).

- converte cada clipe para 9:16 (fundo desfocado ou tela cheia);
- título limpo em EXATAMENTE duas linhas, com palavras-chave coloridas;
- placar do ranking (1…N) que vai sendo revelado + faixa com a legenda do clipe;
- ordem de exibição personalizada: embaralhada, pulando números, com o #1
  sempre por último (gancho de retenção);
- whoosh/pop nas transições, volume nivelado e trilha opcional.
"""
from __future__ import annotations

import json
import random
import subprocess
import tempfile
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import sound, textfx
from .config import Config
from .downloader import Clipe
from .logger import ShortsError, get_logger

log = get_logger("editor")

CORES_POSICAO = {1: "#FFD23F", 2: "#E3E7EE", 3: "#E8955A"}


@dataclass
class ItemRanking:
    posicao: int
    clipe: Clipe
    legenda: str


# ================================================================== ordem
def _penalidade(seq: list[int]) -> int:
    """Quantos pares vizinhos são números consecutivos (ex.: 4→3)."""
    return sum(1 for a, b in zip(seq, seq[1:]) if abs(a - b) == 1)


def ordem_personalizada(n: int, seed: int | None = None) -> list[int]:
    """Ordem embaralhada que pula números e guarda o #1 para o final.

    Ex.: Top 5 → [4, 2, 5, 3, 1]. Nunca começa pelo número mais alto em
    sequência decrescente (5,4,3,2,1), que é previsível e derruba a retenção.
    """
    if n < 1:
        raise ShortsError("O ranking precisa de pelo menos 1 clipe.")
    if n <= 2:
        return list(range(n, 0, -1))
    rng = random.Random(seed)
    resto = list(range(2, n + 1))
    candidatas: list[list[int]] = []
    if n <= 8:
        candidatas = [list(p) for p in permutations(resto)]
    else:
        for _ in range(4000):
            rng.shuffle(resto)
            candidatas.append(resto[:])
    rng.shuffle(candidatas)
    decrescente = sorted(resto, reverse=True)
    melhor = min(
        (c for c in candidatas if c != decrescente),
        key=lambda c: (_penalidade(c + [1]), c[0] == n),  # evita consecutivos e começar pelo último
    )
    return melhor + [1]


def validar_ordem(ordem: list[int], n: int) -> list[int]:
    if sorted(ordem) != list(range(1, n + 1)):
        raise ShortsError(f"A ordem {ordem} precisa conter cada posição de 1 a {n} exatamente uma vez.")
    if ordem[-1] != 1:
        raise ShortsError("A ordem personalizada precisa terminar no #1 (gancho de retenção).")
    return ordem


# ============================================================== utilidades
def sondar(cfg: Config, caminho: Path) -> dict:
    try:
        import ffmpeg  # ffmpeg-python
        info = ffmpeg.probe(str(caminho), cmd=cfg.ffprobe)
    except ImportError:
        out = subprocess.run([cfg.ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
                              str(caminho)], capture_output=True, text=True, check=True)
        info = json.loads(out.stdout)
    except Exception as exc:  # ffmpeg.Error e afins
        detalhe = getattr(exc, "stderr", b"") or b""
        raise ShortsError(f"Não consegui ler {caminho.name}: {detalhe.decode(errors='ignore')[-200:] or exc}") from exc
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if not video:
        raise ShortsError(f"{caminho.name} não tem faixa de vídeo.")
    w, h = int(video["width"]), int(video["height"])
    rot = 0
    for sd in video.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = abs(int(float(sd["rotation"])))
    if rot in (90, 270):
        w, h = h, w
    dur = float(info.get("format", {}).get("duration") or video.get("duration") or 0)
    tem_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    return {"largura": w, "altura": h, "duracao": dur, "audio": tem_audio}


def _rodar(cmd: list[str], etapa: str) -> None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    except FileNotFoundError as exc:
        raise ShortsError("FFmpeg não encontrado. Instale o FFmpeg e deixe-o no PATH.") from exc
    if r.returncode != 0:
        raise ShortsError(f"FFmpeg falhou em {etapa}:\n{r.stderr[-800:]}")


# ======================================================== camadas de texto
class Overlays:
    def __init__(self, cfg: Config, n: int, titulo: str, palavras_chave: list[str] | None, legendas: dict[int, str]):
        self.cfg = cfg
        self.W, self.H = cfg.width, cfg.height
        self.n = n
        self.legendas = legendas
        self.cor = cfg.highlight_color
        self.titulo = textfx.render_titulo_duas_linhas(titulo, self.W - 80, cor_destaque=self.cor,
                                                       palavras_chave=palavras_chave,
                                                       maiusculo=cfg.titulo_maiusculo)
        topo, area = 560, 1020
        self.passo = min(150, area // max(1, n))
        self.y0 = topo + max(0, (area - self.passo * n) // 2) // 3
        self.tam_num = min(96, int(self.passo * 0.66))
        self.tam_leg = min(64, int(self.passo * 0.46))

    def _gradientes(self, img: Image.Image) -> None:
        alfa = np.zeros(self.H, dtype=np.float32)
        topo, base = 560, 420
        alfa[:topo] = np.linspace(215, 0, topo)
        alfa[self.H - base:] = np.linspace(0, 200, base)
        coluna = np.zeros((self.H, 1, 4), dtype=np.uint8)
        coluna[:, 0, 3] = alfa.astype(np.uint8)
        img.alpha_composite(Image.fromarray(coluna, "RGBA").resize((self.W, self.H)))

    def _linha(self, img: Image.Image, pos: int, legenda: str | None, atual: bool) -> None:
        y = self.y0 + (pos - 1) * self.passo
        cor_num = self.cor if atual else CORES_POSICAO.get(pos, "#FFFFFF")
        num = textfx.render_texto(f"{pos}.", self.tam_num, cor_num)
        img.alpha_composite(num, (28, int(y)))
        if legenda:
            leg = textfx.render_texto(legenda, self.tam_leg, self.cor if atual else "#FFFFFF",
                                      largura_max=self.W - 60 - num.width - 40)
            img.alpha_composite(leg, (28 + num.width - 6, int(y + (num.height - leg.height) / 2)))

    def base(self, reveladas: list[int], atual: int) -> Image.Image:
        """Título + placar com as posições já mostradas; a atual só com o número aceso."""
        img = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        self._gradientes(img)
        img.alpha_composite(self.titulo, ((self.W - self.titulo.width) // 2, max(40, 250 - self.titulo.height // 2)))
        for pos in range(1, self.n + 1):
            if pos == atual:
                continue
            self._linha(img, pos, self.legendas.get(pos) if pos in reveladas else None, False)
        return img

    def atual(self, pos: int) -> Image.Image:
        """Camada que entra com fade: legenda da posição atual no placar + faixa inferior."""
        img = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        self._linha(img, pos, self.legendas.get(pos), True)
        texto = self.legendas.get(pos, "")
        etiqueta = textfx.render_texto(f"#{pos}", 120, CORES_POSICAO.get(pos, self.cor))
        leg = textfx.render_texto(texto, 76, "#FFFFFF", largura_max=self.W - etiqueta.width - 160) if texto else None
        largura = etiqueta.width + (leg.width + 10 if leg else 0) + 50
        altura = max(etiqueta.height, leg.height if leg else 0) + 20
        x0 = (self.W - largura) // 2
        y0 = self.H - 300
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([x0, y0, x0 + largura, y0 + altura], radius=34, fill=(8, 10, 16, 215),
                            outline=textfx.hex_rgb(self.cor) + (255,), width=6)
        img.alpha_composite(etiqueta, (x0 + 20, y0 + (altura - etiqueta.height) // 2))
        if leg:
            img.alpha_composite(leg, (x0 + 20 + etiqueta.width + 4, y0 + (altura - leg.height) // 2))
        return img


# ================================================================ editor
class EditorRanking:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def _segmento(self, item: ItemRanking, ov_base: Path, ov_atual: Path, audio_wav: Path, inicio: float,
                  duracao: float, info: dict, saida: Path, modo_fundo: str, flash: bool = True) -> None:
        W, H, fps = self.cfg.width, self.cfg.height, self.cfg.fps
        vertical = info["largura"] / max(1, info["altura"]) < 0.75
        if vertical or modo_fundo == "cheio":
            fg = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
            pos = "0:0"
        else:
            fg = f"scale={W}:{int(H * 0.62)}:force_original_aspect_ratio=decrease"
            pos = "(W-w)/2:(H-h)/2+40"
        if modo_fundo == "preto":
            filtro = f"color=c=0x0B0D14:s={W}x{H}:r={fps}[bg];[0:v]fps={fps},setsar=1,{fg}[fg];"
        else:
            filtro = (f"[0:v]fps={fps},setsar=1,split=2[s1][s2];"
                      f"[s1]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},"
                      f"boxblur=10:2,scale={W}:{H},eq=brightness=-0.13:saturation=1.25[bg];"
                      f"[s2]{fg}[fg];")
        filtro += (
            f"[bg][fg]overlay={pos}:shortest=1[base];"
            f"[base][1:v]overlay=0:0[b1];"
            f"[2:v]format=rgba,fade=t=in:st=0.12:d=0.28:alpha=1[ov];"
            f"[b1][ov]overlay=0:0{',fade=t=in:st=0:d=0.14:color=white' if flash else ''},format=yuv420p[v]"
        )
        cmd = [self.cfg.ffmpeg, "-y", "-loglevel", "error",
               "-ss", f"{inicio:.3f}", "-t", f"{duracao:.3f}", "-i", str(item.clipe.caminho),
               "-loop", "1", "-t", f"{duracao:.3f}", "-i", str(ov_base),
               "-loop", "1", "-t", f"{duracao:.3f}", "-i", str(ov_atual),
               "-i", str(audio_wav),
               "-filter_complex", filtro, "-map", "[v]", "-map", "3:a",
               "-t", f"{duracao:.3f}", "-r", str(fps),
               "-c:v", "libx264", "-preset", "veryfast", "-crf", str(self.cfg.crf), "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2", str(saida)]
        _rodar(cmd, f"clipe #{item.posicao}")

    def montar(self, itens: list[ItemRanking], titulo: str, saida: Path, ordem: list[int] | None = None,
               palavras_chave: list[str] | None = None, max_seg: float = 8.0, modo_fundo: str = "blur",
               musica: Path | None = None, efeitos: bool = True) -> Path:
        n = len(itens)
        if n == 0:
            raise ShortsError("Nenhum clipe para montar.")
        por_pos = {it.posicao: it for it in itens}
        if sorted(por_pos) != list(range(1, n + 1)):
            raise ShortsError("As posições do ranking precisam ser 1..N sem buracos.")
        ordem = validar_ordem(ordem, n) if ordem else ordem_personalizada(n)
        log.info("Ordem de exibição: " + " → ".join(f"#{p}" for p in ordem))
        overlays = Overlays(self.cfg, n, titulo, palavras_chave, {it.posicao: it.legenda for it in itens})
        whoosh, pop = sound.whoosh(0.5), sound.pop()

        with tempfile.TemporaryDirectory(prefix="ranking_", dir=self.cfg.cache_dir) as tmp:
            tmpd = Path(tmp)
            segmentos = []
            for k, pos in enumerate(ordem):
                item = por_pos[pos]
                info = sondar(self.cfg, item.clipe.caminho)
                if info["duracao"] <= 0.3:
                    raise ShortsError(f"Clipe #{pos} ({item.clipe.caminho.name}) é curto demais.")
                dur = min(max_seg, info["duracao"])
                if pos == 1:
                    dur = min(info["duracao"], max_seg * 1.25)  # o #1 ganha um pouco mais de tela
                inicio = sound.melhor_trecho(self.cfg, item.clipe.caminho, info["duracao"], dur) if info["audio"] else 0.0
                inicio = min(inicio, max(0.0, info["duracao"] - dur))
                log.info(f"[{k + 1}/{n}] #{pos} · {item.legenda} · {dur:.1f}s (a partir de {inicio:.1f}s)")

                ov_b, ov_a = tmpd / f"base_{k}.png", tmpd / f"atual_{k}.png"
                overlays.base(ordem[:k], pos).save(ov_b)
                overlays.atual(pos).save(ov_a)

                audio = sound.carregar_trecho(self.cfg, item.clipe.caminho, inicio, dur)
                audio = sound.normalizar_volume(audio)
                if efeitos:
                    audio = sound.mixar(dur, audio, None, [(0.0, whoosh, 0.55), (0.14, pop, 0.4)])
                wav = sound.salvar_wav(tmpd / f"audio_{k}.wav", audio)

                seg = tmpd / f"seg_{k:02d}.mp4"
                # sem flash no 1º clipe: o primeiro quadro precisa ser limpo (vira a prévia do vídeo)
                self._segmento(item, ov_b, ov_a, wav, inicio, dur, info, seg, modo_fundo, flash=k > 0)
                segmentos.append(seg)

            lista = tmpd / "lista.txt"
            lista.write_text("".join(f"file '{s.as_posix()}'\n" for s in segmentos), encoding="utf-8")
            juntado = tmpd / "juntado.mp4"
            _rodar([self.cfg.ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lista),
                    "-c", "copy", str(juntado)], "concatenação")
            saida.parent.mkdir(parents=True, exist_ok=True)
            if musica:
                self._com_musica(juntado, musica, saida)
            else:
                _rodar([self.cfg.ffmpeg, "-y", "-loglevel", "error", "-i", str(juntado), "-c", "copy",
                        "-movflags", "+faststart", str(saida)], "finalização")
        return saida

    def _com_musica(self, video: Path, musica: Path, saida: Path) -> None:
        log.info(f"Adicionando trilha: {musica.name}")
        dur = sondar(self.cfg, video)["duracao"]
        voz = sound.carregar(self.cfg, video)
        trilha = sound.carregar(self.cfg, musica)
        mix = sound.mixar(dur, voz, trilha, ganho_trilha=0.16, ducking=0.3)
        with tempfile.NamedTemporaryFile(suffix=".wav", dir=self.cfg.cache_dir, delete=False) as f:
            wav = Path(f.name)
        try:
            sound.salvar_wav(wav, mix)
            _rodar([self.cfg.ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-i", str(wav), "-map", "0:v",
                    "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(saida)], "mixagem da trilha")
        finally:
            wav.unlink(missing_ok=True)


def formatar_9x16(cfg: Config, entrada: Path, saida: Path, modo_fundo: str = "blur") -> Path:
    """Converte qualquer vídeo para 1080x1920 (fundo desfocado ou corte em tela cheia)."""
    info = sondar(cfg, entrada)
    W, H = cfg.width, cfg.height
    if modo_fundo == "cheio":
        filtro = f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,format=yuv420p[v]"
    else:
        filtro = (f"[0:v]split=2[a][b];[a]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,"
                  f"crop={W // 4}:{H // 4},boxblur=10:2,scale={W}:{H},eq=brightness=-0.13[bg];"
                  f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease[fg];"
                  f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p[v]")
    cmd = [cfg.ffmpeg, "-y", "-loglevel", "error", "-i", str(entrada), "-filter_complex", filtro,
           "-map", "[v]", "-r", str(cfg.fps), "-c:v", "libx264", "-preset", "veryfast", "-crf", str(cfg.crf)]
    cmd += (["-map", "0:a", "-c:a", "aac", "-b:a", "192k"] if info["audio"] else [])
    cmd += ["-movflags", "+faststart", str(saida)]
    _rodar(cmd, "formatação 9:16")
    return saida
