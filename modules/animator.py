"""Modelo B: animação 2.5D "papel recortado" renderizada por código.

Cada quadro é desenhado em Python (Pillow + numpy), sem nenhum gerador de
imagem externo:

- cenários em camadas (paralaxe) com contorno preto, luz/sombra simuladas e
  textura de papel;
- personagem narrador chapado 2D com 6 emoções, piscadas e boca sincronizada
  com o volume da narração (lip-sync);
- objetos flutuantes com brilho pulsante, partículas, vinheta e granulação;
- câmera em movimento contínuo (zoom, pan, órbita, tremor) e transições
  "whip pan" entre cenas;
- legendas dinâmicas palavra a palavra + destaques que "pulam" na tela.

O vídeo final é escrito com MoviePy (ou direto no FFmpeg, se o MoviePy faltar).
"""
from __future__ import annotations

import math
import random
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import Config
from .logger import ShortsError, get_logger
from . import textfx

log = get_logger("animação")

# =================================================================== catálogo
CENARIOS = {
    "oceano": "mar aberto à noite, ondas e lua",
    "espaco": "espaço profundo, nebulosas e asteroide",
    "floresta": "floresta escura de pinheiros com neblina",
    "cidade": "cidade MODERNA à noite, prédios com janelas acesas (só para temas atuais)",
    "caverna": "subterrâneo: túneis e arcos de pedra, cavernas, minas, catacumbas, iluminados por tochas",
    "ruinas": "ruínas antigas: colunas de pedra e templos, civilizações antigas, ao entardecer",
    "deserto": "deserto ao entardecer, dunas e pirâmides",
    "montanha": "montanhas geladas com neve",
    "vulcao": "vulcão em erupção com lava",
    "abismo": "vazio escuro e misterioso com névoa e feixe de luz",
}
OBJETOS = {
    "planeta": "planeta com anel", "lua": "lua cheia com crateras", "navio": "navio à vela",
    "olho": "olho gigante flutuando", "interrogacao": "ponto de interrogação", "caveira": "caveira",
    "relogio": "relógio", "moeda": "moeda de ouro", "raio": "raio/energia", "alerta": "placa de perigo",
    "piramide": "pirâmide", "foguete": "foguete", "cadeado": "cadeado", "bussola": "bússola",
}
EMOCOES = ["neutro", "surpreso", "assustado", "pensativo", "feliz", "serio"]
CAMERAS = ["zoom_in", "zoom_out", "pan_esquerda", "pan_direita", "subir", "descer", "orbita", "tremor"]

CONTORNO = (14, 11, 20)
ESCALA_PERSONAGEM = 0.9
LUZ = (-0.55, -0.83)  # luz vindo de cima/esquerda


# ============================================================ util de cores
def rgb(cor: str) -> tuple[int, int, int]:
    return textfx.hex_rgb(cor)


def misturar(a, b, t: float) -> tuple[int, int, int]:
    a, b = (rgb(a) if isinstance(a, str) else a), (rgb(b) if isinstance(b, str) else b)
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))  # type: ignore[return-value]


def ease(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return p * p * (3 - 2 * p)


def ease_out_back(p: float) -> float:
    p = min(1.0, max(0.0, p))
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (p - 1) ** 3 + c1 * (p - 1) ** 2


# ======================================================== papel com relevo 3D
@dataclass
class Sprite:
    img: Image.Image  # RGBA
    ox: int           # posição da origem da forma dentro de img
    oy: int


def _blur(a: np.ndarray, r: float) -> np.ndarray:
    if r <= 0:
        return a
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(r))
    return np.asarray(im, dtype=np.float32) / 255.0


def _amostra(m: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Retorna m[y+dy, x+dx] (com bordas zeradas pelo padding)."""
    return np.roll(np.roll(m, -dy, axis=0), -dx, axis=1)


@lru_cache(maxsize=1)
def _textura_base() -> np.ndarray:
    rng = np.random.default_rng(11)
    baixo = Image.fromarray((rng.random((90, 60)) * 255).astype(np.uint8), "L").resize((1500, 2600), Image.BICUBIC)
    t = np.asarray(baixo, dtype=np.float32) / 255.0
    fino = rng.normal(0, 1, (2600, 1500)).astype(np.float32)
    return (0.955 + 0.07 * t + 0.012 * fino).astype(np.float32)


def _textura(h: int, w: int) -> np.ndarray:
    base = _textura_base()
    reps = (math.ceil(h / base.shape[0]), math.ceil(w / base.shape[1]))
    if reps != (1, 1):
        base = np.tile(base, reps)
    return base[:h, :w]


def papel(mask: Image.Image, cor, contorno: int = 7, relevo: float = 1.0, sombra: float = 0.42,
          sombra_desloc: tuple[int, int] = (12, 16), textura: bool = True, cor_contorno=CONTORNO) -> Sprite:
    """Transforma uma máscara (L) numa peça de papel: contorno preto, gradiente de luz,
    bisel claro/escuro, oclusão nas bordas, textura e sombra projetada."""
    cor = rgb(cor) if isinstance(cor, str) else cor
    P = contorno + max(sombra_desloc) + 26
    W, H = mask.size
    m = np.zeros((H + 2 * P, W + 2 * P), dtype=np.float32)
    m[P:P + H, P:P + W] = np.asarray(mask, dtype=np.float32) / 255.0
    hh, ww = m.shape

    if contorno > 0:
        d = _blur(m, contorno / 1.5)
        borda = np.maximum(np.clip((d - 0.035) / 0.06, 0, 1), m)
    else:
        borda = m

    ys, xs = np.nonzero(m > 0.5)
    if len(xs) == 0:
        return Sprite(Image.new("RGBA", (ww, hh), (0, 0, 0, 0)), P, P)
    lx, ly = LUZ
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    proj = xx * lx + yy * ly
    pmin, pmax = float((xs * lx + ys * ly).min()), float((xs * lx + ys * ly).max())
    g = np.clip((proj - pmin) / max(1.0, pmax - pmin), 0, 1)  # 1 = lado iluminado
    base = np.array(cor, dtype=np.float32) / 255.0
    cor_px = base[None, None, :] * (0.80 + 0.32 * g)[..., None]

    if relevo > 0:
        dist = max(3, int(contorno * 1.1))
        dx, dy = int(round(lx * dist)), int(round(ly * dist))
        claro = _blur(m * (1 - _amostra(m, dx, dy)), dist * 0.7)
        escuro = _blur(m * (1 - _amostra(m, -dx, -dy)), dist * 0.9)
        cor_px = cor_px + claro[..., None] * 0.5 * relevo * (1 - cor_px)
        cor_px = cor_px * (1 - escuro[..., None] * 0.45 * relevo)
        miolo = _blur(m, dist * 2.5)
        cor_px = cor_px * (0.84 + 0.16 * np.clip(miolo * 1.6, 0, 1))[..., None]
    if textura:
        cor_px = cor_px * _textura(hh, ww)[..., None]
    cor_px = np.clip(cor_px, 0, 1)

    # composição (alfa pré-multiplicado): sombra → contorno → recheio
    C = np.zeros((hh, ww, 3), dtype=np.float32)
    A = np.zeros((hh, ww), dtype=np.float32)
    if sombra > 0:
        sx, sy = sombra_desloc
        s = _amostra(_blur(borda, 7), -sx, -sy) * sombra
        A = s
    cor_c = rgb(cor_contorno) if isinstance(cor_contorno, str) else cor_contorno
    co = np.array(cor_c, dtype=np.float32) / 255.0
    C = co[None, None, :] * borda[..., None] + C * (1 - borda[..., None])
    A = borda + A * (1 - borda)
    C = cor_px * m[..., None] + C * (1 - m[..., None])
    A = m + A * (1 - m)
    rgb_final = np.where(A[..., None] > 1e-4, C / np.maximum(A[..., None], 1e-4), 0)
    out = np.dstack([np.clip(rgb_final, 0, 1) * 255, np.clip(A, 0, 1) * 255]).astype(np.uint8)
    return Sprite(Image.fromarray(out, "RGBA"), P, P)


def mascara(w: int, h: int, desenho: Callable[[ImageDraw.ImageDraw, float], None], ss: int = 2,
            arredondar: float = 0) -> Image.Image:
    """Cria uma máscara L com antisserrilhado (supersampling)."""
    big = Image.new("L", (w * ss, h * ss), 0)
    desenho(ImageDraw.Draw(big), ss)
    m = big.resize((w, h), Image.LANCZOS)
    if arredondar > 0:
        m = m.filter(ImageFilter.GaussianBlur(arredondar)).point(lambda v: 255 if v > 140 else (0 if v < 116 else (v - 116) * 10))
    return m


def colar(base: Image.Image, spr: Sprite | Image.Image, x: float, y: float) -> None:
    """Cola um sprite (posição = origem da forma) com alfa, cortando nas bordas."""
    if isinstance(spr, Sprite):
        img, x, y = spr.img, x - spr.ox, y - spr.oy
    else:
        img = spr
    x, y = int(round(x)), int(round(y))
    if base.mode == "RGBA":
        bw, bh = base.size
        w, h = img.size
        sx0, sy0 = max(0, -x), max(0, -y)
        sx1, sy1 = min(w, bw - x), min(h, bh - y)
        if sx1 > sx0 and sy1 > sy0:
            base.alpha_composite(img, (max(0, x), max(0, y)), (sx0, sy0, sx1, sy1))
    else:
        base.paste(img, (x, y), img)


def montar(tamanho: tuple[int, int], partes: list[tuple[Sprite, float, float]], pad: int = 60) -> Sprite:
    w, h = tamanho
    tela = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    for spr, x, y in partes:
        colar(tela, spr, x + pad, y + pad)
    return Sprite(tela, pad, pad)


# ================================================================ objetos (props)
def _circulo(d, s, x0, y0, x1, y1, fill=255):
    d.ellipse([x0 * s, y0 * s, x1 * s, y1 * s], fill=fill)


def _poli(d, s, pts, fill=255):
    d.polygon([(x * s, y * s) for x, y in pts], fill=fill)


def _glifo(texto: str, tam: int, caixa: int) -> Image.Image:
    f = textfx.fonte(tam)
    m = Image.new("L", (caixa, caixa), 0)
    x0, y0, x1, y1 = f.getbbox(texto)
    ImageDraw.Draw(m).text(((caixa - (x1 - x0)) / 2 - x0, (caixa - (y1 - y0)) / 2 - y0), texto, font=f, fill=255)
    return m


def _detalhe(spr: Sprite, desenho: Callable[[ImageDraw.ImageDraw, int, int], None]) -> Sprite:
    desenho(ImageDraw.Draw(spr.img), spr.ox, spr.oy)
    return spr


def prop_planeta() -> Sprite:
    S = 400
    anel_m = mascara(S, S, lambda d, s: (_circulo(d, s, 10, 150, 390, 255), _circulo(d, s, 62, 178, 338, 228, 0)))
    tras = anel_m.copy()
    ImageDraw.Draw(tras).rectangle([0, 203, S, S], fill=0)
    frente = anel_m.copy()
    ImageDraw.Draw(frente).rectangle([0, 0, S, 203], fill=0)
    corpo = papel(mascara(S, S, lambda d, s: _circulo(d, s, 88, 88, 312, 312)), "#E07A5F")
    faixas = mascara(S, S, lambda d, s: (_circulo(d, s, 88, 88, 312, 312),
                                         d.rectangle([0, 0, S * s, 150 * s], fill=0),
                                         d.rectangle([0, 172 * s, S * s, 215 * s], fill=0),
                                         d.rectangle([0, 240 * s, S * s, 262 * s], fill=0),
                                         d.rectangle([0, 280 * s, S * s, S * s], fill=0)))
    return montar((S, S), [(papel(tras, "#F2CC8F", 6), 0, 0), (corpo, 0, 0),
                           (papel(faixas, "#B85A44", 0, 0.4, 0), 0, 0), (papel(frente, "#F2CC8F", 6), 0, 0)])


def prop_lua() -> Sprite:
    S = 400
    partes = [(papel(mascara(S, S, lambda d, s: _circulo(d, s, 60, 60, 340, 340)), "#EEE7CF"), 0, 0)]
    for (x, y, r) in [(150, 140, 38), (250, 210, 52), (170, 260, 28), (265, 120, 22)]:
        partes.append((papel(mascara(S, S, lambda d, s, x=x, y=y, r=r: _circulo(d, s, x - r, y - r, x + r, y + r)),
                             "#C9C0A2", 3, 0.8, 0), 0, 0))
    return montar((S, S), partes)


def prop_navio() -> Sprite:
    S = 400
    mastro = papel(mascara(S, S, lambda d, s: d.rectangle([192 * s, 50 * s, 208 * s, 280 * s], fill=255)), "#4A2C1A", 5)
    vela1 = papel(mascara(S, S, lambda d, s: _poli(d, s, [(80, 95), (186, 80), (186, 250), (70, 236)]), arredondar=3), "#E9DFC4")
    vela2 = papel(mascara(S, S, lambda d, s: _poli(d, s, [(214, 105), (318, 125), (328, 238), (214, 252)]), arredondar=3), "#DCCFAE")
    bandeira = papel(mascara(S, S, lambda d, s: _poli(d, s, [(208, 50), (262, 64), (208, 80)])), "#C0392B", 4)
    casco = papel(mascara(S, S, lambda d, s: _poli(d, s, [(30, 268), (370, 268), (322, 345), (80, 345)]), arredondar=3), "#7A4428")
    return montar((S, S), [(mastro, 0, 0), (vela1, 0, 0), (vela2, 0, 0), (bandeira, 0, 0), (casco, 0, 0)])


def prop_olho() -> Sprite:
    S = 400
    m1 = mascara(S, S, lambda d, s: _circulo(d, s, -30, 100, 430, 560))
    m2 = mascara(S, S, lambda d, s: _circulo(d, s, -30, -160, 430, 300))
    lente_m = Image.fromarray(np.minimum(np.asarray(m1), np.asarray(m2)), "L")
    branco = papel(lente_m, "#F2EEE6")
    iris_m = Image.fromarray(np.minimum(np.asarray(mascara(S, S, lambda d, s: _circulo(d, s, 128, 128, 272, 272))),
                                        np.asarray(lente_m)), "L")
    iris = papel(iris_m, "#B23A48", 5, 0.8, 0.25)
    spr = montar((S, S), [(branco, 0, 0), (iris, 0, 0)])

    def det(d, ox, oy):
        d.ellipse([ox + 168, oy + 168, ox + 232, oy + 232], fill=(10, 8, 14, 255))
        d.ellipse([ox + 206, oy + 172, ox + 228, oy + 194], fill=(255, 255, 255, 235))
        for ang in (-60, -30, 0, 30, 60):
            a = math.radians(ang - 90)
            x0, y0 = ox + 200 + math.cos(a) * 205, oy + 200 + math.sin(a) * 100 - 5
            d.line([x0, y0, x0 + math.cos(a) * 28, y0 + math.sin(a) * 28], fill=CONTORNO + (255,), width=7)
    return _detalhe(spr, det)


def prop_interrogacao() -> Sprite:
    return papel(_glifo("?", 380, 400), "#FFD23F", 9)


def prop_caveira() -> Sprite:
    S = 400
    m = mascara(S, S, lambda d, s: (_circulo(d, s, 78, 36, 322, 280),
                                    d.rounded_rectangle([128 * s, 210 * s, 272 * s, 335 * s], 30 * s, fill=255)))
    spr = papel(m, "#ECE6D6")

    def det(d, ox, oy):
        esc = (26, 18, 30, 255)
        d.ellipse([ox + 118, oy + 138, ox + 190, oy + 214], fill=esc)
        d.ellipse([ox + 210, oy + 138, ox + 282, oy + 214], fill=esc)
        d.polygon([(ox + 200, oy + 220), (ox + 182, oy + 258), (ox + 218, oy + 258)], fill=esc)
        d.line([ox + 140, oy + 290, ox + 260, oy + 290], fill=esc, width=6)
        for x in (162, 186, 214, 238):
            d.line([ox + x, oy + 278, ox + x, oy + 326], fill=esc, width=6)
    return _detalhe(spr, det)


def prop_relogio() -> Sprite:
    S = 400
    aro = papel(mascara(S, S, lambda d, s: _circulo(d, s, 40, 40, 360, 360)), "#D4A017")
    face = papel(mascara(S, S, lambda d, s: _circulo(d, s, 78, 78, 322, 322)), "#F7F1E3", 4, 0.6, 0.2)
    spr = montar((S, S), [(aro, 0, 0), (face, 0, 0)])

    def det(d, ox, oy):
        c = (ox + 200, oy + 200)
        for i in range(12):
            a = math.radians(i * 30)
            r0 = 100 if i % 3 else 88
            d.line([c[0] + math.cos(a) * r0, c[1] + math.sin(a) * r0, c[0] + math.cos(a) * 112,
                    c[1] + math.sin(a) * 112], fill=CONTORNO + (255,), width=8 if i % 3 == 0 else 5)
        d.line([c, (c[0], c[1] - 72)], fill=CONTORNO + (255,), width=14)
        d.line([c, (c[0] + 74, c[1] + 26)], fill=(178, 34, 52, 255), width=9)
        d.ellipse([c[0] - 13, c[1] - 13, c[0] + 13, c[1] + 13], fill=CONTORNO + (255,))
    return _detalhe(spr, det)


def prop_moeda() -> Sprite:
    S = 400
    spr = papel(mascara(S, S, lambda d, s: _circulo(d, s, 50, 50, 350, 350)), "#F4C430")
    cifrao = papel(_glifo("$", 230, 400), "#C8961A", 0, 0.9, 0)

    def det(d, ox, oy):
        d.ellipse([ox + 82, oy + 82, ox + 318, oy + 318], outline=(176, 128, 20, 255), width=10)
    _detalhe(spr, det)
    colar(spr.img, cifrao, spr.ox, spr.oy)
    return spr


def prop_raio() -> Sprite:
    pts = [(232, 15), (88, 222), (186, 222), (138, 388), (316, 158), (212, 158), (268, 15)]
    return papel(mascara(400, 400, lambda d, s: _poli(d, s, pts), arredondar=2), "#FFD60A", 9)


def prop_alerta() -> Sprite:
    S = 400
    spr = papel(mascara(S, S, lambda d, s: _poli(d, s, [(200, 38), (372, 352), (28, 352)]), arredondar=10), "#FFC300", 9)
    excl = _glifo("!", 210, 400)
    excl = excl.transform(excl.size, Image.AFFINE, (1, 0, 0, 0, 1, -40))
    colar(spr.img, papel(excl, "#1B1B22", 0, 0.5, 0, textura=False), spr.ox, spr.oy)
    return spr


def prop_piramide() -> Sprite:
    S = 400
    spr = papel(mascara(S, S, lambda d, s: _poli(d, s, [(200, 48), (384, 342), (16, 342)])), "#E9C46A")

    def det(d, ox, oy):
        d.polygon([(ox + 200, oy + 48), (ox + 384, oy + 342), (ox + 236, oy + 342)], fill=(150, 112, 50, 120))
        for y in range(110, 340, 34):
            frac = (y - 48) / 294
            d.line([ox + 200 - 184 * frac + 8, oy + y, ox + 200 + 184 * frac - 8, oy + y], fill=(120, 88, 36, 110), width=3)
        d.rectangle([ox + 186, oy + 296, ox + 214, oy + 342], fill=(30, 22, 18, 255))
    return _detalhe(spr, det)


def prop_foguete() -> Sprite:
    S = 400
    chama = papel(mascara(S, S, lambda d, s: _poli(d, s, [(166, 318), (200, 398), (234, 318)]), arredondar=3), "#FF9F1C", 6)
    chama2 = papel(mascara(S, S, lambda d, s: _poli(d, s, [(184, 318), (200, 368), (216, 318)])), "#FFE66D", 0, 0.5, 0)
    aletas = papel(mascara(S, S, lambda d, s: (_poli(d, s, [(152, 236), (96, 334), (152, 314)]),
                                               _poli(d, s, [(248, 236), (304, 334), (248, 314)]))), "#E63946", 7)
    corpo = papel(mascara(S, S, lambda d, s: (d.rounded_rectangle([150 * s, 104 * s, 250 * s, 325 * s], 44 * s, fill=255),
                                              _poli(d, s, [(150, 140), (200, 22), (250, 140)])), arredondar=4), "#ECECEC", 8)
    ponta = papel(mascara(S, S, lambda d, s: _poli(d, s, [(163, 108), (200, 26), (237, 108)]), arredondar=3), "#E63946", 0, 0.6, 0)
    janela = papel(mascara(S, S, lambda d, s: _circulo(d, s, 172, 150, 228, 206)), "#5FA8D3", 6, 1.0, 0.2)
    return montar((S, S), [(chama, 0, 0), (chama2, 0, 0), (aletas, 0, 0), (corpo, 0, 0), (ponta, 0, 0), (janela, 0, 0)])


def prop_cadeado() -> Sprite:
    S = 400
    arco = mascara(S, S, lambda d, s: (_circulo(d, s, 108, 36, 292, 236), _circulo(d, s, 146, 74, 254, 198, 0)))
    ImageDraw.Draw(arco).rectangle([0, 170, S, S], fill=0)
    corpo = papel(mascara(S, S, lambda d, s: d.rounded_rectangle([78 * s, 158 * s, 322 * s, 352 * s], 34 * s, fill=255)), "#D4A017")
    spr = montar((S, S), [(papel(arco, "#AEB6C1"), 0, 0), (corpo, 0, 0)])

    def det(d, ox, oy):
        esc = (30, 22, 18, 255)
        d.ellipse([ox + 182, oy + 212, ox + 218, oy + 248], fill=esc)
        d.polygon([(ox + 190, oy + 236), (ox + 210, oy + 236), (ox + 216, oy + 298), (ox + 184, oy + 298)], fill=esc)
    return _detalhe(spr, det)


def prop_bussola() -> Sprite:
    S = 400
    aro = papel(mascara(S, S, lambda d, s: _circulo(d, s, 40, 40, 360, 360)), "#9C6B4E")
    face = papel(mascara(S, S, lambda d, s: _circulo(d, s, 74, 74, 326, 326)), "#F1EAD8", 4, 0.6, 0.15)
    norte = papel(mascara(S, S, lambda d, s: _poli(d, s, [(200, 92), (228, 200), (172, 200)])), "#D62828", 4, 0.8, 0.2)
    sul = papel(mascara(S, S, lambda d, s: _poli(d, s, [(200, 308), (228, 200), (172, 200)])), "#E9E9E9", 4, 0.8, 0.2)
    spr = montar((S, S), [(aro, 0, 0), (face, 0, 0), (sul, 0, 0), (norte, 0, 0)])

    def det(d, ox, oy):
        d.ellipse([ox + 188, oy + 188, ox + 212, oy + 212], fill=CONTORNO + (255,))
        f = textfx.fonte(46)
        d.text((ox + 200, oy + 102), "N", font=f, fill=CONTORNO + (255,), anchor="mm")
    return _detalhe(spr, det)


PROP_BUILDERS: dict[str, Callable[[], Sprite]] = {
    "planeta": prop_planeta, "lua": prop_lua, "navio": prop_navio, "olho": prop_olho,
    "interrogacao": prop_interrogacao, "caveira": prop_caveira, "relogio": prop_relogio,
    "moeda": prop_moeda, "raio": prop_raio, "alerta": prop_alerta, "piramide": prop_piramide,
    "foguete": prop_foguete, "cadeado": prop_cadeado, "bussola": prop_bussola,
}


@lru_cache(maxsize=32)
def obter_prop(nome: str) -> Sprite:
    return PROP_BUILDERS.get(nome, prop_interrogacao)()


@lru_cache(maxsize=16)
def brilho(raio: int, cor: tuple[int, int, int]) -> Image.Image:
    tam = raio * 2
    yy, xx = np.mgrid[0:tam, 0:tam].astype(np.float32)
    d = np.sqrt((xx - raio) ** 2 + (yy - raio) ** 2) / raio
    a = np.clip(1 - d, 0, 1) ** 2.2 * 0.75
    img = np.dstack([np.full_like(a, c) for c in cor] + [a * 255]).astype(np.uint8)
    return Image.fromarray(img, "RGBA")


# ================================================================== personagem
PELE, CABELO, MOLETOM, CALCA, SAPATO = "#F6D2B0", "#2D1E2F", "#F2A541", "#2B2D42", "#1B1B24"


def _corpo_personagem(pose: str) -> Sprite:
    W, H = 480, 760
    def cap(d, s, p0, p1, r):
        d.line([p0[0] * s, p0[1] * s, p1[0] * s, p1[1] * s], fill=255, width=int(2 * r * s))
        for (x, y) in (p0, p1):
            d.ellipse([(x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s], fill=255)

    pernas = papel(mascara(W, H, lambda d, s: (d.rounded_rectangle([166 * s, 560 * s, 226 * s, 728 * s], 24 * s, fill=255),
                                               d.rounded_rectangle([254 * s, 560 * s, 314 * s, 728 * s], 24 * s, fill=255))), CALCA, 7)
    sapatos = papel(mascara(W, H, lambda d, s: (_circulo(d, s, 146, 706, 236, 758), _circulo(d, s, 244, 706, 334, 758))), SAPATO, 7)
    capuz = papel(mascara(W, H, lambda d, s: _circulo(d, s, 150, 286, 330, 410)), "#C9822C", 7)
    corpo = papel(mascara(W, H, lambda d, s: _poli(d, s, [(156, 352), (324, 352), (360, 606), (120, 606)]), arredondar=9), MOLETOM, 8)
    if pose == "alto":
        bracos = [((160, 390), (92, 292)), ((320, 390), (388, 292))]
    elif pose == "queixo":
        bracos = [((160, 390), (128, 560)), ((320, 390), (300, 318))]
    else:
        bracos = [((160, 390), (124, 566)), ((320, 390), (356, 566))]
    braco_m = mascara(W, H, lambda d, s: [cap(d, s, a, b, 27) for a, b in bracos])
    bracos_s = papel(braco_m, MOLETOM, 7)
    maos = papel(mascara(W, H, lambda d, s: [_circulo(d, s, b[0] - 30, b[1] - 30, b[0] + 30, b[1] + 30) for _, b in bracos]), PELE, 7)
    cabeca = papel(mascara(W, H, lambda d, s: _circulo(d, s, 140, 88, 340, 292)), PELE, 8)
    cabelo_m = mascara(W, H, lambda d, s: (_circulo(d, s, 130, 70, 350, 252),
                                           d.rectangle([0, 162 * s, W * s, H * s], fill=0),
                                           _circulo(d, s, 186, 52, 252, 112),
                                           _circulo(d, s, 236, 60, 292, 116)))
    cabelo = papel(cabelo_m, CABELO, 7)
    return montar((W, H), [(pernas, 0, 0), (sapatos, 0, 0), (capuz, 0, 0), (corpo, 0, 0), (bracos_s, 0, 0),
                           (maos, 0, 0), (cabeca, 0, 0), (cabelo, 0, 0)])


def _pose(emocao: str) -> str:
    return {"surpreso": "alto", "assustado": "alto", "pensativo": "queixo"}.get(emocao, "baixo")


@lru_cache(maxsize=8)
def corpo_cache(pose: str) -> Sprite:
    return _corpo_personagem(pose)


@lru_cache(maxsize=256)
def personagem(emocao: str, olhos_abertos: bool, boca: int, olhar: tuple[int, int]) -> Sprite:
    base = corpo_cache(_pose(emocao))
    spr = Sprite(base.img.copy(), base.ox, base.oy)
    d = ImageDraw.Draw(spr.img)
    ox, oy = spr.ox, spr.oy
    preto = CONTORNO + (255,)
    grande = emocao in ("surpreso", "assustado")
    rx, ry = (29, 35) if grande else (25, 30)
    for cx in (205, 275):
        cy = 196
        if olhos_abertos:
            d.ellipse([ox + cx - rx, oy + cy - ry, ox + cx + rx, oy + cy + ry], fill=(250, 250, 250, 255), outline=preto, width=5)
            pr = 10 if emocao == "assustado" else 13
            px, py = ox + cx + olhar[0] * 9, oy + cy + olhar[1] * 9
            d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=preto)
            d.ellipse([px - pr * 0.6, py - pr * 0.75, px - pr * 0.1, py - pr * 0.25], fill=(255, 255, 255, 255))
        else:
            d.arc([ox + cx - rx, oy + cy - 14, ox + cx + rx, oy + cy + 18], 200, 340, fill=preto, width=7)
    sob = {
        "neutro": [((180, 152), (228, 149)), ((252, 149), (300, 152))],
        "surpreso": [((178, 134), (228, 126)), ((252, 126), (302, 134))],
        "assustado": [((180, 150), (228, 132)), ((252, 132), (300, 150))],
        "pensativo": [((180, 150), (228, 150)), ((252, 136), (300, 128))],
        "feliz": [((180, 146), (228, 140)), ((252, 140), (300, 146))],
        "serio": [((180, 138), (228, 154)), ((252, 154), (300, 138))],
    }[emocao if emocao in EMOCOES else "neutro"]
    for (a, b) in sob:
        d.line([ox + a[0], oy + a[1], ox + b[0], oy + b[1]], fill=preto, width=10)
        for p in (a, b):
            d.ellipse([ox + p[0] - 5, oy + p[1] - 5, ox + p[0] + 5, oy + p[1] + 5], fill=preto)
    cx, cy = ox + 240, oy + 252
    escuro = (70, 18, 32, 255)
    if boca == 0:
        if emocao == "feliz":
            d.arc([cx - 30, cy - 26, cx + 30, cy + 14], 20, 160, fill=preto, width=7)
        elif emocao == "surpreso":
            d.ellipse([cx - 11, cy - 12, cx + 11, cy + 14], fill=escuro, outline=preto, width=5)
        elif emocao == "assustado":
            pts = [(cx - 26 + i * 8.6, cy + (4 if i % 2 else -4)) for i in range(7)]
            d.line(pts, fill=preto, width=6)
        elif emocao == "serio":
            d.arc([cx - 24, cy - 2, cx + 24, cy + 26], 200, 340, fill=preto, width=7)
        elif emocao == "pensativo":
            d.line([cx - 8, cy + 2, cx + 24, cy - 4], fill=preto, width=7)
        else:
            d.line([cx - 20, cy, cx + 20, cy], fill=preto, width=7)
    else:
        a, b = (18, 12) if boca == 1 else (24, 22)
        d.ellipse([cx - a, cy - b + 4, cx + a, cy + b + 4], fill=escuro, outline=preto, width=6)
        d.ellipse([cx - a * 0.55, cy + b * 0.25 + 4, cx + a * 0.55, cy + b + 2], fill=(214, 92, 104, 255))
    if emocao == "feliz":
        for x in (182, 298):
            d.ellipse([ox + x - 16, oy + 228, ox + x + 16, oy + 244], fill=(240, 120, 120, 90))
    return spr


@lru_cache(maxsize=4)
def sombra_chao(largura: int) -> Image.Image:
    m = Image.new("L", (largura, largura // 4), 0)
    ImageDraw.Draw(m).ellipse([0, 0, largura - 1, largura // 4 - 1], fill=150)
    m = m.filter(ImageFilter.GaussianBlur(10))
    img = Image.new("RGBA", m.size, (0, 0, 0, 0))
    img.putalpha(m)
    return img


# ================================================================= cenários
@dataclass
class Cenario:
    nome: str
    fundo: Image.Image      # RGB, camada distante (paralaxe)
    frente: Image.Image     # RGBA, terreno próximo
    chao_y: int             # y (mundo) dos pés do personagem
    particulas: str
    cor_brilho: tuple[int, int, int]
    cor_particula: tuple[int, int, int]


def _ceu(w: int, h: int, paradas: list[tuple[float, str]]) -> Image.Image:
    ys = np.linspace(0, 1, h, dtype=np.float32)
    canais = []
    pos = [p for p, _ in paradas]
    cores = [rgb(c) for _, c in paradas]
    for i in range(3):
        canais.append(np.interp(ys, pos, [c[i] for c in cores]))
    col = np.stack(canais, axis=1)[:, None, :].repeat(w, axis=1)
    return Image.fromarray(col.astype(np.uint8), "RGB")


def _brilho_radial(img: Image.Image, cx: float, cy: float, raio: float, cor, forca: float = 0.6) -> None:
    g = brilho(int(raio), rgb(cor) if isinstance(cor, str) else cor)
    a = np.asarray(g, dtype=np.float32)
    a[..., 3] *= forca / 0.75
    colar(img, Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA"), cx - raio, cy - raio)


def _estrelas(img: Image.Image, n: int, seed: int, y_max: float) -> None:
    rng = random.Random(seed)
    d = ImageDraw.Draw(img, "RGBA")
    w = img.width
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, y_max)
        r = rng.choice([1.2, 1.6, 2.2, 3.0])
        a = rng.randint(120, 255)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 250, 235, a))
        if r >= 3.0 and rng.random() < 0.5:
            d.line([x - 9, y, x + 9, y], fill=(255, 250, 235, 120), width=1)
            d.line([x, y - 9, x, y + 9], fill=(255, 250, 235, 120), width=1)


def _nevoa(img: Image.Image, y: float, altura: float, cor, alpha: int, seed: int = 0) -> None:
    rng = random.Random(seed)
    camada = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(camada)
    c = rgb(cor) if isinstance(cor, str) else cor
    for _ in range(14):
        cx = rng.uniform(-100, img.width + 100)
        rx, ry = rng.uniform(180, 420), altura * rng.uniform(0.3, 0.6)
        cy = y + rng.uniform(-altura * 0.3, altura * 0.3)
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=c + (alpha,))
    camada = camada.filter(ImageFilter.GaussianBlur(40))
    if img.mode == "RGBA":
        img.alpha_composite(camada)
    else:
        img.paste(camada, (0, 0), camada)


def _perfil(w: int, base_y: float, amp: float, seed: int, tipo: str = "colinas", passos: int = 60) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    pts: list[tuple[float, float]] = []
    if tipo == "montanhas":
        x = -60.0
        while x < w + 120:
            pts.append((x, base_y - rng.uniform(0.15, 0.35) * amp))
            x += rng.uniform(60, 110)
            pts.append((x, base_y - rng.uniform(0.55, 1.0) * amp))
            x += rng.uniform(60, 120)
    elif tipo == "predios":
        x = -40.0
        while x < w + 80:
            larg = rng.uniform(70, 170)
            alt = base_y - rng.uniform(0.25, 1.0) * amp
            pts += [(x, alt), (x + larg, alt)]
            x += larg + rng.uniform(0, 18)
    else:
        f1, f2 = rng.uniform(1.2, 2.2), rng.uniform(3.5, 6)
        p1, p2 = rng.uniform(0, 6), rng.uniform(0, 6)
        for i in range(passos + 1):
            x = -40 + (w + 80) * i / passos
            u = x / w
            if tipo == "ondas":
                y = base_y - amp * (0.5 + 0.5 * math.sin(2 * math.pi * (u * 5 + p1))) ** 3
            elif tipo == "dunas":
                s = math.sin(2 * math.pi * (u * f1 + p1))
                y = base_y - amp * (0.55 + 0.45 * np.sign(s) * abs(s) ** 0.7)
            else:
                y = base_y - amp * (0.5 + 0.35 * math.sin(2 * math.pi * (u * f1 + p1)) + 0.15 * math.sin(2 * math.pi * (u * f2 + p2)))
            pts.append((x, y))
    return pts


def _terreno(w: int, h: int, pts: list[tuple[float, float]], cor, contorno: int = 7, arred: float = 0,
             relevo: float = 0.8, sombra: float = 0.4) -> tuple[Sprite, int]:
    """Peça de terreno a partir do perfil superior; corta a máscara na área útil (mais rápido)."""
    topo = int(max(0, min(y for _, y in pts) - 10))
    altura = h - topo
    poli = [(x, y - topo) for x, y in pts] + [(w + 60, altura + 60), (-60, altura + 60)]
    m = mascara(w, altura, lambda d, s: _poli(d, s, poli), arredondar=arred)
    return papel(m, cor, contorno, relevo, sombra), topo


def _pinheiros(img: Image.Image, n: int, y_base: float, altura: tuple[float, float], cor, seed: int,
               contorno: int = 5, x_range: tuple[float, float] | None = None) -> None:
    rng = random.Random(seed)
    for _ in range(n):
        h = rng.uniform(*altura)
        wb = h * 0.42
        x = rng.uniform(*(x_range or (-40, img.width + 40)))
        caixa_w, caixa_h = int(wb + 20), int(h + 20)

        def des(d, s, h=h, wb=wb):
            for k in range(3):
                topo = 10 + k * h * 0.22
                base = 10 + h * (0.42 + k * 0.25)
                larg = wb * (0.55 + k * 0.22)
                _poli(d, s, [(10 + wb / 2, topo), (10 + wb / 2 + larg / 2, base), (10 + wb / 2 - larg / 2, base)])
            d.rectangle([(10 + wb / 2 - 6) * s, (10 + h * 0.85) * s, (10 + wb / 2 + 6) * s, (10 + h) * s], fill=255)
        spr = papel(mascara(caixa_w, caixa_h, des), cor, contorno, 0.6, 0.3)
        colar(img, spr, x - wb / 2 - 10, y_base - h - 10)


def _construir_cenario(nome: str, WW: int, WH: int, seed: int = 3) -> Cenario:
    rng = random.Random(seed)
    chao = int(WH * 0.80)

    def frente_rgba() -> Image.Image:
        return Image.new("RGBA", (WW, WH), (0, 0, 0, 0))

    frente = frente_rgba()
    if nome == "oceano":
        fundo = _ceu(WW, WH, [(0, "#060B1E"), (0.55, "#12284A"), (0.8, "#1D4068"), (1, "#1D4068")])
        _estrelas(fundo, 260, seed, WH * 0.55)
        _brilho_radial(fundo, WW * 0.74, WH * 0.2, 360, "#9EC9FF", 0.35)
        colar(fundo, papel(mascara(300, 300, lambda d, s: _circulo(d, s, 0, 0, 300, 300)), "#E9E4D0", 6, 0.6, 0), WW * 0.74 - 150, WH * 0.2 - 150)
        for i, (cor, base, amp) in enumerate([("#0F2C4A", 0.66, 50), ("#133A5E", 0.71, 60)]):
            spr, topo = _terreno(WW, WH, _perfil(WW, WH * base, amp, seed + i, "ondas"), cor, 5)
            colar(fundo, spr, 0, topo)
        for i, (cor, base, amp) in enumerate([("#16466F", 0.78, 70), ("#1B5687", 0.86, 80)]):
            spr, topo = _terreno(WW, WH, _perfil(WW, WH * base, amp, seed + 10 + i, "ondas"), cor, 7)
            colar(frente, spr, 0, topo)
        rocha = mascara(560, 300, lambda d, s: _poli(d, s, [(20, 300), (60, 120), (170, 40), (330, 30), (470, 110), (545, 300)]), arredondar=8)
        colar(frente, papel(rocha, "#3C3F4C", 8), WW * 0.5 - 280, chao - 50)
        chao -= 25
        part, brilho_c, part_c = "estrelas", (120, 190, 255), (220, 235, 255)
    elif nome == "espaco":
        fundo = _ceu(WW, WH, [(0, "#04020C"), (0.5, "#120A2C"), (1, "#1E1240")])
        for cor, x, y, r in [("#5B2A86", 0.3, 0.3, 520), ("#1F6F8B", 0.75, 0.55, 460), ("#8B2F5B", 0.5, 0.15, 380)]:
            _brilho_radial(fundo, WW * x, WH * y, r, cor, 0.55)
        _estrelas(fundo, 520, seed, WH)
        planeta = papel(mascara(700, 700, lambda d, s: _circulo(d, s, 0, 0, 700, 700)), "#3A2C6B", 8, 0.8, 0)
        colar(fundo, planeta, WW * 0.62, WH * 0.58)
        spr, topo = _terreno(WW, WH, _perfil(WW, chao + 40, 90, seed, "colinas"), "#5A5266", 8, 3)
        colar(frente, spr, 0, topo)
        d = ImageDraw.Draw(frente)
        for _ in range(9):
            x, y, r = rng.uniform(0, WW), rng.uniform(chao + 60, WH - 40), rng.uniform(18, 46)
            d.ellipse([x - r, y - r * 0.45, x + r, y + r * 0.45], fill=(52, 46, 62, 255), outline=CONTORNO + (255,), width=4)
        part, brilho_c, part_c = "estrelas", (170, 120, 255), (230, 220, 255)
    elif nome == "floresta":
        fundo = _ceu(WW, WH, [(0, "#04110F"), (0.55, "#0C2E2A"), (1, "#123F38")])
        _brilho_radial(fundo, WW * 0.5, WH * 0.25, 520, "#6FD3B8", 0.25)
        _pinheiros(fundo, 26, WH * 0.70, (320, 520), "#0B2622", seed=seed, contorno=4)
        _nevoa(fundo, WH * 0.66, 220, "#7FB8A8", 70, seed)
        _pinheiros(fundo, 16, WH * 0.78, (420, 680), "#0E302A", seed=seed + 1, contorno=5)
        _nevoa(fundo, WH * 0.76, 200, "#8CC4B4", 60, seed + 2)
        spr, topo = _terreno(WW, WH, _perfil(WW, chao + 30, 70, seed, "colinas"), "#1B4A34", 8, 3)
        colar(frente, spr, 0, topo)
        _pinheiros(frente, 3, chao + 40, (760, 900), "#0A2219", seed=seed + 3, contorno=8, x_range=(0, WW * 0.22))
        _pinheiros(frente, 3, chao + 40, (760, 900), "#0A2219", seed=seed + 4, contorno=8, x_range=(WW * 0.82, WW))
        part, brilho_c, part_c = "poeira", (150, 255, 210), (190, 255, 220)
    elif nome == "cidade":
        fundo = _ceu(WW, WH, [(0, "#070A18"), (0.6, "#1A1A3F"), (1, "#2B2552")])
        _estrelas(fundo, 150, seed, WH * 0.45)
        colar(fundo, papel(mascara(240, 240, lambda d, s: _circulo(d, s, 0, 0, 240, 240)), "#F0E8C8", 6, 0.6, 0), WW * 0.18, WH * 0.16)
        _brilho_radial(fundo, WW * 0.18 + 120, WH * 0.16 + 120, 300, "#F5E6A8", 0.25)
        for i, (cor, base, amp, janelas) in enumerate([("#141834", 0.72, 620, 0.25), ("#1C2246", 0.79, 460, 0.35)]):
            pts = _perfil(WW, WH * base, amp, seed + i, "predios")
            spr, topo = _terreno(WW, WH, pts, cor, 5, relevo=0.5)
            dd = ImageDraw.Draw(spr.img)
            r2 = random.Random(seed + 20 + i)
            for k in range(0, len(pts) - 1, 2):
                (x0, y0), (x1, _) = pts[k], pts[k + 1]
                for yy in range(int(y0 - topo + 30), int(WH * base - topo), 46):
                    for xx in range(int(x0 + 16), int(x1 - 20), 34):
                        if r2.random() < janelas:
                            dd.rectangle([xx + spr.ox, yy + spr.oy, xx + 16 + spr.ox, yy + 24 + spr.oy],
                                         fill=(255, 214, 120, 255) if r2.random() < 0.8 else (140, 210, 255, 255))
            colar(fundo, spr, 0, topo)
        spr, topo = _terreno(WW, WH, [(-40, chao + 20), (WW + 40, chao + 20)], "#20202C", 8)
        colar(frente, spr, 0, topo)
        poste = mascara(80, 760, lambda d, s: (d.rectangle([32 * s, 60 * s, 48 * s, 760 * s], fill=255),
                                               d.rounded_rectangle([6 * s, 30 * s, 74 * s, 80 * s], 14 * s, fill=255)))
        x_p = WW * 0.86
        colar(frente, papel(poste, "#2E2E3A", 6), x_p, chao - 740)
        _brilho_radial(frente, x_p + 40, chao - 690, 260, "#FFD27A", 0.5)
        part, brilho_c, part_c = "poeira", (255, 210, 120), (255, 230, 180)
    elif nome == "deserto":
        fundo = _ceu(WW, WH, [(0, "#1E0B33"), (0.45, "#6B2346"), (0.7, "#D9633A"), (1, "#F2A65A")])
        _brilho_radial(fundo, WW * 0.5, WH * 0.62, 520, "#FFC46B", 0.8)
        colar(fundo, papel(mascara(320, 320, lambda d, s: _circulo(d, s, 0, 0, 320, 320)), "#FFD27F", 0, 0.4, 0), WW * 0.5 - 160, WH * 0.62 - 220)
        for x, sz in ((WW * 0.15, 360), (WW * 0.32, 240)):
            tri = mascara(int(sz), int(sz * 0.62), lambda d, s, sz=sz: _poli(d, s, [(sz / 2, 0), (sz, sz * 0.62), (0, sz * 0.62)]))
            colar(fundo, papel(tri, "#7A3550", 5, 0.6, 0.2), x, WH * 0.70 - sz * 0.62)
        spr, topo = _terreno(WW, WH, _perfil(WW, WH * 0.72, 70, seed, "dunas"), "#8E3F45", 5)
        colar(fundo, spr, 0, topo)
        spr, topo = _terreno(WW, WH, _perfil(WW, chao + 40, 110, seed + 1, "dunas"), "#C8693A", 8, 4)
        colar(frente, spr, 0, topo)
        part, brilho_c, part_c = "areia", (255, 200, 120), (255, 220, 170)
    elif nome == "montanha":
        fundo = _ceu(WW, WH, [(0, "#081426"), (0.55, "#1D3B5C"), (1, "#4C7A9C")])
        _estrelas(fundo, 220, seed, WH * 0.5)
        for i, (cor, base, amp) in enumerate([("#2A4767", 0.66, 760), ("#355A80", 0.74, 560)]):
            pts = _perfil(WW, WH * base, amp, seed + i, "montanhas")
            spr, topo = _terreno(WW, WH, pts, cor, 6)
            dd = ImageDraw.Draw(spr.img)
            for k in range(1, len(pts) - 1):
                x, y = pts[k]
                if y < pts[k - 1][1] and y < pts[k + 1][1]:
                    dd.polygon([(x + spr.ox, y - topo + spr.oy), (x - 46 + spr.ox, y - topo + 70 + spr.oy),
                                (x - 10 + spr.ox, y - topo + 58 + spr.oy), (x + 12 + spr.ox, y - topo + 76 + spr.oy),
                                (x + 50 + spr.ox, y - topo + 66 + spr.oy)], fill=(235, 242, 250, 255))
            colar(fundo, spr, 0, topo)
        _nevoa(fundo, WH * 0.72, 200, "#B8D4EA", 60, seed)
        spr, topo = _terreno(WW, WH, _perfil(WW, chao + 30, 60, seed + 5, "colinas"), "#E6EEF5", 8, 3, relevo=1.0)
        colar(frente, spr, 0, topo)
        _pinheiros(frente, 2, chao + 50, (700, 820), "#123247", seed=seed + 6, contorno=8, x_range=(0, WW * 0.18))
        part, brilho_c, part_c = "neve", (180, 220, 255), (255, 255, 255)
    elif nome == "vulcao":
        fundo = _ceu(WW, WH, [(0, "#0C0204"), (0.5, "#2B0708"), (1, "#5E1409")])
        _brilho_radial(fundo, WW * 0.5, WH * 0.36, 620, "#FF5A1F", 0.7)
        cone = mascara(WW, int(WH * 0.5), lambda d, s: _poli(d, s, [(WW * 0.12, WH * 0.5), (WW * 0.42, WH * 0.08),
                                                                     (WW * 0.58, WH * 0.08), (WW * 0.88, WH * 0.5)]), arredondar=6)
        cone_s = papel(cone, "#2A1212", 7)
        dd = ImageDraw.Draw(cone_s.img)
        for k, xs in enumerate((0.47, 0.53, 0.5)):
            pts = [(WW * xs + cone_s.ox, WH * 0.09 + cone_s.oy)]
            y = WH * 0.09
            x = WW * xs
            r2 = random.Random(seed + k)
            while y < WH * 0.45:
                y += 60
                x += r2.uniform(-40, 40)
                pts.append((x + cone_s.ox, y + cone_s.oy))
            dd.line(pts, fill=(255, 110, 40, 255), width=14, joint="curve")
            dd.line(pts, fill=(255, 210, 90, 255), width=5, joint="curve")
        colar(fundo, cone_s, 0, WH * 0.30)
        _nevoa(fundo, WH * 0.22, 260, "#3B2B2B", 140, seed)
        spr, topo = _terreno(WW, WH, _perfil(WW, chao + 40, 80, seed, "colinas"), "#1E1212", 8, 3)
        dd = ImageDraw.Draw(spr.img)
        for _ in range(6):
            x0 = rng.uniform(0, WW)
            y0 = rng.uniform(chao + 80 - topo, WH - topo - 40)
            pts = [(x0 + spr.ox, y0 + spr.oy)]
            for _ in range(4):
                x0 += rng.uniform(30, 70)
                y0 += rng.uniform(-20, 20)
                pts.append((x0 + spr.ox, y0 + spr.oy))
            dd.line(pts, fill=(255, 100, 30, 255), width=7)
        colar(frente, spr, 0, topo)
        part, brilho_c, part_c = "brasas", (255, 110, 40), (255, 150, 60)
    elif nome == "caverna":
        fundo = _ceu(WW, WH, [(0, "#070403"), (0.55, "#1E130D"), (1, "#2E1D13")])
        # parede de pedra com arcos de túneis
        parede = mascara(WW, int(WH * 0.62), lambda d, s: (
            d.rectangle([0, int(WH * 0.12) * s, WW * s, int(WH * 0.62) * s], fill=255),
            *[d.rounded_rectangle([(x - 150) * s, int(WH * 0.27) * s, (x + 150) * s, int(WH * 0.70) * s], 150 * s,
                                  fill=0) for x in (WW * 0.22, WW * 0.78)],
            d.rounded_rectangle([(WW * 0.5 - 210) * s, int(WH * 0.20) * s, (WW * 0.5 + 210) * s, int(WH * 0.70) * s],
                                210 * s, fill=0)))
        parede_s = papel(parede, "#3A281C", 6, 0.9, 0.35)
        dd = ImageDraw.Draw(parede_s.img)
        r2 = random.Random(seed)
        for _ in range(140):  # blocos de pedra
            x, y = r2.uniform(0, WW), r2.uniform(WH * 0.13, WH * 0.6)
            w, h = r2.uniform(60, 130), r2.uniform(30, 60)
            dd.rounded_rectangle([x + parede_s.ox, y + parede_s.oy, x + w + parede_s.ox, y + h + parede_s.oy], 8,
                                 outline=(28, 18, 12, 140), width=3)
        colar(fundo, parede_s, 0, 0)
        for x in (WW * 0.22, WW * 0.5, WW * 0.78):  # luz quente vindo de dentro dos túneis
            _brilho_radial(fundo, x, WH * 0.55, 230, "#FF8A3D", 0.35)
        estal = mascara(WW, 360, lambda d, s: [_poli(d, s, [(x - r2.uniform(25, 45), 0), (x + r2.uniform(25, 45), 0),
                                                              (x, r2.uniform(140, 340))])
                                               for x in range(30, WW, 95)])
        colar(fundo, papel(estal, "#2B1D14", 5, 0.8, 0.3), 0, WH * 0.10)
        spr, topo = _terreno(WW, WH, _perfil(WW, chao + 30, 60, seed, "colinas"), "#4A3324", 8, 3)
        colar(frente, spr, 0, topo)
        for x_t in (WW * 0.08, WW * 0.92):  # tochas
            haste = mascara(60, 520, lambda d, s: d.rectangle([24 * s, 60 * s, 36 * s, 520 * s], fill=255))
            colar(frente, papel(haste, "#3B2A1E", 5), x_t - 30, chao - 480)
            chama = mascara(80, 120, lambda d, s: _poli(d, s, [(40, 0), (75, 80), (40, 120), (5, 80)]), arredondar=6)
            colar(frente, papel(chama, "#FFB03B", 4, 0.6, 0), x_t - 40, chao - 560)
            _brilho_radial(frente, x_t, chao - 500, 260, "#FF8A3D", 0.55)
        part, brilho_c, part_c = "poeira", (255, 150, 60), (255, 190, 120)
    elif nome == "ruinas":
        fundo = _ceu(WW, WH, [(0, "#140E22"), (0.5, "#3E2638"), (0.78, "#8A5040"), (1, "#B8704A")])
        _brilho_radial(fundo, WW * 0.62, WH * 0.58, 480, "#FFB06A", 0.55)
        templo = mascara(WW, int(WH * 0.4), lambda d, s: (
            _poli(d, s, [(WW * 0.18, WH * 0.12), (WW * 0.5, WH * 0.03), (WW * 0.82, WH * 0.12)]),
            d.rectangle([WW * 0.17 * s, WH * 0.12 * s, WW * 0.83 * s, WH * 0.145 * s], fill=255),
            *[d.rectangle([(WW * 0.2 + k * WW * 0.105) * s, WH * 0.145 * s, (WW * 0.2 + k * WW * 0.105 + 46) * s,
                           (WH * 0.40 if k != 4 else WH * 0.30) * s], fill=255) for k in range(6)]))
        colar(fundo, papel(templo, "#4A3242", 5, 0.6, 0.25), 0, WH * 0.38)
        spr, topo = _terreno(WW, WH, _perfil(WW, WH * 0.78, 40, seed, "colinas"), "#5A3A3E", 5)
        colar(fundo, spr, 0, topo)
        spr, topo = _terreno(WW, WH, _perfil(WW, chao + 30, 50, seed + 1, "colinas"), "#7A5E48", 8, 3)
        colar(frente, spr, 0, topo)
        for x_c, alt in ((WW * 0.06, 980), (WW * 0.90, 640)):  # colunas (uma quebrada)
            col = mascara(150, alt, lambda d, s, alt=alt: (
                d.rectangle([20 * s, 40 * s, 130 * s, alt * s], fill=255),
                d.rectangle([0, 0, 150 * s, 50 * s], fill=255) if alt > 800 else
                _poli(d, s, [(20, 40), (130, 70), (110, 20), (60, 55), (40, 10)])))
            col_s = papel(col, "#C9B79C", 7)
            dd = ImageDraw.Draw(col_s.img)
            for fx in (45, 75, 105):
                dd.line([fx + col_s.ox, 70 + col_s.oy, fx + col_s.ox, alt - 10 + col_s.oy], fill=(150, 132, 108, 200), width=5)
            colar(frente, col_s, x_c - 75, chao + 30 - alt)
        part, brilho_c, part_c = "poeira", (255, 190, 120), (255, 220, 170)
    else:  # abismo
        fundo = _ceu(WW, WH, [(0, "#030306"), (0.6, "#0E0C18"), (1, "#1A1626")])
        feixe = Image.new("RGBA", (WW, WH), (0, 0, 0, 0))
        ImageDraw.Draw(feixe).polygon([(WW * 0.42, 0), (WW * 0.58, 0), (WW * 0.75, WH), (WW * 0.25, WH)],
                                      fill=(190, 200, 255, 38))
        feixe = feixe.filter(ImageFilter.GaussianBlur(50))
        fundo.paste(feixe, (0, 0), feixe)
        _nevoa(fundo, WH * 0.62, 260, "#3A3550", 120, seed)
        for _ in range(5):
            x, y, r = rng.uniform(80, WW - 80), rng.uniform(WH * 0.3, WH * 0.6), rng.uniform(40, 90)
            pedra = mascara(int(r * 2), int(r * 1.4), lambda d, s, r=r: _poli(
                d, s, [(0, r * 0.5), (r * 0.6, 0), (r * 1.6, r * 0.15), (r * 2, r * 0.7), (r, r * 1.4)]), arredondar=3)
            colar(fundo, papel(pedra, "#2A2638", 5, 0.8, 0.3), x - r, y)
        spr, topo = _terreno(WW, WH, _perfil(WW, chao + 30, 50, seed, "colinas"), "#1B1A26", 8, 3)
        colar(frente, spr, 0, topo)
        part, brilho_c, part_c = "poeira", (170, 170, 255), (200, 200, 255)
    return Cenario(nome, fundo.convert("RGB"), frente, chao, part, brilho_c, part_c)


# ============================================================== renderizador
@dataclass
class CenaTempo:
    indice: int
    inicio: float
    fim: float
    cenario: Cenario
    objeto: str | None
    emocao: str
    camera: str
    destaque: str
    personagem: bool
    lado: int  # 1 = personagem à esquerda, -1 = à direita


class Renderizador:
    TRANSICAO = 0.30
    Y_LEGENDA = 0.50  # altura do centro da legenda (fração da tela)

    def __init__(self, cfg: Config, cenas: list[CenaTempo], palavras, env_voz: np.ndarray, duracao: float,
                 cor_destaque: str = "#FFE14D"):
        self.cfg = cfg
        self.W, self.H, self.fps = cfg.width, cfg.height, cfg.fps
        self.WW, self.WH = int(self.W * 1.25), int(self.H * 1.25)
        self.cenas = cenas
        self.palavras = palavras
        self.env = env_voz
        self.duracao = duracao
        self.cor_destaque = cor_destaque
        self.blocos = self._blocos_legenda(palavras)
        self._cache_legenda: dict = {}
        self._cache_destaque: dict = {}
        self._overlays = self._criar_overlays()
        rng = random.Random(5)
        self._piscadas = []
        t = 1.2
        while t < duracao:
            self._piscadas.append(t)
            t += rng.uniform(2.4, 4.2)
        self._part_seed = [(rng.random(), rng.random(), rng.uniform(0.4, 1.0), rng.random()) for _ in range(70)]

    # --------------------------------------------------------- preparação
    def _criar_overlays(self) -> list[Image.Image]:
        W, H = self.W, self.H
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
        vinheta = np.clip((d - 0.55) / 0.6, 0, 1) ** 1.6 * 200
        rng = np.random.default_rng(3)
        overlays = []
        for _ in range(3):
            grao = rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32)
            grao = np.asarray(Image.fromarray(np.clip(grao * 40 + 128, 0, 255).astype(np.uint8), "L").resize((W, H)),
                              dtype=np.float32)
            claro = grao > 128
            a = np.clip(vinheta + np.abs(grao - 128) * 0.18, 0, 255)
            cor = np.where(claro[..., None], 255, 0) * np.ones((1, 1, 3))
            cor = np.where((vinheta > 1)[..., None], 0, cor)
            overlays.append(Image.fromarray(np.dstack([cor, a]).astype(np.uint8), "RGBA"))
        return overlays

    @staticmethod
    def _blocos_legenda(palavras) -> list[tuple[float, float, list]]:
        blocos, atual = [], []
        for p in palavras:
            atual.append(p)
            texto = " ".join(x.texto for x in atual)
            if len(atual) >= 3 or len(texto) >= 16 or p.texto[-1:] in ".!?,;:…":
                blocos.append(atual)
                atual = []
        if atual:
            blocos.append(atual)
        # nenhuma palavra sozinha no fim de uma frase (super-video-agent: captionChunks)
        i = 1
        while i < len(blocos):
            b, anterior = blocos[i], blocos[i - 1]
            fecha_frase = anterior[-1].texto[-1:] in ".!?…"
            if len(b) == 1 and not fecha_frase:
                juntos = " ".join(x.texto for x in anterior + b)
                if len(anterior) < 4 and len(juntos) <= 24:
                    anterior.extend(b)
                    blocos.pop(i)
                    continue
                if len(anterior) >= 3:
                    b.insert(0, anterior.pop())
            i += 1
        res = []
        for i, b in enumerate(blocos):
            fim = blocos[i + 1][0].inicio if i + 1 < len(blocos) else b[-1].fim + 0.6
            res.append((0.0 if i == 0 else b[0].inicio, fim, b))
        return res

    # ------------------------------------------------------------- câmera
    def _camera(self, cena: CenaTempo, t: float) -> tuple[float, float, float]:
        dur = max(0.5, cena.fim - cena.inicio)
        tl = t - cena.inicio
        e = ease(tl / dur)
        tipo = cena.camera
        z, dx, dy = 1.06, 0.0, 0.0
        if tipo == "zoom_in":
            z, dy = 1.0 + 0.17 * e, -50 * e
        elif tipo == "zoom_out":
            z, dy = 1.17 - 0.17 * e, -50 * (1 - e)
        elif tipo == "pan_esquerda":
            z, dx = 1.10, 120 - 240 * e
        elif tipo == "pan_direita":
            z, dx = 1.10, -120 + 240 * e
        elif tipo == "subir":
            z, dy = 1.10, 150 - 280 * e
        elif tipo == "descer":
            z, dy = 1.10, -130 + 260 * e
        elif tipo == "orbita":
            z = 1.07 + 0.07 * math.sin(math.pi * e)
            dx, dy = 110 * math.sin(2 * math.pi * 0.8 * e), 60 * math.cos(2 * math.pi * 0.8 * e) - 60
        elif tipo == "tremor":
            z = 1.05 + 0.10 * e
        # respiração contínua + "punch-in" no começo de cada cena
        z += 0.012 * math.sin(t * 1.3) + 0.05 * math.exp(-tl / 0.2)
        dx += 18 * math.sin(t * 0.7)
        dy += 12 * math.sin(t * 0.9 + 1)
        if tipo == "tremor" or cena.indice == 0:
            amp = 16 * math.exp(-tl / 0.7) + (3 if tipo == "tremor" else 0)
            dx += amp * math.sin(t * 61.0)
            dy += amp * math.sin(t * 47.0 + 2)
        return z, dx, dy

    # ------------------------------------------------------------ quadros
    def _quadro_cena(self, cena: CenaTempo, t: float, indice_quadro: int) -> Image.Image:
        W, H, WW, WH = self.W, self.H, self.WW, self.WH
        z, dx, dy = self._camera(cena, t)
        vw, vh = W / z, H / z
        cx = min(max(WW / 2 + dx, vw / 2), WW - vw / 2)
        cy = min(max(WH / 2 + dy, vh / 2), WH - vh / 2)
        caixa = (cx - vw / 2, cy - vh / 2, cx + vw / 2, cy + vh / 2)
        zf = 1 + (z - 1) * 0.5
        fw, fh = W / zf, H / zf
        fcx = min(max(WW / 2 + (cx - WW / 2) * 0.45, fw / 2), WW - fw / 2)
        fcy = min(max(WH / 2 + (cy - WH / 2) * 0.45, fh / 2), WH - fh / 2)
        quadro = cena.cenario.fundo.resize((W, H), Image.BILINEAR,
                                           box=(fcx - fw / 2, fcy - fh / 2, fcx + fw / 2, fcy + fh / 2))
        escala = W / vw

        def tela(x: float, y: float) -> tuple[float, float]:
            return (x - caixa[0]) * escala, (y - caixa[1]) * escala

        tl = t - cena.inicio
        # objeto flutuante com brilho pulsante
        if cena.objeto:
            spr = obter_prop(cena.objeto)
            tamanho = 1.0 if cena.personagem else 1.35
            ox_mundo = WW / 2 + (150 * cena.lado if cena.personagem else 0)
            oy_mundo = WH * 0.36 + 18 * math.sin(t * 2.1)
            # a cena do gancho já começa montada: o 1º quadro vira a prévia do vídeo
            entrada = 1.0 if cena.indice == 0 else ease_out_back(min(1.0, tl / 0.45))
            s = escala * tamanho * (0.4 + 0.6 * entrada) * (1 + 0.025 * math.sin(t * 3.0))
            g = brilho(200, cena.cenario.cor_brilho)
            gs = int(400 * s * (1.05 + 0.08 * math.sin(t * 4)))
            if gs > 4:
                gx, gy = tela(ox_mundo, oy_mundo)
                colar(quadro, g.resize((gs, gs), Image.BILINEAR), gx - gs / 2, gy - gs / 2)
            img = spr.img.resize((max(1, int(spr.img.width * s)), max(1, int(spr.img.height * s))), Image.BILINEAR)
            px, py = tela(ox_mundo, oy_mundo)
            colar(quadro, img, px - (spr.ox + 200) * s, py - (spr.oy + 200) * s)

        frente = cena.cenario.frente.resize((W, H), Image.BILINEAR, box=caixa)
        quadro.paste(frente, (0, 0), frente)

        if cena.personagem:
            env = float(self.env[min(len(self.env) - 1, indice_quadro)]) if len(self.env) else 0.0
            boca = 2 if env > 0.62 else 1 if env > 0.22 else 0
            aberto = not any(p <= t < p + 0.12 for p in self._piscadas)
            olhar = (1 * cena.lado, -1) if (cena.objeto and tl < (cena.fim - cena.inicio) * 0.4) else (0, 0)
            spr = personagem(cena.emocao, aberto, boca, olhar)
            respira = 1 + 0.012 * math.sin(t * 2.6)
            pulo = -10 * abs(math.sin(t * 7.5)) * min(1.0, env * 2)
            treme = 2.5 * math.sin(t * 70) if cena.emocao == "assustado" else 0
            pe_x = WW / 2 - 190 * cena.lado + treme
            pe_y = cena.cenario.chao_y + 30
            sx, sy = tela(pe_x, pe_y)
            sombra = sombra_chao(int(280 * escala))
            colar(quadro, sombra, sx - sombra.width / 2, sy - sombra.height / 2)
            ep = escala * ESCALA_PERSONAGEM
            w = int(spr.img.width * ep)
            h = int(spr.img.height * ep * respira)
            img = spr.img.resize((w, h), Image.BILINEAR)
            colar(quadro, img, sx - (spr.ox + 240) * ep, sy - (spr.oy + 760) * ep * respira + pulo * ep)

        self._particulas(quadro, cena, t, caixa)
        return quadro

    def _particulas(self, quadro: Image.Image, cena: CenaTempo, t: float, caixa) -> None:
        tipo = cena.cenario.particulas
        d = ImageDraw.Draw(quadro, "RGBA")
        W, H = self.W, self.H
        c = cena.cenario.cor_particula
        px, py = -caixa[0] * 0.3, -caixa[1] * 0.3
        for i, (a, b, vel, fase) in enumerate(self._part_seed):
            if tipo == "estrelas":
                if i > 40:
                    break
                x, y = (a * W + px) % W, (b * H * 0.6 + py) % (H * 0.6)
                brilho_ = 0.5 + 0.5 * math.sin(t * (2 + vel * 3) + fase * 6)
                r = 1.5 + 2.5 * brilho_ * vel
                d.ellipse([x - r, y - r, x + r, y + r], fill=c + (int(200 * brilho_),))
            elif tipo == "brasas":
                y = (b * H - t * 160 * vel + py) % H
                x = (a * W + 30 * math.sin(t * 2 + fase * 6) + px) % W
                r = 2 + 4 * vel
                d.ellipse([x - r, y - r, x + r, y + r], fill=c + (int(230 * vel),))
            elif tipo == "neve":
                y = (b * H + t * 120 * vel + py) % H
                x = (a * W + 40 * math.sin(t * 1.5 + fase * 6) + px) % W
                r = 2 + 4 * vel
                d.ellipse([x - r, y - r, x + r, y + r], fill=c + (int(210 * vel),))
            elif tipo == "areia":
                x = (a * W + t * 260 * vel + px) % W
                y = (b * H + 10 * math.sin(t * 3 + fase * 6) + py) % H
                d.line([x, y, x + 10 * vel, y], fill=c + (int(150 * vel),), width=2)
            else:  # poeira
                x = (a * W + 25 * math.sin(t * 0.6 + fase * 6) + px) % W
                y = (b * H - t * 22 * vel + py) % H
                r = 1.5 + 3 * vel
                d.ellipse([x - r, y - r, x + r, y + r], fill=c + (int(120 * vel),))

    def _destaque(self, quadro: Image.Image, cena: CenaTempo, t: float) -> None:
        if not cena.destaque:
            return
        tl = t - (cena.inicio + 0.1)
        if cena.indice == 0:
            tl = max(tl, 1.0)  # destaque do gancho visível desde o 1º quadro
        restante = cena.fim - t
        if tl < 0:
            return
        img = self._cache_destaque.get(cena.indice)
        if img is None:
            larg = self.W > self.H  # vídeo longo 16:9: destaque menor
            img = textfx.render_texto(cena.destaque, 96 if larg else 132, self.cor_destaque,
                                      largura_max=int(self.W * (0.6 if larg else 0.82)))
            self._cache_destaque[cena.indice] = img
        esc = 0.55 + 0.45 * ease_out_back(min(1.0, tl / 0.28))
        alpha = min(1.0, restante / 0.2) if restante < 0.2 else 1.0
        w, h = max(1, int(img.width * esc)), max(1, int(img.height * esc))
        im = img.resize((w, h), Image.BILINEAR)
        if alpha < 1.0:
            a = im.getchannel("A").point(lambda v: int(v * alpha))
            im.putalpha(a)
        y = self.H * 0.17 + 6 * math.sin(t * 2.2)
        colar(quadro, im, (self.W - w) / 2, y - h / 2)

    def _legenda(self, quadro: Image.Image, t: float) -> None:
        for ini, fim, bloco in self.blocos:
            if ini - 0.05 <= t < fim:
                atual = 0
                for i, p in enumerate(bloco):
                    if p.inicio <= t:
                        atual = i
                desde = t - bloco[atual].inicio
                pop = round(1.0 + 0.16 * max(0.0, 1 - desde / 0.14), 2)
                chave = (id(bloco), atual, pop)
                img = self._cache_legenda.get(chave)
                if img is None:
                    palavras = [textfx.emoji_safe(p.texto).upper() or p.texto.upper() for p in bloco]
                    # zona segura dos Shorts (shorts-kit): ~80% da largura, longe dos botões da direita
                    img = textfx.render_legenda(palavras, atual, 92, min(self.W - 140, int(self.W * 0.80)),
                                                self.cor_destaque, escala_atual=pop)
                    if len(self._cache_legenda) > 400:
                        self._cache_legenda.clear()
                    self._cache_legenda[chave] = img
                colar(quadro, img, (self.W - img.width) / 2, self.H * self.Y_LEGENDA - img.height / 2)
                return

    def quadro(self, t: float) -> Image.Image:
        t = min(max(0.0, t), self.duracao - 1e-3)
        n = int(t * self.fps)
        idx = next((i for i, c in enumerate(self.cenas) if c.inicio <= t < c.fim), len(self.cenas) - 1)
        cena = self.cenas[idx]
        img = self._quadro_cena(cena, t, n)
        tl = t - cena.inicio
        if idx > 0 and tl < self.TRANSICAO and getattr(self, "TRANSICAO_ESTILO", "slide") == "dissolve":
            # dissolve suave (vídeos longos)
            prev = self._quadro_cena(self.cenas[idx - 1], t, n)
            img = Image.blend(prev, img, ease(tl / self.TRANSICAO))
        elif idx > 0 and tl < self.TRANSICAO and self._com_transicao(self.cenas[idx - 1], cena):
            anterior = self.cenas[idx - 1]
            prev = self._quadro_cena(anterior, t, n)
            u = ease(tl / self.TRANSICAO)
            borrar = 1 - abs(2 * (tl / self.TRANSICAO) - 1)
            direcao = 1 if idx % 2 else -1
            desloc = int(self.W * u) * direcao
            tela = Image.new("RGB", (self.W, self.H))
            tela.paste(prev, (-desloc, 0))
            tela.paste(img, (direcao * self.W - desloc, 0))
            if borrar > 0.15:
                fator = int(2 + 14 * borrar)
                tela = tela.resize((self.W // fator, self.H), Image.BILINEAR).resize((self.W, self.H), Image.BILINEAR)
            img = tela
        self._destaque(img, cena, t)
        self._legenda(img, t)
        img.paste(self._overlays[n % len(self._overlays)], (0, 0), self._overlays[n % len(self._overlays)])
        return img

    def _com_transicao(self, anterior, cena) -> bool:
        """Deslize entre cenas; formatos com câmera contínua (mapas) desligam entre cenas que seguem."""
        return True

    def quadro_np(self, t: float) -> np.ndarray:
        return np.asarray(self.quadro(t))


# ============================================================== orquestração
class Animador:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._cenarios: dict[str, Cenario] = {}

    def cenario(self, nome: str) -> Cenario:
        nome = nome if nome in CENARIOS else "abismo"
        if nome not in self._cenarios:
            WW, WH = int(self.cfg.width * 1.25), int(self.cfg.height * 1.25)
            self._cenarios[nome] = _construir_cenario(nome, WW, WH, seed=sum(map(ord, nome)))
        return self._cenarios[nome]

    def montar_cenas(self, roteiro, narracao, duracao: float) -> list[CenaTempo]:
        palavras = narracao.palavras
        cenas: list[CenaTempo] = []
        cursor = 0
        for i, c in enumerate(roteiro.cenas):
            n = len(c.texto.split())
            if i == 0:
                ini = 0.0
            else:
                ini = palavras[min(cursor, len(palavras) - 1)].inicio - 0.08 if palavras else i * duracao / len(roteiro.cenas)
            cursor += n
            cenas.append(CenaTempo(i, max(0.0, ini), 0.0, self.cenario(c.cenario), c.objeto, c.emocao, c.camera,
                                   c.destaque, c.personagem, 1 if i % 2 == 0 else -1))
        for i in range(len(cenas)):
            cenas[i].fim = cenas[i + 1].inicio if i + 1 < len(cenas) else duracao
        return [c for c in cenas if c.fim - c.inicio > 0.05]

    def renderizar(self, cenas: list[CenaTempo], narracao, audio_mix: Path, env: np.ndarray, duracao: float,
                   saida: Path, miniatura: Path | None = None) -> Path:
        from .render import gravar
        r = Renderizador(self.cfg, cenas, narracao.palavras, env, duracao)
        if miniatura:
            r.quadro(min(1.2, duracao * 0.1)).save(miniatura, quality=92)
        return gravar(self.cfg, r, duracao, audio_mix, saida)

    def _escrever_ffmpeg(self, r: Renderizador, audio_mix: Path, duracao: float, saida: Path) -> Path:
        cfg = self.cfg
        cmd = [cfg.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{cfg.width}x{cfg.height}", "-r", str(cfg.fps), "-i", "pipe:0", "-i", str(audio_mix),
               "-c:v", "libx264", "-preset", "medium", "-crf", str(cfg.crf), "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(saida)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        total = int(duracao * cfg.fps)
        try:
            for i in range(total):
                proc.stdin.write(r.quadro(i / cfg.fps).tobytes())
                if i % (cfg.fps * 5) == 0:
                    log.info(f"  renderizando… {100 * i // total}%")
            proc.stdin.close()
        except BrokenPipeError as exc:
            raise ShortsError("O FFmpeg encerrou durante a renderização.") from exc
        if proc.wait() != 0:
            raise ShortsError("O FFmpeg falhou ao gravar o vídeo animado.")
        return saida
