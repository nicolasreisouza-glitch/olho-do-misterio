"""Motor de animação 2D por código para os vídeos longos (sem gerador de imagens pago).

Dois estilos, copiados dos canais de referência:
  • "guerra"  — documentário de história em flat design (estilo Ampulheta): mapas reais com países em destaque e
    setas de ataque que se desenham, Countryballs com bandeiras e capacetes, soldados planos, documentos com carimbo,
    contadores de baixas e cartões de capítulo;
  • "ese"     — ciência "E se…?" (estilo Awaken Studios): bonecos de cabeça preta e olhos grandes, cenários planos
    (rua à noite, quarto, quadro negro, espaço, ilha, cidade vazia, laboratório), multidões, contadores e gráficos.

Cada cena é descrita por um dicionário "visual" que a IA escreve (ver CATALOGO); o renderizador desenha o fundo uma
vez, e a cada quadro só anima os elementos (entrar, balançar, piscar, setas, números a contar, câmera lenta).
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .animator import Renderizador, colar, ease, ease_out_back
from .tatico import (EMBLEMAS, FORMAS, TERRENOS, TIPOS_UNIDADE, bandeira_emblema, choque, legenda_lados,
                     obstaculo, seta_curva, terreno, unidade)
from .textfx import render_texto

RAIZ = Path(__file__).resolve().parent.parent
PRETO = (22, 22, 28)

# bandeira moderna usada numa batalha anterior a ~1700 → a da época (a tricolor francesa só existe desde 1790, etc.)
ANACRONICAS = {"FR": "FRANCA_REAL", "GB": "INGLATERRA_MEDIEVAL", "PT": "PORTUGAL_MEDIEVAL", "ES": "CASTELA",
               "DE": "SACRO_IMPERIO", "AT": "SACRO_IMPERIO", "TR": "OT",
               "RU": "RUSSIA_IMPERIAL", "MN": "MONGOL", "IR": "PERSIA", "EG": "EGITO_ANTIGO"}

# ------------------------------------------------------------------ bandeiras
# (tipo, cores): h = faixas horizontais, v = verticais; casos especiais tratados em _bandeira
BANDEIRAS = {
    "DE": ("h", ["#000000", "#DD0000", "#FFCE00"]), "DE_IMP": ("h", ["#000000", "#FFFFFF", "#DD0000"]),
    "DE_NAZI": ("especial", ["#DD0000"]), "FR": ("v", ["#002395", "#FFFFFF", "#ED2939"]),
    "GB": ("especial", ["#012169"]), "US": ("especial", ["#B22234"]), "RU": ("h", ["#FFFFFF", "#0039A6", "#D52B1E"]),
    "SU": ("especial", ["#CC0000"]), "IT": ("v", ["#009246", "#FFFFFF", "#CE2B37"]),
    "AT": ("h", ["#ED2939", "#FFFFFF", "#ED2939"]), "AH": ("h", ["#000000", "#FFD700"]),
    "HU": ("h", ["#CE2939", "#FFFFFF", "#477050"]), "TR": ("especial", ["#E30A17"]), "OT": ("especial", ["#E30A17"]),
    "JP": ("especial", ["#FFFFFF"]), "CN": ("especial", ["#DE2910"]), "ES": ("h", ["#AA151B", "#F1BF00", "#F1BF00", "#AA151B"]),
    "PT": ("v", ["#006600", "#FF0000", "#FF0000"]), "PL": ("h", ["#FFFFFF", "#DC143C"]),
    "UA": ("h", ["#0057B7", "#FFD700"]), "BE": ("v", ["#000000", "#FAE042", "#ED2939"]),
    "NL": ("h", ["#AE1C28", "#FFFFFF", "#21468B"]), "SE": ("cruz", ["#006AA7", "#FECC00"]),
    "NO": ("cruz", ["#BA0C2F", "#FFFFFF", "#00205B"]), "DK": ("cruz", ["#C8102E", "#FFFFFF"]),
    "FI": ("cruz", ["#FFFFFF", "#003580"]), "CH": ("especial", ["#D52B1E"]), "GR": ("h", ["#0D5EAF", "#FFFFFF"] * 4 + ["#0D5EAF"]),
    "BR": ("especial", ["#009C3B"]), "AR": ("h", ["#74ACDF", "#FFFFFF", "#74ACDF"]), "MX": ("v", ["#006847", "#FFFFFF", "#CE1126"]),
    "CA": ("v", ["#FF0000", "#FFFFFF", "#FFFFFF", "#FF0000"]), "IN": ("h", ["#FF9933", "#FFFFFF", "#138808"]),
    "EG": ("h", ["#CE1126", "#FFFFFF", "#000000"]), "IR": ("h", ["#239F40", "#FFFFFF", "#DA0000"]),
    "IQ": ("h", ["#CE1126", "#FFFFFF", "#000000"]), "IL": ("h", ["#FFFFFF", "#0038B8", "#FFFFFF", "#FFFFFF", "#0038B8", "#FFFFFF"]),
    "SA": ("h", ["#006C35"]), "KR": ("especial", ["#FFFFFF"]), "KP": ("h", ["#024FA2", "#ED1C27", "#ED1C27", "#024FA2"]),
    "VN": ("especial", ["#DA251D"]), "AU": ("h", ["#012169"]), "RS": ("h", ["#C6363C", "#0C4076", "#FFFFFF"]),
    "BG": ("h", ["#FFFFFF", "#00966E", "#D62612"]), "RO": ("v", ["#002B7F", "#FCD116", "#CE1126"]),
    "CZ": ("h", ["#FFFFFF", "#D7141A"]), "IE": ("v", ["#169B62", "#FFFFFF", "#FF883E"]),
    "AF": ("v", ["#000000", "#D32011", "#007A36"]), "SY": ("h", ["#CE1126", "#FFFFFF", "#000000"]),
    "KZ": ("h", ["#00AFCA"]), "MN": ("v", ["#C4272F", "#015197", "#C4272F"]), "ET": ("h", ["#078930", "#FCDD09", "#DA121A"]),
    "ZA": ("h", ["#E03C31", "#FFFFFF", "#007749", "#FFFFFF", "#001489"]), "NG": ("v", ["#008751", "#FFFFFF", "#008751"]),
    "PK": ("v", ["#FFFFFF", "#01411C", "#01411C", "#01411C"]), "TH": ("h", ["#A51931", "#F4F5F8", "#2D2A4A", "#2D2A4A", "#F4F5F8", "#A51931"]),
    "ROMA": ("h", ["#8B0000", "#8B0000", "#D4AF37", "#8B0000"]), "CARTAGO": ("h", ["#4B0082", "#D4AF37", "#4B0082"]),
    "MONGOL": ("h", ["#1E4D8C", "#C8102E", "#1E4D8C"]),
}


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def cor_pais(iso: str) -> tuple[int, int, int]:
    if iso.upper() in EMBLEMAS:  # fação antiga: a cor de fundo (ou a do emblema, se o fundo for claro)
        fundo, _, cor = EMBLEMAS[iso.upper()]
        f = _hex(fundo)
        return f if sum(f) / 3 < 200 else _hex(cor)
    if iso.upper().startswith("X:") and len(iso.split(":")) >= 2:
        f = _hex(iso.split(":")[1])
        return f if sum(f) / 3 < 200 else _hex(iso.split(":")[3] if len(iso.split(":")) > 3 else "#555555")
    tipo, cores = BANDEIRAS.get(iso.upper(), ("h", ["#8A8F98"]))
    for c in cores:  # a cor mais "forte" da bandeira (nem branco nem preto)
        r, g, b = _hex(c)
        if 40 < (r + g + b) / 3 < 230:
            return (r, g, b)
    return _hex(cores[0])


def _bandeira(iso: str, w: int, h: int) -> Image.Image:
    emblema = bandeira_emblema(iso, w, h)
    if emblema is not None:
        return emblema
    iso = iso.upper()
    tipo, cores = BANDEIRAS.get(iso, ("h", ["#8A8F98", "#B0B5BD"]))
    im = Image.new("RGB", (w, h), _hex(cores[0]))
    d = ImageDraw.Draw(im)
    if tipo == "h":
        for i, c in enumerate(cores):
            d.rectangle([0, i * h / len(cores), w, (i + 1) * h / len(cores)], fill=_hex(c))
    elif tipo == "v":
        for i, c in enumerate(cores):
            d.rectangle([i * w / len(cores), 0, (i + 1) * w / len(cores), h], fill=_hex(c))
    elif tipo == "cruz":
        x, t = w * 0.36, h * 0.2
        d.rectangle([x, 0, x + t, h], fill=_hex(cores[1]))
        d.rectangle([0, h / 2 - t / 2, w, h / 2 + t / 2], fill=_hex(cores[1]))
        if len(cores) > 2:
            t2 = t * 0.5
            d.rectangle([x + t / 2 - t2 / 2, 0, x + t / 2 + t2 / 2, h], fill=_hex(cores[2]))
            d.rectangle([0, h / 2 - t2 / 2, w, h / 2 + t2 / 2], fill=_hex(cores[2]))
    elif iso == "US":
        for i in range(13):
            d.rectangle([0, i * h / 13, w, (i + 1) * h / 13], fill=_hex("#B22234" if i % 2 == 0 else "#FFFFFF"))
        d.rectangle([0, 0, w * 0.45, h * 7 / 13], fill=_hex("#3C3B6E"))
        for yy in range(5):
            for xx in range(6):
                cx, cy = w * 0.04 + xx * w * 0.07, h * 0.05 + yy * h * 0.1
                d.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill="#FFFFFF")
    elif iso == "GB" or iso == "AU":
        d.rectangle([0, 0, w, h], fill=_hex("#012169"))
        for a, b in (((0, 0), (w, h)), ((0, h), (w, 0))):
            d.line([a, b], fill="#FFFFFF", width=int(h * 0.2))
            d.line([a, b], fill=_hex("#C8102E"), width=int(h * 0.07))
        d.rectangle([w * 0.42, 0, w * 0.58, h], fill="#FFFFFF")
        d.rectangle([0, h * 0.36, w, h * 0.64], fill="#FFFFFF")
        d.rectangle([w * 0.45, 0, w * 0.55, h], fill=_hex("#C8102E"))
        d.rectangle([0, h * 0.4, w, h * 0.6], fill=_hex("#C8102E"))
    elif iso == "JP":
        r = h * 0.3
        d.ellipse([w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r], fill=_hex("#BC002D"))
    elif iso == "KR":
        r = h * 0.25
        d.pieslice([w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r], 180, 360, fill=_hex("#CD2E3A"))
        d.pieslice([w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r], 0, 180, fill=_hex("#0047A0"))
    elif iso in ("TR", "OT"):
        r = h * 0.25
        d.ellipse([w * 0.42 - r, h / 2 - r, w * 0.42 + r, h / 2 + r], fill="#FFFFFF")
        d.ellipse([w * 0.47 - r * 0.8, h / 2 - r * 0.8, w * 0.47 + r * 0.8, h / 2 + r * 0.8], fill=_hex("#E30A17"))
        _estrela(d, w * 0.62, h / 2, h * 0.1, "#FFFFFF")
    elif iso == "SU":
        cx, cy, r = w * 0.24, h * 0.36, h * 0.16
        d.arc([cx - r, cy - r, cx + r, cy + r], 200, 470, fill="#FFDE00", width=max(2, int(h * 0.05)))  # foice
        d.line([(cx - r * 0.7, cy - r * 0.7), (cx + r * 0.8, cy + r * 0.8)], fill="#FFDE00", width=max(2, int(h * 0.06)))
        d.line([(cx - r * 0.95, cy - r * 0.35), (cx - r * 0.35, cy - r * 0.95)], fill="#FFDE00", width=max(2, int(h * 0.07)))
        _estrela(d, cx, cy - r * 1.55, h * 0.06, "#FFDE00")
    elif iso in ("CN", "VN"):
        _estrela(d, w * (0.5 if iso == "VN" else 0.22), h * (0.5 if iso == "VN" else 0.3), h * 0.17, "#FFDE00")
    elif iso == "CH":
        d.rectangle([w * 0.42, h * 0.2, w * 0.58, h * 0.8], fill="#FFFFFF")
        d.rectangle([w * 0.25, h * 0.4, w * 0.75, h * 0.6], fill="#FFFFFF")
    elif iso == "BR":
        d.polygon([(w * 0.08, h / 2), (w / 2, h * 0.1), (w * 0.92, h / 2), (w / 2, h * 0.9)], fill=_hex("#FFDF00"))
        r = h * 0.22
        d.ellipse([w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r], fill=_hex("#002776"))
    elif iso == "DE_NAZI":  # sem símbolo: só o vermelho com círculo branco (evita propaganda)
        r = h * 0.3
        d.ellipse([w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r], fill="#FFFFFF")
    return im


def _estrela(d: ImageDraw.ImageDraw, cx: float, cy: float, r: float, cor: str) -> None:
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.42
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=cor)


# ---------------------------------------------------------------- countryballs
@lru_cache(maxsize=256)
def countryball(iso: str, r: int, expressao: str = "normal", chapeu: str = "", olhar: int = 0) -> Image.Image:
    """Bola com a bandeira, contorno preto e olhos brancos sem pupila (estilo Polandball)."""
    s = 4  # desenha em 4x e reduz (antialias)
    R = r * s
    tam = int(R * 2.9)
    im = Image.new("RGBA", (tam, tam), (0, 0, 0, 0))
    cx, cy = tam // 2, int(tam * 0.6)
    flag = _bandeira(iso, R * 2, R * 2).convert("RGBA")
    mask = Image.new("L", (R * 2, R * 2), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, R * 2 - 1, R * 2 - 1], fill=255)
    im.paste(flag, (cx - R, cy - R), mask)
    d = ImageDraw.Draw(im)
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=PRETO, width=max(2, int(R * 0.07)))
    # olhos: desenhados numa camada à parte; raiva/tristeza "cortam" o topo do olho na diagonal
    ew, eh = R * 0.26, R * 0.34
    olhos = Image.new("RGBA", im.size, (0, 0, 0, 0))
    do = ImageDraw.Draw(olhos)
    cortes = Image.new("L", im.size, 255)
    dc = ImageDraw.Draw(cortes)
    for k, dx in enumerate((-0.33, 0.33)):
        ex, ey = cx + R * dx + R * 0.12 * olhar, cy - R * 0.12
        caixa = [ex - ew, ey - eh, ex + ew, ey + eh]
        if expressao == "feliz":
            do.arc(caixa, 200, 340, fill=PRETO, width=int(R * 0.07))
            continue
        do.ellipse(caixa, fill="#FFFFFF", outline=PRETO, width=int(R * 0.045))
        if expressao == "medo":
            do.ellipse([ex - ew * 0.25, ey - eh * 0.2, ex + ew * 0.25, ey + eh * 0.25], fill=PRETO)
        if expressao in ("raiva", "triste"):
            interno = (k == 0) == (expressao == "raiva")  # raiva: lado de dentro mais baixo
            y_int, y_ext = ey - eh * 0.05, ey - eh * 0.75
            ya, yb = (y_ext, y_int) if interno else (y_int, y_ext)
            if k == 1:
                ya, yb = yb, ya
            dc.polygon([(ex - ew * 1.4, ya), (ex + ew * 1.4, yb), (ex + ew * 1.4, ey - eh * 2), (ex - ew * 1.4, ey - eh * 2)], fill=0)
            do.line([(ex - ew * 1.1, ya + (yb - ya) * 0.1), (ex + ew * 1.1, yb - (yb - ya) * 0.1)], fill=PRETO,
                    width=int(R * 0.05))
    olhos.putalpha(Image.fromarray(np.minimum(np.asarray(olhos.getchannel("A")), np.asarray(cortes))))
    im.alpha_composite(olhos)
    d = ImageDraw.Draw(im)
    if expressao in ("medo", "triste"):
        gx, gy = cx + R * 0.72, cy - R * 0.55
        d.polygon([(gx, gy - R * 0.18), (gx - R * 0.1, gy), (gx + R * 0.1, gy)], fill="#7EC8F2")
        d.ellipse([gx - R * 0.1, gy - R * 0.06, gx + R * 0.1, gy + R * 0.14], fill="#7EC8F2")
    _chapeu(d, chapeu, cx, cy - R, R)
    return im.resize((tam // s, tam // s), Image.LANCZOS)


def _chapeu(d: ImageDraw.ImageDraw, chapeu: str, cx: float, topo: float, R: float) -> None:
    w = max(2, int(R * 0.05))
    if chapeu == "pickelhaube":
        d.chord([cx - R * 0.75, topo - R * 0.25, cx + R * 0.75, topo + R * 0.9], 180, 360, fill="#2B2B2B", outline=PRETO, width=w)
        d.polygon([(cx - R * 0.08, topo - R * 0.05), (cx, topo - R * 0.55), (cx + R * 0.08, topo - R * 0.05)], fill="#B8B8B8", outline=PRETO)
    elif chapeu == "capacete":  # capacete de soldado (Brodie/M1)
        d.chord([cx - R * 0.95, topo - R * 0.15, cx + R * 0.95, topo + R * 1.0], 180, 360, fill="#55603A", outline=PRETO, width=w)
        d.rectangle([cx - R * 1.05, topo + R * 0.32, cx + R * 1.05, topo + R * 0.42], fill="#55603A", outline=PRETO)
    elif chapeu == "cartola":
        d.rectangle([cx - R * 0.4, topo - R * 0.7, cx + R * 0.4, topo + R * 0.1], fill="#1A1A1A", outline=PRETO, width=w)
        d.rectangle([cx - R * 0.65, topo + R * 0.05, cx + R * 0.65, topo + R * 0.18], fill="#1A1A1A", outline=PRETO)
    elif chapeu == "coroa":
        pts = [(cx - R * 0.5, topo + R * 0.1), (cx - R * 0.5, topo - R * 0.35), (cx - R * 0.25, topo - R * 0.1),
               (cx, topo - R * 0.45), (cx + R * 0.25, topo - R * 0.1), (cx + R * 0.5, topo - R * 0.35), (cx + R * 0.5, topo + R * 0.1)]
        d.polygon(pts, fill="#F2C230", outline=PRETO)
    elif chapeu == "quepe":  # boné militar de oficial
        d.chord([cx - R * 0.7, topo - R * 0.2, cx + R * 0.7, topo + R * 0.55], 180, 360, fill="#4B5320", outline=PRETO, width=w)
        d.rectangle([cx - R * 0.75, topo + R * 0.12, cx + R * 0.75, topo + R * 0.26], fill="#222222")
        d.polygon([(cx - R * 0.2, topo + R * 0.26), (cx + R * 0.8, topo + R * 0.26), (cx + R * 0.5, topo + R * 0.4)], fill="#222222")
    elif chapeu == "elmo":  # elmo de crista (romano/grego)
        d.chord([cx - R * 0.5, topo - R * 0.5, cx + R * 0.5, topo + R * 0.36], 180, 360, fill="#B3121B", outline=PRETO, width=w)
        d.chord([cx - R * 0.8, topo - R * 0.2, cx + R * 0.8, topo + R * 0.95], 180, 360, fill="#B08D57", outline=PRETO, width=w)
        d.rectangle([cx - R * 0.85, topo + R * 0.3, cx + R * 0.85, topo + R * 0.4], fill="#8C6D3F", outline=PRETO)
    elif chapeu == "elmo_medieval":  # chapéu de ferro (kettle hat) dos homens de armas medievais
        d.chord([cx - R * 0.72, topo - R * 0.25, cx + R * 0.72, topo + R * 0.85], 180, 360, fill="#8E949C", outline=PRETO, width=w)
        d.ellipse([cx - R * 1.05, topo + R * 0.22, cx + R * 1.05, topo + R * 0.42], fill="#7A8088", outline=PRETO, width=w)
        d.line([(cx, topo - R * 0.22), (cx, topo + R * 0.28)], fill="#5E636A", width=w)
    elif chapeu == "ushanka":
        d.chord([cx - R * 0.85, topo - R * 0.25, cx + R * 0.85, topo + R * 0.9], 180, 360, fill="#6B4F3A", outline=PRETO, width=w)
        _estrela(d, cx, topo + R * 0.05, R * 0.12, "#D52B1E")


# -------------------------------------------------------------- boneco "Awaken"
@lru_cache(maxsize=256)
def boneco(roupa: str = "#E8E2D0", expressao: str = "normal", mulher: bool = False, altura: int = 300,
           chapeu: str = "", olhar: int = 0, piscar: bool = False, passo: int = 0) -> Image.Image:
    """Cabeça preta redonda com olhos brancos grandes, sem boca, corpo de palito com tronco colorido."""
    s = 3
    H = altura * s
    W = int(H * 0.6)
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx = W / 2
    rc = H * 0.15  # raio da cabeça
    cy = rc * 1.15
    cor = _hex(roupa)
    lw = int(H * 0.022)
    # pernas (passo = 0..3 anima a caminhada)
    ang = [0, 0.25, 0, -0.25][passo % 4]
    quadril = H * 0.72
    for lado in (-1, 1):
        a = ang * lado
        d.line([(cx + lado * H * 0.035, quadril), (cx + lado * H * 0.05 + math.sin(a) * H * 0.26, H * 0.985)],
               fill=PRETO, width=lw)
    # tronco (vestido/casaco)
    if mulher:
        d.polygon([(cx - H * 0.09, H * 0.33), (cx + H * 0.09, H * 0.33), (cx + H * 0.16, quadril + H * 0.04),
                   (cx - H * 0.16, quadril + H * 0.04)], fill=cor)
    else:
        d.rounded_rectangle([cx - H * 0.11, H * 0.31, cx + H * 0.11, quadril + H * 0.02], radius=H * 0.04, fill=cor)
    # braços
    for lado in (-1, 1):
        d.line([(cx + lado * H * 0.1, H * 0.36), (cx + lado * H * 0.16 - math.sin(ang * lado) * H * 0.05, H * 0.6)],
               fill=PRETO, width=lw)
    # cabelo comprido (mulher)
    if mulher:
        d.ellipse([cx - rc * 1.18, cy - rc * 1.1, cx + rc * 1.18, cy + rc * 1.45], fill="#3A2418")
    d.ellipse([cx - rc, cy - rc, cx + rc, cy + rc], fill=PRETO)
    # olhos grandes
    ew, eh = rc * 0.3, rc * (0.06 if piscar else 0.38)
    for dx in (-0.38, 0.38):
        ex, ey = cx + rc * dx + rc * 0.12 * olhar, cy - rc * 0.02
        if expressao == "apaixonado":
            _coracao(d, ex, ey, rc * 0.32, "#FF5E8A")
            continue
        if expressao == "feliz" and not piscar:
            d.arc([ex - ew, ey - eh, ex + ew, ey + eh], 200, 340, fill="#FFFFFF", width=int(rc * 0.1))
            continue
        d.ellipse([ex - ew, ey - eh, ex + ew, ey + eh], fill="#FFFFFF")
        if not piscar:
            pr = ew * (0.28 if expressao == "medo" else 0.5)
            d.ellipse([ex - pr + olhar * ew * 0.3, ey - pr, ex + pr + olhar * ew * 0.3, ey + pr], fill=PRETO)
        if expressao in ("raiva", "triste") and not piscar:
            inc = 0.5 if (expressao == "raiva") == (dx < 0) else -0.5
            d.line([(ex - ew * 1.1, ey - eh * (1.1 + inc * 0.6)), (ex + ew * 1.1, ey - eh * (1.1 - inc * 0.6))],
                   fill=PRETO, width=int(rc * 0.16))
    if expressao in ("medo", "triste"):
        gx, gy = cx + rc * 0.95, cy - rc * 0.55
        d.ellipse([gx - rc * 0.12, gy, gx + rc * 0.12, gy + rc * 0.28], fill="#7EC8F2")
    if chapeu:
        _chapeu(d, chapeu, cx, cy - rc, rc)
    return im.resize((W // s, H // s), Image.LANCZOS)


def _coracao(d: ImageDraw.ImageDraw, cx: float, cy: float, r: float, cor: str) -> None:
    d.ellipse([cx - r, cy - r * 0.8, cx, cy + r * 0.2], fill=cor)
    d.ellipse([cx, cy - r * 0.8, cx + r, cy + r * 0.2], fill=cor)
    d.polygon([(cx - r, cy - r * 0.2), (cx + r, cy - r * 0.2), (cx, cy + r)], fill=cor)


# ------------------------------------------------------------------ mapas
REGIOES = {  # lon_min, lat_min, lon_max, lat_max
    "mundo": (-170, -58, 180, 80), "europa": (-12, 34, 45, 66), "europa_ocidental": (-11, 40, 20, 58),
    "europa_oriental": (12, 42, 50, 64), "russia": (20, 40, 140, 75), "medio_oriente": (25, 12, 62, 42),
    "norte_africa": (-18, 12, 38, 38), "africa": (-20, -36, 52, 38), "asia": (60, -10, 150, 55),
    "pacifico": (100, -30, 200, 50), "china": (73, 18, 135, 54), "japao": (125, 28, 148, 46),
    "america_norte": (-130, 14, -55, 60), "america_sul": (-85, -56, -32, 14), "mediterraneo": (-8, 28, 38, 47),
    "india": (66, 6, 98, 36), "balcas": (13, 36, 30, 47), "franca": (-5, 42, 9, 51.5), "alemanha": (5, 47, 16, 55.5),
    "polonia": (13, 48.5, 25, 55.5), "ucrania": (21, 44, 41, 53), "coreia": (124, 33, 131, 43.5),
    "vietname": (101, 8, 110, 24), "atlantico_norte": (-70, 30, 10, 65), "reino_unido": (-11, 49.5, 2.5, 59.5),
}
_PAISES: list[dict] | None = None
# impérios/estados antigos → país atual no mapa (as cores vêm da bandeira antiga)
GEO = {"DE_IMP": ["DE"], "DE_NAZI": ["DE", "AT"], "AH": ["AT", "HU", "CZ", "SK", "HR", "SI", "BA"], "OT": ["TR", "SY", "IQ"],
       "SU": ["RU", "UA", "BY", "KZ", "UZ", "GE", "AM", "AZ", "LT", "LV", "EE", "MD", "TM", "KG", "TJ"],
       "ROMA": ["IT"], "CARTAGO": ["TN"], "MONGOL": ["MN"]}


NOMES_ANTIGOS = {"DE_IMP": "Império Alemão", "DE_NAZI": "Alemanha Nazi", "AH": "Áustria-Hungria",
                 "OT": "Império Otomano", "SU": "URSS", "ROMA": "Roma", "CARTAGO": "Cartago", "MONGOL": "Império Mongol"}


def geo(codigo: str) -> list[str]:
    c = str(codigo).upper()
    return GEO.get(c, [c[:2]])


def paises() -> list[dict]:
    global _PAISES
    if _PAISES is None:
        _PAISES = json.loads((RAIZ / "assets" / "mapas" / "paises.json").read_text(encoding="utf-8"))
    return _PAISES


class Mapa:
    """Mapa plano (cor de pergaminho) de uma região, com países em destaque e conversão lon/lat → pixel."""

    def __init__(self, regiao: str, W: int, H: int):
        lo0, la0, lo1, la1 = REGIOES.get(regiao, REGIOES["europa"])
        # ajusta a caixa ao formato 16:9 mantendo a escala (projeção equiretangular corrigida pela latitude)
        k = math.cos(math.radians((la0 + la1) / 2))
        larg, alt = (lo1 - lo0) * k, la1 - la0
        if larg / alt > W / H:
            extra = (larg * H / W - alt) / 2
            la0, la1 = la0 - extra, la1 + extra
        else:
            extra = (alt * W / H - larg) / 2 / k
            lo0, lo1 = lo0 - extra, lo1 + extra
        self.caixa, self.k, self.W, self.H = (lo0, la0, lo1, la1), k, W, H

    def xy(self, lon: float, lat: float) -> tuple[float, float]:
        lo0, la0, lo1, la1 = self.caixa
        return (lon - lo0) / (lo1 - lo0) * self.W, (la1 - lat) / (la1 - la0) * self.H

    def centro(self, iso: str) -> tuple[float, float] | None:
        alvo = geo(iso)[0]
        for p in paises():
            if p["iso"].upper() == alvo:
                return self.xy(p["lx"], p["ly"])
        return None

    def desenhar(self, destaques: dict[str, tuple[int, int, int]], nomes: bool = True) -> Image.Image:
        W, H = self.W, self.H
        img = Image.new("RGB", (W, H), (118, 158, 178))  # mar
        d = ImageDraw.Draw(img)
        terra, borda = (226, 214, 186), (150, 130, 100)
        cores = {g: cor for cod, cor in destaques.items() for g in geo(cod)}
        for p in paises():
            cor = cores.get(p["iso"].upper(), terra)
            polis = [p["c"]] if p["g"] == "Polygon" else p["c"]
            for poli in polis:
                pts = [self.xy(lo, la) for lo, la in poli[0]]
                if all(x < -50 or x > W + 50 for x, _ in pts) or all(y < -50 or y > H + 50 for _, y in pts):
                    continue
                d.polygon(pts, fill=cor, outline=borda)
        # textura de papel envelhecido
        rng = np.random.default_rng(7)
        ruido = rng.normal(0, 7, (H // 4, W // 4)).astype(np.float32)
        ruido = np.asarray(Image.fromarray(np.clip(ruido + 128, 0, 255).astype(np.uint8)).resize((W, H)), np.float32) - 128
        arr = np.clip(np.asarray(img, np.float32) + ruido[..., None], 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        if nomes:
            for iso in destaques:
                pos = self.centro(iso)
                nome = NOMES_ANTIGOS.get(iso) or next((p["nome"] for p in paises() if p["iso"].upper() == geo(iso)[0]), None)
                if pos and nome and 0 < pos[0] < W and 0 < pos[1] < H:
                    rot = render_texto(nome.upper(), 34, "#FFFFFF", largura_max=360)
                    colar(img, rot, pos[0] - rot.width / 2, pos[1] + 60)
        return img


def seta(img: Image.Image, a: tuple[float, float], b: tuple[float, float], progresso: float,
         cor: tuple[int, int, int] = (200, 30, 30), largura: int = 26) -> None:
    """Seta de ataque curva que se desenha de a até b (progresso 0..1)."""
    if progresso <= 0:
        return
    d = ImageDraw.Draw(img)
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    nx, ny = -(b[1] - a[1]), b[0] - a[0]
    norm = math.hypot(nx, ny) or 1
    ctrl = (mx + nx / norm * 0.18 * norm, my + ny / norm * 0.18 * norm)
    n = 40
    pts = []
    for i in range(int(n * min(1.0, progresso)) + 1):
        t = i / n
        pts.append(((1 - t) ** 2 * a[0] + 2 * (1 - t) * t * ctrl[0] + t * t * b[0],
                    (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * ctrl[1] + t * t * b[1]))
    if len(pts) < 2:
        return
    d.line(pts, fill=(30, 20, 20), width=largura + 8, joint="curve")
    d.line(pts, fill=cor, width=largura, joint="curve")
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    ang = math.atan2(y2 - y1, x2 - x1)
    L = largura * 2.2
    ponta = [(x2 + math.cos(ang) * L * 0.6, y2 + math.sin(ang) * L * 0.6),
             (x2 + math.cos(ang + 2.4) * L, y2 + math.sin(ang + 2.4) * L),
             (x2 + math.cos(ang - 2.4) * L, y2 + math.sin(ang - 2.4) * L)]
    d.polygon(ponta, fill=cor, outline=(30, 20, 20))


# ------------------------------------------------------------- cenários planos
FUNDOS = ["rua_noite", "quarto", "quadro_negro", "espaco", "ilha", "cidade_vazia", "laboratorio", "campo_batalha",
          "trincheira", "deserto", "floresta", "escritorio", "palacio", "mar", "neve", "pergaminho", "cidade_antiga",
          "acampamento"]
MODERNOS = {"rua_noite", "cidade_vazia", "quarto", "escritorio", "laboratorio", "trincheira"}


def _grad(W: int, H: int, c1, c2) -> Image.Image:
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    arr = (np.array(c1, np.float32) * (1 - t) + np.array(c2, np.float32) * t) * np.ones((1, W, 1), np.float32)
    return Image.fromarray(arr.astype(np.uint8))


@lru_cache(maxsize=32)
def fundo(nome: str, W: int, H: int, semente: int = 0) -> Image.Image:
    rng = random.Random(semente + hash(nome) % 1000)
    chao = int(H * 0.78)
    if nome == "rua_noite" or nome == "cidade_vazia":
        img = _grad(W, H, (34, 40, 74), (86, 70, 110))
        d = ImageDraw.Draw(img)
        x = -50
        while x < W:
            bw, bh = rng.randint(180, 340), rng.randint(int(H * 0.35), int(H * 0.7))
            base = (52, 52, 84) if nome == "rua_noite" else (70, 74, 80)
            d.rectangle([x, chao - bh, x + bw, chao], fill=base)
            for wy in range(chao - bh + 30, chao - 40, 70):
                for wx in range(x + 22, x + bw - 40, 60):
                    if rng.random() < (0.45 if nome == "rua_noite" else 0.08):
                        d.rectangle([wx, wy, wx + 30, wy + 40], fill=(255, 214, 120))
                    else:
                        d.rectangle([wx, wy, wx + 30, wy + 40], fill=(40, 42, 66))
            if nome == "cidade_vazia" and rng.random() < 0.6:  # trepadeiras
                d.ellipse([x + 10, chao - bh * 0.5, x + 120, chao - bh * 0.2], fill=(70, 120, 60))
            x += bw + rng.randint(10, 40)
        d.rectangle([0, chao, W, H], fill=(48, 48, 60))
        d.rectangle([0, chao + 60, W, chao + 72], fill=(220, 200, 120))
        for lx in range(200, W, 640):
            d.line([(lx, chao), (lx, chao - 360)], fill=(30, 30, 36), width=12)
            d.ellipse([lx - 30, chao - 390, lx + 30, chao - 340], fill=(255, 230, 160))
    elif nome == "quarto" or nome == "escritorio":
        img = _grad(W, H, (232, 214, 190), (210, 186, 160))
        d = ImageDraw.Draw(img)
        d.rectangle([0, chao, W, H], fill=(150, 104, 70))
        d.rectangle([W * 0.62, H * 0.18, W * 0.86, H * 0.5], fill=(150, 196, 230), outline=(120, 90, 60), width=14)
        if nome == "quarto":
            d.rounded_rectangle([W * 0.06, chao - 160, W * 0.42, chao + 20], 30, fill=(90, 120, 170))
            d.rounded_rectangle([W * 0.06, chao - 210, W * 0.16, chao - 120], 20, fill=(240, 240, 240))
        else:
            d.rectangle([W * 0.1, chao - 150, W * 0.45, chao - 130], fill=(110, 70, 40))
            d.rectangle([W * 0.2, chao - 290, W * 0.34, chao - 160], fill=(40, 44, 52))
    elif nome == "quadro_negro":
        img = Image.new("RGB", (W, H), (120, 82, 52))
        d = ImageDraw.Draw(img)
        d.rectangle([W * 0.05, H * 0.06, W * 0.95, H * 0.86], fill=(38, 62, 50), outline=(90, 60, 36), width=26)
    elif nome == "espaco":
        img = Image.new("RGB", (W, H), (8, 10, 24))
        d = ImageDraw.Draw(img)
        for _ in range(500):
            x, y, r = rng.random() * W, rng.random() * H, rng.choice([1, 1, 2, 3])
            d.ellipse([x, y, x + r, y + r], fill=(255, 255, 255))
        d.ellipse([W * 0.55, H * 0.25, W * 0.55 + H * 0.9, H * 0.25 + H * 0.9], fill=(40, 110, 200))
        d.ellipse([W * 0.62, H * 0.35, W * 0.75, H * 0.5], fill=(70, 160, 80))
        d.ellipse([W * 0.7, H * 0.55, W * 0.85, H * 0.75], fill=(70, 160, 80))
    elif nome in ("ilha", "mar"):
        img = _grad(W, H, (150, 210, 240), (230, 240, 250))
        d = ImageDraw.Draw(img)
        d.rectangle([0, H * 0.62, W, H], fill=(40, 120, 190))
        if nome == "ilha":
            d.ellipse([W * 0.25, H * 0.42, W * 0.75, H * 0.85], fill=(90, 160, 80))
            d.rectangle([W * 0.2, H * 0.68, W * 0.8, H], fill=(40, 120, 190))
        for _ in range(6):
            x, y = rng.random() * W, H * 0.7 + rng.random() * 100
            d.arc([x, y, x + 120, y + 40], 200, 340, fill=(220, 240, 255), width=6)
    elif nome in ("campo_batalha", "trincheira"):
        img = _grad(W, H, (150, 140, 120), (200, 180, 150))
        d = ImageDraw.Draw(img)
        d.rectangle([0, chao, W, H], fill=(96, 80, 60))
        if nome == "trincheira":
            d.rectangle([0, chao - 120, W, chao], fill=(110, 92, 70))
            for x in range(0, W, 90):
                d.rectangle([x, chao - 140, x + 70, chao - 110], fill=(170, 150, 110), outline=(90, 74, 54))
        for _ in range(18):
            x, y = rng.random() * W, chao + rng.random() * (H - chao)
            d.ellipse([x, y, x + 120, y + 30], fill=(80, 66, 50))
        fumo = Image.new("L", (W, H), 0)
        df = ImageDraw.Draw(fumo)
        for _ in range(5):
            x = rng.random() * W
            df.ellipse([x, H * 0.25, x + 380, H * 0.55], fill=110)
        img.paste((185, 180, 170), mask=fumo.filter(ImageFilter.GaussianBlur(60)))
    elif nome == "deserto":
        img = _grad(W, H, (250, 200, 130), (250, 230, 190))
        d = ImageDraw.Draw(img)
        d.ellipse([-W * 0.2, H * 0.6, W * 0.7, H * 1.4], fill=(220, 170, 100))
        d.ellipse([W * 0.4, H * 0.65, W * 1.3, H * 1.4], fill=(200, 150, 90))
    elif nome == "floresta":
        img = _grad(W, H, (170, 210, 200), (220, 235, 220))
        d = ImageDraw.Draw(img)
        d.rectangle([0, chao, W, H], fill=(70, 120, 60))
        for _ in range(16):
            x = rng.random() * W
            d.rectangle([x + 30, chao - 160, x + 50, chao], fill=(90, 60, 40))
            d.polygon([(x - 40, chao - 140), (x + 40, chao - 420), (x + 120, chao - 140)], fill=(40, 100, 60))
    elif nome == "laboratorio":
        img = _grad(W, H, (220, 236, 244), (196, 214, 226))
        d = ImageDraw.Draw(img)
        d.rectangle([0, chao, W, H], fill=(160, 176, 190))
        d.rectangle([W * 0.05, chao - 160, W * 0.95, chao - 130], fill=(240, 244, 246))
        for x in range(int(W * 0.1), int(W * 0.9), 220):
            d.rectangle([x, chao - 250, x + 50, chao - 160], fill=(130, 200, 160), outline=(80, 110, 120), width=5)
    elif nome == "palacio":
        img = _grad(W, H, (110, 40, 40), (70, 24, 24))
        d = ImageDraw.Draw(img)
        d.rectangle([0, chao, W, H], fill=(140, 110, 70))
        for x in range(80, W, 320):
            d.rectangle([x, H * 0.08, x + 70, chao], fill=(200, 170, 110))
    elif nome == "neve":
        img = _grad(W, H, (190, 205, 225), (240, 244, 250))
        d = ImageDraw.Draw(img)
        d.rectangle([0, chao, W, H], fill=(245, 248, 252))
        for _ in range(300):
            x, y = rng.random() * W, rng.random() * H
            d.ellipse([x, y, x + 5, y + 5], fill=(255, 255, 255))
    elif nome == "cidade_antiga":  # muralhas, colunas e templos (Antiguidade/Idade Média)
        img = _grad(W, H, (236, 200, 150), (246, 226, 190))
        d = ImageDraw.Draw(img)
        d.rectangle([0, chao, W, H], fill=(170, 140, 100))
        x = -40
        while x < W:
            bw, bh = rng.randint(220, 360), rng.randint(int(H * 0.25), int(H * 0.45))
            d.rectangle([x, chao - bh, x + bw, chao], fill=(214, 190, 150), outline=(150, 120, 90), width=4)
            if rng.random() < 0.5:  # templo com colunas e frontão
                d.polygon([(x - 10, chao - bh), (x + bw / 2, chao - bh - 90), (x + bw + 10, chao - bh)], fill=(200, 176, 136))
                for cx in range(int(x + 25), int(x + bw - 20), 55):
                    d.rectangle([cx, chao - bh + 20, cx + 22, chao], fill=(232, 216, 186))
            else:
                for cx in range(int(x + 30), int(x + bw - 40), 80):
                    d.rectangle([cx, chao - bh + 40, cx + 30, chao - bh + 90], fill=(110, 80, 60))
            x += bw + rng.randint(20, 80)
    elif nome == "acampamento":  # tendas militares
        img = _grad(W, H, (190, 170, 140), (220, 200, 160))
        d = ImageDraw.Draw(img)
        d.rectangle([0, chao, W, H], fill=(140, 120, 80))
        for k in range(7):
            x = W * (0.03 + k * 0.14) + rng.randint(-30, 30)
            d.polygon([(x, chao), (x + 110, chao - 170), (x + 220, chao)], fill=(200, 184, 150), outline=(120, 100, 70))
            d.polygon([(x + 95, chao), (x + 110, chao - 80), (x + 125, chao)], fill=(80, 60, 40))
    else:  # pergaminho
        img = Image.new("RGB", (W, H), (232, 220, 190))
    return img


# ------------------------------------------------------------- catálogo p/ IA
CATALOGO = {
    "mapa": '{"tipo": "mapa", "regiao": uma de REGIOES, "destaques": ["ISO2"...], "setas": [["ISO2_origem", "ISO2_destino"]], '
            '"bolas": [{"pais": "ISO2", "expressao": "...", "chapeu": "..."}] (opcional, countryballs no mapa)}',
    "bolas": '{"tipo": "bolas", "fundo": um de FUNDOS, "bolas": [{"pais": "ISO2", "expressao": "...", "chapeu": "..."}] (1 a 4)}',
    "bonecos": '{"tipo": "bonecos", "fundo": um de FUNDOS, "bonecos": [{"roupa": "#hex", "expressao": "...", "mulher": false, '
               '"chapeu": "..."}] (1 a 3), "andar": false}',
    "multidao": '{"tipo": "multidao", "fundo": um de FUNDOS, "quantidade": número de bonecos a mostrar (5 a 200)}',
    "numero": '{"tipo": "numero", "valor": número, "prefixo": "", "sufixo": "", "legenda": "texto curto", "fundo": um de FUNDOS}',
    "documento": '{"tipo": "documento", "titulo": "título do papel", "linhas": ["2 a 4 linhas"], "carimbo": "PALAVRA" ou ""}',
    "capitulo": '{"tipo": "capitulo", "numero": "I", "titulo": "título do capítulo"}',
    "barras": '{"tipo": "barras", "titulo": "...", "itens": [["rótulo", valor], ...] (2 a 5)}',
    "tatico": '{"tipo": "tatico", "titulo": "fase/lugar em 2–5 palavras", "terreno": um de TERRENOS, '
              '"rio": [[x,y],[x,y],...] (opcional, curso do rio), "unidades": [{"lado": "A" ou "B", "tipo": um de '
              'TIPOS_UNIDADE, "forma": uma de FORMAS, "rotulo": "nº de homens ou nome (ex.: 40.000, Aníbal)", '
              '"de": [x,y], "para": [x,y] (igual a "de" se não se mexe), "perdas": false}] (2 a 8), '
              '"setas": [{"lado": "A", "pontos": [[x,y],[x,y],[x,y]]}] (manobras, 0 a 3), '
              '"obstaculos": [{"tipo": "fosso" ou "estacas" ou "muralha", "de": [x,y], "para": [x,y], "rotulo": ""}] '
              '(opcional), "choque": [x,y] ou null (onde os exércitos colidem)} — coordenadas numa grelha 0–10 (x da esquerda '
              'para a direita, y de cima para baixo); o lado A começa à esquerda e o B à direita',
}
EXPRESSOES = ["normal", "feliz", "raiva", "medo", "triste", "apaixonado"]
CHAPEUS = ["", "elmo", "elmo_medieval", "capacete", "pickelhaube", "quepe", "cartola", "coroa", "ushanka"]


def descricao_catalogo(estilo: str) -> str:
    if estilo == "guerra":
        tipos = ["tatico", "mapa", "bolas", "numero", "documento", "barras"]
        regra = ("Tipos de cena visual. O MAPA TÁTICO é o coração do vídeo: usa \"tatico\" em pelo menos 1 de cada 3 "
                 "cenas e em TODAS as fases da batalha (posições iniciais, avanço, manobra, choque, cerco, fuga), com as "
                 "posições de cada cena a continuar as da cena anterior (o \"para\" de uma é o \"de\" da seguinte). "
                 "As unidades são só TROPAS (com o nº de homens ou o nome do comandante no rótulo); fossos, estacas e muralhas "
                 "vão em \"obstaculos\". Cada mapa tático tem 4 a 8 unidades e os DOIS lados quando ambos estão no terreno; é só para exércitos "
                 "(política, crises, economia: usa mapa, bolas, documento ou numero). Nas bolas usa sempre \"A\"/\"B\". "
                 "\"mapa\" para o contexto geográfico (países, rotas de invasão); \"bolas\" para diálogos/reações "
                 "dos lados (pais = \"A\" ou \"B\" para as fações do vídeo). Nunca uses elementos de outra época.")
    else:
        tipos = ["bonecos", "multidao", "numero", "barras", "mapa"]
        regra = "Tipos de cena visual (escolhe o que melhor ILUSTRA a fala; varia muito):"
    return (regra + "\n" + "\n".join(f"- {CATALOGO[t]}" for t in tipos) +
            f"\nREGIOES: {', '.join(REGIOES)}\nFUNDOS: {', '.join(FUNDOS)}\nexpressao: {', '.join(EXPRESSOES)}"
            f"\nchapeu: {', '.join(c or '\"\"' for c in CHAPEUS)} (Antiguidade e Idade Média: só elmo, coroa ou nada)"
            f"\nTERRENOS: {', '.join(TERRENOS)}\nTIPOS_UNIDADE: {', '.join(TIPOS_UNIDADE)}\nFORMAS: {', '.join(FORMAS)}"
            "\nPaíses: código ISO de 2 letras (DE, FR, GB, US, RU, IT, JP, CN…); impérios: DE_IMP, AH, OT, SU, DE_NAZI; "
            f"fações antigas/medievais: {', '.join(EMBLEMAS)}.")


# ------------------------------------------------------------- renderizador
@dataclass
class CenaDesenho:
    indice: int
    inicio: float
    fim: float
    visual: dict
    destaque: str = ""
    camera: str = "zoom_in"
    extras: dict = field(default_factory=dict)


class RenderizadorDesenho(Renderizador):
    """Usa as transições, legendas e destaques do Renderizador base; desenha cada cena com o motor acima."""

    TRANSICAO = 0.45
    TRANSICAO_ESTILO = "dissolve"

    def __init__(self, cfg, cenas: list[CenaDesenho], palavras, duracao: float, estilo: str = "ese",
                 cor_destaque: str = "#FFE14D"):
        super().__init__(cfg, cenas, palavras, np.zeros(1, dtype=np.float32), duracao, cor_destaque)
        self.estilo = estilo
        self._fundos: dict[int, Image.Image] = {}
        # acabamento: só uma vinheta suave (sem grão: o estilo é limpo) — dá profundidade e prende o olhar ao centro
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        d = np.sqrt(((xx - self.W / 2) / (self.W * 0.6)) ** 2 + ((yy - self.H / 2) / (self.H * 0.6)) ** 2)
        alfa = (np.clip((d - 0.62) / 0.75, 0, 1) ** 1.8 * 105).astype(np.uint8)
        vinheta = np.zeros((self.H, self.W, 4), np.uint8)
        vinheta[..., 3] = alfa
        self._overlays = [Image.fromarray(vinheta, "RGBA")]
        self.capitulos: dict[int, tuple[int, str]] = {}  # índice da cena → (número, título): título no canto
        self.lados: dict = {}  # {"A": {"nome": "Cartago", "bandeira": "CARTAGO"}, "B": {...}} (vídeos de batalhas)

    def cod(self, x: str) -> str:
        """Código de bandeira de um país ("FR") ou de uma fação do vídeo ("A"/"B")."""
        x = str(x or "").strip()
        lado = self.lados.get(x.upper()) if len(x) <= 2 else None
        if lado is not None and getattr(self, "antigo", False):
            b = str(lado.get("bandeira") or "").upper()
            if b in ANACRONICAS:
                return ANACRONICAS[b]
        if lado is None:  # "PT" numa batalha de 1385 → a bandeira medieval da fação que ocupa Portugal
            lado = next((l for l in self.lados.values() if x.upper() in [str(i).upper() for i in l.get("paises") or []]
                         and str(l.get("bandeira") or "").upper() != x.upper()), None)
        cod = str(lado.get("bandeira") or x) if lado else x
        if getattr(self, "antigo", False) and cod.upper() in ANACRONICAS:
            return ANACRONICAS[cod.upper()]
        return cod

    def chapeu(self, c: str) -> str:
        c = str(c or "")
        if getattr(self, "antigo", False) and c not in ("", "coroa"):
            # nada de capacetes modernos numa batalha antiga; elmo de crista na Antiguidade, de ferro na Idade Média
            return "elmo" if getattr(self, "era", "antiga") == "antiga" else "elmo_medieval"
        return c

    # o fundo estático de cada cena (mapa, cenário, papel) é desenhado uma vez
    def _fundo(self, cena: CenaDesenho) -> Image.Image:
        if cena.indice in self._fundos:
            return self._fundos[cena.indice]
        v, W, H = cena.visual, self.W, self.H
        tipo = v.get("tipo")
        if tipo == "tatico":
            rio = tuple(tuple(float(c) for c in pt[:2]) for pt in (v.get("rio") or []) if isinstance(pt, (list, tuple)))
            img = terreno(str(v.get("terreno") or "planicie"), W, H, cena.indice % 4, rio).copy()
            self._fundos[cena.indice] = img
            return img
        if tipo == "mapa":
            mapa = Mapa(str(v.get("regiao") or "europa"), W, H)
            dest = {}
            for p in v.get("destaques") or []:
                lado = self.lados.get(str(p).upper())
                if lado:  # fação do vídeo: pinta os países que ela ocupa (se o roteiro os indicar) com a sua cor
                    for iso in lado.get("paises") or []:
                        dest[str(iso).upper()] = cor_pais(self.cod(p))
                else:
                    dest[str(p).upper()] = cor_pais(str(p))
            img = mapa.desenhar(dest)
            cena.extras["mapa"] = mapa
        elif tipo == "documento":
            img = fundo("pergaminho" if self.estilo == "guerra" else "escritorio", W, H)
        elif tipo == "capitulo":
            img = Image.new("RGB", (W, H), (24, 22, 20) if self.estilo == "guerra" else (30, 34, 60))
        elif tipo == "barras":
            img = fundo("quadro_negro", W, H)
        else:
            nome = str(v.get("fundo") or ("campo_batalha" if self.estilo == "guerra" else "rua_noite"))
            if self.estilo == "guerra" and nome in MODERNOS and getattr(self, "antigo", False):
                nome = "cidade_antiga" if nome in ("rua_noite", "cidade_vazia", "quarto", "escritorio") else "acampamento"
            img = fundo(nome, W, H, cena.indice)
        if len(self._fundos) > 6:
            self._fundos.pop(next(iter(self._fundos)))
        self._fundos[cena.indice] = img
        return img

    def _frame_video(self, cena: CenaDesenho, tl: float) -> Image.Image | None:
        """Quadro do vídeo real (stock) da cena, já no tamanho e na cor finais."""
        clips = self.__dict__.setdefault("_clips", {})
        clip = clips.get(cena.indice)
        if clip is None:
            try:
                from moviepy import VideoFileClip
                clip = VideoFileClip(str(cena.visual["arquivo"]), audio=False)
            except Exception:  # noqa: BLE001 - vídeo ilegível: a cena volta ao desenho
                cena.visual.pop("arquivo", None)
                return None
            clips[cena.indice] = clip
            for k in [k for k in clips if k < cena.indice - 1]:
                clips.pop(k).close()
        t = min(max(0.0, tl), clip.duration - 1.0 / self.fps)
        img = Image.fromarray(clip.get_frame(t))
        if img.size != (self.W, self.H):
            img = img.resize((self.W, self.H), Image.BILINEAR)
        return img

    def fechar(self) -> None:
        for c in self.__dict__.get("_clips", {}).values():
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        self.__dict__["_clips"] = {}

    def _quadro_cena(self, cena: CenaDesenho, t: float, indice_quadro: int) -> Image.Image:
        tl = max(0.0, t - cena.inicio)
        dur = max(0.5, cena.fim - cena.inicio)
        v = cena.visual
        tipo = v.get("tipo")
        img = self._frame_video(cena, tl) if v.get("arquivo") else None
        if img is not None:
            if tipo == "numero":  # número por cima do vídeo: escurece o centro para ler bem
                img = Image.blend(img, Image.new("RGB", img.size, (0, 0, 0)), 0.45)
                self._cena_numero(img, cena, tl, dur)
        else:
            img = self._fundo(cena).copy()
            try:
                getattr(self, f"_cena_{tipo}", self._cena_bonecos)(img, cena, tl, dur)
            except Exception:  # noqa: BLE001 - um visual mal descrito não pode derrubar o render
                pass
        # câmera lenta (zoom de 0% a 6%) para nada ficar parado
        z = 1.0 + 0.06 * ease(min(1.0, tl / dur)) * (1 if cena.indice % 2 == 0 else -1) + (0.06 if cena.indice % 2 else 0)
        # corte dinâmico: em cenas longas, um "punch-in" a meio (como um corte de câmara num documentário)
        if dur > 5.5 and tl > dur * 0.5:
            z += 0.09
        if abs(z - 1.0) > 1e-3:
            vw, vh = self.W / z, self.H / z
            x0, y0 = (self.W - vw) / 2, (self.H - vh) / 2
            img = img.resize((self.W, self.H), Image.BILINEAR, box=(x0, y0, x0 + vw, y0 + vh))
        return img

    def _legenda(self, quadro: Image.Image, t: float) -> None:
        """Legenda de documentário: maior, palavra atual a amarelo, sobre uma faixa escura translúcida."""
        from .textfx import emoji_safe, render_legenda
        for ini, fim, bloco in self.blocos:
            if not (ini - 0.05 <= t < fim):
                continue
            atual = max((i for i, p in enumerate(bloco) if p.inicio <= t), default=0)
            pop = round(1.0 + 0.12 * max(0.0, 1 - (t - bloco[atual].inicio) / 0.12), 2)
            chave = ("doc", id(bloco), atual, pop)
            img = self._cache_legenda.get(chave)
            if img is None:
                palavras = [emoji_safe(p.texto).upper() or p.texto.upper() for p in bloco]
                txt = render_legenda(palavras, atual, 70, int(self.W * 0.72), self.cor_destaque, escala_atual=pop)
                caixa = txt.getchannel("A").point(lambda v: 255 if v > 90 else 0).getbbox()
                if caixa:
                    txt = txt.crop(caixa)
                pad_x, pad_y = 34, 14
                img = Image.new("RGBA", (txt.width + 2 * pad_x, txt.height + 2 * pad_y), (0, 0, 0, 0))
                ImageDraw.Draw(img).rounded_rectangle([0, 0, img.width - 1, img.height - 1], radius=22,
                                                      fill=(8, 10, 18, 150))
                img.alpha_composite(txt, (pad_x, pad_y))
                if len(self._cache_legenda) > 400:
                    self._cache_legenda.clear()
                self._cache_legenda[chave] = img
            colar(quadro, img, (self.W - img.width) / 2, self.H * 0.865 - img.height / 2)
            return

    def _etiqueta(self, texto: str, tamanho: int, cor_texto: str) -> Image.Image:
        txt = render_texto(texto, tamanho, cor_texto, largura_max=int(self.W * 0.6))
        caixa = txt.getchannel("A").point(lambda v: 255 if v > 90 else 0).getbbox()
        if caixa:
            txt = txt.crop(caixa)
        pad_x, pad_y, barra = 30, 16, 10
        img = Image.new("RGBA", (txt.width + 2 * pad_x + barra, txt.height + 2 * pad_y), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)
        dr.rounded_rectangle([0, 0, img.width - 1, img.height - 1], radius=18, fill=(8, 10, 18, 185))
        dr.rounded_rectangle([0, 0, barra + 8, img.height - 1], radius=18, fill=self.cor_destaque)
        dr.rectangle([barra, 0, barra + 10, img.height - 1], fill=(8, 10, 18, 185))
        img.alpha_composite(txt, (barra + pad_x, pad_y))
        return img

    def _destaque(self, quadro: Image.Image, cena, t: float) -> None:
        if not cena.destaque:
            return
        tl = t - (cena.inicio + 0.15)
        if tl < 0:
            return
        img = self._cache_destaque.get(cena.indice)
        if img is None:
            img = self._etiqueta(cena.destaque.upper(), 64, "#FFFFFF")
            self._cache_destaque[cena.indice] = img
        e = ease(min(1.0, tl / 0.35))
        restante = cena.fim - t
        alfa = min(1.0, restante / 0.25) if restante < 0.25 else e
        im = img if alfa >= 0.99 else img.copy()
        if alfa < 0.99:
            im.putalpha(im.getchannel("A").point(lambda v: int(v * alfa)))
        colar(quadro, im, (self.W - im.width) / 2, self.H * 0.09 - 30 * (1 - e))

    def quadro(self, t: float) -> Image.Image:
        img = super().quadro(t)
        tt = min(max(0.0, t), self.duracao - 1e-3)
        atual = next((c for c in self.cenas if c.inicio <= tt < c.fim), self.cenas[-1])
        if atual.visual.get("tipo") == "tatico":
            self._sobreposicao_tatico(img, atual, tt - atual.inicio)
        # título do capítulo no canto superior esquerdo (entra a deslizar, fica 3,5 s), como nos documentários
        for i, (n, titulo) in self.capitulos.items():
            if i >= len(self.cenas):
                continue
            tl = t - self.cenas[i].inicio
            if 0 <= tl < 3.8:
                chave = ("cap", i)
                et = self._cache_destaque.get(chave)
                if et is None:
                    topo = render_texto(f"CAPÍTULO {n}", 44, self.cor_destaque, largura_max=700)
                    corpo = self._etiqueta(str(titulo).upper(), 60, "#FFFFFF")
                    et = Image.new("RGBA", (max(topo.width, corpo.width), topo.height + corpo.height - 4),
                                   (0, 0, 0, 0))
                    et.alpha_composite(topo, (6, 0))
                    et.alpha_composite(corpo, (0, topo.height - 4))
                    self._cache_destaque[chave] = et
                entra = ease(min(1.0, tl / 0.5))
                sai = min(1.0, (3.8 - tl) / 0.4)
                x = 60 - (et.width + 80) * (1 - entra)
                im = et
                if sai < 1:
                    im = et.copy()
                    im.putalpha(im.getchannel("A").point(lambda v: int(v * sai)))
                colar(img, im, x, 50)
        return img

    @staticmethod
    def _entrada(tl: float, atraso: float) -> float:
        return ease_out_back(min(1.0, max(0.0, (tl - atraso) / 0.45)))

    def _colar_sprite(self, img, spr, cx, base_y, esc):
        if esc <= 0.02:
            return
        w, h = max(1, int(spr.width * esc)), max(1, int(spr.height * esc))
        colar(img, spr.resize((w, h), Image.BILINEAR), cx - w / 2, base_y - h)

    def _cena_mapa(self, img, cena, tl, dur):
        mapa: Mapa = cena.extras.get("mapa")
        if mapa is None:
            return
        for k, par in enumerate(cena.visual.get("setas") or []):
            try:
                a, b = self._ponto_mapa(mapa, par[0]), self._ponto_mapa(mapa, par[1])
            except (IndexError, TypeError):
                continue
            if a and b:
                p = min(1.0, max(0.0, (tl - 0.4 - k * 0.8) / 1.6))
                seta(img, a, b, ease(p), cor_pais(self.cod(par[0])))
        for k, bola in enumerate(cena.visual.get("bolas") or []):
            pos = self._ponto_mapa(mapa, bola.get("pais", ""))
            if not pos:
                continue
            spr = countryball(self.cod(bola.get("pais")).upper(), 70, str(bola.get("expressao") or "normal"),
                              self.chapeu(bola.get("chapeu")))
            bob = 6 * math.sin(tl * 3 + k)
            px = min(self.W - spr.width * 0.6, max(spr.width * 0.6, pos[0]))
            py = min(self.H * 0.8, max(spr.height * 1.1, pos[1] + 40))
            self._colar_sprite(img, spr, px, py + bob, self._entrada(tl, 0.2 + 0.25 * k))

    def _ponto_mapa(self, mapa, ref):
        """Centro de um país, de uma fação (o seu 1.º país) ou um ponto [lon, lat]."""
        if isinstance(ref, (list, tuple)) and len(ref) >= 2:
            return mapa.xy(float(ref[0]), float(ref[1]))
        lado = self.lados.get(str(ref).upper())
        if lado and lado.get("paises"):
            return mapa.centro(str(lado["paises"][0]))
        return mapa.centro(str(ref))

    @staticmethod
    def _xy(p, W, H, padrao=(5, 5)):
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            x, y = padrao
        return min(9.6, max(0.4, x)) * W / 10, min(9.6, max(0.4, y)) * H / 10

    def _cena_tatico(self, img, cena, tl, dur):
        v, W, H = cena.visual, self.W, self.H
        unidades = [u for u in (v.get("unidades") or []) if isinstance(u, dict)][:8]
        # obstáculos (fossos, estacas, muralhas) por baixo das tropas
        for k, ob in enumerate((v.get("obstaculos") or [])[:4]):
            if isinstance(ob, dict):
                pa, pb = self._xy(ob.get("de"), W, H), self._xy(ob.get("para") or ob.get("de"), W, H)
                obstaculo(img, pa, pb, str(ob.get("tipo") or "fosso"), ease(min(1.0, max(0.0, (tl - 0.2) / 1.0))))
                if ob.get("rotulo") and tl > 0.8:
                    rot = render_texto(str(ob["rotulo"]).upper(), 34, "#F3E3B5", largura_max=320)
                    colar(img, rot, (pa[0] + pb[0]) / 2 - rot.width / 2, (pa[1] + pb[1]) / 2 + 18)
        mover = ease(min(1.0, max(0.0, (tl - 0.35) / max(1.0, dur * 0.65))))
        posicoes = []
        for k, u in enumerate(unidades):
            a = self._xy(u.get("de"), W, H, (3 if str(u.get("lado")).upper() == "A" else 7, 5))
            b = self._xy(u.get("para") or u.get("de"), W, H, (a[0] * 10 / W, a[1] * 10 / H))
            posicoes.append((u, a, b, (a[0] + (b[0] - a[0]) * mover, a[1] + (b[1] - a[1]) * mover)))
        # separa unidades sobrepostas (a IA às vezes põe duas no mesmo sítio) e mantém-nas fora das zonas de texto
        pts = [list(p) for _, _, _, p in posicoes]
        largas = [str(u.get("forma")) in ("linha", "crescente") for u, *_ in posicoes]
        minimo_base = 200 if len(pts) <= 6 else 170
        for _ in range(10):
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    dx, dy = pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]
                    dist = math.hypot(dx, dy)
                    minimo = minimo_base + (70 if largas[i] or largas[j] else 0)
                    if dist < minimo:
                        if dist < 1:
                            dx, dy, dist = 0.0, 1.0, 1.0
                        empurra = (minimo - dist) / 2
                        pts[i][0] -= dx / dist * empurra * 0.6
                        pts[i][1] -= dy / dist * empurra
                        pts[j][0] += dx / dist * empurra * 0.6
                        pts[j][1] += dy / dist * empurra
            for q in pts:
                q[0] = min(W * 0.9, max(W * 0.1, q[0]))
                q[1] = min(H * 0.71, max(H * 0.2, q[1]))
        posicoes = [(u, a, b, tuple(q)) for (u, a, b, _), q in zip(posicoes, pts)]
        # rasto do caminho percorrido (tracejado da cor da fação)
        d = ImageDraw.Draw(img, "RGBA")
        for u, a, b, p in posicoes:
            if math.dist(a, b) > 30:
                cor = cor_pais(self.cod(u.get("lado") or "A"))
                n = int(math.dist(a, p) / 26)
                for i in range(n):
                    t0, t1 = i / max(1, math.dist(a, b) / 26), (i + 0.5) / max(1, math.dist(a, b) / 26)
                    d.line([(a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0),
                            (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)], fill=cor + (170,), width=7)
        # setas de manobra
        for k, s_ in enumerate((v.get("setas") or [])[:3]):
            if not isinstance(s_, dict):
                continue
            pts = [self._xy(pt, W, H) for pt in (s_.get("pontos") or [])[:3]]
            prog = ease(min(1.0, max(0.0, (tl - 0.6 - k * 0.5) / 1.6)))
            seta_curva(img, pts, prog, cor_pais(self.cod(s_.get("lado") or "A")))
        # nuvem de combate
        if v.get("choque"):
            cx, cy = self._xy(v["choque"], W, H)
            choque(img, cx, cy, min(1.0, max(0.0, (tl - dur * 0.3) / 1.2)), cena.indice, tl)
        # unidades (a apontar para onde vão, ou para o inimigo se estão paradas)
        inimigos = {}
        for u, a, b, p in posicoes:
            inimigos.setdefault(str(u.get("lado") or "A").upper(), []).append(p)
        for k, (u, a, b, p) in enumerate(posicoes):
            lado = str(u.get("lado") or "A").upper()
            if math.dist(a, b) > 30:
                ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
            else:
                outros = [q for l, qs in inimigos.items() if l != lado for q in qs]
                if outros:
                    ox, oy = sum(q[0] for q in outros) / len(outros), sum(q[1] for q in outros) / len(outros)
                    ang = math.degrees(math.atan2(oy - p[1], ox - p[0]))
                else:
                    ang = 0 if lado == "A" else 180
            perdas = bool(u.get("perdas"))
            alfa = 1 - 0.55 * ease(min(1.0, max(0.0, (tl - dur * 0.5) / 1.5))) if perdas else 1.0
            spr = unidade(str(u.get("tipo") or "infantaria"), cor_pais(self.cod(lado)),
                          str(u.get("forma") or "bloco"), 1.0 if len(posicoes) > 6 else 1.22, alfa)
            spr = spr.rotate(-ang, expand=True, resample=Image.BICUBIC)
            esc = self._entrada(tl, 0.1 + 0.08 * k)
            if esc > 0.02:
                self._colar_sprite(img, spr, p[0], p[1] + spr.height / 2, esc)
                if u.get("rotulo"):
                    rot = render_texto(str(u["rotulo"]).upper(), 46, "#FFFFFF", largura_max=420)
                    colar(img, rot, p[0] - rot.width / 2, p[1] + spr.height * 0.32 + 4)
    def _sobreposicao_tatico(self, img, cena, tl):
        """Título da fase e legenda das fações: fora da câmara (não são cortados pelo zoom)."""
        v, W = cena.visual, self.W
        if tl < 0.1:
            return
        if v.get("titulo"):
            chave = ("tat_tit", cena.indice)
            et = self._cache_destaque.get(chave)
            if et is None:
                et = self._etiqueta(str(v["titulo"]).upper(), 52, "#FFFFFF")
                self._cache_destaque[chave] = et
            colar(img, et, 50, 46)
        if self.lados:
            leg = self._cache_destaque.get("legenda_lados")
            if leg is None:
                leg = legenda_lados(self.lados, _bandeira) or Image.new("RGBA", (1, 1))
                self._cache_destaque["legenda_lados"] = leg
            colar(img, leg, W - leg.width - 46, 46)

    def _cena_bolas(self, img, cena, tl, dur):
        bolas = (cena.visual.get("bolas") or [{"pais": "DE"}])[:4]
        n = len(bolas)
        for k, bola in enumerate(bolas):
            cx = self.W * (k + 1) / (n + 1)
            olhar = 1 if k < n / 2 - 0.1 else (-1 if k > n / 2 - 0.9 else 0)
            spr = countryball(self.cod(bola.get("pais", "DE")).upper(), 150 if n <= 2 else 120,
                              str(bola.get("expressao") or "normal"), self.chapeu(bola.get("chapeu")), olhar)
            bob = 10 * math.sin(tl * 2.6 + k * 1.3)
            self._colar_sprite(img, spr, cx, self.H * 0.83 + bob, self._entrada(tl, 0.15 + 0.2 * k))

    def _cena_bonecos(self, img, cena, tl, dur):
        bonecos = (cena.visual.get("bonecos") or [{}])[:3]
        n = len(bonecos)
        andar = bool(cena.visual.get("andar"))
        for k, b in enumerate(bonecos):
            piscar = (tl + k * 0.7) % 3.1 < 0.12
            passo = int(tl * 6) % 4 if andar else 0
            spr = boneco(str(b.get("roupa") or ["#E8E2D0", "#F2C14E", "#7FB3D5"][k % 3]),
                         str(b.get("expressao") or "normal"), bool(b.get("mulher")), 480,
                         str(b.get("chapeu") or ""), 0, piscar, passo)
            lugares = {1: [0.26 if cena.indice % 2 else 0.74], 2: [0.22, 0.78], 3: [0.16, 0.5, 0.84]}[n]
            cx = self.W * lugares[k] + (tl * 60 - 120 if andar else 0)
            bob = 4 * math.sin(tl * 2 + k)
            self._colar_sprite(img, spr, cx, self.H * 0.9 + bob, self._entrada(tl, 0.1 + 0.2 * k))

    def _cena_multidao(self, img, cena, tl, dur):
        n = int(max(5, min(200, float(cena.visual.get("quantidade") or 40))))
        rng = random.Random(cena.indice)
        cols = math.ceil(math.sqrt(n * 2.4))
        mostrar = int(n * min(1.0, tl / 1.5))
        for i in range(mostrar):
            linha, col = divmod(i, cols)
            alt = max(60, 150 - linha * 12)
            spr = boneco(rng.choice(["#E8E2D0", "#F2C14E", "#7FB3D5", "#E07A5F", "#81B29A"]), "normal",
                         rng.random() < 0.5, alt)
            cx = (col + 0.5 + (linha % 2) * 0.5) * self.W / cols
            colar(img, spr, cx - spr.width / 2, self.H * 0.9 - linha * alt * 0.45 - spr.height)

    def _cena_numero(self, img, cena, tl, dur):
        v = cena.visual
        if not v.get("arquivo"):  # cenário desenhado: desfoca e escurece (o vídeo real já vem escurecido)
            chave = ("num", cena.indice)
            fundo_num = self._fundos.get(chave)
            if fundo_num is None:
                fundo_num = Image.blend(img.filter(ImageFilter.GaussianBlur(14)),
                                        Image.new("RGB", img.size, (8, 10, 22)), 0.55)
                self._fundos[chave] = fundo_num
            img.paste(fundo_num)
        try:
            alvo = float(str(v.get("valor", 0)).replace(".", "").replace(",", ".").replace(" ", ""))
        except ValueError:
            alvo = 0.0
        # números pequenos (1 ano, 7 dias) aparecem logo; os grandes contam até ao valor
        atual = alvo if abs(alvo) < 20 else alvo * ease(min(1.0, tl / 1.6))
        sufixo = str(v.get("sufixo") or "")
        if sufixo and sufixo[0].isalpha():  # "1ano" → "1 ano"
            sufixo = " " + sufixo
        txt = f"{v.get('prefixo') or ''}{int(round(atual)):,}{sufixo}".replace(",", ".")
        num = render_texto(txt, 230, self.cor_destaque, largura_max=int(self.W * 0.85))
        colar(img, num, (self.W - num.width) / 2, self.H * 0.32)
        if v.get("legenda"):
            leg = render_texto(str(v["legenda"]).upper(), 70, "#FFFFFF", largura_max=int(self.W * 0.8))
            colar(img, leg, (self.W - leg.width) / 2, self.H * 0.32 + num.height + 10)

    def _cena_documento(self, img, cena, tl, dur):
        v = cena.visual
        W, H = self.W, self.H
        folha = Image.new("RGBA", (int(W * 0.5), int(H * 0.78)), (246, 238, 214, 255))
        d = ImageDraw.Draw(folha)
        d.rectangle([0, 0, folha.width - 1, folha.height - 1], outline=(150, 130, 100), width=6)
        tit = render_texto(str(v.get("titulo") or "").upper(), 78, "#2B2B2B", largura_max=folha.width - 80, sombra=False)
        colar(folha, tit, (folha.width - tit.width) / 2, 50)
        linhas = [str(x) for x in (v.get("linhas") or [])][:4]
        visiveis = min(len(linhas), int(tl / 0.6) + 1)
        for i, linha in enumerate(linhas[:visiveis]):
            r = render_texto(linha, 50, "#3A3A3A", largura_max=folha.width - 100, sombra=False)
            colar(folha, r, 50, 190 + i * 110)
        esc = self._entrada(tl, 0.0)
        self._colar_sprite(img, folha, W / 2, H * 0.89, esc)
        if v.get("carimbo") and tl > 1.6:
            p = min(1.0, (tl - 1.6) / 0.2)
            car = render_texto(str(v["carimbo"]).upper(), 110, "#C0392B", largura_max=int(W * 0.4), sombra=False)
            car = car.rotate(14, expand=True)
            e = 1.6 - 0.6 * p
            car = car.resize((int(car.width * e), int(car.height * e)))
            colar(img, car, W * 0.5 - car.width / 2 + 60, H * 0.55 - car.height / 2)

    def _cena_capitulo(self, img, cena, tl, dur):
        v = cena.visual
        a = min(1.0, tl / 0.5)
        num = render_texto(f"CAPÍTULO {v.get('numero') or ''}".strip(), 60, self.cor_destaque, largura_max=self.W)
        tit = render_texto(str(v.get("titulo") or "").upper(), 120, "#FFFFFF", largura_max=int(self.W * 0.85))
        y = self.H * 0.38 + (1 - a) * 40
        colar(img, num, (self.W - num.width) / 2, y - num.height)
        colar(img, tit, (self.W - tit.width) / 2, y + 10)
        ImageDraw.Draw(img).line([(self.W * 0.3, y + tit.height + 40), (self.W * (0.3 + 0.4 * a), y + tit.height + 40)],
                                 fill=self.cor_destaque, width=6)

    def _cena_barras(self, img, cena, tl, dur):
        v = cena.visual
        itens = []
        for it in (v.get("itens") or [])[:5]:
            try:
                itens.append((str(it[0]), float(it[1])))
            except (TypeError, ValueError, IndexError):
                continue
        if not itens:
            return
        tit = render_texto(str(v.get("titulo") or "").upper(), 72, "#FFFFFF", largura_max=int(self.W * 0.8))
        colar(img, tit, (self.W - tit.width) / 2, self.H * 0.08)
        itens = [(r, abs(x)) for r, x in itens]  # valores negativos (ex.: temperaturas) viram altura positiva
        mx = max(x for _, x in itens) or 1
        d = ImageDraw.Draw(img)
        cores = [self.cor_destaque, "#FF8A3D", "#7FB3D5", "#E07A5F", "#81B29A"]
        base, alt_max = self.H * 0.70, self.H * 0.44
        larg = self.W * 0.66 / len(itens)
        d.line([self.W * 0.15, base + 2, self.W * 0.85, base + 2], fill=(255, 255, 255), width=4)
        for k, (rot, val) in enumerate(itens):
            h = alt_max * (val / mx) * ease(min(1.0, max(0.0, (tl - 0.25 * k) / 1.0)))
            x = self.W * 0.17 + k * larg + larg * 0.14
            w = larg * 0.72
            if h > 4:
                d.rounded_rectangle([x + 8, base - h + 10, x + w + 8, base + 8], radius=16, fill=(0, 0, 0))  # sombra
                d.rounded_rectangle([x, base - h, x + w, base], radius=16, fill=cores[k % len(cores)])
            r = render_texto(rot.upper(), 44, "#FFFFFF", largura_max=int(larg * 0.95))
            colar(img, r, x + w / 2 - r.width / 2, base + 16)
            n = render_texto(f"{val:,.0f}".replace(",", "."), 58, "#FFFFFF", largura_max=int(larg))
            colar(img, n, x + w / 2 - n.width / 2, base - h - n.height - 4)
