"""Mapa tático animado (o coração dos vídeos de batalhas): terreno visto de cima, blocos de tropas com símbolos
militares que se deslocam, setas de manobra, nuvens de combate e legenda das fações — no estilo dos grandes canais
de história militar. Também desenha as bandeiras com emblema das fações antigas (Roma, Cartago, Esparta…).

Coordenadas do roteiro: grelha 0–10 em x (esquerda→direita) e em y (cima→baixo).
"""
from __future__ import annotations

import math
import random
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .textfx import fonte, render_texto

TERRENOS = ["planicie", "rio", "colinas", "floresta", "costa", "deserto", "neve", "cidade"]
TIPOS_UNIDADE = ["infantaria", "cavalaria", "arqueiros", "artilharia", "navios", "tanques", "elefantes"]
FORMAS = ["bloco", "linha", "crescente", "coluna"]

# ------------------------------------------------------------------ bandeiras com emblema
# código: (cor de fundo, emblema, cor do emblema)
EMBLEMAS = {
    "ROMA": ("#7A0019", "spqr", "#E3B841"), "CARTAGO": ("#4B1E78", "tanit", "#E8C766"),
    "ESPARTA": ("#8E1B1B", "lambda", "#F3E3B5"), "ATENAS": ("#1F4E8C", "estrela", "#F3F0E6"),
    "GRECIA_ANTIGA": ("#1F4E8C", "lambda", "#F3F0E6"), "PERSIA": ("#8B1E1E", "aguia", "#E8B53A"),
    "MACEDONIA": ("#9B1B1B", "sol", "#E8B53A"), "GAULESES": ("#2E6B3A", "triskel", "#E8D27A"),
    "GERMANOS": ("#3A3A3A", "triskel", "#C9B37E"), "MONGOL": ("#1E4D8C", "sol", "#E8B53A"),
    "BIZANCIO": ("#5B1A6E", "aguia", "#E8C766"), "CRUZADOS": ("#F2EFE6", "cruz", "#B3121B"),
    "TEMPLARIOS": ("#F2EFE6", "cruz", "#B3121B"), "SARRACENOS": ("#1E6B3A", "crescente", "#F2EFE6"),
    "OMIADAS": ("#F2EFE6", "crescente", "#1E6B3A"), "VIKINGS": ("#8B1E1E", "aguia", "#1A1A1A"),
    "FRANCOS": ("#1F3F8C", "lis", "#E8C766"), "FRANCA_REAL": ("#1F3F8C", "lis", "#E8C766"),
    "SACRO_IMPERIO": ("#E8C766", "aguia", "#1A1A1A"), "RUSSIA_IMPERIAL": ("#F2EFE6", "aguia", "#1A1A1A"), "INGLATERRA_MEDIEVAL": ("#F2EFE6", "cruz_jorge", "#C8102E"),
    "CASTELA": ("#9B1B1B", "torre", "#E8C766"), "PORTUGAL_MEDIEVAL": ("#F2EFE6", "cruz", "#1F3F8C"),
    "EGITO_ANTIGO": ("#C9A23A", "sol", "#1F3F8C"), "HUNOS": ("#5A3A1E", "triskel", "#E8C766"),
    "ASTECAS": ("#1E6B5A", "sol", "#E8C766"), "ESPANHA_IMPERIAL": ("#F2EFE6", "cruz", "#B3121B"),
    "JAPAO_FEUDAL": ("#F2EFE6", "sol", "#B3121B"), "CHINA_IMPERIAL": ("#E8C766", "aguia", "#B3121B"),
}


def _poli_estrela(cx, cy, r, pontas=5, interno=0.45, rot=-90):
    pts = []
    for i in range(pontas * 2):
        rr = r if i % 2 == 0 else r * interno
        a = math.radians(rot + i * 180 / pontas)
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def desenhar_emblema(im: Image.Image, emblema: str, cor: str) -> None:
    w, h = im.size
    d = ImageDraw.Draw(im)
    cx, cy, s = w / 2, h / 2, min(w, h)
    lw = max(2, int(s * 0.06))
    if emblema == "spqr" or emblema.startswith("txt:"):
        texto = "SPQR" if emblema == "spqr" else emblema[4:]
        t = render_texto(texto, max(10, int(s * 0.32)), cor, largura_max=int(w * 0.8), sombra=False)
        im.paste(t, (int(cx - t.width / 2), int(cy - t.height / 2)), t)
        if emblema == "spqr":  # louros
            for lado in (-1, 1):
                for k in range(5):
                    a = math.radians(200 + k * 28) if lado < 0 else math.radians(-20 - k * 28)
                    x, y = cx + lado * 0 + math.cos(a) * s * 0.38, cy + math.sin(a) * s * 0.33 + s * 0.05
                    d.ellipse([x - s * 0.04, y - s * 0.025, x + s * 0.04, y + s * 0.025], fill=cor)
    elif emblema == "tanit":
        d.polygon([(cx, cy - s * 0.05), (cx - s * 0.22, cy + s * 0.32), (cx + s * 0.22, cy + s * 0.32)], fill=cor)
        d.rectangle([cx - s * 0.28, cy - s * 0.08, cx + s * 0.28, cy - s * 0.02], fill=cor)
        d.ellipse([cx - s * 0.11, cy - s * 0.32, cx + s * 0.11, cy - s * 0.1], fill=cor)
    elif emblema == "lambda":
        d.line([(cx - s * 0.25, cy + s * 0.3), (cx, cy - s * 0.32), (cx + s * 0.25, cy + s * 0.3)], fill=cor,
               width=int(s * 0.12), joint="curve")
    elif emblema == "sol":
        r = s * 0.13
        for k in range(16):
            a = math.radians(k * 22.5)
            p1 = (cx + math.cos(a - 0.12) * r * 1.2, cy + math.sin(a - 0.12) * r * 1.2)
            p2 = (cx + math.cos(a) * r * 2.6, cy + math.sin(a) * r * 2.6)
            p3 = (cx + math.cos(a + 0.12) * r * 1.2, cy + math.sin(a + 0.12) * r * 1.2)
            d.polygon([p1, p2, p3], fill=cor)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=cor)
    elif emblema == "aguia":
        d.ellipse([cx - s * 0.08, cy - s * 0.12, cx + s * 0.08, cy + s * 0.22], fill=cor)  # corpo
        d.ellipse([cx - s * 0.07, cy - s * 0.3, cx + s * 0.07, cy - s * 0.14], fill=cor)  # cabeça
        for lado in (-1, 1):
            d.polygon([(cx, cy - s * 0.05), (cx + lado * s * 0.42, cy - s * 0.3), (cx + lado * s * 0.36, cy - s * 0.12),
                       (cx + lado * s * 0.4, cy - s * 0.05), (cx + lado * s * 0.3, cy + s * 0.05),
                       (cx + lado * s * 0.32, cy + s * 0.12), (cx, cy + s * 0.08)], fill=cor)
        d.polygon([(cx - s * 0.12, cy + s * 0.2), (cx + s * 0.12, cy + s * 0.2), (cx, cy + s * 0.36)], fill=cor)
    elif emblema == "triskel":
        for k in range(3):
            a = math.radians(k * 120 - 90)
            ox, oy = cx + math.cos(a) * s * 0.14, cy + math.sin(a) * s * 0.14
            r = s * 0.14
            d.arc([ox - r, oy - r, ox + r, oy + r], k * 120, k * 120 + 250, fill=cor, width=lw)
    elif emblema == "cruz":
        t = s * 0.14
        d.rectangle([cx - t / 2, cy - s * 0.36, cx + t / 2, cy + s * 0.36], fill=cor)
        d.rectangle([cx - s * 0.3, cy - t / 2 - s * 0.06, cx + s * 0.3, cy + t / 2 - s * 0.06], fill=cor)
    elif emblema == "crescente":
        r = s * 0.28
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=cor)
        fundo = im.getpixel((2, 2))
        d.ellipse([cx - r * 0.55, cy - r * 0.85, cx + r * 1.15, cy + r * 0.85], fill=fundo)
        d.polygon(_poli_estrela(cx + r * 0.75, cy, r * 0.3), fill=cor)
    elif emblema == "cruz_jorge":  # cruz de São Jorge: braços até às bordas
        t = s * 0.2
        d.rectangle([cx - t / 2, 0, cx + t / 2, h], fill=cor)
        d.rectangle([0, cy - t / 2, w, cy + t / 2], fill=cor)
    elif emblema == "lis":  # flor-de-lis simplificada
        d.ellipse([cx - s * 0.08, cy - s * 0.34, cx + s * 0.08, cy + s * 0.05], fill=cor)
        for lado in (-1, 1):
            d.ellipse([cx + lado * s * 0.2 - s * 0.09, cy - s * 0.2, cx + lado * s * 0.2 + s * 0.09, cy + s * 0.06], fill=cor)
        d.rectangle([cx - s * 0.26, cy + s * 0.04, cx + s * 0.26, cy + s * 0.1], fill=cor)
        d.polygon([(cx - s * 0.06, cy + s * 0.1), (cx + s * 0.06, cy + s * 0.1), (cx, cy + s * 0.32)], fill=cor)
    elif emblema == "estrela":
        d.polygon(_poli_estrela(cx, cy, s * 0.32), fill=cor)
    elif emblema == "torre":
        d.rectangle([cx - s * 0.2, cy - s * 0.15, cx + s * 0.2, cy + s * 0.3], fill=cor)
        for k in range(3):
            x = cx - s * 0.2 + k * s * 0.16
            d.rectangle([x, cy - s * 0.27, x + s * 0.08, cy - s * 0.12], fill=cor)


def bandeira_emblema(codigo: str, w: int, h: int) -> Image.Image | None:
    """Bandeira de fação com emblema. Aceita os códigos de EMBLEMAS ou "X:#fundo:emblema:#cor"."""
    codigo = codigo.strip()
    if codigo.upper() in EMBLEMAS:
        fundo, emblema, cor = EMBLEMAS[codigo.upper()]
    elif codigo.upper().startswith("X:"):
        partes = codigo.split(":")
        if len(partes) < 4:
            return None
        fundo, emblema, cor = partes[1], partes[2].lower(), partes[3]
    else:
        return None
    im = Image.new("RGB", (w, h), fundo)
    if w == h:  # bandeira de countryball: emblema na metade de baixo, longe dos olhos
        sub = Image.new("RGB", (int(w * 0.5), int(h * 0.34)), fundo)
        desenhar_emblema(sub, emblema, cor)
        im.paste(sub, (int(w * 0.25), int(h * 0.6)))
    else:
        desenhar_emblema(im, emblema, cor)
    return im


# ------------------------------------------------------------------------- terreno
@lru_cache(maxsize=12)
def terreno(nome: str, W: int, H: int, semente: int = 0, rio: tuple = ()) -> Image.Image:
    """Terreno de campanha visto de cima: cores suaves, relevo, florestas e rios (cacheado por cena)."""
    rng = np.random.default_rng(semente + 11)
    paletas = {
        "planicie": ((128, 140, 88), (156, 160, 104)), "rio": ((124, 138, 86), (150, 156, 100)),
        "colinas": ((122, 128, 84), (164, 154, 106)), "floresta": ((96, 118, 74), (130, 140, 90)),
        "costa": ((132, 142, 92), (166, 162, 112)), "deserto": ((196, 170, 120), (222, 198, 150)),
        "neve": ((214, 220, 226), (238, 242, 246)), "cidade": ((140, 136, 104), (168, 160, 122)),
    }
    c0, c1 = paletas.get(nome, paletas["planicie"])
    # ruído de baixa frequência (manchas de vegetação/solo)
    base = rng.random((9, 16)).astype(np.float32)
    base = np.asarray(Image.fromarray((base * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255
    fino = rng.normal(0, 1, (H // 6, W // 6)).astype(np.float32)
    fino = np.asarray(Image.fromarray(np.clip(fino * 40 + 128, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR),
                      np.float32) / 255 - 0.5
    t = np.clip(base + fino * 0.25, 0, 1)[..., None]
    arr = np.array(c0, np.float32) * (1 - t) + np.array(c1, np.float32) * t
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    r = random.Random(semente)
    if nome in ("colinas", "neve", "deserto"):  # relevo: elipses com sombra a sudeste e luz a noroeste
        for _ in range(9 if nome == "colinas" else 5):
            x, y, rx, ry = r.uniform(0, W), r.uniform(0, H), r.uniform(120, 280), r.uniform(70, 160)
            d.ellipse([x - rx + 18, y - ry + 18, x + rx + 18, y + ry + 18], fill=(40, 40, 20, 45))
            d.ellipse([x - rx, y - ry, x + rx, y + ry], fill=(255, 250, 220, 38))
            d.ellipse([x - rx * 0.55, y - ry * 0.55, x + rx * 0.45, y + ry * 0.45], fill=(255, 250, 225, 30))
    if nome in ("floresta", "colinas", "rio", "planicie"):  # bosques
        for _ in range(7 if nome == "floresta" else 3):
            x, y = r.uniform(0, W), r.uniform(0, H)
            for _ in range(70 if nome == "floresta" else 35):
                px, py, rr = x + r.gauss(0, 90), y + r.gauss(0, 60), r.uniform(10, 22)
                d.ellipse([px - rr + 4, py - rr + 5, px + rr + 4, py + rr + 5], fill=(30, 40, 20, 70))
                d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(58, 86, 46, 230))
    if nome == "costa":  # mar no lado direito
        pts = [(W * 0.78 + 40 * math.sin(k / 3), k * H / 30) for k in range(31)] + [(W, H), (W, 0)]
        d.polygon(pts, fill=(84, 128, 150, 255))
        d.line(pts[:31], fill=(200, 220, 210, 200), width=6)
    if nome == "cidade":  # muralhas
        cx, cy, rr = W * 0.62, H * 0.42, min(W, H) * 0.2
        d.regular_polygon((cx, cy, rr), 8, rotation=22, fill=(150, 130, 100, 255), outline=(70, 60, 45, 255), width=10)
        for _ in range(40):
            px, py = cx + r.uniform(-rr * 0.7, rr * 0.7), cy + r.uniform(-rr * 0.7, rr * 0.7)
            d.rectangle([px - 9, py - 7, px + 9, py + 7], fill=(180, 160, 128, 255), outline=(90, 75, 55, 255))
    caminho = [(x * W / 10, y * H / 10) for x, y in rio] if rio else (
        [(W * 0.12 + k * W * 0.08, H * (0.15 + 0.06 * math.sin(k * 0.9))) for k in range(12)] if nome == "rio" else [])
    if len(caminho) >= 2:
        d.line(caminho, fill=(70, 110, 140, 255), width=34, joint="curve")
        d.line(caminho, fill=(110, 150, 175, 255), width=18, joint="curve")
    # grelha discreta de mapa militar + vinheta
    for k in range(1, 10):
        d.line([(k * W / 10, 0), (k * W / 10, H)], fill=(255, 255, 255, 14), width=1)
        d.line([(0, k * H / 10), (W, k * H / 10)], fill=(255, 255, 255, 14), width=1)
    return img.filter(ImageFilter.SMOOTH)


# -------------------------------------------------------------------------- unidades
def _simbolo(d: ImageDraw.ImageDraw, tipo: str, x0, y0, x1, y1, cor="#FFFFFF", lw=4) -> None:
    """Símbolo militar dentro do retângulo da unidade (convenção NATO simplificada)."""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0, y1 - y0
    if tipo == "infantaria":
        d.line([(x0 + 6, y0 + 6), (x1 - 6, y1 - 6)], fill=cor, width=lw)
        d.line([(x0 + 6, y1 - 6), (x1 - 6, y0 + 6)], fill=cor, width=lw)
    elif tipo == "cavalaria":
        d.line([(x0 + 6, y1 - 6), (x1 - 6, y0 + 6)], fill=cor, width=lw)
    elif tipo == "arqueiros":
        d.arc([cx - h * 0.45, y0 + 5, cx + h * 0.45, y1 - 5], 120, 240, fill=cor, width=lw)
        d.line([(cx - h * 0.3, cy), (cx + h * 0.55, cy)], fill=cor, width=lw)
    elif tipo == "artilharia":
        r = h * 0.18
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=cor)
    elif tipo == "tanques":
        d.rounded_rectangle([x0 + w * 0.2, y0 + h * 0.28, x1 - w * 0.2, y1 - h * 0.28], radius=h * 0.2, outline=cor, width=lw)
    elif tipo == "navios":
        d.polygon([(x0 + w * 0.15, cy), (x1 - w * 0.15, cy), (x1 - w * 0.25, y1 - 6), (x0 + w * 0.25, y1 - 6)], outline=cor, width=lw)
        d.line([(cx, y0 + 6), (cx, cy)], fill=cor, width=lw)
    elif tipo == "elefantes":
        d.ellipse([cx - w * 0.2, cy - h * 0.25, cx + w * 0.15, cy + h * 0.2], outline=cor, width=lw)
        d.arc([cx + w * 0.05, cy - h * 0.1, cx + w * 0.3, cy + h * 0.35], 270, 90, fill=cor, width=lw)


def _escurecer(cor: tuple, f: float) -> tuple:
    return tuple(int(c * f) for c in cor[:3])


def unidade(tipo: str, cor: tuple, forma: str = "bloco", escala: float = 1.0, alfa: float = 1.0) -> Image.Image:
    """Sprite da unidade apontada para a direita (rodado depois para a direção do movimento)."""
    if forma == "linha":
        w, h = 240, 54
    elif forma == "coluna":
        w, h = 120, 60
    else:
        w, h = 170, 78
    w, h = int(w * escala), int(h * escala)
    pad = 16
    if forma == "crescente":  # vários blocos em arco
        im = Image.new("RGBA", (int(260 * escala) + 2 * pad, int(330 * escala) + 2 * pad), (0, 0, 0, 0))
        cxa, cya, rr = im.width * 0.15, im.height / 2, im.height * 0.42
        for k in range(5):
            a = math.radians(-60 + k * 30)
            bx, by = cxa + math.cos(a) * rr, cya + math.sin(a) * rr
            sub = unidade(tipo, cor, "bloco", escala * 0.48).rotate(-math.degrees(a), expand=True, resample=Image.BICUBIC)
            im.alpha_composite(sub, (int(bx - sub.width / 2), int(by - sub.height / 2)))
    else:
        im = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([pad + 6, pad + 8, pad + w + 6, pad + h + 8], radius=8, fill=(0, 0, 0, 90))  # sombra
        d.rounded_rectangle([pad, pad, pad + w, pad + h], radius=8, fill=cor, outline=_escurecer(cor, 0.45),
                            width=max(3, int(5 * escala)))
        d.rectangle([pad + w - 10, pad + 6, pad + w - 5, pad + h - 6], fill=(255, 255, 255, 160))  # frente
        _simbolo(d, tipo, pad + w * 0.3, pad + 8, pad + w * 0.7, pad + h - 8, lw=max(3, int(5 * escala)))
    if alfa < 1:
        im.putalpha(im.getchannel("A").point(lambda v: int(v * alfa)))
    return im


def seta_curva(img: Image.Image, pts: list[tuple[float, float]], progresso: float, cor: tuple, largura: int = 26) -> None:
    """Seta grossa de manobra (curva de Bézier quadrática), desenhada progressivamente, com contorno escuro."""
    if progresso <= 0.01 or len(pts) < 2:
        return
    if len(pts) == 2:
        (ax, ay), (bx, by) = pts
        pts = [(ax, ay), ((ax + bx) / 2, (ay + by) / 2), (bx, by)]
    (ax, ay), (cx, cy), (bx, by) = pts[0], pts[1], pts[-1]
    n = 60
    curva = []
    for i in range(int(n * progresso) + 1):
        t = i / n
        curva.append(((1 - t) ** 2 * ax + 2 * (1 - t) * t * cx + t ** 2 * bx,
                      (1 - t) ** 2 * ay + 2 * (1 - t) * t * cy + t ** 2 * by))
    if len(curva) < 2:
        return
    camada = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(camada)
    escuro = _escurecer(cor, 0.4)
    d.line(curva, fill=escuro + (255,), width=largura + 10, joint="curve")
    d.line(curva, fill=tuple(cor[:3]) + (235,), width=largura, joint="curve")
    (x1, y1), (x2, y2) = curva[-2], curva[-1]
    ang = math.atan2(y2 - y1, x2 - x1)
    ponta = largura * 2.2
    tri = [(x2 + math.cos(ang) * ponta * 0.7, y2 + math.sin(ang) * ponta * 0.7),
           (x2 + math.cos(ang + 2.4) * ponta, y2 + math.sin(ang + 2.4) * ponta),
           (x2 + math.cos(ang - 2.4) * ponta, y2 + math.sin(ang - 2.4) * ponta)]
    d.polygon(tri, fill=tuple(cor[:3]) + (255,), outline=escuro + (255,), width=5)
    img.paste(camada, (0, 0), camada)


def choque(img: Image.Image, x: float, y: float, intensidade: float, semente: int, t: float) -> None:
    """Nuvem de combate: poeira a crescer e faíscas, animada no tempo."""
    if intensidade <= 0:
        return
    camada = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(camada)
    r = random.Random(semente)
    for k in range(16):
        fase = (t * 0.7 + r.random()) % 1.0
        ang, dist = r.uniform(0, 6.28), r.uniform(10, 120) * (0.4 + fase)
        px, py = x + math.cos(ang) * dist, y + math.sin(ang) * dist * 0.6
        rr = (25 + 50 * fase) * intensidade
        a = int(120 * (1 - fase) * intensidade)
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(205, 190, 160, a))
    for k in range(10):
        if r.random() < 0.5 + 0.5 * math.sin(t * 9 + k):
            ang = r.uniform(0, 6.28)
            l1, l2 = r.uniform(10, 40), r.uniform(45, 90)
            d.line([(x + math.cos(ang) * l1, y + math.sin(ang) * l1), (x + math.cos(ang) * l2, y + math.sin(ang) * l2)],
                   fill=(255, 220, 120, int(220 * intensidade)), width=4)
    camada = camada.filter(ImageFilter.GaussianBlur(3))
    img.paste(camada, (0, 0), camada)


def legenda_lados(lados: dict, bandeira_fn, largura_max: int = 520) -> Image.Image | None:
    """Caixa com a bandeira e o nome de cada lado (canto superior direito do mapa tático)."""
    linhas = []
    for chave in ("A", "B", "C"):
        lado = lados.get(chave)
        if not lado:
            continue
        flag = bandeira_fn(str(lado.get("bandeira") or ""), 66, 44).convert("RGB")
        nome = render_texto(str(lado.get("nome") or chave).upper(), 40, "#FFFFFF", largura_max=largura_max - 120)
        linhas.append((flag, nome))
    if not linhas:
        return None
    alt = sum(max(44, n.height) + 14 for _, n in linhas) + 26
    larg = max(66 + 24 + n.width for _, n in linhas) + 40
    im = Image.new("RGBA", (larg, alt), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, larg - 1, alt - 1], radius=16, fill=(10, 12, 18, 175))
    y = 13
    for flag, nome in linhas:
        hh = max(44, nome.height)
        im.paste(flag, (20, int(y + (hh - 44) / 2)))
        d.rectangle([19, int(y + (hh - 44) / 2) - 1, 86, int(y + (hh - 44) / 2) + 44], outline=(0, 0, 0), width=2)
        im.alpha_composite(nome, (20 + 66 + 18, int(y + (hh - nome.height) / 2)))
        y += hh + 14
    return im


def obstaculo(img: Image.Image, a: tuple, b: tuple, tipo: str, progresso: float = 1.0) -> None:
    """Fossos, estacas e muralhas: linhas de terreno (não são tropas)."""
    if progresso <= 0.01:
        return
    bx, by = a[0] + (b[0] - a[0]) * progresso, a[1] + (b[1] - a[1]) * progresso
    d = ImageDraw.Draw(img, "RGBA")
    comp = math.dist(a, (bx, by))
    if comp < 4:
        return
    ux, uy = (bx - a[0]) / comp, (by - a[1]) / comp
    if tipo == "muralha":
        d.line([a, (bx, by)], fill=(70, 60, 45, 255), width=26)
        d.line([a, (bx, by)], fill=(160, 140, 110, 255), width=16)
        for k in range(int(comp // 34)):
            x, y = a[0] + ux * k * 34, a[1] + uy * k * 34
            d.rectangle([x - 7, y - 7, x + 7, y + 7], fill=(120, 100, 75, 255))
    elif tipo == "estacas":
        for k in range(int(comp // 22)):
            x, y = a[0] + ux * k * 22, a[1] + uy * k * 22
            d.line([(x - uy * 16 - ux * 6, y + ux * 16 - uy * 6), (x + uy * 16 + ux * 6, y - ux * 16 + uy * 6)],
                   fill=(92, 62, 34, 255), width=6)
    else:  # fosso / trincheira
        d.line([a, (bx, by)], fill=(60, 48, 30, 230), width=22)
        d.line([a, (bx, by)], fill=(110, 90, 60, 230), width=10)
