"""Renderização de texto com Pillow: fontes, título em duas linhas com
palavras-chave destacadas e legendas dinâmicas palavra a palavra."""
from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import FONTS_DIR
from .logger import ShortsError, get_logger

log = get_logger("texto")

_SYSTEM_FONTS = [
    # Linux
    "/usr/share/fonts/truetype/anton/Anton-Regular.ttf",
    "/usr/share/fonts/opentype/inter/Inter-Black.otf",
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-Black.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    # Windows
    "C:/Windows/Fonts/impact.ttf",
    "C:/Windows/Fonts/ariblk.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    # macOS
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
]

STOPWORDS = set("""
a o as os um uma uns umas de do da dos das em no na nos nas por pelo pela pelos pelas para pra
com sem que e é ou se sua seu suas seus mais menos muito muitos muita muitas como quando onde
the of and to in on for with at by is are this that these those from your you top mais
ao aos à às já foi ser ter tem isso essa esse este esta você vocês nunca ninguém
""".split())


@lru_cache(maxsize=1)
def caminho_fonte() -> str:
    candidatos: list[Path] = []
    if FONTS_DIR.exists():
        candidatos += sorted(FONTS_DIR.glob("*.ttf")) + sorted(FONTS_DIR.glob("*.otf"))
    for p in candidatos:
        return str(p)
    for p in _SYSTEM_FONTS:
        if Path(p).exists():
            return p
    raise ShortsError(
        "Nenhuma fonte encontrada. Coloque um arquivo .ttf/.otf em assets/fonts/ "
        "(ex.: Anton-Regular.ttf, de fonts.google.com)."
    )


@lru_cache(maxsize=256)
def fonte(tamanho: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(caminho_fonte(), int(tamanho))


def hex_rgb(cor: str) -> tuple[int, int, int]:
    cor = cor.lstrip("#")
    if len(cor) == 3:
        cor = "".join(c * 2 for c in cor)
    return tuple(int(cor[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def largura_texto(texto: str, f: ImageFont.FreeTypeFont, stroke: int = 0) -> int:
    if not texto:
        return 0
    x0, _, x1, _ = f.getbbox(texto, stroke_width=stroke)
    return x1 - x0


# --------------------------------------------------------------- destaques
def parse_destaques(texto: str, palavras_chave: list[str] | None = None) -> list[tuple[str, bool]]:
    """Converte 'TOP 5 *GOLS* mais *INSANOS*' em [(palavra, destacada), ...].

    Aceita marcação com *asteriscos* ou [colchetes]; palavras extras podem ser
    destacadas via `palavras_chave`. Sem marcação nem chaves, escolhe sozinho.
    """
    texto = re.sub(r"\s+", " ", texto.replace("|", " | ").strip())
    tokens: list[tuple[str, bool]] = []
    marcado = False
    for bruto in texto.split(" "):
        if not bruto:
            continue
        if bruto == "|":
            tokens.append(("|", False))
            continue
        destaque = False
        if re.match(r"^[\*\[].*[\*\]][^\w]*$", bruto) or (bruto.startswith("*") and bruto.endswith("*")):
            destaque = True
            marcado = True
        palavra = bruto.replace("*", "").replace("[", "").replace("]", "")
        tokens.append((palavra, destaque))

    chaves = {_norm(k) for k in (palavras_chave or []) for k in k.split()}
    if chaves:
        tokens = [(w, d or _norm(w) in chaves) for w, d in tokens]
    elif not marcado:
        auto = set(auto_palavras_chave([w for w, _ in tokens if w != "|"]))
        tokens = [(w, _norm(w) in auto) for w, _ in tokens]
    return tokens


def _norm(p: str) -> str:
    return re.sub(r"[^\w]", "", p.lower())


def auto_palavras_chave(palavras: list[str], maximo: int = 2) -> list[str]:
    """Escolhe as palavras mais "fortes": números e as palavras longas que não são stopwords."""
    normais = [_norm(w) for w in palavras]
    numeros = [n for n in normais if n.isdigit()][:1]
    candidatas = sorted(
        {n: i for i, n in reversed(list(enumerate(normais)))
         if len(n) >= 4 and n not in STOPWORDS and not n.isdigit()}.items(),
        key=lambda t: (-len(t[0]), t[1]),
    )
    return numeros + [n for n, _ in candidatas[:maximo]]


# ------------------------------------------------------------- duas linhas
def dividir_duas_linhas(tokens: list[tuple[str, bool]], f: ImageFont.FreeTypeFont, stroke: int
                        ) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]]:
    """Divide em EXATAMENTE duas linhas. Respeita '|' se o usuário marcou a quebra;
    senão escolhe o ponto que deixa as linhas mais equilibradas."""
    if any(w == "|" for w, _ in tokens):
        i = next(i for i, (w, _) in enumerate(tokens) if w == "|")
        a = [t for t in tokens[:i] if t[0] != "|"]
        b = [t for t in tokens[i + 1:] if t[0] != "|"]
        if a and b:
            return a, b
        tokens = a + b
    if len(tokens) == 1:
        # uma palavra só: divide no meio para manter as duas linhas
        w, d = tokens[0]
        meio = max(1, len(w) // 2)
        return [(w[:meio] + "-", d)], [(w[meio:], d)]
    melhor = None
    for corte in range(1, len(tokens)):
        l1 = " ".join(w for w, _ in tokens[:corte])
        l2 = " ".join(w for w, _ in tokens[corte:])
        w1, w2 = largura_texto(l1, f, stroke), largura_texto(l2, f, stroke)
        custo = max(w1, w2) + 0.15 * abs(w1 - w2)
        if melhor is None or custo < melhor[0]:
            melhor = (custo, corte)
    corte = melhor[1]
    return tokens[:corte], tokens[corte:]


def _sombra(img: Image.Image, raio: int, deslocamento: tuple[int, int], opacidade: float) -> Image.Image:
    alpha = img.getchannel("A").filter(ImageFilter.GaussianBlur(raio))
    alpha = alpha.point(lambda a: int(a * opacidade))
    sombra = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sombra.putalpha(alpha)
    base = Image.new("RGBA", img.size, (0, 0, 0, 0))
    base.alpha_composite(sombra, deslocamento)
    base.alpha_composite(img)
    return base


def desenhar_linha_rica(draw: ImageDraw.ImageDraw, x: float, y: float, tokens: list[tuple[str, bool]],
                        f: ImageFont.FreeTypeFont, cor_base, cor_destaque, stroke: int,
                        cor_contorno=(0, 0, 0)) -> None:
    espaco = largura_texto(" ", f) or f.size // 4
    for i, (palavra, destaque) in enumerate(tokens):
        draw.text((x, y), palavra, font=f, fill=cor_destaque if destaque else cor_base,
                  stroke_width=stroke, stroke_fill=cor_contorno)
        x += largura_texto(palavra, f, stroke) - stroke + espaco


def render_titulo_duas_linhas(texto: str, largura_max: int, cor_destaque: str = "#19E3D3",
                              cor_base: str = "#FFFFFF", tamanho_max: int = 118, tamanho_min: int = 48,
                              palavras_chave: list[str] | None = None, maiusculo: bool = True,
                              espacamento: float = 1.04) -> Image.Image:
    """Título limpo em exatamente duas linhas, centralizado, com destaques coloridos."""
    if maiusculo:
        texto = texto.upper()
        palavras_chave = [p.upper() for p in (palavras_chave or [])]
    tokens = parse_destaques(texto, palavras_chave)
    tokens = [t for t in tokens if t[0]]
    if not tokens:
        raise ShortsError("Título vazio.")
    base, dest = hex_rgb(cor_base), hex_rgb(cor_destaque)
    tamanho = tamanho_max
    while True:
        f = fonte(tamanho)
        stroke = max(3, tamanho // 14)
        l1, l2 = dividir_duas_linhas(tokens, f, stroke)
        w1 = largura_texto(" ".join(w for w, _ in l1), f, stroke)
        w2 = largura_texto(" ".join(w for w, _ in l2), f, stroke)
        if max(w1, w2) <= largura_max or tamanho <= tamanho_min:
            break
        tamanho -= 4
    asc, desc = f.getmetrics()
    altura_linha = int((asc + desc) * espacamento)
    pad = stroke * 3 + 16
    W = largura_max + 2 * pad
    H = altura_linha * 2 + 2 * pad
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for idx, (linha, wl) in enumerate(((l1, w1), (l2, w2))):
        x = (W - wl) / 2
        y = pad + idx * altura_linha
        desenhar_linha_rica(d, x, y, linha, f, base, dest, stroke)
    return _sombra(img, raio=10, deslocamento=(0, 8), opacidade=0.65)


def render_texto(texto: str, tamanho: int, cor: str = "#FFFFFF", stroke: int | None = None,
                 cor_contorno: str = "#000000", largura_max: int | None = None, sombra: bool = True
                 ) -> Image.Image:
    """Texto simples em uma linha com contorno (encolhe para caber em `largura_max`)."""
    f = fonte(tamanho)
    stroke = max(2, tamanho // 12) if stroke is None else stroke
    if largura_max:
        while largura_texto(texto, f, stroke) > largura_max and tamanho > 20:
            tamanho -= 2
            f = fonte(tamanho)
            stroke = max(2, tamanho // 12)
    x0, y0, x1, y1 = f.getbbox(texto, stroke_width=stroke)
    pad = stroke * 2 + 8
    img = Image.new("RGBA", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((pad - x0, pad - y0), texto, font=f, fill=hex_rgb(cor),
                             stroke_width=stroke, stroke_fill=hex_rgb(cor_contorno))
    return _sombra(img, 6, (0, 5), 0.6) if sombra else img


def render_legenda(palavras: list[str], atual: int, tamanho: int, largura_max: int,
                   cor_destaque: str = "#FFE14D", cor_base: str = "#FFFFFF", escala_atual: float = 1.0
                   ) -> Image.Image:
    """Legenda dinâmica: um bloco curto de palavras com a palavra falada em destaque."""
    texto = " ".join(palavras)
    f = fonte(tamanho)
    stroke = max(4, tamanho // 9)
    while largura_texto(texto, f, stroke) > largura_max and tamanho > 30:
        tamanho -= 3
        f = fonte(tamanho)
        stroke = max(4, tamanho // 9)
    f_pop = fonte(max(tamanho, int(tamanho * escala_atual)))
    stroke_pop = max(4, f_pop.size // 9)
    espaco = largura_texto(" ", f) or tamanho // 4
    larguras = [largura_texto(w, f_pop if i == atual else f, stroke_pop if i == atual else stroke)
                for i, w in enumerate(palavras)]
    total = sum(larguras) + espaco * (len(palavras) - 1)
    asc, desc = f_pop.getmetrics()
    pad = stroke_pop * 2 + 12
    W, H = total + 2 * pad, asc + desc + 2 * pad
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x = pad
    base_y = pad + asc  # alinha pela linha de base
    for i, w in enumerate(palavras):
        ff = f_pop if i == atual else f
        st = stroke_pop if i == atual else stroke
        a, _ = ff.getmetrics()
        cor = hex_rgb(cor_destaque) if i == atual else hex_rgb(cor_base)
        d.text((x, base_y - a), w, font=ff, fill=cor, stroke_width=st, stroke_fill=(0, 0, 0))
        x += larguras[i] + espaco
    return _sombra(img, 8, (0, 6), 0.7)


def emoji_safe(texto: str) -> str:
    """Remove emojis e símbolos que a fonte não desenha (mantém a marcação *destaque* e a quebra |)."""
    return re.sub(r"[^\w\s\.,!?\-:;'\"%#&()/+ºª°$€£@\*\|\[\]]", "", texto, flags=re.UNICODE).strip()


if __name__ == "__main__":  # teste rápido: python -m modules.textfx "Título *teste*"
    img = render_titulo_duas_linhas(" ".join(sys.argv[1:]) or "TOP 5 *gols* mais *insanos* da história", 1000)
    img.save("titulo_teste.png")
    print("titulo_teste.png", img.size)
