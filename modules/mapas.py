"""Mapas animados no estilo dos canais de geografia: satélite real, países que acendem (com cor ou
bandeira), rotas que se desenham, alfinetes e balões de texto, com a câmera "voando" entre as cenas.

Tudo grátis e de domínio público (os créditos vão na descrição do vídeo):
- satélite: NASA GIBS, Blue Marble Next Generation (até ~500 m por pixel, sem chave);
- fronteiras: Natural Earth 1:50m (países + estados de Brasil, EUA, Rússia, Índia, China…);
- bandeiras: flagcdn.com (as imagens da Wikipédia).

Coordenadas em Web Mercator normalizado: x de 0 (180° O) a 1 (180° L), y de 0 (norte) a 1 (sul).
A câmera é (cx, cy, w): centro e largura visível nessas unidades; a altura visível é w * H / W.
Uma rota que cruza o meridiano 180 continua além de 0..1 (x "desembrulhado"); os ladrilhos e as
fronteiras se repetem a cada volta, então a câmera pode seguir por cima do Pacífico sem saltos.
"""
from __future__ import annotations

import io
import json
import math
import threading
import unicodedata
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance

from . import textfx
from .animator import colar, ease, ease_out_back
from .config import Config
from .logger import get_logger

log = get_logger("mapas")

TILE = 256
Z_MAX = 8
URL_SATELITE = ("https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/BlueMarble_NextGeneration/default/"
                "GoogleMapsCompatible_Level8/{z}/{y}/{x}.jpeg")
URL_GEO = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/{nome}.geojson"
URL_BANDEIRA = "https://flagcdn.com/w640/{iso2}.png"
CREDITO = ("Mapas: imagens de satélite NASA Blue Marble (NASA GIBS, domínio público); fronteiras Natural Earth "
           "(domínio público); bandeiras via flagcdn.com")
OCEANO = (6, 18, 40)
W_MIN, W_MAX = 0.010, 1.0
W_ALVO_MAX = 1.0      # países muito distantes (Brasil e Japão) cabem os dois, mesmo pequenos
FOCO_PAIS = 0.17      # país enorme (Rússia, Canadá…): a câmera mostra a região em volta do nome, não o país todo
CORES = {"verde": "#2ECC71", "azul": "#3498DB", "vermelho": "#E74C3C", "amarelo": "#F5C518", "roxo": "#9B59B6",
         "laranja": "#FF8C1A", "rosa": "#FF5FA2", "ciano": "#19D3E6", "branco": "#FFFFFF"}
PALETA = ["#2ECC71", "#FF8C1A", "#3498DB", "#E74C3C", "#9B59B6", "#F5C518", "#FF5FA2", "#19D3E6"]
COR_ROTA = (255, 214, 0)
APELIDOS = {"eua": "USA", "usa": "USA", "estadosunidos": "USA", "america": "USA", "inglaterra": "GBR",
            "reinounido": "GBR", "uk": "GBR", "escocia": "GBR", "holanda": "NLD", "paisesbaixos": "NLD",
            "coreia": "KOR", "russia": "RUS", "china": "CHN", "republicadocongo": "COG", "congo": "COG",
            "rdcongo": "COD", "republicademocraticadocongo": "COD", "costadomarfim": "CIV", "tchequia": "CZE",
            "republicatcheca": "CZE", "emirados": "ARE", "emiradosarabes": "ARE", "vaticano": "VAT"}


def merc(lon: float, lat: float) -> tuple[float, float]:
    lat = max(-85.0, min(85.0, float(lat)))
    s = math.sin(math.radians(lat))
    return (float(lon) + 180.0) / 360.0, 0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)


def _merc_np(coords) -> np.ndarray:
    a = np.asarray(coords, dtype=np.float64)[:, :2]
    lat = np.clip(a[:, 1], -85.0, 85.0)
    s = np.sin(np.radians(lat))
    return np.column_stack([(a[:, 0] + 180.0) / 360.0, 0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)])


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()
    return "".join(c for c in t if c.isalnum())


def _latino(texto: str, limite: int = 28) -> str:
    """Só letras que a fonte desenha (alfabeto latino); ideogramas e emojis viram quadrados."""
    t = "".join(c for c in textfx.emoji_safe(str(texto or "")) if ord(c) < 0x250 or c in "–—’“”…")
    return " ".join(t.split())[:limite]


def _rgb(cor: str | None, i: int) -> tuple[int, int, int]:
    cor = (cor or "").strip().lower()
    if cor in CORES:
        return textfx.hex_rgb(CORES[cor])
    if cor.startswith("#") and len(cor) in (4, 7):
        try:
            return textfx.hex_rgb(cor)
        except ValueError:
            pass
    return textfx.hex_rgb(PALETA[i % len(PALETA)])


def _dentro(px: float, py: float, anel: np.ndarray) -> bool:
    x, y = anel[:, 0], anel[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cruza = ((y > py) != (y2 > py)) & (px < (x2 - x) * (py - y) / np.where(y2 - y == 0, 1e-12, y2 - y) + x)
    return bool(np.count_nonzero(cruza) % 2)


# ================================================================ geografia
@dataclass
class Regiao:
    codigo: str
    nome: str                                   # em português
    iso2: str                                   # para a bandeira ("" se não houver)
    poligonos: list                             # [(externo, [buracos], caixa)] em Mercator normalizado
    rotulo: tuple[float, float]
    caixa: tuple[float, float, float, float]    # do território principal (sem ilhas distantes)
    caixa_total: tuple[float, float, float, float]


def _regiao(codigo: str, nome: str, iso2: str, geom: dict, rotulo_lonlat: tuple[float, float]) -> Regiao | None:
    if not geom:
        return None
    partes = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    poligonos = []
    for p in partes:
        if not p or len(p[0]) < 3:
            continue
        e = _merc_np(p[0])
        caixa = (float(e[:, 0].min()), float(e[:, 1].min()), float(e[:, 0].max()), float(e[:, 1].max()))
        poligonos.append((e, [_merc_np(b) for b in p[1:] if len(b) >= 3], caixa))
    if not poligonos:
        return None
    try:
        rot = merc(*rotulo_lonlat)
    except (TypeError, ValueError):
        rot = None
    caixas = [c for _, _, c in poligonos]
    areas = [(c[2] - c[0]) * (c[3] - c[1]) for c in caixas]
    principal = next((i for i, (e, _, _) in enumerate(poligonos) if rot and _dentro(rot[0], rot[1], e)),
                     int(np.argmax(areas)))
    if rot is None:
        c = caixas[principal]
        rot = ((c[0] + c[2]) / 2, (c[1] + c[3]) / 2)
    x0, y0, x1, y1 = caixas[principal]
    mx, my = (x1 - x0) * 0.6 + 0.002, (y1 - y0) * 0.6 + 0.002
    perto = [c for c in caixas if c[2] >= x0 - mx and c[0] <= x1 + mx and c[3] >= y0 - my and c[1] <= y1 + my]
    caixa = (min(c[0] for c in perto), min(c[1] for c in perto), max(c[2] for c in perto), max(c[3] for c in perto))
    total = (min(c[0] for c in caixas), min(c[1] for c in caixas), max(c[2] for c in caixas), max(c[3] for c in caixas))
    return Regiao(codigo, nome, iso2, poligonos, rot, caixa, total)


class Geo:
    """Países e estados (Natural Earth), com busca por código ISO ou nome em português/inglês."""
    _instancia: "Geo | None" = None

    def __init__(self, cfg: Config):
        pasta = cfg.cache_dir / "geo"
        pasta.mkdir(parents=True, exist_ok=True)
        self.paises: dict[str, Regiao] = {}
        self.estados: dict[str, Regiao] = {}
        self._nomes: dict[str, str] = {}
        self._nomes_estados: dict[str, list[str]] = {}
        for f in self._ler(pasta, "ne_50m_admin_0_countries"):
            p = f["properties"]
            codigo = p.get("ADM0_A3") or p.get("ISO_A3")
            iso2 = next((str(p.get(k)) for k in ("ISO_A2_EH", "ISO_A2") if str(p.get(k) or "-99") != "-99"), "")
            r = _regiao(codigo, p.get("NAME_PT") or p.get("NAME"), iso2.lower(), f.get("geometry"),
                        (p.get("LABEL_X"), p.get("LABEL_Y")))
            if r is None:
                continue
            self.paises[codigo] = r
            for k in ("ISO_A3", "ISO_A3_EH", "ADM0_A3", "SOV_A3"):
                v = str(p.get(k) or "")
                if v and v != "-99":
                    self._nomes.setdefault(_norm(v), codigo)
            for k in ("NAME_PT", "NAME", "NAME_LONG", "ADMIN", "NAME_ES", "NAME_EN", "NAME_SORT"):
                if p.get(k):
                    self._nomes.setdefault(_norm(p[k]), codigo)
            if iso2:
                self._nomes.setdefault(_norm(iso2), codigo)
        for f in self._ler(pasta, "ne_50m_admin_1_states_provinces"):
            p = f["properties"]
            nome = p.get("name_pt") or p.get("name") or ""
            chave = f"{p.get('adm0_a3')}:{_norm(p.get('name') or nome)}"
            r = _regiao(chave, nome, "", f.get("geometry"), (p.get("longitude"), p.get("latitude")))
            if r is None:
                continue
            self.estados[chave] = r
            for n in {p.get("name"), p.get("name_pt"), p.get("name_en")}:
                if n:
                    self._nomes_estados.setdefault(_norm(n), []).append(chave)

    @staticmethod
    def _ler(pasta: Path, nome: str) -> list[dict]:
        arq = pasta / f"{nome}.geojson"
        if not arq.exists():
            log.info(f"Baixando fronteiras ({nome})…")
            r = requests.get(URL_GEO.format(nome=nome), timeout=120)
            r.raise_for_status()
            arq.write_bytes(r.content)
        return json.loads(arq.read_text(encoding="utf-8"))["features"]

    @classmethod
    def carregar(cls, cfg: Config) -> "Geo":
        if cls._instancia is None:
            cls._instancia = Geo(cfg)
        return cls._instancia

    def pais(self, chave: str) -> Regiao | None:
        if not chave:
            return None
        k = str(chave).strip()
        if k.upper() in self.paises:
            return self.paises[k.upper()]
        n = _norm(k)
        codigo = self._nomes.get(n) or APELIDOS.get(n)
        return self.paises.get(codigo) if codigo else None

    def estado(self, nome: str, pais: str = "") -> Regiao | None:
        chaves = self._nomes_estados.get(_norm(nome), [])
        if pais:
            p = self.pais(pais)
            chaves = [c for c in chaves if p and c.startswith(p.codigo + ":")] or chaves
        return self.estados.get(chaves[0]) if chaves else None


# ================================================================ satélite
class Satelite:
    """Ladrilhos do Blue Marble (NASA GIBS) com cache em disco e em memória."""

    def __init__(self, cfg: Config):
        self.pasta = cfg.cache_dir / "satelite"
        self.sessao = requests.Session()
        self.sessao.headers["User-Agent"] = "shorts-factory/1.0"
        self._mem: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def _arquivo(self, z: int, x: int, y: int) -> Path:
        return self.pasta / str(z) / str(y) / f"{x}.jpg"

    def _baixar_um(self, zxy: tuple[int, int, int]) -> bool:
        z, x, y = zxy
        arq = self._arquivo(z, x, y)
        if arq.exists():
            return True
        for _ in range(3):
            try:
                r = self.sessao.get(URL_SATELITE.format(z=z, x=x, y=y), timeout=30)
                if r.status_code == 200 and r.content[:2] == b"\xff\xd8":
                    arq.parent.mkdir(parents=True, exist_ok=True)
                    tmp = arq.with_suffix(".tmp")
                    tmp.write_bytes(r.content)
                    tmp.replace(arq)
                    return True
            except requests.RequestException:
                pass
        return False

    def baixar(self, ladrilhos: set[tuple[int, int, int]]) -> int:
        faltam = [t for t in ladrilhos if not self._arquivo(*t).exists()]
        if not faltam:
            return 0
        with ThreadPoolExecutor(max_workers=12) as ex:
            ok = sum(ex.map(self._baixar_um, faltam))
        if ok < len(faltam):
            log.warning(f"{len(faltam) - ok} ladrilho(s) de satélite não baixaram (ficam como oceano).")
        return ok

    def ladrilho(self, z: int, x: int, y: int) -> Image.Image | None:
        chave = (z, x, y)
        with self._lock:
            img = self._mem.get(chave)
            if img is not None:
                self._mem.move_to_end(chave)
                return img
        arq = self._arquivo(z, x, y)
        if not arq.exists() and not self._baixar_um(chave):
            return None
        try:
            img = Image.open(arq).convert("RGB")
        except OSError:
            return None
        with self._lock:
            self._mem[chave] = img
            while len(self._mem) > 500:
                self._mem.popitem(last=False)
        return img

    @staticmethod
    def _grade(cx: float, cy: float, w: float, W: int, H: int):
        h = w * H / W
        z = max(1, min(Z_MAX, int(round(math.log2(W / (TILE * w))))))
        n = 2 ** z
        N = TILE * n
        left, top = (cx - w / 2) * N, (cy - h / 2) * N
        pw, ph = w * N, h * N
        tx0, ty0 = math.floor(left / TILE), math.floor(top / TILE)
        tx1, ty1 = math.floor((left + pw) / TILE), math.floor((top + ph) / TILE)
        return z, n, left, top, pw, ph, tx0, ty0, tx1, ty1

    def ladrilhos_da_vista(self, cx: float, cy: float, w: float, W: int, H: int) -> set[tuple[int, int, int]]:
        z, n, *_, tx0, ty0, tx1, ty1 = self._grade(cx, cy, w, W, H)
        return {(z, tx % n, ty) for ty in range(max(0, ty0), min(n - 1, ty1) + 1) for tx in range(tx0, tx1 + 1)}

    def vista(self, cx: float, cy: float, w: float, W: int, H: int) -> Image.Image:
        z, n, left, top, pw, ph, tx0, ty0, tx1, ty1 = self._grade(cx, cy, w, W, H)
        tela = Image.new("RGB", ((tx1 - tx0 + 1) * TILE, (ty1 - ty0 + 1) * TILE), OCEANO)
        for ty in range(max(0, ty0), min(n - 1, ty1) + 1):
            for tx in range(tx0, tx1 + 1):
                img = self.ladrilho(z, tx % n, ty)
                if img is not None:
                    tela.paste(img, ((tx - tx0) * TILE, (ty - ty0) * TILE))
        ox, oy = left - tx0 * TILE, top - ty0 * TILE
        return tela.resize((W, H), Image.BILINEAR, box=(ox, oy, ox + pw, oy + ph))


# ================================================================== cenas
@dataclass
class Aceso:
    regiao: Regiao
    cor: tuple[int, int, int]
    bandeira: bool
    texto: str
    nome: bool
    atraso: float
    ja_visivel: bool = False


@dataclass
class CenaMapa:
    indice: int
    inicio: float
    fim: float
    acesos: list[Aceso]
    pinos: list[tuple[float, float, str, float]]      # x, y, nome, atraso
    trecho: tuple[int, int, int] | None               # (rota, ponto inicial, ponto final) desenhado nesta cena
    alvo: tuple[float, float, float]
    origem: tuple[float, float, float]
    voo: float
    escurecer: bool = True
    primeira_rota: int = 0                            # rotas anteriores a esta ficam escondidas ("limpar")


class FilmeMapa:
    """Todas as cenas de mapa de um vídeo, com continuidade de câmera e de rotas entre elas."""

    def __init__(self, cfg: Config, W: int | None = None, H: int | None = None, y_foco: float = 0.40,
                 altura_util: float = 0.58):
        self.cfg = cfg
        self.W, self.H = W or cfg.width, H or cfg.height
        self.y_foco, self.altura_util = y_foco, altura_util
        self.geo = Geo.carregar(cfg)
        self.sat = Satelite(cfg)
        self.cenas: dict[int, CenaMapa] = {}
        self.rotas: list[list[tuple[float, float]]] = []
        self.nomes_rota: list[dict[int, str]] = []
        self._ultima: CenaMapa | None = None
        self._ultimo_indice = -10
        self._cache_txt: dict = {}
        self._bandeiras: dict[str, Image.Image | None] = {}
        self.avisos: list[str] = []

    # --------------------------------------------------------- montagem
    def _vista_para(self, caixa, perto_de: float | None) -> tuple[float, float, float]:
        x0, y0, x1, y1 = caixa
        W, H = self.W, self.H
        w = max((x1 - x0) * 1.4, (y1 - y0) * W / H / self.altura_util, W_MIN)
        w = min(w, W_ALVO_MAX)
        h = w * H / W
        cx = (x0 + x1) / 2
        if perto_de is not None:
            cx += round(perto_de - cx)
        cy = (y0 + y1) / 2 + (0.5 - self.y_foco) * h
        return cx, self._limitar_cy(cy, h), w

    @staticmethod
    def _caixa_foco(reg: Regiao) -> tuple[float, float, float, float]:
        """Caixa do território principal, cortada a uma janela em volta do nome se o país for enorme."""
        x0, y0, x1, y1 = reg.caixa
        rx, ry = reg.rotulo
        m = FOCO_PAIS / 2
        return max(x0, rx - m), max(y0, ry - m), min(x1, rx + m), min(y1, ry + m)

    @staticmethod
    def _limitar_cy(cy: float, h: float) -> float:
        return 0.5 if h >= 1 else min(max(cy, h / 2), 1 - h / 2)

    def adicionar(self, indice: int, inicio: float, fim: float, spec: dict) -> None:
        spec = spec if isinstance(spec, dict) else {}
        dur = max(0.5, fim - inicio)
        anterior = self._ultima
        continua = anterior is not None and self._ultimo_indice == indice - 1
        perto = anterior.alvo[0] if anterior else None
        acesos: list[Aceso] = []
        caixas = []
        if continua and spec.get("manter"):
            for a in anterior.acesos:
                acesos.append(Aceso(a.regiao, a.cor, a.bandeira, "", a.nome, 0.0, ja_visivel=True))
        n_novos = 0
        for i, item in enumerate(spec.get("paises") or []):
            if isinstance(item, str):
                item = {"pais": item}
            if not isinstance(item, dict):
                continue
            reg = None
            if item.get("estado"):
                reg = self.geo.estado(str(item["estado"]), str(item.get("pais") or ""))
            if reg is None:
                reg = self.geo.pais(str(item.get("pais") or item.get("iso") or item.get("nome") or ""))
            if reg is None:
                self.avisos.append(f"região não encontrada: {item}")
                continue
            if any(a.regiao.codigo == reg.codigo for a in acesos):
                continue
            acesos.append(Aceso(reg, _rgb(item.get("cor"), len(acesos)), bool(item.get("bandeira")),
                                _latino(item.get("texto")),
                                item.get("mostrar_nome", True) is not False, 0.25 * n_novos))
            n_novos += 1
        # enquadramento: a rota desta cena manda; sem rota, os países novos (os mantidos são só contexto)
        caixas_paises = [self._caixa_foco(a.regiao) for a in acesos if not a.ja_visivel]
        if spec.get("foco"):
            reg = self.geo.pais(str(spec["foco"])) or self.geo.estado(str(spec["foco"]))
            if reg:
                caixas_paises.append(self._caixa_foco(reg))

        # rota: continua a anterior, a não ser que a cena peça uma nova; "limpar" esconde as rotas já feitas
        primeira_rota = anterior.primeira_rota if anterior else 0
        if spec.get("limpar"):
            primeira_rota = len(self.rotas)
            spec = {**spec, "rota_nova": True}
        trecho = None
        pontos = []
        for p in spec.get("rota") or []:
            try:
                lat, lon = float(p.get("lat")), float(p.get("lon"))
            except (AttributeError, TypeError, ValueError):
                continue
            pontos.append((merc(lon, lat), _latino(p.get("nome"), 26)))
        if pontos:
            if spec.get("rota_nova") or not self.rotas:
                self.rotas.append([])
                self.nomes_rota.append({})
            rota, nomes = self.rotas[-1], self.nomes_rota[-1]
            ini = max(0, len(rota) - 1)
            for (x, y), nome in pontos:
                if rota:
                    px = rota[-1][0]
                    x += round(px - x)
                    if abs(x - rota[-1][0]) < 1e-6 and abs(y - rota[-1][1]) < 1e-6:
                        if nome:
                            nomes[len(rota) - 1] = nome
                        continue
                elif perto is not None:
                    x += round(perto - x)
                rota.append((x, y))
                if nome:
                    nomes[len(rota) - 1] = nome
            fim_rota = len(rota) - 1
            if fim_rota > ini or (fim_rota == 0 and ini == 0):
                trecho = (len(self.rotas) - 1, ini, fim_rota)
                xs = [p[0] for p in rota[ini:fim_rota + 1]]
                ys = [p[1] for p in rota[ini:fim_rota + 1]]
                caixas.append((min(xs), min(ys), max(xs), max(ys)))

        pinos = []
        for j, p in enumerate(spec.get("pontos") or []):
            try:
                x, y = merc(float(p.get("lon")), float(p.get("lat")))
            except (AttributeError, TypeError, ValueError):
                continue
            if perto is not None:
                x += round(perto - x)
            pinos.append((x, y, _latino(p.get("nome"), 26), 0.3 * j))
            caixas.append((x - 0.004, y - 0.004, x + 0.004, y + 0.004))

        if not (trecho and trecho[2] > trecho[1]):  # rota de um ponto só não enquadra nada sozinha
            caixas += caixas_paises
        if caixas:
            caixa = (min(c[0] for c in caixas), min(c[1] for c in caixas),
                     max(c[2] for c in caixas), max(c[3] for c in caixas))
            if caixa[2] - caixa[0] > 1.0:  # caixa "dá a volta ao mundo": usa a das regiões sem as ilhas distantes
                caixa = (caixa[0], caixa[1], caixa[0] + 1.0, caixa[3])
            alvo = self._vista_para(caixa, perto)
        elif anterior:
            alvo = anterior.alvo
        else:
            alvo = self._vista_para(self.geo.pais("BRA").caixa, None)

        if continua:
            origem, voo = anterior.alvo, min(1.5, max(0.6, dur * 0.45))
            # a câmera parte de onde a cena anterior terminou (com a deriva de zoom)
            origem = (origem[0], origem[1], origem[2] * 0.95)
        elif anterior is None:
            # 1º mapa do vídeo: vem do espaço (no gancho, mais rápido: o 1º quadro já precisa mostrar o lugar)
            if indice == 0:
                origem, voo = (alvo[0], alvo[1], min(W_MAX * 0.6, alvo[2] * 1.8)), min(1.2, max(0.6, dur * 0.4))
            else:
                origem, voo = (alvo[0], alvo[1], max(alvo[2], 0.75)), min(2.2, max(0.8, dur * 0.6))
        else:
            origem, voo = (alvo[0], alvo[1], min(W_MAX, alvo[2] * 3.0)), min(1.4, max(0.6, dur * 0.4))
        cena = CenaMapa(indice, inicio, fim, acesos, pinos, trecho, alvo, origem, voo,
                        escurecer=bool(acesos) and spec.get("escurecer", True) is not False,
                        primeira_rota=primeira_rota)
        self.cenas[indice] = cena
        self._ultima, self._ultimo_indice = cena, indice

    # ----------------------------------------------------------- câmera
    def camera(self, cena: CenaMapa, t: float) -> tuple[float, float, float]:
        tl = t - cena.inicio
        (x0, y0, w0), (x1, y1, w1) = cena.origem, cena.alvo
        if tl < cena.voo:
            u = tl / cena.voo
            u = 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2
            lw = (1 - u) * math.log(w0) + u * math.log(w1)
            dist = math.hypot(x1 - x0, y1 - y0)
            pico = dist * 1.3
            if pico > max(w0, w1):
                lw += (math.log(min(W_MAX, pico)) - (math.log(w0) + math.log(w1)) / 2) * math.sin(math.pi * u) * 0.9
            w = math.exp(lw)
            cx, cy = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
        else:
            resto = max(0.2, cena.fim - cena.inicio - cena.voo)
            w = w1 * (1 - 0.05 * ease((tl - cena.voo) / resto))
            cx, cy = x1, y1
        w = min(max(w, W_MIN * 0.9), W_MAX)
        return cx, self._limitar_cy(cy, w * self.H / self.W), w

    # ---------------------------------------------------------- preparo
    def preparar(self) -> None:
        """Baixa (em paralelo) os ladrilhos de satélite e as bandeiras que o vídeo vai usar."""
        ladrilhos: set = set()
        for cena in self.cenas.values():
            t = cena.inicio
            while t < cena.fim:
                ladrilhos |= self.sat.ladrilhos_da_vista(*self.camera(cena, t), self.W, self.H)
                t += 0.2 if t - cena.inicio < cena.voo else 0.6
        baixados = self.sat.baixar(ladrilhos)
        log.info(f"Mapa: {len(ladrilhos)} ladrilhos de satélite ({baixados} baixados agora)")
        for cena in self.cenas.values():
            for a in cena.acesos:
                if a.bandeira:
                    self._bandeira(a.regiao.iso2)
        if self.avisos:
            log.warning("Mapa: " + "; ".join(self.avisos[:5]))

    def _bandeira(self, iso2: str) -> Image.Image | None:
        if iso2 in self._bandeiras:
            return self._bandeiras[iso2]
        img = None
        if iso2:
            arq = self.cfg.cache_dir / "bandeiras" / f"{iso2}.png"
            try:
                if not arq.exists():
                    r = requests.get(URL_BANDEIRA.format(iso2=iso2), timeout=30)
                    if r.status_code == 200:
                        arq.parent.mkdir(parents=True, exist_ok=True)
                        arq.write_bytes(r.content)
                if arq.exists():
                    img = Image.open(arq).convert("RGB")
            except (OSError, requests.RequestException):
                img = None
        self._bandeiras[iso2] = img
        return img

    # -------------------------------------------------------- desenho
    def _tela(self, pts: np.ndarray, cam, k: int = 0) -> np.ndarray:
        cx, cy, w = cam
        h = w * self.H / self.W
        esc = self.W / w
        return np.column_stack([(pts[:, 0] + k - (cx - w / 2)) * esc, (pts[:, 1] - (cy - h / 2)) * esc])

    @staticmethod
    def _lista(p: np.ndarray) -> list[tuple[int, int]]:
        q = np.round(p).astype(np.int64)
        if len(q) > 2:
            manter = np.concatenate([[True], np.any(np.diff(q, axis=0) != 0, axis=1)])
            q = q[manter]
        return [tuple(v) for v in q.tolist()]

    def _voltas(self, caixa, cam) -> list[int]:
        cx, cy, w = cam
        h = w * self.H / self.W
        vx0, vx1, vy0, vy1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
        if caixa[3] < vy0 or caixa[1] > vy1:
            return []
        return [k for k in range(math.floor(vx0) - 1, math.floor(vx1) + 2)
                if caixa[2] + k >= vx0 and caixa[0] + k <= vx1]

    def _poligonos_tela(self, reg: Regiao, cam):
        for k in self._voltas(reg.caixa_total, cam):
            for externo, buracos, caixa in reg.poligonos:
                if k not in self._voltas(caixa, cam):
                    continue
                ext = self._lista(self._tela(externo, cam, k))
                if len(ext) < 3:
                    continue
                yield ext, [self._lista(self._tela(b, cam, k)) for b in buracos]

    def _texto(self, texto: str, tam: int, cor: str = "#FFFFFF") -> Image.Image:
        chave = ("t", texto, tam, cor)
        img = self._cache_txt.get(chave)
        if img is None:
            img = textfx.render_texto(texto.upper(), tam, cor, largura_max=int(self.W * 0.8))
            self._cache_txt[chave] = img
        return img

    def _balao(self, texto: str, bandeira: Image.Image | None) -> Image.Image:
        chave = ("b", texto, id(bandeira))
        img = self._cache_txt.get(chave)
        if img is not None:
            return img
        f = textfx.fonte(76)
        x0, y0, x1, y1 = f.getbbox(texto.upper())
        bw = 0
        band = None
        if bandeira is not None:
            bh = 64
            band = bandeira.resize((max(1, int(bandeira.width * bh / bandeira.height)), bh), Image.LANCZOS)
            bw = band.width + 18
        pad_x, pad_y, rabo = 34, 22, 30
        largura = x1 - x0 + 2 * pad_x + bw
        altura = y1 - y0 + 2 * pad_y
        img = Image.new("RGBA", (largura + 16, altura + rabo + 16), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([8, 8, 8 + largura, 8 + altura], radius=26, fill=(255, 255, 255, 255),
                            outline=(20, 20, 20, 255), width=5)
        meio = 8 + largura // 2
        d.polygon([(meio - 22, 8 + altura - 3), (meio + 22, 8 + altura - 3), (meio, 8 + altura + rabo)],
                  fill=(255, 255, 255, 255))
        d.line([(meio - 22, 8 + altura), (meio, 8 + altura + rabo), (meio + 22, 8 + altura)],
               fill=(20, 20, 20, 255), width=5)
        if band is not None:
            img.paste(band, (8 + pad_x, 8 + (altura - band.height) // 2))
        d.text((8 + pad_x + bw - x0, 8 + pad_y - y0), texto.upper(), font=f, fill=(15, 15, 15))
        self._cache_txt[chave] = img
        return img

    @staticmethod
    def _pop(img: Image.Image, p: float) -> Image.Image | None:
        if p <= 0:
            return None
        s = 0.3 + 0.7 * ease_out_back(min(1.0, p))
        if s >= 0.999 and p >= 1:
            return img
        return img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.BILINEAR)

    def quadro(self, indice: int, t: float) -> Image.Image:
        cena = self.cenas[indice]
        cam = self.camera(cena, t)
        tl = t - cena.inicio
        W, H = self.W, self.H
        base = self.sat.vista(*cam, W, H)
        base = ImageEnhance.Color(base).enhance(1.25)
        t_acende = cena.voo * 0.85
        if cena.escurecer:
            f = 1 - 0.30 * ease((tl - t_acende + 0.2) / 0.5)
            if f < 0.999:
                base = base.point(lambda v, f=f: int(v * f))
        base = base.convert("RGBA")

        # fronteiras discretas de todos os países à vista
        camada = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(camada)
        largura_linha = 2 if cam[2] < 0.25 else 1
        for reg in self.geo.paises.values():
            for ext, _ in self._poligonos_tela(reg, cam):
                d.line(ext + [ext[0]], fill=(255, 255, 255, 80), width=largura_linha)

        # regiões acesas (cor ou bandeira), com contorno branco
        contornos = []
        for a in cena.acesos:
            alfa = 1.0 if a.ja_visivel else ease((tl - t_acende - a.atraso) / 0.35)
            if alfa <= 0:
                continue
            polys = list(self._poligonos_tela(a.regiao, cam))
            band = self._bandeira(a.regiao.iso2) if a.bandeira else None
            if band is not None:
                mascara = Image.new("L", (W, H), 0)
                dm = ImageDraw.Draw(mascara)
                for ext, buracos in polys:
                    dm.polygon(ext, fill=int(235 * alfa))
                    for b in buracos:
                        if len(b) >= 3:
                            dm.polygon(b, fill=0)
                caixa = mascara.getbbox()
                if caixa:
                    bw, bh = caixa[2] - caixa[0], caixa[3] - caixa[1]
                    escala = max(bw / band.width, bh / band.height)
                    img_b = band.resize((max(1, int(band.width * escala)), max(1, int(band.height * escala))),
                                        Image.BILINEAR)
                    folha = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                    folha.paste(img_b, (caixa[0] - (img_b.width - bw) // 2, caixa[1] - (img_b.height - bh) // 2))
                    folha.putalpha(mascara)
                    camada.alpha_composite(folha)
            else:
                for ext, buracos in polys:
                    d.polygon(ext, fill=a.cor + (int(150 * alfa),))
                    for b in buracos:
                        if len(b) >= 3:
                            d.polygon(b, fill=(0, 0, 0, 0))
            contornos.append((polys, alfa))
        for polys, alfa in contornos:
            for ext, _ in polys:
                d.line(ext + [ext[0]], fill=(255, 255, 255, int(255 * alfa)), width=5, joint="curve")
        base.alpha_composite(camada)

        # rotas (as anteriores inteiras; a desta cena se desenha durante a fala)
        d = ImageDraw.Draw(base)
        cabeca = None
        nomes_visiveis: list[tuple[float, float, str, float]] = []
        self._ocupados: list[tuple[float, float, float, float]] = []
        for r, rota in enumerate(self.rotas):
            if not rota or r < cena.primeira_rota:
                continue
            ate = self._desenhada_ate(r, cena.indice)  # último ponto já desenhado em cenas anteriores
            pts = self._tela(np.asarray(rota), cam)
            if cena.trecho and cena.trecho[0] == r:
                _, ini, fim = cena.trecho
                desenho = max(0.4, cena.fim - cena.inicio - t_acende - 0.35)
                p = ease((tl - t_acende) / desenho)
                seg = pts[ini:fim + 1]
                comp = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(seg, axis=0).T))]) \
                    if len(seg) > 1 else np.array([0.0])
                alvo_c = comp[-1] * p
                k = int(np.searchsorted(comp, alvo_c, side="right"))
                visivel = list(pts[:ini + 1]) + list(seg[1:k])
                if 0 < k < len(seg):
                    u = (alvo_c - comp[k - 1]) / max(1e-6, comp[k] - comp[k - 1])
                    visivel.append(seg[k - 1] + (seg[k] - seg[k - 1]) * u)
                if p > 0 or ini > 0:
                    cabeca = visivel[-1]
                for j, nome in self.nomes_rota[r].items():
                    if j <= ini:
                        nomes_visiveis.append((*pts[j], nome, 2.0))
                    elif j <= fim and comp[-1] > 0:
                        quando = comp[j - ini] / comp[-1]
                        if p >= quando:
                            nomes_visiveis.append((*pts[j], nome, (p - quando) * desenho))
            elif ate >= 0:
                visivel = list(pts[:ate + 1])
                for j, nome in self.nomes_rota[r].items():
                    if j <= ate:
                        nomes_visiveis.append((*pts[j], nome, 2.0))
            else:
                continue
            if len(visivel) >= 2:
                linha = [tuple(map(float, v)) for v in visivel]
                d.line(linha, fill=(255, 255, 255), width=17, joint="curve")
                d.line(linha, fill=COR_ROTA, width=9, joint="curve")
        # um nome por lugar: sem repetir paradas com o mesmo nome nem o nome de um país aceso
        ja = {_norm(a.regiao.nome) for a in cena.acesos if a.nome}
        for x, y, nome, idade in reversed(nomes_visiveis):
            chave = _norm(nome)
            self._pino(base, x, y, (230, 57, 70), "" if chave in ja else nome, idade)
            ja.add(chave)
        if cabeca is not None:
            x, y = float(cabeca[0]), float(cabeca[1])
            r = 15 + 3 * math.sin(t * 8)
            d.ellipse([x - r - 6, y - r - 6, x + r + 6, y + r + 6], fill=(255, 255, 255))
            d.ellipse([x - r, y - r, x + r, y + r], fill=COR_ROTA)

        # alfinetes
        for x, y, nome, atraso in cena.pinos:
            px, py = self._tela(np.array([[x, y]]), cam)[0]
            self._pino(base, px, py, (230, 57, 70), nome, tl - t_acende - atraso)

        # nomes e balões das regiões acesas
        for a in cena.acesos:
            idade = 2.0 if a.ja_visivel else tl - t_acende - a.atraso - 0.15
            if idade <= 0:
                continue
            k = (self._voltas(a.regiao.caixa, cam) or [0])[0]
            lx, ly = self._tela(np.array([a.regiao.rotulo]), cam, k)[0]
            y_nome = ly
            if a.texto:
                img = self._pop(self._balao(a.texto, self._bandeira(a.regiao.iso2) if not a.bandeira else None),
                                idade / 0.3)
                if img is not None:
                    self._colocar(base, img, [(lx - img.width / 2, ly - img.height - 6),
                                              (lx - img.width / 2, ly - img.height - 90)])
                y_nome = ly + 40
            if a.nome and a.regiao.nome:
                img = self._pop(self._texto(a.regiao.nome, 58), idade / 0.3)
                if img is not None:
                    self._colocar(base, img, [(lx - img.width / 2, y_nome - img.height / 2),
                                              (lx - img.width / 2, y_nome + img.height * 0.6),
                                              (lx - img.width / 2, y_nome - img.height * 1.6)])
        return base.convert("RGB")

    def _desenhada_ate(self, r: int, indice: int) -> int:
        """Último ponto da rota r já desenhado nas cenas de mapa anteriores a `indice` (-1 = nenhum)."""
        return max((c.trecho[2] for i, c in self.cenas.items() if i < indice and c.trecho and c.trecho[0] == r),
                   default=-1)

    def _pino(self, base: Image.Image, x: float, y: float, cor, nome: str, idade: float) -> None:
        if idade <= 0:
            return
        s = 0.3 + 0.7 * ease_out_back(min(1.0, idade / 0.3))
        d = ImageDraw.Draw(base)
        r = 13 * s
        d.ellipse([x - r - 5, y - r - 5, x + r + 5, y + r + 5], fill=(255, 255, 255))
        d.ellipse([x - r, y - r, x + r, y + r], fill=cor)
        if nome:
            img = self._pop(self._texto(nome, 50, "#FFFFFF"), idade / 0.3)
            if img is not None:
                direita = (x + 26, y - img.height / 2)
                esquerda = (x - 26 - img.width, y - img.height / 2)
                lados = [direita, esquerda] if x < self.W * 0.62 else [esquerda, direita]
                lados += [(x - img.width / 2, y + 22), (x - img.width / 2, y - 22 - img.height)]
                self._colocar(base, img, lados)

    def _colocar(self, base: Image.Image, img: Image.Image, posicoes: list[tuple[float, float]]) -> None:
        """Cola o rótulo na primeira posição livre (sem cobrir outro rótulo e dentro da tela)."""
        ocupados = getattr(self, "_ocupados", [])
        margem = 8

        def livre(x: float, y: float) -> bool:
            if x < 0 or y < 0 or x + img.width > self.W or y + img.height > self.H:
                return False
            return all(x + img.width + margem < a or x > c + margem or y + img.height + margem < b or y > d + margem
                       for a, b, c, d in ocupados)

        x, y = next(((px, py) for px, py in posicoes if livre(px, py)), posicoes[0])
        colar(base, img, x, y)
        ocupados.append((x, y, x + img.width, y + img.height))
