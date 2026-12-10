"""Formato sobrevivência: Shorts de histórias REAIS de quem sobreviveu ao limite e de cenários extremos
("e se fosses tu?") resolvidos com a técnica certa, contados como um thriller.

Direção (o "realizador" do canal):
- gancho letal nos 0–5 s: começa no momento de maior perigo; 2 aberturas alternativas pontuadas (fala + visual);
- risco que escala com causa → efeito: ambiente → corpo (frio, sede, exaustão, pânico) → recursos → escolha sob
  pressão (clímax) → desfecho com uma lição verdadeira;
- imagem fria e cinematográfica (vídeos reais do ambiente + imagens de IA dos momentos-chave, num estilo fixo),
  câmara à mão discreta, cortes secos, neve/chuva/brasas desenhadas por cima e um carimbo de estado ("DIA 3 · -40 °C");
- som: ambiência de cada cena (vento, nevasca, mar, selva…), efeitos (gelo a estalar, respiração, coração), música de
  tensão que acelera, silêncio de meio segundo antes do impacto — sempre por baixo da voz.
Ative com AGENTE_FORMATO=sobrevivencia (perfil canais/misterio.env).
"""
from __future__ import annotations

import html
import os
import io
import json
import math
import random
import re
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from . import sound, textfx
from .agent import CAMERAS, Agente, _idioma_texto
from .animator import colar, ease
from .cinematic import CenaCine, RenderizadorCine, preparar_imagem, preparar_video
from .config import Config
from .logger import ShortsError, etapa, get_logger
from .media import UA, Candidato
from .semanal import texto_para_agente
from .qualidade import FORMULAS_GANCHO, ajustar_titulo, limpar_fala

log = get_logger("sobrevivência")
AMBIENTES = sound.AMBIENTES
SFX = sound.SFX
PLANOS = ("plano_geral", "plano_medio", "grande_plano", "pormenor", "pov")
ESTILO = ("cinematic survival film still, harsh natural light, cold desaturated color grade, visible texture of skin, "
          "frost, water and fabric, shallow depth of field, 35mm film grain, photorealistic, gritty, dramatic")
ESTILO_ILUSTRADO = ("flat 2D vector illustration, bold simple shapes, clean thick outlines, limited cold palette of deep navy, "
                    "teal and ice white with one warm orange accent, soft grain, minimalist faceless human figures, "
                    "dramatic cinematic composition, consistent animated-documentary style")
ILUSTRADO = os.getenv("SOBREV_ILUSTRADO", "false").lower() == "true"
_PROMPT_IA = ('"prompt_ia": "plano ILUSTRADO EM INGLÊS que mostra o ACONTECIMENTO da fala (não um objeto solto): '
              'tipo de plano (wide / medium / close-up / low angle / top-down / over-the-shoulder) + o protagonista como '
              '\'the survivor\' (figura simples SEM rosto, sempre o mesmo) a fazer UMA ação concreta + o cenário + a '
              'luz. Planos DIFERENTES em cenas seguidas e nunca a mesma composição duas vezes; a última cena não repete '
              'a anterior (mostra o desfecho ou a lição); sem texto, sem idades, sem descrever corpos"}]}') if ILUSTRADO else (
              '"prompt_ia": "fotograma de filme EM INGLÊS do AMBIENTE ou de um pormenor (destroços, mãos, pés, '
              'equipamento, silhueta de costas) — sem rostos, sem idades, sem descrever corpos; luz, clima, '
              'textura, composição vertical; sem texto"}]}')
VOZ = ("Narra em português de Portugal, como um documentário de sobrevivência tenso: voz grave, contida e próxima, "
       "ritmo firme e natural. Frases curtas, com micro-pausas nos pontos finais; baixa ligeiramente o tom nos momentos "
       "de perigo e nas revelações, sem teatro. Não leias estas instruções.")
_HUMANO = re.compile(r"\b(man|men|woman|women|boy|girl|person|people|survivor|climber|sailor|pilot|diver|hiker|"
                     r"he|she|his|her|him|hands?|face|body|feet|fingers|eyes|arm|legs?)\b", re.I)
# ambiente → partículas desenhadas por cima da imagem (quantidade, tipo)
CLIMA = {"nevasca": (170, "neve_forte"), "montanha": (70, "neve"), "gelo": (28, "neve"),
         "chuva": (110, "chuva"), "tempestade": (170, "chuva"), "mar_tempestade": (150, "chuva"),
         "deserto": (70, "poeira"), "fogo": (55, "brasas"), "subaquatico": (60, "particulas"),
         "caverna": (30, "particulas")}


def _carimbo_limpo(texto: str) -> str:
    """O carimbo de estado sobrevive ao filtro de emojis: '·' vira '|' (e volta a '·' no ecrã); '−' vira '-'."""
    t = str(texto or "").replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s*[·•]\s*", " | ", t).strip()


# --------------------------------------------------------------- português de Portugal
# o modelo escorrega para o português do Brasil ("ela despenca", "está caindo"): o que tem tradução segura corrige-se
# aqui; o resto ("você", "a gente") volta para reescrita como problema grave
_PTBR = {"despenca": "cai", "despencam": "caem", "despencou": "caiu", "despencaram": "caíram", "despencar": "cair",
         "despencando": "a cair", "aterrissar": "aterrar", "aterrissou": "aterrou", "aterrissa": "aterra",
         "decolar": "descolar", "decolou": "descolou", "decola": "descola", "ônibus": "autocarro", "trem": "comboio",
         "celular": "telemóvel", "celulares": "telemóveis", "geladeira": "frigorífico", "banheiro": "casa de banho",
         "caminhão": "camião", "caminhões": "camiões", "garoto": "rapaz", "garota": "rapariga", "garotos": "rapazes",
         "garotas": "raparigas", "moça": "rapariga", "equipe": "equipa", "esporte": "desporto", "registro": "registo",
         "contato": "contacto", "contatos": "contactos", "xícara": "chávena", "sorvete": "gelado",
         "sára": "saara", "sahara": "saara"}
# "está caindo" → "está a cair" ("vai caindo" também é português de Portugal: fica como está)
_AUX = (r"estou|estás|está|estamos|estão|estava|estavas|estávamos|estavam|esteve|estiveram|estará|continua|continuam|"
        r"continuou|continuava|fica|ficam|ficou|ficava|anda|andam|andava|segue|seguem|seguia")
_GERUNDIO = re.compile(rf"\b({_AUX})\s+(\w*?)(ando|endo|indo|ondo)\b", re.I)
_NAO_GERUNDIO = {"quando", "lindo", "bando", "comando", "brando", "horrendo", "estupendo", "remendo", "adendo",
                 "dividendo", "infindo"}
_BR_RESTO = re.compile(r"\b(você|vocês|a gente)\b", re.I)


def _ptpt(texto: str) -> str:
    def palavra(m: re.Match) -> str:
        novo = _PTBR.get(m.group(0).lower())
        if novo is None:
            return m.group(0)
        return novo[:1].upper() + novo[1:] if m.group(0)[:1].isupper() else novo

    def gerundio(m: re.Match) -> str:
        aux, raiz, fim = m.group(1), m.group(2), m.group(3).lower()
        if (raiz + fim).lower() in _NAO_GERUNDIO:
            return m.group(0)
        verbo = raiz + {"ando": "ar", "endo": "er", "indo": "ir", "ondo": "or"}[fim]
        verbo = {"por": "pôr"}.get(verbo.lower(), verbo)
        return f"{aux} a {verbo}"

    t = re.sub(r"\b[\wÀ-ÿ]+\b", palavra, str(texto or ""))
    return _GERUNDIO.sub(gerundio, t)


def _buscas(valor, limite: int = 3) -> str:
    """'busca_video' como 1 a 3 buscas curtas separadas por ' | ' (o banco de vídeos acha mais com termos simples)."""
    partes = valor if isinstance(valor, list) else re.split(r"\s*[|;,]\s*", str(valor or ""))
    limpas = []
    for p in partes:
        p = re.sub(r"[^A-Za-z0-9 '\-]", " ", str(p))
        p = " ".join(p.split()[:4]).strip()
        if p and p.lower() not in (x.lower() for x in limpas):
            limpas.append(p)
    return " | ".join(limpas[:limite])


# idades e corpos não entram nos prompts de IA (os modelos grátis sexualizam "girl"/"17-year-old"): fica o sobrevivente;
# crianças nunca são geradas por IA
_CRIANCA = re.compile(r"\b(child|children|kid|kids|baby|toddler|infant)\b", re.I)


_WIKI = "https://en.wikipedia.org"
_FIM_ARTIGO = re.compile(r'<h2[^>]*id="(?:References|Notes|Citations|Sources|Bibliography|Further_reading|'
                         r'External_links|See_also)"')
_VAZIAS = {"the", "and", "of", "in", "a", "de", "da", "do", "na", "no", "em", "e", "o", "a", "with", "flight"}


def _wiki_get(url: str, **kw) -> requests.Response | None:
    """GET à Wikipédia; num 429 (IP partilhado) espera o Retry-After uma vez, se for curto."""
    for tentativa in range(2):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=25, **kw)
        except requests.RequestException:
            return None
        if r.status_code != 429 or tentativa:
            return r
        try:
            espera = float(r.headers.get("retry-after") or 0)
        except ValueError:
            espera = 0
        if not 0 < espera <= 30:
            return r
        time.sleep(espera + 1)
    return None


def _wikipedia(consulta: str, limite: int = 9000) -> str:
    """Texto do artigo da Wikipédia (inglês) sobre o caso, ou '' se não houver um que lhe corresponda.
    Tenta primeiro o título exato (1 pedido); só depois a pesquisa. A API 'action' bloqueia IPs partilhados."""
    consulta = re.sub(r"\s+", " ", consulta or "").strip()
    if not consulta:
        return ""
    r = _wiki_get(f"{_WIKI}/api/rest_v1/page/html/{quote(consulta.replace(' ', '_'), safe='')}")
    if r is None or r.status_code != 200:
        if r is not None and r.status_code == 429:
            return ""
        busca = _wiki_get(f"{_WIKI}/w/rest.php/v1/search/page", params={"q": consulta, "limit": 1})
        try:
            paginas = (busca.json().get("pages") or []) if busca is not None and busca.ok else []
        except ValueError:
            paginas = []
        if not paginas:
            return ""
        r = _wiki_get(f"{_WIKI}/api/rest_v1/page/html/{quote(paginas[0]['key'], safe='')}")
        if r is None or r.status_code != 200:
            return ""
    t = _FIM_ARTIGO.split(r.text)[0]
    t = re.sub(r"<(style|script)[^>]*>.*?</\1>", " ", t, flags=re.S)
    t = re.sub(r"<sup[^>]*>.*?</sup>", "", t, flags=re.S)
    t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t))).strip()
    # o artigo tem de ser sobre o caso: pelo menos uma palavra forte da consulta logo no início
    fortes = {w for w in re.findall(r"[a-zà-ú0-9]{4,}", consulta.lower()) if w not in _VAZIAS}
    if fortes and not any(w in t[:2500].lower() for w in fortes):
        return ""
    return t[:limite]


def _cara_de_postal(previa: bytes | None) -> bool:
    """Céu azul limpo ou cores de agência de viagens: num thriller de sobrevivência é quase sempre a imagem errada
    (calibrado em quadros reais: ponte ao sol 0,93 de céu, lago turístico satur. 0,63; tempestade/chuva/selva ≈ 0)."""
    if not previa:
        return False
    try:
        im = Image.open(io.BytesIO(previa)).convert("RGB").resize((96, 96))
    except (OSError, ValueError):
        return False
    hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    topo = slice(0, 38)  # 40% de cima
    ceu = float(((h[topo] > 185) & (h[topo] < 240) & (s[topo] > 0.18) & (v[topo] > 0.5)).mean())
    return ceu > 0.35 or (float(s.mean()) > 0.5 and float(v.mean()) > 0.6)


def _prompt_seguro(prompt: str) -> str:
    t = re.sub(r"\b(\d{1,2}[- ]year[- ]old|teen\w*|adolescent)\s*", "", prompt, flags=re.I)
    t = re.sub(r"\b(young |little )?(girl|boy|woman|man)\b", "survivor", t, flags=re.I)
    t = re.sub(r"\b(dress|skirt|bikini|lingerie|swimsuit)\b", "jacket", t, flags=re.I)
    t = re.sub(r"\b(cleavage|bare skin|naked|nude|sexy|seductive)\b", "", t, flags=re.I)
    return re.sub(r"\s{2,}", " ", t).strip()


# efeitos que só fazem sentido em certos ambientes (passos na neve na selva → galho a partir)
SFX_AMBIENTES = {"passos_neve": ({"nevasca", "montanha", "gelo"}, "galho"),
                 "gelo_estalar": ({"gelo", "nevasca", "montanha", "mar", "subaquatico", "caverna"}, "rangido"),
                 "onda": ({"mar", "mar_tempestade"}, "agua")}


# ================================================================== agente
class AgenteSobrevivencia(Agente):
    FORMATO = "sobrevivencia"
    # ambiência ~12 dB abaixo da voz enquanto ela fala e mais presente nas pausas (antes ficava 17 dB abaixo: inaudível
    # num telemóvel)
    GANHO_TRILHA, DUCKING = 0.48, 0.55
    RODADAS_QA = 2  # o gancho decide tudo: duas rondas de troca de imagens
    PROBLEMAS_GRAVES = Agente.PROBLEMAS_GRAVES + ("roteiro curto demais", "português do Brasil")
    DUAS_TOMADAS = True  # 2 planos por cena: corte a cada ~2,5 s, como os Shorts que retêm
    SO_IA = ILUSTRADO  # no modo ilustrado nunca se mistura com fotos/vídeos reais (quebram o estilo)
    ESTILO_VOZ = VOZ
    PALAVRAS_POR_S = 2.6  # a voz Gemini a ~165 palavras/min
    CONSULTAS = ["sobreviveu #shorts", "survival story #shorts", "how he survived #shorts",
                 "história real sobrevivência #shorts", "o que fazer se #shorts sobrevivência",
                 "survived alone days #shorts", "trapped survival story #shorts", "lost at sea survived #shorts"]

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        lingua = _idioma_texto(cfg)
        self.system = (
            f"És o argumentista e realizador de um canal faceless de YouTube Shorts de SOBREVIVÊNCIA que cresce rápido: "
            f"histórias reais de pessoas que ficaram no limite (gelo, mar, selva, deserto, montanha, cavernas, "
            f"desastres) e cenários extremos explicados com a técnica certa. Escreves como um thriller: quem vê sente o "
            f"frio, a sede, o pânico e o peso de cada escolha. Os 5 primeiros segundos decidem tudo. Escreves em "
            f"{lingua}, com frases curtas, linguagem falada e presente narrativo. NUNCA inventas factos: nas histórias "
            f"reais usas só detalhes documentados (nomes, datas, números); nos cenários, só técnicas corretas e seguras "
            f"(Cruz Vermelha, manuais de sobrevivência, serviços de emergência). Respondes sempre em JSON.")
        self.qa_contexto = (
            "ESTILO DO CANAL (não é erro): imagens frias e escuras de sobrevivência (neve, mar, selva, deserto, noite), "
            "neve/chuva/brasas desenhadas por cima, um carimbo de estado no canto de cima (ex.: 'DIA 3 · -40 °C') e "
            "cortes secos entre cenas. Reprova imagens sem relação com a história, com texto/marca d'água, "
            "anacrónicas ou ridículas (desenho animado, pessoas sorridentes num momento de perigo).")
        if ILUSTRADO:
            self.qa_contexto = (
                "ESTILO DO CANAL (não é erro): TODAS as cenas são ilustrações planas 2D num estilo único (paleta fria "
                "azul-marinho/turquesa com um acento laranja, figuras simples sem rosto), como um documentário animado; "
                "neve/chuva desenhadas por cima e um carimbo de estado no canto de cima. Não reprovas por ser desenho. "
                "Reprova só: texto/marca d'água, cenas sem relação com a fala, anacronismos ou figuras com rostos deformados.")
        self.contexto_critica = (
            "Formato sobrevivência — sê exigente (média ≥ 8,5 só para um guião que agarraria TU até ao fim): penaliza "
            "um gancho que não começa no perigo (ou que perde tempo a apresentar), escalada sem causa → efeito, cenas "
            "que só informam sem piorar a situação, falta de sensações concretas (o que se sente, ouve, vê), números "
            "vagos, frases longas, um clímax sem uma ESCOLHA SOB PRESSÃO clara, o pormenor mais forte da história "
            "deixado de fora, uma lição de sobrevivência errada ou perigosa (isso é FACTO DUVIDOSO), português do "
            "Brasil (você, a gente, gerúndio 'está caindo', 'despenca') e cenas cujo ambiente/sfx não combinam com a "
            "fala. Qualquer menção a suicídio/automutilação, gore explícito ou crueldade com animais em pormenor é "
            "problema GRAVE (o YouTube restringe o vídeo): aponta-o em 'fatos_duvidosos' para obrigar a reescrever. "
            "Não penalizes o presente narrativo nem as frases curtas: são o estilo.")
        self._roteiro_atual: dict | None = None
        self._dossie_atual: dict = {}
        # o 1.º segundo decide tudo: imagens escolhidas e revistas pelos modelos fortes (≈ 9 chamadas por Short)
        self.llm.visao_forte = True
        self._tempos: list | None = None

        # o desempenho que orienta as ideias é só o dos vídeos deste formato (os antigos eram de curiosidades)
        def desempenho():
            com = [r for r in self.memoria.registros
                   if r.get("formato") == self.FORMATO and (r.get("stats") or {}).get("views") is not None]
            com.sort(key=lambda r: r["stats"]["views"], reverse=True)
            return com[:3], com[-3:] if len(com) > 3 else []
        self.memoria.desempenho = desempenho

    # ------------------------------------------------------------ ideias
    def _tendencias(self, nicho: str) -> list[dict]:
        vistos, itens = set(), []
        for consulta in random.sample(self.CONSULTAS, 2):
            for i in self.baixador.pesquisar_titulos(consulta, 20):
                if i["titulo"] not in vistos and (i["duracao"] or 0) <= 180:
                    vistos.add(i["titulo"])
                    itens.append(i)
        itens.sort(key=lambda i: i["views"] or 0, reverse=True)
        log.info(f"{len(itens)} Shorts de sobrevivência analisados.")
        return itens[:20]

    def _pedido_ideias(self) -> str:
        return """Gera 6 ideias de Shorts de SOBREVIVÊNCIA de 40–50 segundos. Mistura dois tipos:
1. HISTÓRIA REAL: uma pessoa real (nome, lugar, ano) que sobreviveu a algo extremo — presa no gelo, à deriva no mar,
   perdida na selva ou no deserto, soterrada, presa numa gruta, num naufrágio, num avião caído, numa avalanche.
   Tem de ser um caso documentado (livros, jornais, documentários), com números concretos (dias, graus, quilómetros,
   litros). Prefere casos menos batidos ou um ângulo pouco conhecido de um caso famoso.
2. CENÁRIO "E SE FOSSES TU": uma situação-limite concreta (cair num lago gelado, carro a afundar, perdido na serra à
   noite, sem água no deserto, apanhado por uma corrente de retorno) resolvida passo a passo com a técnica CORRETA e
   segura. O instinto errado mata; a técnica certa salva.
Cada ideia precisa de um ambiente forte e filmável (neve, mar, selva, deserto, montanha, gelo, gruta, tempestade),
de um risco que escala e de uma virada (a escolha ou o detalhe que salvou, ou que matou).
EVITA: gore, crimes, suicídio, animais a sofrer, e histórias sem fontes.
PREFERE casos cujo cenário existe em bancos de vídeo grátis (gelo, neve, montanha, deserto, selva, rio, mar à superfície, tempestade, noite, estrada, floresta). EVITA os que se passam dentro de sítios que quase nunca se filmam (interior de naufrágio, caverna submersa, cabine de avião, mina).
Responde: {"ideias": [{"tema": "...", "tipo": "historia_real | cenario", "angulo": "a escolha/virada que prende",
"gancho": "frase de abertura (máx. 12 palavras)", "ambiente": "onde se passa", "visual": "o que se vê",
"caso_en": "história real: o nome do caso EM INGLÊS como na Wikipédia (ex.: Juliane Koepcke; 1972 Andes flight
disaster); cenário: o fenómeno em inglês (ex.: rip current; cold shock response)"}]}""" + texto_para_agente(self.cfg)

    def _criterio_visual(self) -> str:
        return ("visual (ambiente filmável com vídeos reais — neve, mar, selva, deserto, montanha — e momentos-chave "
                "fáceis de ilustrar)")

    # ----------------------------------------------------------- roteiro
    def _formato_roteiro(self) -> str:
        return ('{"titulo": "título curto, sem asteriscos", '
                '"assunto_en": "assunto principal EM INGLÊS para fotos reais (ex.: 1972 Andes flight disaster)", '
                '"contexto": "lugar, ano e clima (ex.: Cordilheira dos Andes, Chile, 1972, inverno, -30 °C)", '
                '"protagonista_en": "aparência FIXA do protagonista EM INGLÊS para as imagens de IA, SEM idade nem '
                'corpo: só roupa, cabelo e equipamento (ex.: dark beard, torn red parka, climbing harness), ou vazio", '
                '"ganchos_alternativos": [{"fala": "outra abertura, máx. 12 palavras", "visual_en": "o que se vê no '
                '1.º segundo, EM INGLÊS", "busca_video": "3 buscas curtas EM INGLÊS separadas por | "}] '
                '(exatamente 2), '
                '"fontes": ["2 a 4 fontes reais (livros, jornais, instituições; sem links)"], '
                '"titulos": ["3 títulos de alta curiosidade, sem clickbait vazio, até 40 caracteres (os virais têm mediana 39), verbo forte + objeto concreto, sem hashtags, sem asteriscos"], '
                '"miniatura": {"texto": "2 a 4 palavras", "ideia": "1 ideia central com no máximo 3 elementos"}, '
                '"cenas": [{"texto": "fala da cena", '
                '"destaque": "carimbo do estado da situação, até 20 caracteres (ex.: DIA 3 · -40 °C, HORA 14, '
                '0 L DE ÁGUA, 3000 M DE QUEDA); na cena 1: 2 a 4 palavras de impacto DIFERENTES da fala, que '
                'funcionem sem som", '
                f'"ambiente": "um de: {", ".join(AMBIENTES)}", '
                f'"sfx": "um de: {", ".join(SFX)}, ou vazio", '
                '"tensao": 1-5 (perigo nesta cena; sobe até ao clímax), '
                f'"plano": "um de: {", ".join(PLANOS)}", '
                f'"camera": "uma de: {", ".join(CAMERAS)} (tremor só no pânico ou impacto)", '
                '"busca_video": "3 buscas CURTAS EM INGLÊS separadas por | , de 1 a 3 palavras cada, com coisas '
                'concretas que existem num banco de vídeos e EVOCAM a fala (ex.: airplane turbulence | lightning storm '
                '| dark clouds); nada de ações complexas", '
                '"busca_imagem": "história real: o NOME do caso, da pessoa ou do lugar EM INGLÊS para fotos de '
                'arquivo (ex.: Uruguayan Air Force Flight 571); cenário: vazio", '
                + _PROMPT_IA)

    def _regras_roteiro(self) -> str:
        return ("REGRAS DO FORMATO (obrigatórias também ao reescrever): português de PORTUGAL (tu, 'está a cair', "
                "nunca 'você', 'a gente', 'está caindo', 'despenca'); gancho de até 12 palavras que começa no perigo; "
                "escalada com causa → efeito, sensações concretas e números; o pormenor mais forte e verdadeiro da "
                "história tem de estar lá; uma escolha sob pressão como clímax (tensao 5); desfecho com 1 lição "
                "verdadeira e um pedido de comentário de uma palavra; frases curtas; cada cena com ambiente, sfx, "
                "tensao, plano e camera coerentes com a fala; busca_video = 3 buscas curtas separadas por ' | '; "
                "'ganchos_alternativos' com 2 objetos {fala, visual_en, busca_video}." + self._lembrete_dossie())

    def _lembrete_dossie(self) -> str:
        d = getattr(self, "_dossie_atual", None) or {}
        fortes = [str(x) for x in d.get("pormenores_fortes") or [] if str(x).strip()][:5]
        if not fortes and not d.get("escolha"):
            return ""
        return (f" PORMENORES FORTES DO CASO (o guião usa pelo menos 2, ditos com concretude): {'; '.join(fortes)}."
                + (f" ESCOLHA SOB PRESSÃO real: {d['escolha']}." if d.get("escolha") else "")
                + (f" NÃO afirmes (incerto): {'; '.join(map(str, d['duvidas'][:4]))}." if d.get("duvidas") else ""))

    def _dossie(self, ideia: dict) -> dict:
        """Pesquisa ANTES de escrever: os factos mais fortes e documentados do caso (ou da técnica). Separar a
        pesquisa da escrita é o que põe no guião o pormenor que toda a gente comenta, em vez de um resumo morno."""
        consulta = ideia.get("caso_en") or ideia.get("tema") or ""
        fonte = _wikipedia(consulta)
        log.info(f"📚 Pesquisa: {'Wikipédia (' + str(len(fonte)) + ' caracteres)' if fonte else 'sem artigo; só factos certos'}"
                 f" · {consulta[:60]}")
        dados = self.llm.json(f"""És o investigador de um canal de SOBREVIVÊNCIA. Antes de se escrever o guião, juntas os
factos. Caso/tema: {ideia.get('tema')}. Ângulo pedido: {ideia.get('angulo') or '(livre)'}.
{('FONTE (artigo da Wikipédia em inglês; se não for sobre este caso, ignora-a):' + chr(10) + fonte) if fonte else
 'Sem fonte externa: usa só o que sabes COM CERTEZA sobre o caso.'}

Notas secas em português de Portugal, só factos documentados (na dúvida, deixa de fora). Em cenários "e se fosses tu",
os factos são a fisiologia, os números e a técnica correta segundo manuais e serviços de emergência.
FORA dos pormenores (regras do YouTube e do canal): suicídio, tentativas de suicídio ou automutilação, gore explícito
(descrever feridas abertas, sangue a jorrar, mutilação) e crueldade com animais descrita em pormenor (comer o que
apanhou para sobreviver pode entrar, dito sem crueza).
Responde só com JSON: {{"factos": ["8 a 12 factos concretos com números (data, hora, dias, graus, metros, quilómetros,
litros, idade)"], "pormenores_fortes": ["os 3 a 5 pormenores mais chocantes ou memoráveis — os que toda a gente comenta
(o que comeu, a ferida, o objeto improvisado, o que ouviu, o que encontrou)"], "sensacoes": ["4 a 6 sensações concretas
do corpo e do ambiente (o que via, ouvia, sentia)"], "escolha": "a decisão sob pressão mais arriscada: o que fez, porquê e
o que podia ter corrido mal", "erro_comum": "o que a maioria faria e que a teria matado", "desfecho": "como acabou, com
números", "duvidas": ["o que é incerto ou tem versões diferentes"]}}""", self.system)
        self._dossie_atual = dados if isinstance(dados, dict) else {}
        if self._dossie_atual.get("pormenores_fortes"):
            log.info("   pormenores fortes: " + " · ".join(map(str, self._dossie_atual["pormenores_fortes"][:4]))[:260])
        return self._dossie_atual

    def _roteiro(self, ideia: dict, duracao: int) -> dict:
        palavras = int(duracao * self.PALAVRAS_POR_S)
        dossie = self._dossie(ideia)
        bloco_dossie = (f"""
DOSSIÊ DO CASO (factos verificados — a matéria-prima do guião):
{json.dumps(dossie, ensure_ascii=False)[:4000]}
Usa os números e as sensações do dossiê; pelo menos 2 "pormenores_fortes" têm de estar no guião (um deles cedo, até à
cena 3) e a "escolha" é o clímax. O "erro_comum" pode virar tensão, sempre colado ao protagonista (ex.: "Tudo nele grita: nada para a saída.
Seria a morte."), nunca como aviso genérico solto. Nada de "duvidas".
""" if dossie else "")
        dados = self.llm.json(f"""Escreve o guião de um YouTube Short de SOBREVIVÊNCIA sobre: {ideia['tema']}
Tipo: {ideia.get('tipo') or 'historia_real'}. Virada: {ideia.get('angulo') or 'a escolha que mudou tudo'}.
Gancho sugerido: {ideia.get('gancho') or '(cria um)'}. Ambiente: {ideia.get('ambiente') or '(define)'}.
Duração narrada: {duracao}s (≈ {palavras} palavras no total, nunca mais que {palavras + 12}). 6 a 8 cenas.
{bloco_dossie}{texto_para_agente(self.cfg)}
ESTRUTURA (thriller de sobrevivência):
1. GANCHO LETAL (cena 1, 0–5 s): até 12 palavras. Começa NO momento de maior perigo ou numa consequência brutal
   (ex.: "Três mil metros de altura. Ainda presa ao assento."). Sem apresentação nem contexto. Proibido: "Olá",
   "Hoje vamos", "Neste vídeo", "Imagina", "Já pensaste". Abre uma pergunta que só o fim responde; se o gancho
   revela que a pessoa sobreviveu, abre logo uma pergunta maior ("…e o pior ainda não tinha começado.").
2. CONTEXTO DENTRO DA AÇÃO (cena 2): quem/onde/quando em 3 a 6 palavras ("Nigéria, 2013. 4h50 da manhã.") e logo
   a CAUSA a acontecer, no presente, com uma sensação. A tensão NÃO pode descer em relação ao gancho.
3. ESCALADA (3 a 4 cenas): cada cena piora UMA coisa, com causa → efeito, nesta ordem natural:
   ambiente (frio, calor, água, escuridão, visibilidade) → corpo (hipotermia, sede, exaustão, dor, pânico) →
   recursos (o que tem, o que acaba) → mente (desistir?). Números concretos (graus, horas, dias, litros, metros).
   Cada cena acaba numa micro-tensão que obriga a ver a seguinte. Usa o pormenor mais forte e verdadeiro do caso
   (aquele que toda a gente comenta).
4. ESCOLHA SOB PRESSÃO (1 cena, tensao 5): a decisão arriscada ou o truque improvisado que muda tudo.
5. DESFECHO (última cena): o que aconteceu + UMA lição de sobrevivência verdadeira e útil, numa frase. Termina com um
   pedido de comentário de UMA palavra ligado ao tema (ex.: "Comenta GELO se aguentavas uma hora.").
RITMO: frases curtas (3 a 12 palavras na tensão); ponto final para criar pausas; presente narrativo; sensações
concretas (o que se ouve, sente, vê). Nada de adjetivos vazios (incrível, chocante, assustador, inacreditável).
LÍNGUA: português de PORTUGAL falado — "tu", "está a cair", "apanhar", "telemóvel"; nunca "você", "a gente",
gerúndio ("está caindo") nem "despencar".
Nomes em português de Portugal: Saara (nunca "Sára"), Amazónia, Himalaia, Antártida, Atlântico.
VERDADE: nada inventado. Em histórias reais, só factos documentados; em cenários, só técnicas corretas e seguras.
SEGURO PARA O YOUTUBE: nunca menciones suicídio, tentativas de suicídio ou automutilação (nem de passagem);
nada de gore, sangue, feridas abertas, larvas, podridão, ossos partidos, amputações ou ferimentos descritos ou desenhados em pormenor (se o caso real os tem, escolhe OUTRO caso), nem de crueldade com animais.
VISUAL: alterna os planos (geral → médio → grande plano → pormenor), câmara lenta e calma; "tremor" só no pânico ou
impacto. O ambiente e o sfx de cada cena combinam com a fala (ex.: gelo a estalar quando o gelo cede).
As imagens vêm de bancos de vídeos reais: "busca_video" são 3 buscas simples do que se VÊ (céu de tempestade,
chuva nas folhas, mãos na lama, rio à noite), que EVOCAM a fala sem a mostrar à letra; "prompt_ia" é o plano de
reserva, sem rostos.
"ganchos_alternativos": 2 aberturas com fórmulas diferentes ({json.dumps(FORMULAS_GANCHO, ensure_ascii=False)}).

EXEMPLO DE TOM E RITMO (outro tema — não o copies; vê como cada frase aperta mais):
1. "O gelo parte-se debaixo de ti. Tens sessenta segundos." [destaque: LAGO A 2 °C]
2. "Lago gelado, fim de tarde. A água está a dois graus. O choque tira-te o ar e obriga-te a arfar."
3. "Se arfares com a boca dentro de água, afogas-te. Cabeça fora. Boca fechada. Respira devagar." [MINUTO 1]
4. "Agora tens dez minutos de força nos braços. Depois, os dedos deixam de obedecer." [10 MIN DE FORÇA]
5. "O instinto manda trepar para a frente. Não. Vira-te para trás: aquele gelo já aguentou o teu peso." [tensao 5]
6. "Braços em cima do gelo. Pontapés de nadador. Desliza de barriga e rola. Nunca te levantes."
7. "Regra 1-10-1: um minuto para respirar, dez para sair, uma hora até desmaiares. Comenta GELO se já sabias."
(cena 1 nesse exemplo: "busca_video": "ice cracking | frozen lake | dark icy water")

Responde só com JSON: {self._formato_roteiro()}""", self.system)
        return self._escolher_gancho(self._validar_roteiro(dados))

    def _criticar_e_revisar(self, roteiro: dict, duracao: int) -> tuple[dict, float]:
        # o crítico conta 2,2 palavras/s; a voz deste formato é mais rápida (2,6/s)
        base = self.contexto_critica
        extra = self._lembrete_dossie()
        if extra:  # o editor sabe o que a pesquisa encontrou: guião sem os pormenores fortes é problema
            self.contexto_critica = (base + " Se o guião deixa de fora os pormenores fortes abaixo ou troca a escolha "
                                     "real por uma genérica, aponta-o como problema e a retenção fica ≤ 7." + extra)
        try:
            return super()._criticar_e_revisar(roteiro, int(round(duracao * self.PALAVRAS_POR_S / 2.2)))
        finally:
            self.contexto_critica = base

    def _checagens_extra(self, roteiro: dict) -> list[str]:
        achados = sorted({m.group(0).lower() for c in roteiro["cenas"] for m in _BR_RESTO.finditer(c["texto"])})
        return [f"português do Brasil ({', '.join(achados)}): usa 'tu' e o português de Portugal"] if achados else []

    def _escolher_visual(self, cena: dict, roteiro: dict, candidatos: list[Candidato], dica: str = "",
                         previas_prontas: dict | None = None) -> Candidato | None:
        # antes de gastar a visão: fora os "postais" (céu azul, cores de férias), salvo no deserto e nas fotos do caso
        # (nunca no mar, no gelo, na neve nem no deserto: lá o azul/claro é o cenário verdadeiro)
        if len(candidatos) > 2 and cena.get("ambiente") in ("selva", "floresta", "chuva", "tempestade", "caverna"):
            previas = previas_prontas or {}
            postal = {c.chave for c in candidatos if c.fonte != "wikimedia" and _cara_de_postal(previas.get(c.chave))}
            if postal and len(candidatos) - len(postal) >= 2:
                log.info(f"   {len(postal)} candidato(s) com cara de postal fora (céu azul / cores de férias)")
                candidatos = [c for c in candidatos if c.chave not in postal]
        return super()._escolher_visual(cena, roteiro, candidatos, dica, previas_prontas)

    def _regras_visuais(self) -> str:
        return ("\nEste é um Short de SOBREVIVÊNCIA (tom de thriller, frio e tenso). REJEITE também: postais turísticos "
                "(cascatas bonitas ao sol, céu azul limpo, praias de férias, voos de drone de agência de viagens), "
                "pessoas a posar ou sorridentes, animais fofos, interiores modernos, veículos militares, carros e edifícios modernos numa história antiga ou isolada, e qualquer cenário que contradiga "
                "a fala (mar quando a fala é um avião sobre a selva; neve numa história de deserto). PREFIRA: "
                "tempestade, chuva, nevoeiro, noite, escuridão, texturas de perto (lama, água, folhas, gelo, mãos, "
                "pés), câmara à altura dos olhos ou POV. Uma imagem que EVOCA a fala vale; uma bonita mas sem tensão "
                "não vale.")

    def _validar_roteiro(self, dados) -> dict:
        visuais: dict[str, dict] = {}
        if isinstance(dados, dict):
            textos = []
            for g in dados.get("ganchos_alternativos") or []:
                if isinstance(g, dict) and str(g.get("fala") or "").strip():
                    fala = limpar_fala(_ptpt(str(g["fala"])))
                    textos.append(fala)
                    visuais[fala] = {"prompt_ia": str(g.get("visual_en") or "").strip()[:500],
                                     "busca_video": _buscas(g.get("busca_video"))}
                elif isinstance(g, str) and g.strip():
                    textos.append(_ptpt(g))
            cenas_brutas = [c for c in dados.get("cenas") or [] if isinstance(c, dict)]
            for c in cenas_brutas:
                c["destaque"] = _carimbo_limpo(c.get("destaque"))
                c["texto"] = _ptpt(str(c.get("texto") or ""))
            dados = dict(dados, ganchos_alternativos=textos, cenas=cenas_brutas,
                         titulo=_ptpt(str(dados.get("titulo") or "")) or None)
        roteiro = super()._validar_roteiro(dados)
        brutas = [c for c in dados["cenas"] if str(c.get("texto", "")).strip()]
        anterior = "vento"
        for i, (c, b) in enumerate(zip(roteiro["cenas"], brutas)):
            c["busca_video"] = _buscas(b.get("busca_video")) or c["busca_video"]
            amb = str(b.get("ambiente") or "").strip().lower()
            c["ambiente"] = amb if amb in AMBIENTES else anterior
            anterior = c["ambiente"]
            sfx = str(b.get("sfx") or "").strip().lower()
            sfx = sfx if sfx in SFX else ""
            if sfx in SFX_AMBIENTES and c["ambiente"] not in SFX_AMBIENTES[sfx][0]:
                sfx = SFX_AMBIENTES[sfx][1]  # passos na neve numa selva viram um galho a partir
            c["sfx"] = sfx
            try:
                c["tensao"] = min(5, max(1, int(float(b.get("tensao") or 0))))
            except (TypeError, ValueError):
                c["tensao"] = 2
            plano = str(b.get("plano") or "").strip().lower()
            c["plano"] = plano if plano in PLANOS else PLANOS[i % len(PLANOS)]
            if c["tensao"] >= 5 and c["camera"] not in ("tremor", "zoom_in"):
                c["camera"] = "tremor"
        if roteiro["cenas"] and not roteiro["cenas"][0].get("tensao"):
            roteiro["cenas"][0]["tensao"] = 4
        roteiro["ganchos_visuais"] = visuais
        roteiro["protagonista_en"] = _prompt_seguro(str((dados or {}).get("protagonista_en") or "").strip()[:220])
        roteiro["titulos"] = [ajustar_titulo(_ptpt(str(t))) for t in (dados or {}).get("titulos") or []
                              if str(t).strip()][:3]
        mini = (dados or {}).get("miniatura")
        roteiro["miniatura"] = mini if isinstance(mini, dict) else {}
        roteiro["estilo_visual"] = self.cfg.visual_estilo or (ESTILO_ILUSTRADO if ILUSTRADO else ESTILO)
        roteiro["titulo"] = roteiro["titulo"].replace("*", "")
        return roteiro

    def _escolher_gancho(self, roteiro: dict) -> dict:
        antes = roteiro["cenas"][0]["texto"]
        roteiro = super()._escolher_gancho(roteiro)
        novo = roteiro["cenas"][0]["texto"]
        visual = (roteiro.get("ganchos_visuais") or {}).get(novo)
        if novo != antes and visual:  # a abertura escolhida traz o seu próprio primeiro plano
            if visual.get("prompt_ia"):
                roteiro["cenas"][0]["prompt_ia"] = visual["prompt_ia"]
            if visual.get("busca_video"):
                roteiro["cenas"][0]["busca_video"] = visual["busca_video"]
        return roteiro

    # ------------------------------------------------------------- mídia
    def _imagem_ia(self, cena: dict, roteiro: dict, dica: str = "") -> Candidato | None:
        """Imagem de IA no estilo fixo do canal, com o protagonista sempre igual (consistência entre cenas).
        Plano de reserva: sem crianças nunca; com pessoas só num modelo forte (o grátis inventa retratos de pose)."""
        pedido = _prompt_seguro(cena["prompt_ia"])
        if _CRIANCA.search(pedido):
            return None
        humano = bool(_HUMANO.search(pedido))
        if humano and not ILUSTRADO and not (self.fontes.tem_cloudflare or self.fontes.tem_higgsfield):
            log.info("   sem IA forte para pessoas: a cena fica com a imagem da vizinha")
            return None
        prot = roteiro.get("protagonista_en") or ""
        pessoa = (f". The survivor wears: {prot}" if prot and (humano or ILUSTRADO and "survivor" in pedido.lower())
                  else "")
        base = (f"{pedido}{pessoa}. {roteiro.get('estilo_visual') or ESTILO}. Fully clothed, no nudity. Vertical 9:16 "
                f"frame, subject in the center third, no text, no letters, no watermark, no logo")
        generico = (f"The survivor ({prot or 'a lone figure'}) in a dramatic cold environment, wide shot. "
                    f"{roteiro.get('estilo_visual') or ESTILO}. Vertical 9:16 frame, no text, no letters, no watermark")
        for tentativa in range(3 if ILUSTRADO else 2):
            cand = self.fontes.gerar_ia(generico if tentativa == 2 else
                                        base if tentativa == 0 else base + ", different angle, clearer subject")
            if cand is None:
                return None
            # ilustração: o estilo fixo já garante a coerência; a revisão de "foto real" reprovava-as todas
            if ILUSTRADO or not self.llm.tem_visao or self._escolher_visual(cena, roteiro, [cand], dica):
                return cand
            log.info("   imagem de IA reprovada pela revisão visual; a gerar outra")
        return None

    def _tempos_cenas(self, cenas: list[dict], palavras, total: float) -> list[tuple[float, float]]:
        self._palavras = list(palavras or [])  # o _preparar corta cada cena em 2 planos no fim de uma frase
        return Agente._tempos_cenas(cenas, palavras, total)

    @staticmethod
    def _ponto_de_corte(palavras, ini: float, fim: float) -> float | None:
        """Onde cortar uma cena em 2 planos: no início da frase (ou pedaço de frase) mais perto do meio,
        deixando pelo menos 1,4 s de cada lado."""
        meio = (ini + fim) / 2
        melhor = None
        for a, b in zip(palavras, palavras[1:]):
            corte = b.inicio - 0.06
            if not (ini + 1.4 <= corte <= fim - 1.4):
                continue
            fim_palavra = a.texto.strip()[-1:]
            custo = abs(corte - meio) + (0.0 if fim_palavra in ".!?…" and fim_palavra else
                                          0.5 if fim_palavra in ",;:" and fim_palavra else 1.2)
            if melhor is None or custo < melhor[0]:
                melhor = (custo, corte)
        return melhor[1] if melhor else None

    def _preparar_midia(self, cand: Candidato, duracao: float, destino: Path, trabalho: Path) -> Path:
        arquivo = self.fontes.baixar(cand)
        if cand.tipo == "video":
            return preparar_video(self.cfg, arquivo, duracao + 0.5, destino.with_suffix(".mp4"),
                                  inicio=1.0 if cand.duracao > duracao + 3 else 0.0)
        with Image.open(arquivo) as im:
            pequena = min(im.size) < 600
            if pequena and cand.fonte != "ia":
                raise ShortsError("imagem pequena demais")
            if pequena:  # IA grátis devolve ~580 px: amplia com nitidez antes de preparar
                escala = 1100 / min(im.size)
                im2 = im.convert("RGB").resize((int(im.width * escala), int(im.height * escala)), Image.LANCZOS)
                im2 = im2.filter(ImageFilter.UnsharpMask(radius=2, percent=70, threshold=2))
                arquivo = trabalho / f"ia_{destino.stem}.jpg"
                im2.save(arquivo, quality=95)
        return preparar_imagem(self.cfg, arquivo, destino.with_suffix(".jpg"))

    def _preparar(self, roteiro: dict, escolhidos: list, tempos: list[tuple[float, float]], pasta: Path):
        """Como o do agente base, mas nunca cai para a animação em papel (fora do estilo), aceita as imagens de IA
        pequenas (ampliadas e afinadas) e divide as cenas longas em 2 planos (corte seco no início de uma frase):
        um Short de tensão não fica 5 s parado no mesmo plano."""
        trabalho = pasta / "midia"
        trabalho.mkdir(exist_ok=True)
        if sum(1 for e in escolhidos if e) < max(2, round(len(escolhidos) * 0.4)):
            return [], [], False
        final = list(escolhidos)
        for i in range(len(final)):
            if final[i] is None:
                final[i] = next((escolhidos[j] for j in sorted(range(len(escolhidos)), key=lambda j: abs(j - i))
                                 if escolhidos[j] is not None), None)
        primeiras = {c.chave for c in escolhidos if c}
        segundas = getattr(self, "_segundas", {})
        palavras = getattr(self, "_palavras", [])
        planos: list[CenaCine] = []
        creditos: list[str] = []
        usou_ia = False

        def creditar(cand: Candidato) -> None:
            credito = cand.credito + (f" — {cand.pagina}" if cand.pagina else "")
            if cand.credito and credito not in creditos:
                creditos.append(credito)

        for i, (cena, cand, (ini, fim)) in enumerate(zip(roteiro["cenas"], final, tempos)):
            camera = cena["camera"] if escolhidos[i] is not None else CAMERAS[(i + 3) % len(CAMERAS)]
            try:
                preparado = self._preparar_midia(cand, fim - ini, trabalho / f"cena_{i:02d}", trabalho)
            except Exception as exc:  # noqa: BLE001
                log.warning(f"   cena {i + 1}: falha ao preparar mídia ({exc}); reaproveitando a anterior")
                if not planos:  # o gancho não pode ficar sem imagem: tenta as imagens das outras cenas
                    preparado = None
                    for alt in [e for e in escolhidos if e and e.chave != cand.chave]:
                        try:
                            preparado = self._preparar_midia(alt, fim - ini, trabalho / f"cena_{i:02d}", trabalho)
                            cand = alt
                            break
                        except Exception as exc2:  # noqa: BLE001
                            log.debug(f"   alternativa para o gancho falhou ({exc2})")
                    if preparado is None:
                        return [], [], False
                    log.info("   gancho: usada outra imagem (a escolhida não descarregou)")
                    usou_ia = usou_ia or cand.fonte == "ia"
                    creditar(cand)
                    planos.append(CenaCine(len(planos), ini, fim, cand.tipo, preparado, camera, cena["destaque"],
                                           cand.credito, cena=i))
                    continue
                anterior = planos[-1]
                planos.append(CenaCine(len(planos), ini, fim, anterior.tipo, anterior.arquivo,
                                       CAMERAS[(i + 3) % len(CAMERAS)], cena["destaque"], anterior.credito, cena=i))
                continue
            usou_ia = usou_ia or cand.fonte == "ia"
            creditar(cand)
            segunda = segundas.get(cena["texto"]) if escolhidos[i] is not None else None
            corte = (self._ponto_de_corte(palavras, ini, fim)
                     if segunda and segunda.chave not in primeiras and fim - ini >= 3.4 else None)
            if corte is not None:
                try:
                    prep2 = self._preparar_midia(segunda, fim - corte, trabalho / f"cena_{i:02d}b", trabalho)
                except Exception as exc:  # noqa: BLE001 - sem 2.º plano, a cena fica inteira no 1.º
                    log.debug(f"cena {i + 1}: 2.º plano falhou ({exc})")
                    corte = None
            if corte is None and ILUSTRADO and cand.tipo != "video" and fim - ini >= 3.4:
                # ilustração: 2.º plano = grande plano (recorte central ampliado) da mesma imagem, corte seco
                corte2 = self._ponto_de_corte(palavras, ini, fim)
                if corte2 is not None:
                    try:
                        with Image.open(preparado) as im:
                            w, h = im.size
                            cw, ch = int(w * 0.62), int(h * 0.62)
                            x0, y0 = (w - cw) // 2, int(h * 0.12)
                            zoom = im.convert("RGB").crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.LANCZOS)
                            prep2 = trabalho / f"cena_{i:02d}b.jpg"
                            zoom.save(prep2, quality=95)
                        cam2 = {"zoom_in": "zoom_out", "zoom_out": "zoom_in"}.get(camera, "zoom_in")
                        planos.append(CenaCine(len(planos), ini, corte2, cand.tipo, preparado, camera,
                                               cena["destaque"], cand.credito, cena=i))
                        planos.append(CenaCine(len(planos), corte2, fim, cand.tipo, prep2, cam2,
                                               cena["destaque"], cand.credito, cena=i))
                        continue
                    except Exception as exc:  # noqa: BLE001
                        log.debug(f"cena {i + 1}: grande plano falhou ({exc})")
            if corte is None:
                planos.append(CenaCine(len(planos), ini, fim, cand.tipo, preparado, camera, cena["destaque"],
                                       cand.credito, cena=i))
                continue
            # 2.º plano: outro enquadramento e outro movimento (nunca o mesmo zoom duas vezes seguidas)
            cam2 = {"zoom_in": "zoom_out", "zoom_out": "zoom_in", "tremor": "tremor"}.get(camera, "zoom_in")
            planos.append(CenaCine(len(planos), ini, corte, cand.tipo, preparado, camera, cena["destaque"],
                                   cand.credito, cena=i))
            planos.append(CenaCine(len(planos), corte, fim, segunda.tipo, prep2, cam2, cena["destaque"],
                                   segunda.credito, cena=i))
            primeiras.add(segunda.chave)
            usou_ia = usou_ia or segunda.fonte == "ia"
            creditar(segunda)
        if len(planos) > len(roteiro["cenas"]):
            log.info(f"   {len(planos)} planos para {len(roteiro['cenas'])} cenas (cortes no início das frases)")
        return planos, creditos, usou_ia

    # -------------------------------------------------------------- som
    @staticmethod
    def _indice_climax(roteiro: dict) -> int | None:
        cenas = roteiro["cenas"]
        if len(cenas) < 4:
            return None
        i = max(range(1, len(cenas) - 1), key=lambda k: (cenas[k].get("tensao", 0), k))
        return i if cenas[i].get("tensao", 0) >= 4 else None

    def _efeitos(self, roteiro: dict, tempos: list[tuple[float, float]]) -> list:
        self._roteiro_atual, self._tempos = roteiro, tempos  # a trilha (chamada a seguir) segue as mesmas cenas
        efeitos = [(0.0, sound.impacto(), 0.42)]  # o gancho entra com peso
        for i, (c, (ini, fim)) in enumerate(zip(roteiro["cenas"], tempos)):
            nome = c.get("sfx") or ""
            if not nome:
                continue
            if nome in ("respiracao", "ofegante", "coracao", "passos_neve"):  # camadas que acompanham a cena
                clip = sound.efeito(nome, seed=i + 3, duracao=min(max(1.0, fim - ini), 8.0))
                efeitos.append((ini + 0.05, clip, 0.30 if nome == "coracao" else 0.16))
            else:
                clip = sound.efeito(nome, seed=i + 3)
                if clip is not None:
                    efeitos.append((max(0.0, ini - 0.04), clip, 0.34))
        climax = self._indice_climax(roteiro)
        if climax is not None:  # riser discreto → 0,45 s de silêncio → impacto
            ini = tempos[climax][0]
            efeitos.append((max(0.0, ini - 0.45 - 2.2), sound.riser(2.2), 0.24))
            efeitos.append((ini, sound.impacto(), 0.6))
            efeitos.append((ini + 0.15, sound.zumbido(2.0), 0.05))
        return efeitos

    def _trilha(self, total: float, seed: int):
        roteiro, tempos = self._roteiro_atual, self._tempos
        if not roteiro or not tempos:
            return sound.trilha_dark(total, seed=seed)
        cenas = roteiro["cenas"]
        ci = self._indice_climax(roteiro)
        climax = tempos[ci][0] if ci is not None else None
        musica = sound.trilha_sobrevivencia(total, [(a, b, c.get("tensao", 2)) for c, (a, b) in zip(cenas, tempos)],
                                            climax, seed=seed % 1000)
        n = len(musica)
        amb = np.zeros_like(musica)
        camas: dict[str, np.ndarray] = {}
        for c, (a, b) in zip(cenas, tempos):
            tipo = c.get("ambiente") or "vento"
            if tipo not in camas:
                camas[tipo] = sound.ambiencia(tipo, total + 1.0, seed=sum(map(ord, tipo)) + seed % 97)
            i0, i1 = max(0, int((a - 0.2) * sound.SR)), min(n, int((b + 0.2) * sound.SR))
            trecho = camas[tipo][i0:i1].copy()
            rampa = min(int(0.4 * sound.SR), len(trecho) // 2)
            if rampa:
                trecho[:rampa] *= np.linspace(0, 1, rampa)[:, None]
                trecho[-rampa:] *= np.linspace(1, 0, rampa)[:, None]
            amb[i0:i0 + len(trecho)] += trecho
        if climax and 0.6 < climax < total:  # o silêncio antes do impacto também cala o vento
            a, b = int((climax - 0.45) * sound.SR), int(climax * sound.SR)
            amb[max(0, a):b] *= 0.12
        # vento, mar e nevasca têm quase tudo abaixo de 150 Hz, que o telemóvel não toca: corta parte do sub para a
        # normalização deixar subir o que se ouve (o sopro, o assobio, a rebentação)
        for canal in range(amb.shape[1]):
            amb[:, canal] -= 0.6 * sound._banda(amb[:, canal], 1.0, 110.0)
        mix = musica * 0.55 + amb * 0.9
        return (mix / (float(np.max(np.abs(mix))) or 1.0) * 0.9).astype(np.float32)

    # ------------------------------------------------------------ render
    def _renderizar(self, cenas_cine, roteiro, narr, mix_wav: Path, total: float, video: Path, capa: Path) -> None:
        from .render import gravar
        if not cenas_cine:
            raise ShortsError("Pouca mídia boa para este Short de sobrevivência; nova tentativa mais tarde.")
        ci = self._indice_climax(roteiro)
        climax = next((p.inicio for p in cenas_cine if (p.cena if p.cena >= 0 else p.indice) == ci), None)
        with etapa(log, f"Renderizando {int(total * self.cfg.fps)} quadros"):
            r = RenderizadorSobrev(self.cfg, cenas_cine, narr.palavras, total, roteiro["cenas"], climax)
            try:
                if capa:
                    r.quadro(min(0.6, total * 0.05)).save(capa, quality=92)
                gravar(self.cfg, r, total, mix_wav, video)
            finally:
                r.fechar()

    # ------------------------------------------------------------ pacote
    @staticmethod
    def _nota_titulo(t: str) -> float:
        t = t.replace("*", "").strip()
        n = len(t)
        nota = 0.0
        if re.search(r"\d", t):
            nota += 2.0
        if re.search(r"\b(sobreviv\w*|pres[oa]s?|sozinh\w*|dias|horas|gelo|mar|deserto|selva|montanha|queda|naufr\w*|"
                     r"deriva|avalanche|gruta|caverna|tempestade|°C)", t, re.I):
            nota += 1.5
        if "?" in t:
            nota += 0.6
        nota += 2.5 if 22 <= n <= 42 else 1.2 if n <= 58 else 0.3 if n <= 70 else -1.0
        if sum(1 for w in t.split() if len(w) > 2 and w.isupper()) > 2:
            nota -= 1.0
        if re.search(r"incr[ií]vel|chocante|inacredit|n[ãa]o vai(s)? acreditar|insano", t, re.I):
            nota -= 1.5
        return nota

    def _metadados(self, roteiro: dict, creditos: list[str]) -> dict:
        meta = super()._metadados(roteiro, creditos)
        candidatos = [meta["titulo"]] + list(roteiro.get("titulos") or [])
        melhor = max(candidatos, key=self._nota_titulo)
        meta["titulo"] = ajustar_titulo(melhor, 70)
        if melhor != candidatos[0]:
            log.info(f"🏷️  Título escolhido entre {len(candidatos)}: {meta['titulo']}")
        return meta


# ============================================================= renderização
def _grade_sobrevivencia(r: float, g: float, b: float) -> tuple[float, float, float]:
    """Grade de filme de sobrevivência: cor bem dessaturada, céus estourados contidos, curva em S, sombras azul-petróleo
    e pretos de filme. Um plano de postal (cascata ao sol, céu azul) fica frio e áspero como o resto do vídeo."""
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    saida = []
    for v in (r, g, b):
        v = (lum + (v - lum) * 0.55) * 0.92
        if v > 0.6:
            v = 0.6 + (v - 0.6) * 0.55
        v = min(1.0, max(0.0, v + 0.22 * v * (1 - v) * (v - 0.5) * 4))
        saida.append(v)
    sombras = (1 - lum) ** 2
    saida[0] -= 0.045 * sombras + 0.02 * lum
    saida[1] += 0.008 * sombras
    saida[2] += 0.05 * sombras
    return tuple(0.025 + min(1.0, max(0.0, v)) * 0.95 for v in saida)


def _lut_sobrevivencia() -> ImageFilter.Color3DLUT:
    return ImageFilter.Color3DLUT.generate(33, _grade_sobrevivencia)


class RenderizadorSobrev(RenderizadorCine):
    Y_LEGENDA = 0.63  # legenda abaixo do centro: o sujeito da imagem fica livre

    def __init__(self, cfg: Config, cenas: list[CenaCine], palavras, duracao: float, info: list[dict],
                 climax: float | None):
        super().__init__(cfg, cenas, palavras, duracao, cor_destaque="#FFD23F")
        self._lut = _lut_sobrevivencia()
        self.info = info
        self.climax = climax
        self._cache_carimbo: dict = {}
        rng = random.Random(17)
        self._gotas = [(rng.random(), rng.random(), rng.uniform(0.35, 1.0), rng.random()) for _ in range(180)]
        # uma cena do roteiro pode ter 2 planos: o carimbo, o relâmpago e o texto do gancho seguem a CENA
        self._limites: dict[int, tuple[float, float]] = {}
        for p in cenas:
            n = self._n(p)
            a, b = self._limites.get(n, (p.inicio, p.fim))
            self._limites[n] = (min(a, p.inicio), max(b, p.fim))

    @staticmethod
    def _n(plano) -> int:
        return plano.cena if getattr(plano, "cena", -1) >= 0 else plano.indice

    def _com_transicao(self, anterior, cena) -> bool:
        return False  # cortes secos: as transições vistosas distraem da tensão

    def _info(self, cena) -> dict:
        n = self._n(cena)
        return self.info[n] if n < len(self.info) else {}

    def _caixa(self, cena, t: float, largura: int, altura: int):
        """Câmara à mão discreta (mais nervosa quanto maior o perigo), por cima do movimento da cena."""
        x0, y0, x1, y1 = super()._caixa(cena, t, largura, altura)
        amp = 2.5 + 2.0 * self._info(cena).get("tensao", 2)
        dx = amp * (math.sin(t * 1.7 + cena.indice) + 0.5 * math.sin(t * 3.3 + 1.3))
        dy = amp * (math.sin(t * 1.3 + 2 * cena.indice) + 0.5 * math.sin(t * 2.9 + 0.4))
        vw, vh = x1 - x0, y1 - y0
        cx = min(max((x0 + x1) / 2 + dx, vw / 2), largura - vw / 2)
        cy = min(max((y0 + y1) / 2 + dy, vh / 2), altura - vh / 2)
        return cx - vw / 2, cy - vh / 2, cx + vw / 2, cy + vh / 2

    def _quadro_cena(self, cena, t: float, indice_quadro: int) -> Image.Image:
        fonte = self._fonte(cena, t - cena.inicio)
        caixa = self._caixa(cena, t, fonte.width, fonte.height)
        quadro = fonte.resize((self.W, self.H), Image.BILINEAR, box=caixa)
        quadro = quadro.convert("RGB").filter(self._lut)  # a mesma cor fria para o vídeo inteiro
        info = self._info(cena)
        self._clima(quadro, info.get("ambiente", ""), t)
        tl = t - self._limites.get(self._n(cena), (cena.inicio, cena.fim))[0]
        if info.get("sfx") == "trovao" and (0.04 < tl < 0.12 or 0.2 < tl < 0.26):
            quadro = ImageEnhance.Brightness(quadro).enhance(1.75)  # relâmpago com o trovão
        if self.climax is not None:  # mergulho no escuro antes do impacto (o "silêncio" visual)
            falta = self.climax - t
            if 0 <= falta < 0.42:
                quadro = ImageEnhance.Brightness(quadro).enhance(max(0.08, falta / 0.42))
            elif -0.07 < falta < 0:
                quadro = ImageEnhance.Brightness(quadro).enhance(1.35)  # o impacto "acende" a imagem
        return quadro

    def _clima(self, quadro: Image.Image, ambiente: str, t: float) -> None:
        quantos, tipo = CLIMA.get(ambiente, (0, ""))
        if not quantos:
            return
        d = ImageDraw.Draw(quadro, "RGBA")
        W, H = self.W, self.H
        for i, (a, b, v, fase) in enumerate(self._gotas[:quantos]):
            if tipo in ("neve", "neve_forte"):
                forte = tipo == "neve_forte"
                y = (b * H + t * (260 + 520 * v) * (1.8 if forte else 1.0)) % H
                x = (a * W + t * (380 if forte else 60) * v + 30 * math.sin(t * 1.4 + fase * 6)) % W
                r = 1.5 + 4.5 * v
                alpha = int(110 + 120 * v)
                if forte and v > 0.6:  # flocos rápidos e perto da câmara deixam rasto
                    d.line([x, y, x - 22 * v, y - 14 * v], fill=(236, 241, 248, alpha), width=max(2, int(r)))
                else:
                    d.ellipse([x - r, y - r, x + r, y + r], fill=(236, 241, 248, alpha))
            elif tipo == "chuva":
                y = (b * H + t * 2300 * (0.7 + 0.3 * v)) % H
                x = (a * W + t * 320 * v) % W
                comp = 50 + 60 * v
                d.line([x, y, x + comp * 0.16, y + comp], fill=(205, 214, 228, int(55 + 70 * v)), width=2)
            elif tipo == "poeira":
                x = (a * W + t * 240 * v) % W
                y = (b * H + 14 * math.sin(t * 2.2 + fase * 6)) % H
                d.line([x, y, x + 9 * v, y], fill=(214, 186, 150, int(90 * v)), width=2)
            elif tipo == "brasas":
                y = (b * H - t * 150 * v) % H
                x = (a * W + 35 * math.sin(t * 1.8 + fase * 6)) % W
                r = 1.5 + 3 * v
                d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 150, 60, int(150 + 90 * v)))
            else:  # partículas em suspensão (água, gruta)
                y = (b * H - t * 30 * v) % H
                x = (a * W + 18 * math.sin(t * 0.7 + fase * 6)) % W
                r = 1.2 + 2.2 * v
                d.ellipse([x - r, y - r, x + r, y + r], fill=(220, 232, 240, int(70 * v)))

    def _carimbo(self, texto: str, k: int) -> Image.Image:
        chave = (texto, k)
        img = self._cache_carimbo.get(chave)
        if img is None:
            f = textfx.fonte(56)
            parcial = texto[:k]
            x0, y0, x1, y1 = f.getbbox(texto)  # tamanho fixo (o texto completo): a caixa não "cresce"
            pad_x, pad_y, barra = 26, 16, 10
            w, h = x1 - x0 + 2 * pad_x + barra, y1 - y0 + 2 * pad_y
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            d.rectangle([0, 0, w, h], fill=(8, 10, 14, 170))
            d.rectangle([0, 0, barra - 1, h], fill=(229, 50, 45, 255))
            d.text((barra + pad_x - x0, pad_y - y0), parcial, font=f, fill=(244, 244, 240))
            if len(self._cache_carimbo) > 300:
                self._cache_carimbo.clear()
            self._cache_carimbo[chave] = img
        return img

    def _destaque(self, quadro: Image.Image, cena, t: float) -> None:
        n = self._n(cena)
        inicio, fim = self._limites.get(n, (cena.inicio, cena.fim))
        if n == 0:  # gancho: texto grande desde o 1.º quadro (funciona sem som), igual nos 2 planos
            texto = cena.destaque.replace(" | ", " ").replace("|", " ")
            return super()._destaque(quadro, replace(cena, indice=0, inicio=inicio, fim=fim, destaque=texto), t)
        if not cena.destaque:
            return
        texto = cena.destaque.replace("|", "·")
        tl = t - inicio - 0.15
        if tl < 0:
            return
        k = max(1, int(len(texto) * min(1.0, tl / 0.45)))  # máquina de escrever (uma vez por cena)
        img = self._carimbo(texto, k)
        entra = ease(min(1.0, tl / 0.25))
        restante = fim - t
        if restante < 0.15:
            img = img.copy()
            img.putalpha(img.getchannel("A").point(lambda a: int(a * max(0.0, restante / 0.15))))
        colar(quadro, img, 48 - 30 * (1 - entra), self.H * 0.115)
