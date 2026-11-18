"""Pesquisa de ideias virais e criação de roteiros otimizados para retenção.

- Modelo A (ranking): ideias de "Top N", título em duas linhas com palavras-chave
  e legendas curtas para cada clipe.
- Modelo B (animado): roteiro magnético em cenas (gancho → desenvolvimento →
  fechamento), cada cena já com o visual escolhido do catálogo do animador.

Com uma chave de IA (Claude, OpenAI ou Gemini) tudo é gerado sob medida. Sem
chave, o modo offline usa a biblioteca embutida abaixo.
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .animator import CAMERAS, CENARIOS, EMOCOES, OBJETOS
from .llm import LLM
from .logger import ShortsError, get_logger
from .textfx import emoji_safe

log = get_logger("pesquisa")


# =============================================================== estruturas
@dataclass
class IdeiaRanking:
    titulo: str            # com *palavras-chave* marcadas
    busca: str             # consulta para achar os clipes
    nicho: str = ""
    top: int = 5
    por_que: str = ""


@dataclass
class Cena:
    texto: str
    cenario: str = "abismo"
    objeto: str | None = None
    emocao: str = "neutro"
    camera: str = "zoom_in"
    destaque: str = ""
    personagem: bool = True


@dataclass
class Roteiro:
    titulo: str
    tema: str
    cenas: list[Cena]
    descricao: str = ""
    hashtags: list[str] = field(default_factory=list)
    fonte: str = "offline"

    @property
    def texto(self) -> str:
        return " ".join(c.texto.strip() for c in self.cenas)

    @property
    def palavras(self) -> int:
        return len(self.texto.split())

    def salvar(self, caminho: Path) -> None:
        caminho.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def carregar(caminho: Path) -> "Roteiro":
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        cenas = [Cena(**c) for c in dados.pop("cenas")]
        return Roteiro(cenas=cenas, **dados)


@dataclass
class PlanoRanking:
    titulo: str
    legendas: list[str]          # legendas[0] = clipe #1 … legendas[N-1] = clipe #N
    palavras_chave: list[str] = field(default_factory=list)
    descricao: str = ""
    hashtags: list[str] = field(default_factory=list)


# ========================================================= biblioteca offline
IDEIAS_RANKING_OFFLINE = [
    IdeiaRanking("TOP 5 *GOLS* MAIS | *IMPOSSÍVEIS* DA HISTÓRIA", "impossible football goals shorts", "futebol"),
    IdeiaRanking("ANIMAIS MAIS | *INTELIGENTES* DO *MUNDO*", "smartest animals caught on camera shorts", "animais"),
    IdeiaRanking("OS *SALVAMENTOS* MAIS | *INCRÍVEIS* JÁ FILMADOS", "incredible rescues caught on camera shorts", "humanidade"),
    IdeiaRanking("MANOBRAS DE *SKATE* QUE | *DESAFIAM* A FÍSICA", "insane skateboard tricks shorts", "esportes radicais"),
    IdeiaRanking("*FENÔMENOS* NATURAIS MAIS | *ASSUSTADORES*", "scariest natural phenomena caught on camera shorts", "natureza"),
    IdeiaRanking("AS *DEFESAS* MAIS | *ABSURDAS* DO FUTEBOL", "best goalkeeper saves ever shorts", "futebol"),
    IdeiaRanking("*CARROS* MAIS RÁPIDOS | DO *PLANETA*", "fastest cars acceleration shorts", "carros"),
    IdeiaRanking("MOMENTOS MAIS *SATISFATÓRIOS* | DA *INTERNET*", "most satisfying videos shorts", "satisfatório"),
    IdeiaRanking("*TALENTOS* QUE PARECEM | *IMPOSSÍVEIS*", "unbelievable human talent shorts", "talentos"),
    IdeiaRanking("CACHORROS MAIS | *ENGRAÇADOS* DA *SEMANA*", "funniest dogs shorts", "pets"),
    IdeiaRanking("*TEMPESTADES* MAIS | *INSANAS* JÁ GRAVADAS", "insane storms caught on camera shorts", "natureza"),
    IdeiaRanking("ENTERRADAS MAIS | *ÉPICAS* DO *BASQUETE*", "most epic dunks shorts", "basquete"),
    IdeiaRanking("*ROBÔS* QUE VÃO | *ASSUSTAR* VOCÊ", "most advanced robots shorts", "tecnologia"),
    IdeiaRanking("TRUQUES DE *MÁGICA* | *SEM EXPLICAÇÃO*", "unexplainable magic tricks shorts", "mágica"),
    IdeiaRanking("*ONDAS* GIGANTES MAIS | *ASSUSTADORAS*", "biggest waves ever surfed shorts", "surf"),
]

IDEIAS_ANIMADO_OFFLINE = [
    "Ponto Nemo: o lugar mais isolado da Terra",
    "Krakatoa: o som mais alto da história",
    "Betelgeuse: a estrela que pode já ter explodido",
    "1816: o ano sem verão",
    "Pripyat: a cidade congelada no tempo",
]

_C = Cena  # atalho para a tabela abaixo

ROTEIROS_OFFLINE: dict[str, Roteiro] = {
    "ponto nemo": Roteiro(
        titulo="O lugar mais *ISOLADO* da Terra",
        tema="Ponto Nemo",
        cenas=[
            _C("Existe um ponto no oceano onde as pessoas mais próximas de você estão no espaço.",
               "oceano", "olho", "surpreso", "zoom_in", "PONTO NEMO"),
            _C("Ele se chama Ponto Nemo, e fica no meio do Pacífico Sul.",
               "oceano", "navio", "pensativo", "pan_direita", "PACÍFICO SUL"),
            _C("A terra firme mais próxima está a quase dois mil e setecentos quilômetros de distância.",
               "oceano", "bussola", "assustado", "zoom_out", "2.700 KM"),
            _C("Já a Estação Espacial Internacional passa a uns quatrocentos quilômetros de altura.",
               "espaco", "foguete", "surpreso", "subir", "400 KM"),
            _C("Por isso, as agências espaciais usam esse lugar como um cemitério de naves.",
               "espaco", "caveira", "serio", "orbita", "CEMITÉRIO"),
            _C("Centenas de satélites e foguetes velhos foram afundados ali de propósito, incluindo a estação russa Mir.",
               "oceano", "foguete", "assustado", "descer", "MIR"),
            _C("Em 1997, hidrofones registraram ali perto um som tão forte que ganhou até nome: Bloop.",
               "abismo", "interrogacao", "assustado", "tremor", "BLOOP"),
            _C("Depois, os cientistas concluíram que era gelo se partindo na Antártida.",
               "montanha", "raio", "pensativo", "pan_esquerda", ""),
            _C("Mas pensa nisso: se você estivesse ali, ninguém no planeta estaria mais longe de você.",
               "oceano", "olho", "serio", "zoom_in", "SOZINHO"),
        ],
        descricao="O lugar do oceano onde os humanos mais próximos estão no espaço.",
        hashtags=["#curiosidades", "#pontonemo", "#oceano", "#espaço", "#shorts"],
    ),
    "krakatoa": Roteiro(
        titulo="O som mais *ALTO* da história",
        tema="Krakatoa",
        cenas=[
            _C("O som mais alto já registrado foi ouvido a quase cinco mil quilômetros de distância.",
               "vulcao", "raio", "assustado", "tremor", "4.800 KM"),
            _C("Foi em agosto de 1883, quando o vulcão Krakatoa explodiu, na Indonésia.",
               "vulcao", "alerta", "surpreso", "zoom_in", "1883"),
            _C("Na ilha Rodrigues, no meio do Oceano Índico, as pessoas acharam que eram tiros de canhão.",
               "oceano", "navio", "pensativo", "pan_direita", "CANHÕES?"),
            _C("A onda de pressão deu várias voltas ao redor do planeta e apareceu em barômetros do mundo inteiro.",
               "espaco", "planeta", "surpreso", "orbita", "VOLTAS NA TERRA"),
            _C("A explosão também gerou tsunamis gigantes que devastaram o litoral próximo.",
               "oceano", "alerta", "assustado", "tremor", "TSUNAMIS"),
            _C("As cinzas foram tão altas que o pôr do sol ficou vermelho em vários países por meses.",
               "deserto", "lua", "pensativo", "subir", "CÉU VERMELHO"),
            _C("E o mais assustador: o Krakatoa ainda não terminou.",
               "vulcao", "olho", "serio", "zoom_in", ""),
            _C("Hoje, no mesmo lugar, existe um novo vulcão ativo. O nome dele é Filho do Krakatoa.",
               "vulcao", "caveira", "assustado", "zoom_out", "FILHO DO KRAKATOA"),
        ],
        descricao="Krakatoa, 1883: uma explosão ouvida a quase 5.000 km.",
        hashtags=["#curiosidades", "#krakatoa", "#vulcão", "#história", "#shorts"],
    ),
    "betelgeuse": Roteiro(
        titulo="Essa *ESTRELA* talvez já tenha *EXPLODIDO*",
        tema="Betelgeuse",
        cenas=[
            _C("Talvez você esteja olhando para uma estrela que já não existe mais.",
               "espaco", "olho", "surpreso", "zoom_in", ""),
            _C("Ela se chama Betelgeuse, o ombro vermelho da constelação de Órion.",
               "espaco", "planeta", "pensativo", "pan_direita", "BETELGEUSE"),
            _C("Ela fica tão longe que a luz dela leva centenas de anos para chegar até nós.",
               "espaco", "relogio", "surpreso", "zoom_out", "CENTENAS DE ANOS"),
            _C("Ou seja, o brilho que você vê hoje saiu de lá antes do Brasil virar país.",
               "espaco", "interrogacao", "assustado", "orbita", ""),
            _C("Betelgeuse é uma supergigante no fim da vida, e um dia vai explodir como supernova.",
               "espaco", "raio", "assustado", "tremor", "SUPERNOVA"),
            _C("Quando isso acontecer, ela vai brilhar tanto que poderá ser vista até de dia.",
               "deserto", "lua", "surpreso", "subir", "VISÍVEL DE DIA"),
            _C("E pode ser que essa explosão já tenha acontecido, e a luz ainda esteja a caminho.",
               "espaco", "olho", "serio", "zoom_in", "A CAMINHO"),
        ],
        descricao="A estrela de Órion que pode já ter explodido.",
        hashtags=["#curiosidades", "#betelgeuse", "#astronomia", "#espaço", "#shorts"],
    ),
    "ano sem verão": Roteiro(
        titulo="O ano em que o *VERÃO* não *CHEGOU*",
        tema="1816, o ano sem verão",
        cenas=[
            _C("Em 1816, nevou no meio do verão.",
               "montanha", "alerta", "assustado", "tremor", "1816"),
            _C("Um ano antes, o vulcão Tambora, na Indonésia, teve a maior erupção da história registrada.",
               "vulcao", "raio", "surpreso", "zoom_in", "TAMBORA"),
            _C("Uma nuvem de cinzas e enxofre se espalhou pelo céu e bloqueou parte da luz do sol.",
               "vulcao", "lua", "pensativo", "subir", ""),
            _C("Na Europa e na América do Norte, as colheitas morreram e o preço da comida explodiu.",
               "floresta", "moeda", "assustado", "pan_direita", "FOME"),
            _C("Teve neve em junho nos Estados Unidos e chuva sem parar durante meses.",
               "montanha", "relogio", "assustado", "descer", "NEVE EM JUNHO"),
            _C("Presos dentro de casa por causa do tempo, um grupo de escritores fez um desafio: criar histórias de terror.",
               "cidade", "interrogacao", "pensativo", "zoom_out", ""),
            _C("Foi ali que Mary Shelley começou a escrever Frankenstein.",
               "cidade", "caveira", "surpreso", "zoom_in", "FRANKENSTEIN"),
            _C("Um vulcão do outro lado do mundo apagou o verão e ainda criou um monstro.",
               "vulcao", "olho", "serio", "orbita", ""),
        ],
        descricao="Como um vulcão apagou o verão de 1816 e inspirou Frankenstein.",
        hashtags=["#curiosidades", "#história", "#tambora", "#frankenstein", "#shorts"],
    ),
    "pripyat": Roteiro(
        titulo="A cidade *CONGELADA* no *TEMPO*",
        tema="Pripyat",
        cenas=[
            _C("Uma cidade inteira com quase cinquenta mil pessoas foi esvaziada em poucas horas.",
               "cidade", "alerta", "assustado", "zoom_in", "50 MIL PESSOAS"),
            _C("Ela se chama Pripyat, e fica ao lado da usina nuclear de Chernobyl.",
               "cidade", "raio", "pensativo", "pan_direita", "PRIPYAT"),
            _C("Em abril de 1986, um reator explodiu, e os moradores foram retirados no dia seguinte.",
               "vulcao", "alerta", "assustado", "tremor", "1986"),
            _C("Disseram que era por apenas três dias. Ninguém nunca voltou para morar lá.",
               "cidade", "relogio", "serio", "descer", "3 DIAS"),
            _C("Os brinquedos, os livros e até a roda-gigante do parque continuam no mesmo lugar.",
               "cidade", "cadeado", "pensativo", "pan_esquerda", ""),
            _C("Sem humanos, a floresta engoliu as ruas, e lobos e cavalos selvagens voltaram para a região.",
               "floresta", "olho", "surpreso", "zoom_out", "NATUREZA VOLTOU"),
            _C("Partes da zona continuam contaminadas, e devem ficar assim por séculos.",
               "abismo", "caveira", "assustado", "zoom_in", "SÉCULOS"),
        ],
        descricao="Pripyat, a cidade ao lado de Chernobyl que parou em 1986.",
        hashtags=["#curiosidades", "#chernobyl", "#pripyat", "#história", "#shorts"],
    ),
}

# Palavras do texto → visuais (usado em roteiros sem visual definido)
_MAPA_VISUAL = [
    (("oceano", "mar", "navio", "onda", "água", "pacífico", "atlântico", "ilha", "tsunami", "praia"), "oceano", "navio"),
    (("espaço", "estrela", "planeta", "galáxia", "nasa", "astronauta", "lua", "sol", "universo", "órbita"), "espaco", "planeta"),
    (("vulcão", "lava", "erupção", "fogo", "explosão", "explodiu", "reator", "calor"), "vulcao", "raio"),
    (("avião", "voo", "aeronave", "queda", "caiu", "despencou", "céu", "nuvem", "tempestade"), "abismo", "alerta"),
    (("floresta", "árvore", "selva", "animal", "lobo", "natureza", "amazônia", "fungo", "formiga", "inseto",
      "planta", "cogumelo", "esporo", "parasita", "forest", "jungle", "insect", "fungus", "ant "), "floresta", "olho"),
    (("cidade", "prédio", "rua", "casa", "pessoas", "moradores", "país"), "cidade", "cadeado"),
    (("subterrâneo", "subterrânea", "caverna", "túnel", "túneis", "mina", "catacumba", "porão", "gruta", "underground",
      "cave", "tunnel", "mine"), "caverna", "cadeado"),
    (("antiga", "antigo", "império", "romano", "romanos", "grego", "gregos", "templo", "ruína", "civilização",
      "ancient", "roman", "greek", "temple", "ruins"), "ruinas", "relogio"),
    (("deserto", "areia", "egito", "pirâmide", "faraó"), "deserto", "piramide"),
    (("neve", "gelo", "montanha", "frio", "inverno", "antártida", "everest"), "montanha", "alerta"),
    (("dinheiro", "rico", "milhões", "bilhões", "preço", "ouro", "moeda"), "cidade", "moeda"),
    (("tempo", "anos", "século", "relógio", "horas", "dias", "minutos"), "abismo", "relogio"),
    (("morte", "morreu", "mortos", "perigo", "veneno", "monstro", "terror"), "abismo", "caveira"),
    (("segredo", "mistério", "ninguém", "estranho", "inexplicável", "por que"), "abismo", "interrogacao"),
]


# ================================================================ helpers
def slug(texto: str, limite: int = 40) -> str:
    t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    t = re.sub(r"[^\w\s-]", "", t.lower()).strip()
    return re.sub(r"[\s_-]+", "-", t)[:limite].strip("-") or "video"


def _norm(texto: str) -> str:
    return unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()


def visual_por_palavras(texto: str, indice: int, padrao: tuple[str, str | None] | None = None
                        ) -> tuple[str, str | None]:
    """Cenário/objeto pelas palavras do texto. Sem palavra conhecida, usa `padrao` (ex.: o cenário da cena anterior)."""
    t = _norm(texto)
    for chaves, cenario, objeto in _MAPA_VISUAL:
        if any(_norm(k) in t for k in chaves):
            return cenario, objeto
    if padrao:
        return padrao
    return ("abismo", "interrogacao") if indice == 0 else (random.choice(list(CENARIOS)), random.choice(list(OBJETOS)))


def _validar_cena(c: dict, i: int) -> Cena:
    texto = str(c.get("texto", "")).strip()
    if not texto:
        raise ValueError("cena sem texto")
    cenario = str(c.get("cenario", "")).lower().strip()
    objeto = c.get("objeto")
    objeto = str(objeto).lower().strip() if objeto not in (None, "", "null", "nenhum") else None
    if cenario not in CENARIOS:
        cenario, auto_obj = visual_por_palavras(texto, i)
        objeto = objeto if objeto in OBJETOS else auto_obj
    if objeto is None or objeto not in OBJETOS:
        objeto = visual_por_palavras(texto, i)[1]  # cena sem objeto fica vazia: escolhe pelo texto
    emocao = str(c.get("emocao", "neutro")).lower().strip()
    camera = str(c.get("camera", "zoom_in")).lower().strip()
    return Cena(
        texto=texto,
        cenario=cenario,
        objeto=objeto,
        emocao=emocao if emocao in EMOCOES else "surpreso" if i == 0 else "neutro",
        camera=camera if camera in CAMERAS else ("tremor" if i == 0 else random.choice(CAMERAS)),
        destaque=emoji_safe(str(c.get("destaque") or ""))[:28].upper(),
        personagem=bool(c.get("personagem", True)),
    )


def roteiro_de_texto(texto: str, titulo: str = "") -> Roteiro:
    """Transforma um texto livre (seu próprio roteiro) em cenas com visuais automáticos."""
    frases = [f.strip() for f in re.split(r"(?<=[.!?…])\s+", texto.strip()) if f.strip()]
    if not frases:
        raise ShortsError("O arquivo de roteiro está vazio.")
    cenas: list[Cena] = []
    bloco: list[str] = []
    for f in frases:
        bloco.append(f)
        if len(" ".join(bloco).split()) >= 12 or len(cenas) == 0:
            cenas.append(Cena(" ".join(bloco)))
            bloco = []
    if bloco:
        cenas.append(Cena(" ".join(bloco)))
    for i, c in enumerate(cenas):
        c.cenario, c.objeto = visual_por_palavras(c.texto, i)
        c.emocao = "surpreso" if i == 0 else random.choice(["pensativo", "surpreso", "assustado", "serio"])
        c.camera = "tremor" if i == 0 else CAMERAS[i % len(CAMERAS)]
    return Roteiro(titulo=titulo or frases[0][:60], tema=titulo or frases[0][:60], cenas=cenas, fonte="texto do usuário")


# ============================================================== Pesquisador
SYSTEM_ESTRATEGISTA = (
    "Você é um estrategista de conteúdo de canais virais de YouTube Shorts e TikTok, especialista em "
    "retenção (os 2 primeiros segundos decidem tudo). Escreve em português do Brasil, com frases curtas, "
    "linguagem falada e zero enrolação. Nunca inventa fatos: só usa informações verdadeiras e verificáveis; "
    "quando algo é lenda ou hipótese, diz isso no texto."
)


class Pesquisador:
    def __init__(self, llm: LLM):
        self.llm = llm

    # --------------------------------------------------------- Modelo A
    def ideias_ranking(self, nicho: str = "", quantidade: int = 5, top: int = 5) -> list[IdeiaRanking]:
        prompt = f"""Gere {quantidade} ideias de vídeos curtos de RANKING (Top {top}) com clipes reais, no estilo dos canais de ranking que mais crescem no Shorts.
Nicho: {nicho or "variado (o que estiver viralizando: esportes, animais, natureza, talentos, tecnologia)"}.

Regras do título:
- no máximo 7 palavras, que caibam em DUAS linhas; marque a quebra de linha com " | ";
- marque 1 ou 2 palavras-chave com *asteriscos* (elas ficam coloridas para parar o scroll);
- sem emojis e sem hashtags.
Campo "busca": consulta EM INGLÊS para achar clipes curtos e muito vistos no YouTube Shorts (termine com "shorts").

Responda só com JSON: {{"ideias": [{{"titulo": "...", "busca": "...", "nicho": "...", "por_que": "por que viraliza, 1 frase"}}]}}"""
        dados = self.llm.json(prompt, SYSTEM_ESTRATEGISTA)
        ideias: list[IdeiaRanking] = []
        try:
            for item in (dados or {}).get("ideias", []):
                titulo = emoji_safe(str(item["titulo"]).replace("#", ""))
                if titulo and item.get("busca"):
                    ideias.append(IdeiaRanking(titulo, str(item["busca"]), str(item.get("nicho", nicho)), top,
                                               str(item.get("por_que", ""))))
        except (AttributeError, KeyError, TypeError) as exc:
            log.warning(f"Formato inesperado da IA ({exc}); usando ideias offline.")
        if ideias:
            return ideias[:quantidade]
        base = [i for i in IDEIAS_RANKING_OFFLINE if nicho and _norm(nicho) in _norm(i.nicho + " " + i.titulo)]
        base = base or IDEIAS_RANKING_OFFLINE[:]
        random.shuffle(base)
        return [IdeiaRanking(i.titulo, i.busca, i.nicho, top) for i in base[:quantidade]]

    def planejar_ranking(self, tema: str, clipes: list[dict], titulo: str | None = None,
                         legendas: list[str] | None = None) -> PlanoRanking:
        """`clipes` já na ordem do ranking (#1 primeiro). Gera título e legendas curtas."""
        n = len(clipes)
        if legendas and len(legendas) >= n and titulo:
            return PlanoRanking(titulo, [emoji_safe(l)[:32] for l in legendas[:n]],
                                hashtags=self._hashtags(tema, n))
        lista = "\n".join(f"#{i + 1}: {c.get('titulo') or c.get('arquivo')}" for i, c in enumerate(clipes))
        prompt = f"""Vou publicar um Short de ranking Top {n} sobre: "{tema}".
Estes são os clipes, já na posição do ranking (títulos originais, podem estar em outro idioma):
{lista}

1. "titulo": título do vídeo em português, máximo 7 palavras, em DUAS linhas (marque a quebra com " | "), com 1 ou 2 palavras-chave entre *asteriscos*. {"Use exatamente este título: " + titulo if titulo else ""}
2. "legendas": para cada clipe, uma legenda curta (2 a 4 palavras, em MAIÚSCULAS, sem emoji, sem hashtag) dizendo o que acontece de impressionante. Exatamente {n} itens, na mesma ordem.
3. "descricao": descrição de 1 frase para a publicação.
4. "hashtags": 5 hashtags.
Responda só com JSON: {{"titulo": "...", "legendas": ["..."], "descricao": "...", "hashtags": ["#..."]}}"""
        dados = self.llm.json(prompt, SYSTEM_ESTRATEGISTA) or {}
        tit = titulo or emoji_safe(str(dados.get("titulo", ""))) or self._titulo_padrao(tema, n)
        legs = legendas or [emoji_safe(str(l)).upper()[:32] for l in dados.get("legendas", []) if str(l).strip()]
        if len(legs) < n:
            legs = (legs + [self._legenda_de_titulo(c, i) for i, c in enumerate(clipes)][len(legs):])[:n]
        return PlanoRanking(
            titulo=tit,
            legendas=legs[:n],
            descricao=str(dados.get("descricao") or f"Top {n}: {tema}"),
            hashtags=[h if h.startswith("#") else f"#{h}" for h in dados.get("hashtags", [])] or self._hashtags(tema, n),
        )

    @staticmethod
    def _titulo_padrao(tema: str, n: int) -> str:
        palavras = emoji_safe(tema).split()
        if len(palavras) < 2:
            return f"TOP {n} | *{tema.upper()}*"
        return f"TOP {n} " + " ".join(palavras)

    @staticmethod
    def _legenda_de_titulo(clipe: dict, i: int) -> str:
        bruto = str(clipe.get("titulo") or clipe.get("arquivo") or f"Clipe {i + 1}")
        bruto = re.sub(r"#\w+", "", bruto)
        bruto = re.sub(r"\.(mp4|mov|mkv|webm)$", "", bruto, flags=re.I)
        bruto = re.sub(r"[_\-]+", " ", emoji_safe(bruto))
        palavras = [p for p in bruto.split() if p.lower() not in {"shorts", "short", "viral", "fyp", "tiktok"}]
        return " ".join(palavras[:4]).upper() or f"CLIPE {i + 1}"

    @staticmethod
    def _hashtags(tema: str, n: int = 5) -> list[str]:
        base = [w for w in re.findall(r"\w+", _norm(tema)) if len(w) > 3][:3]
        return ["#shorts", f"#top{n}", "#ranking"] + [f"#{w}" for w in base]

    # --------------------------------------------------------- Modelo B
    def ideias_animado(self, nicho: str = "", quantidade: int = 5) -> list[str]:
        prompt = f"""Liste {quantidade} temas para Shorts animados de curiosidades "dark" (mistério, ciência, história, espaço, natureza extrema) com alto potencial viral.
Nicho: {nicho or "curiosidades dark"}. Cada tema precisa ser um fato real e surpreendente, explicável em 40 segundos.
Responda só com JSON: {{"temas": ["...", "..."]}}"""
        dados = self.llm.json(prompt, SYSTEM_ESTRATEGISTA)
        temas = [str(t) for t in (dados or {}).get("temas", []) if str(t).strip()] if isinstance(dados, dict) else []
        return temas[:quantidade] or IDEIAS_ANIMADO_OFFLINE[:quantidade]

    def roteiro_animado(self, tema: str, duracao: int = 45) -> Roteiro:
        offline = self._roteiro_offline(tema)
        if not self.llm.disponivel:
            if offline:
                log.info(f"Modo offline: usando o roteiro embutido sobre '{offline.tema}'.")
                return offline
            raise ShortsError(
                "Sem chave de IA configurada, só os temas embutidos estão disponíveis:\n  - "
                + "\n  - ".join(IDEIAS_ANIMADO_OFFLINE)
                + "\nConfigure ANTHROPIC_API_KEY, OPENAI_API_KEY ou GEMINI_API_KEY no .env, "
                  "ou use --roteiro com o seu próprio texto."
            )
        palavras_alvo = int(duracao * 2.5)
        prompt = f"""Escreva o roteiro de um YouTube Short animado de curiosidade dark sobre: "{tema}".
Duração alvo: {duracao} segundos narrados (≈ {palavras_alvo} palavras no total, nunca mais que {palavras_alvo + 15}).

ESTRUTURA MAGNÉTICA (obrigatória):
1. GANCHO (cena 1): uma frase de no máximo 14 palavras que começa direto no fato mais chocante e abre um loop de curiosidade. Proibido "Olá", "Neste vídeo", "Hoje vamos", "Você já se perguntou".
2. DESENVOLVIMENTO (4 a 7 cenas): cada cena tem 1 ou 2 frases curtas e traz uma informação nova ou uma virada. Mantenha o loop aberto; ritmo rápido; números concretos quando houver.
3. FECHAMENTO (última cena): revelação ou virada final + frase marcante que volta ao gancho (loop) ou provoca comentário.
Só fatos verdadeiros e verificáveis. Escreva números por extenso quando forem falados de forma natural.

Para CADA cena escolha os visuais SÓ destas listas:
- cenario: {", ".join(CENARIOS)}
- objeto: {", ".join(OBJETOS)} (ou null)
- emocao (do personagem narrador): {", ".join(EMOCOES)}
- camera: {", ".join(CAMERAS)} (use "tremor" em momentos de impacto)
- destaque: até 3 palavras ou um número para piscar na tela (ex.: "400 KM"), ou "".

Responda só com JSON:
{{"titulo": "título curto com 1-2 *palavras-chave*", "descricao": "1 frase", "hashtags": ["#..."],
  "cenas": [{{"texto": "...", "cenario": "...", "objeto": "...", "emocao": "...", "camera": "...", "destaque": "..."}}]}}"""
        dados = self.llm.json(prompt, SYSTEM_ESTRATEGISTA)
        try:
            if not isinstance(dados, dict) or not dados.get("cenas"):
                raise ValueError("IA não devolveu cenas")
            cenas = [_validar_cena(c, i) for i, c in enumerate(dados["cenas"]) if isinstance(c, dict)]
            if len(cenas) < 3:
                raise ValueError("roteiro curto demais")
            rot = Roteiro(
                titulo=emoji_safe(str(dados.get("titulo") or tema)),
                tema=tema,
                cenas=cenas,
                descricao=str(dados.get("descricao", "")),
                hashtags=[str(h) if str(h).startswith("#") else f"#{h}" for h in dados.get("hashtags", [])][:6],
                fonte=self.llm.descricao,
            )
            log.info(f"Roteiro gerado por IA: {len(cenas)} cenas, {rot.palavras} palavras.")
            return rot
        except (ValueError, TypeError) as exc:
            if offline:
                log.warning(f"Roteiro da IA inválido ({exc}); usando o roteiro embutido.")
                return offline
            raise ShortsError(f"Não consegui gerar um roteiro válido para '{tema}': {exc}") from exc

    @staticmethod
    def _roteiro_offline(tema: str) -> Roteiro | None:
        t = _norm(tema or "")
        if not t.strip():
            return _copia(random.choice(list(ROTEIROS_OFFLINE.values())))
        for chave, rot in ROTEIROS_OFFLINE.items():
            if _norm(chave) in t or _norm(rot.tema) in t or any(
                    len(w) > 4 and w in t for w in _norm(rot.tema).split()):
                return _copia(rot)
        return None


def _copia(rot: Roteiro) -> Roteiro:
    d = asdict(rot)
    return Roteiro(cenas=[Cena(**c) for c in d.pop("cenas")], **d)
