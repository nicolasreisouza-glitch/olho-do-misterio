"""Formato explicativo: Shorts que ENSINAM, respondendo perguntas que todo mundo já fez
("dá pra ir a pé do Brasil à África do Sul?", "o que realmente matou os dinossauros?",
"como cada país escreve kkkk?", "o esconderijo perfeito, peça por peça").

O fluxo é o do agente do Olho do Mistério (pesquisa → ideias → roteiro → autocrítica → voz → visual →
revisão → publicação), mas cada cena escolhe o visual que melhor explica a fala:
- "mapa": mapa de satélite animado (países acesos, rotas, alfinetes, balões) — modules/mapas.py;
- "ilustracao": ilustração de IA num estilo 3D fixo do canal, com etiquetas apontando as partes;
- "foto": foto ou vídeo real de bancos gratuitos, também com etiquetas.
Ative com AGENTE_FORMATO=explicativo (perfil canais/explica.env).
"""
from __future__ import annotations

import io
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import sound, textfx
from .agent import CAMERAS, Agente, _idioma_texto
from .animator import colar, ease, ease_out_back
from .cinematic import CenaCine, RenderizadorCine, preparar_imagem, preparar_video
from .config import Config
from .logger import ShortsError, etapa, get_logger
from .mapas import CREDITO as CREDITO_MAPA
from .mapas import FilmeMapa
from .media import Candidato
from .qualidade import FORMULAS_GANCHO

log = get_logger("explica")
VISUAIS = ("mapa", "ilustracao", "foto")
ESTILO_PADRAO = ("stylized 3D animation render, cute rounded characters with big expressive eyes, bright saturated "
                 "colors, soft global illumination, clean simple background, playful miniature diorama look")
FORMATO_MAPA = ('{"paises": [{"pais": "código ISO de 3 letras (BRA, USA, ESP, JPN…)", "estado": "nome do estado, '
                'opcional (só Brasil, EUA, Canadá, Rússia, China, Índia, Austrália, Indonésia, África do Sul)", '
                '"cor": "verde|azul|vermelho|amarelo|roxo|laranja|rosa|ciano", "bandeira": true/false, '
                '"texto": "balão curto opcional (até 3 palavras, só letras latinas)"}], '
                '"rota": [{"lat": -22.91, "lon": -43.17, "nome": "parada com nome (opcional)"}], '
                '"pontos": [{"lat": 65.8, "lon": -168.9, "nome": "lugar marcado com alfinete"}], '
                '"manter": true/false, "limpar": true/false, "foco": "país para centralizar sem acender (opcional)"}')


def criar_agente(cfg: Config) -> Agente:
    """O agente certo para o formato do canal (AGENTE_FORMATO)."""
    if cfg.agente_formato == "explicativo":
        return AgenteExplicativo(cfg)
    if cfg.agente_formato == "sobrevivencia":
        from .sobrevivencia import AgenteSobrevivencia
        return AgenteSobrevivencia(cfg)
    return Agente(cfg)


@dataclass
class CenaExplica(CenaCine):
    rotulos: list = field(default_factory=list)  # [(texto, x, y)] em fração da imagem preparada


# ================================================================== agente
class AgenteExplicativo(Agente):
    FORMATO = "explicativo"
    # vídeo explicativo curto demais não explica: o tamanho também força a reescrita
    PROBLEMAS_GRAVES = Agente.PROBLEMAS_GRAVES + ("roteiro curto demais",)
    CONSULTAS = ["curiosidades mapa #shorts", "dá pra #shorts curiosidade", "como funciona #shorts curiosidades",
                 "e se #shorts ciência", "por que #shorts explicação", "história explicada #shorts"]

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        lingua = _idioma_texto(cfg)
        self.system = (
            f"Você é o roteirista e diretor de um canal faceless de YouTube Shorts que EXPLICA coisas de um jeito "
            f"simples e viciante, como um amigo esperto contando algo incrível. Responde perguntas que todo mundo já "
            f"fez, passo a passo, com comparações do dia a dia do público brasileiro. Escreve em {lingua}, com frases "
            f"curtas e linguagem falada, falando com 'você'. NUNCA inventa fatos: usa só informações verdadeiras e "
            f"verificáveis; se algo é estimativa, lenda ou hipótese, diz isso. Responde sempre em JSON."
        )
        self.estilo = cfg.visual_estilo or ESTILO_PADRAO
        self.qa_contexto = (
            "ESTILO DO CANAL (não é erro): mapas de satélite animados com países coloridos ou com a bandeira, rotas "
            "amarelas, alfinetes vermelhos com nomes e balões brancos de texto; ilustrações 3D estilizadas e fotos com "
            "etiquetas amarelas apontando partes da imagem. Mapas e imagens de satélite são esperados.")
        self.contexto_critica = (
            "Contexto do canal: os mapas animados são gerados automaticamente a partir dos dados da cena (países, "
            "estados, rotas com coordenadas, alfinetes); NÃO penalize uma cena por 'animação de mapa complexa'. "
            "Penalize sim: rota com poucos pontos ou coordenadas erradas, cena de foto/ilustração quando um mapa "
            "explicaria melhor (lugares, rotas, países), e um final que só diz 'é impossível' sem uma resposta "
            "interessante.")
        self._filme: FilmeMapa | None = None

    # ------------------------------------------------------------ ideias
    def _tendencias(self, nicho: str) -> list[dict]:
        vistos, itens = set(), []
        for consulta in random.sample(self.CONSULTAS, 2):
            for i in self.baixador.pesquisar_titulos(consulta, 20):
                if i["titulo"] not in vistos and (i["duracao"] or 0) <= 180:
                    vistos.add(i["titulo"])
                    itens.append(i)
        itens.sort(key=lambda i: i["views"] or 0, reverse=True)
        log.info(f"{len(itens)} Shorts explicativos analisados.")
        return itens[:20]

    def _pedido_ideias(self) -> str:
        return """Gere 6 ideias de Shorts EXPLICATIVOS de 60–80 segundos: perguntas e desafios que muita gente já se fez
ou adoraria saber, respondidos passo a passo. Tipos que funcionam muito bem (os exemplos mostram o FORMATO;
invente temas novos e variados, de países, épocas e assuntos diferentes, sem copiar estes):
- "Dá pra…?" (ir a pé do Brasil ao Japão, atravessar a Amazônia de carro, cavar até o outro lado da Terra);
- "Como cada país…?" (escreve kkkk, chama o Papai Noel, come no café da manhã) — um país por cena, com bandeira;
- "O que REALMENTE…?" (matou os dinossauros, acontece se você engolir chiclete) — desmonta um mito;
- "Peça por peça / passo a passo" (o esconderijo perfeito, sobreviver a um tanque, construir uma cabana) — cada cena
  resolve um problema com uma peça nova;
- "Por que…?" sobre geografia e história (por que o Brasil fala português, por que a Rússia é tão grande).
Cada ideia precisa ser explicável com MAPAS animados (países, estados, rotas, distâncias) e/ou ILUSTRAÇÕES (objetos,
construções, animais, situações), com fatos reais e verificáveis.
Responda: {"ideias": [{"tema": "...", "angulo": "a virada ou a resposta surpreendente", "gancho": "a pergunta ou o
desafio da abertura (máx. 14 palavras)", "visual": "mapa, ilustracao ou misto, e o que aparece"}]}"""

    def _criterio_visual(self) -> str:
        return "visual (dá para explicar com mapas animados e/ou ilustrações, passo a passo?)"

    # ----------------------------------------------------------- roteiro
    def _formato_roteiro(self) -> str:
        return ('{"titulo": "título curto com 1-2 *palavras-chave*", '
                '"assunto_en": "assunto principal EM INGLÊS (para achar fotos reais, se precisar)", '
                '"contexto": "época e lugar (ex.: Segunda Guerra, Finlândia, 1939)", '
                '"personagem": "descrição EM INGLÊS do personagem recorrente das ilustrações (ex.: a small cartoon '
                'soldier with a green helmet and a brown backpack), ou vazio", '
                '"ganchos_alternativos": ["4 versões alternativas da fala da cena 1, cada uma com uma fórmula '
                'diferente"], "fontes": ["2 a 4 fontes confiáveis dos fatos (instituições/publicações, sem links)"], '
                '"cenas": [{"texto": "fala da cena", "visual": "mapa | ilustracao | foto", '
                f'"mapa": {FORMATO_MAPA} (só quando visual = mapa), '
                '"prompt_ia": "o que a ilustração mostra, EM INGLÊS, sem estilo e sem texto (em toda cena, também '
                'serve de plano B)", '
                '"rotulos": [{"texto": "ETIQUETA DE ATÉ 3 PALAVRAS", "alvo": "o objeto que a etiqueta aponta, EM '
                'INGLÊS"}] (0 a 2; só em ilustracao/foto), '
                '"busca_video": "2-4 palavras EM INGLÊS de uma cena filmável", '
                '"busca_imagem": "assunto real EM INGLÊS para fotos", '
                '"destaque": "número ou até 3 palavras para piscar no topo (na cena 1: diferente da fala), ou vazio", '
                f'"camera": "uma de: {", ".join(CAMERAS)}"}}]}}')

    def _regras_roteiro(self) -> str:
        """Estrutura e regras de visual: entram no roteiro e em todas as reescritas da autocrítica."""
        return """ESTRUTURA QUE ENSINA E PRENDE:
1. GANCHO (cena 1): a pergunta ou o desafio em até 14 palavras, direto ao ponto ("Dá pra ir a pé do Brasil até a
   África do Sul?", "Você sai do banco com um milhão e a polícia na sua cola."). Proibido: "Olá", "Neste vídeo",
   "Hoje vamos", "Você já se perguntou".
2. EXPLICAÇÃO PASSO A PASSO (7 a 11 cenas, cada uma com 1 a 2 frases e 12 a 25 palavras): cada cena é UM passo — uma parada no mapa, um problema e a solução, uma
   peça nova. Números concretos traduzidos em comparações do dia a dia ("nessa velocidade dá pra ir de São Paulo ao
   Rio em 20 segundos"). Conectores que puxam a próxima cena: "Primeiro problema:", "Só que…", "Aí vem…",
   "E agora a virada:".
3. FECHAMENTO (última cena): a resposta ou virada final + um convite ESPECÍFICO para comentar ou compartilhar
   ("Comenta 'segredo' se você não sabia", "Manda pra aquele amigo que jura que foi o meteoro", "Qual o próximo
   desafio?"). Nada de "se inscreva" antes da última cena.

VISUAL DE CADA CENA ("visual"):
- "mapa" quando a fala cita países, estados, cidades, rotas, distâncias ou compara lugares. É o ponto forte do canal:
  em cenas seguidas a câmera "viaja" de uma para a outra e a rota continua de onde parou. Coordenadas REAIS e precisas
  (lat/lon em graus decimais). Uma rota segue o caminho real por terra, com 4 a 10 pontos por cena (contorna o mar
  quando o caminho real contorna). Use "bandeira": true quando a cena fala do país como um todo (cultura, língua,
  costumes) e "texto" para um balão curto (só letras latinas: escreva "555", "JAJAJA", "MDR"; nada de ideogramas
  ou emojis). "manter": true mantém os países da cena anterior acesos (listas país a país); "limpar": true apaga as
  rotas anteriores quando o assunto muda.
- "ilustracao" para explicar objetos, mecanismos, construções, animais, pessoas e situações ("o buraco fundo até o
  ombro", "a parede falsa atrás da estante"). prompt_ia descreve a cena (enquadramento, o que aparece, a ação),
  sem estilo. Se houver personagem recorrente, comece o prompt com "the character" e descreva-o em "personagem".
  "rotulos": 0 a 2 etiquetas curtas apontando partes da imagem ("SEU BURACO", "PERISCÓPIO").
- "foto" só quando uma foto/vídeo real vale mais (paisagem famosa, animal real, evento histórico fotografado).
Prefira mapa sempre que o tema permitir. Varie: nunca 5 cenas seguidas de ilustração.
Use ponto final para criar pausas (vírgulas quase não pausam na voz). Frases de até 25 palavras.
Escreva números como seriam falados.
Num "Dá pra…?", a graça é o caminho: mostre como seria possível (e onde fica difícil), sem virar um simples
"é impossível"; se algo é raro ou perigoso, diga que pouquíssimas pessoas conseguiram."""

    def _roteiro(self, ideia: dict, duracao: int) -> dict:
        palavras = int(duracao * 2.2)
        dados = self.llm.json(f"""Escreva o roteiro de um YouTube Short EXPLICATIVO sobre: {ideia['tema']}
Ângulo: {ideia.get('angulo') or 'a resposta mais surpreendente'}. Gancho sugerido: {ideia.get('gancho') or '(crie um)'}
Duração narrada: {duracao}s (≈ {palavras} palavras no total, nunca mais que {palavras + 15}).

{self._regras_roteiro()}
Fórmulas de gancho para a cena 1 e para os ganchos_alternativos: {json.dumps(FORMULAS_GANCHO, ensure_ascii=False)}

Responda só com JSON: {self._formato_roteiro()}""", self.system)
        return self._escolher_gancho(self._validar_roteiro(dados))

    def _validar_roteiro(self, dados) -> dict:
        roteiro = super()._validar_roteiro(dados)
        brutos = [c for c in dados["cenas"] if isinstance(c, dict) and str(c.get("texto", "")).strip()]
        for cena, bruto in zip(roteiro["cenas"], brutos):
            visual = str(bruto.get("visual") or "").lower().strip()
            visual = {"ilustração": "ilustracao", "imagem": "ilustracao", "video": "foto", "vídeo": "foto",
                      "mapas": "mapa"}.get(visual, visual)
            mapa = bruto.get("mapa") if isinstance(bruto.get("mapa"), dict) else None
            if visual == "mapa" and not mapa:
                visual = "ilustracao"
            if visual not in VISUAIS:
                visual = "mapa" if mapa else "ilustracao"
            cena["visual"] = visual
            cena["mapa"] = mapa if visual == "mapa" else None
            cena["rotulos"] = [
                {"texto": textfx.emoji_safe(str(r.get("texto"))).replace("*", "").upper().strip()[:24],
                 "alvo": str(r.get("alvo") or r.get("texto"))[:80]}
                for r in (bruto.get("rotulos") or []) if isinstance(r, dict) and str(r.get("texto") or "").strip()
            ][:2] if visual != "mapa" else []
        roteiro["personagem"] = str(dados.get("personagem") or "").strip()[:200]
        return roteiro

    # ------------------------------------------------------------- visual
    def _selecionar(self, roteiro: dict, indices: list[int], usados: set[str], dica: str = "") -> list | dict:
        resultado: dict[int, Candidato | None] = {}
        fotos: list[int] = []
        for i in indices:
            cena = roteiro["cenas"][i]
            visual = cena.get("visual", "foto")
            if visual == "mapa":
                resultado[i] = Candidato("mapa", "mapa", str(i), "", "", credito=CREDITO_MAPA)
                log.info(f"   cena {i + 1}: mapa animado")
            elif visual == "ilustracao" and self.fontes.tem_ia and cena.get("prompt_ia"):
                cand = self._imagem_ia(cena, roteiro, dica)
                if cand:
                    usados.add(cand.chave)
                    resultado[i] = cand
                    log.info(f"   cena {i + 1}: ilustração de IA")
                else:
                    fotos.append(i)
            else:
                fotos.append(i)
        if fotos:  # foto real (e, sem IA de imagem, as ilustrações também viram foto real)
            achados = super()._selecionar(roteiro, fotos, usados, dica)
            if isinstance(achados, list):
                achados = {i: achados[i] for i in fotos}
            resultado.update(achados)
        if dica:
            return resultado
        return [resultado.get(i) for i in range(len(roteiro["cenas"]))]

    def _imagem_ia(self, cena: dict, roteiro: dict, dica: str = "") -> Candidato | None:
        prompt = cena["prompt_ia"]
        if roteiro.get("personagem") and "character" in prompt.lower():
            prompt = f"{prompt}. The character: {roteiro['personagem']}"
        base = (f"{prompt}. Style: {self.estilo}. Vertical 9:16 composition, main subject centered and fully visible, "
                f"clear simple shapes, no text, no letters, no numbers, no watermark, no logo")
        for tentativa in range(2):
            cand = self.fontes.gerar_ia(base if tentativa == 0 else base + ", different composition, simpler scene")
            if cand is None:
                return None
            if not self.llm.tem_visao or self._conferir_ilustracao(cand, cena, roteiro, dica):
                return cand
            log.info("   ilustração reprovada pela revisão visual; gerando outra")
        return None

    def _conferir_ilustracao(self, cand: Candidato, cena: dict, roteiro: dict, dica: str) -> bool:
        previa = self.fontes.baixar_previa(cand)
        if not previa:
            return True
        img = Image.open(io.BytesIO(previa)).convert("RGB")
        img.thumbnail((576, 1024))
        r = self.llm.json(f"""Esta ilustração vai explicar a fala "{cena['texto']}" num Short sobre "{roteiro['titulo']}".
Ela mostra com clareza o que a fala descreve? Está sem texto ou letras deformadas, sem rostos/mãos deformados e sem
nada impróprio? {('Problema apontado antes: ' + dica) if dica else ''}
Responda: {{"aprovada": true/false, "motivo": "..."}}""", self.system, imagens=[img]) or {}
        return bool(r.get("aprovada", True))

    def _localizar_rotulos(self, imagem: Path, cena: dict) -> list[tuple[str, float, float]]:
        """A IA com visão diz onde está cada coisa que as etiquetas apontam (x, y em fração da imagem)."""
        if not cena.get("rotulos") or not self.llm.tem_visao:
            return []
        with Image.open(imagem) as im:
            img = im.convert("RGB")
        img.thumbnail((576, 1024))
        alvos = cena["rotulos"]
        r = self.llm.json(f"""Para cada item abaixo, diga onde ele aparece nesta imagem: o ponto (x, y) no centro do
objeto, numa escala de 0 a 1000 (0,0 = canto superior esquerdo). Se o item não aparece com clareza, use null em x e y.
Itens: {json.dumps([a['alvo'] for a in alvos], ensure_ascii=False)}
Responda: {{"pontos": [{{"item": "...", "x": 0, "y": 0}}]}} (um por item, na mesma ordem)""",
                          imagens=[img]) or {}
        pontos = r.get("pontos") if isinstance(r, dict) else None
        res = []
        for alvo, p in zip(alvos, pontos if isinstance(pontos, list) else []):
            try:
                x, y = float(p["x"]) / 1000, float(p["y"]) / 1000
            except (KeyError, TypeError, ValueError):
                continue
            if 0.04 <= x <= 0.96 and 0.04 <= y <= 0.96 and alvo["texto"]:
                res.append((alvo["texto"], x, y))
        return res

    def _preparar(self, roteiro: dict, escolhidos: list, tempos: list[tuple[float, float]], pasta: Path):
        trabalho = pasta / "midia"
        trabalho.mkdir(exist_ok=True)
        if all(e is None for e in escolhidos):
            return [], [], False  # nada de visual: o agente cai na animação em papel
        final = list(escolhidos)
        for i in range(len(final)):  # sem visual: a vizinha mais próxima (mapa vizinho = o mapa continua)
            if final[i] is None:
                final[i] = next(escolhidos[j] for j in sorted(range(len(escolhidos)), key=lambda j: abs(j - i))
                                if escolhidos[j] is not None)
        filme = FilmeMapa(self.cfg, y_foco=0.38, altura_util=0.52)
        cenas: list[CenaExplica] = []
        creditos: list[str] = []
        usou_ia = False

        def como_mapa(i: int, cena: dict, ini: float, fim: float, spec: dict) -> None:
            filme.adicionar(i, ini, fim, spec)
            cenas.append(CenaExplica(i, ini, fim, "mapa", Path(), "zoom_in", cena["destaque"], CREDITO_MAPA))
            if CREDITO_MAPA not in creditos:
                creditos.append(CREDITO_MAPA)

        for i, (cena, cand, (ini, fim)) in enumerate(zip(roteiro["cenas"], final, tempos)):
            if cand.tipo == "mapa":
                como_mapa(i, cena, ini, fim, (cena.get("mapa") or {}) if escolhidos[i] is not None else {})
                continue
            camera = cena["camera"] if escolhidos[i] is not None else CAMERAS[(i + 3) % len(CAMERAS)]
            try:
                arquivo = self.fontes.baixar(cand)
                if cand.tipo == "video":
                    preparado = preparar_video(self.cfg, arquivo, fim - ini + 0.5, trabalho / f"cena_{i:02d}.mp4",
                                               inicio=1.0 if cand.duracao > fim - ini + 3 else 0.0)
                else:
                    with Image.open(arquivo) as im:
                        if min(im.size) < 600:
                            raise ShortsError("imagem pequena demais")
                    preparado = preparar_imagem(self.cfg, arquivo, trabalho / f"cena_{i:02d}.jpg")
            except Exception as exc:  # noqa: BLE001
                log.warning(f"   cena {i + 1}: falha ao preparar mídia ({exc}); reaproveitando a anterior")
                anterior = cenas[-1] if cenas else None
                if anterior is None or anterior.tipo == "mapa":
                    como_mapa(i, cena, ini, fim, {})
                else:
                    cenas.append(CenaExplica(i, ini, fim, anterior.tipo, anterior.arquivo,
                                             CAMERAS[(i + 3) % len(CAMERAS)], cena["destaque"], anterior.credito))
                continue
            rotulos = []
            if cand.tipo == "imagem" and escolhidos[i] is not None:
                try:
                    rotulos = self._localizar_rotulos(preparado, cena)
                except Exception as exc:  # noqa: BLE001 - etiqueta nunca derruba o vídeo
                    log.warning(f"   cena {i + 1}: não consegui posicionar as etiquetas ({exc})")
            cenas.append(CenaExplica(i, ini, fim, cand.tipo, preparado, camera, cena["destaque"], cand.credito,
                                     rotulos=rotulos))
            credito = cand.credito + (f" — {cand.pagina}" if cand.pagina else "")
            if cand.credito and credito not in creditos:
                creditos.append(credito)
            usou_ia = usou_ia or cand.fonte == "ia"
        if filme.cenas:
            with etapa(log, "Preparando os mapas (satélite e bandeiras)"):
                filme.preparar()
        self._filme = filme
        return cenas, creditos, usou_ia

    def _renderizar(self, cenas_cine, roteiro, narr, mix_wav: Path, total: float, video: Path, capa: Path) -> None:
        if not cenas_cine:
            return super()._renderizar(cenas_cine, roteiro, narr, mix_wav, total, video, capa)
        from .render import gravar
        with etapa(log, f"Renderizando {int(total * self.cfg.fps)} quadros"):
            r = RenderizadorExplica(self.cfg, cenas_cine, narr.palavras, total, self._filme, self.cfg.highlight_color)
            try:
                # capa: o fim da 1ª cena, com o mapa/etiquetas já montados
                r.quadro(max(0.3, min(cenas_cine[0].fim - 0.25, total * 0.15))).save(capa, quality=92)
                gravar(self.cfg, r, total, mix_wav, video)
            finally:
                r.fechar()

    def _qa_video(self, video: Path, total: float, roteiro: dict, tempos: list[tuple[float, float]]) -> dict:
        qa = super()._qa_video(video, total, roteiro, tempos)
        # um mapa "ruim" não se troca por outra mídia: só ilustrações e fotos entram na correção
        qa["cenas_ruins"] = [i for i in qa.get("cenas_ruins", [])
                             if i < len(roteiro["cenas"]) and roteiro["cenas"][i].get("visual") != "mapa"]
        return qa

    # -------------------------------------------------------------- som
    def _trilha(self, total: float, seed: int):
        return sound.trilha_leve(total, seed=seed)

    def _efeitos(self, roteiro: dict, tempos: list[tuple[float, float]]) -> list:
        efeitos = [(0.0, sound.pop(), 0.45)]
        cenas = roteiro["cenas"]
        for i, (ini, _) in enumerate(tempos[1:], start=1):
            if cenas[i].get("visual") == "mapa" and cenas[i - 1].get("visual") == "mapa":
                efeitos.append((ini + 0.6, sound.pop(), 0.3))  # o mapa "acende" no fim do voo da câmera
            else:
                efeitos.append((max(0.0, ini - 0.12), sound.whoosh(), 0.3))
        return efeitos


# ============================================================= renderização
def _lut_vivo() -> list[int]:
    """Cores vivas e claras (o oposto do 'dark cinematic'): leve contraste, sem escurecer."""
    x = np.linspace(0, 1, 256)
    s = np.clip(x + 0.16 * x * (1 - x) * (x - 0.5) * 4, 0, 1)
    s = np.clip(s * 1.03 + 0.01, 0, 1)
    return [int(v * 255) for _ in range(3) for v in s]


class RenderizadorExplica(RenderizadorCine):
    Y_LEGENDA = 0.70  # legenda mais baixa: o centro da tela é do mapa/da ilustração

    def __init__(self, cfg: Config, cenas: list, palavras, duracao: float, filme: FilmeMapa | None,
                 cor_destaque: str = "#FFD400"):
        super().__init__(cfg, cenas, palavras, duracao, cor_destaque)
        self.filme = filme
        self._lut = _lut_vivo()
        self._cache_rotulo: dict[str, Image.Image] = {}

    def _criar_overlays(self) -> list[Image.Image]:
        """Só uma vinheta suave (sem granulação de filme)."""
        W, H = self.W, self.H
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt(((xx - W / 2) / (W * 0.7)) ** 2 + ((yy - H / 2) / (H * 0.7)) ** 2)
        a = (np.clip((d - 0.75) / 0.6, 0, 1) ** 1.8 * 110).astype(np.uint8)
        img = np.zeros((H, W, 4), np.uint8)
        img[..., 3] = a
        return [Image.fromarray(img, "RGBA")]

    def _com_transicao(self, anterior, cena) -> bool:
        return not (anterior.tipo == "mapa" and cena.tipo == "mapa")

    def _quadro_cena(self, cena, t: float, indice_quadro: int) -> Image.Image:
        if cena.tipo == "mapa" and self.filme is not None:
            return self.filme.quadro(cena.indice, t)
        fonte = self._fonte(cena, t - cena.inicio)
        caixa = self._caixa(cena, t, fonte.width, fonte.height)
        quadro = fonte.resize((self.W, self.H), Image.BILINEAR, box=caixa).point(self._lut)
        if getattr(cena, "rotulos", None):
            self._rotulos(quadro, cena, t, caixa, fonte.size)
        return quadro

    def _rotulo_img(self, texto: str) -> Image.Image:
        img = self._cache_rotulo.get(texto)
        if img is None:
            f = textfx.fonte(60)
            x0, y0, x1, y1 = f.getbbox(texto)
            pad_x, pad_y = 28, 16
            w, h = x1 - x0 + 2 * pad_x, y1 - y0 + 2 * pad_y
            img = Image.new("RGBA", (w + 12, h + 12), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            d.rounded_rectangle([6, 6, 6 + w, 6 + h], radius=18, fill=textfx.hex_rgb(self.cor_destaque) + (255,),
                                outline=(15, 15, 15, 255), width=5)
            d.text((6 + pad_x - x0, 6 + pad_y - y0), texto, font=f, fill=(15, 15, 15))
            self._cache_rotulo[texto] = img
        return img

    def _rotulos(self, quadro: Image.Image, cena, t: float, caixa, tamanho) -> None:
        fw, fh = tamanho
        esc = self.W / (caixa[2] - caixa[0])
        d = ImageDraw.Draw(quadro)
        topo_legenda, base_legenda = self.H * (self.Y_LEGENDA - 0.07), self.H * (self.Y_LEGENDA + 0.07)
        for j, (texto, fx, fy) in enumerate(cena.rotulos):
            idade = t - cena.inicio - 0.35 - 0.45 * j
            if idade <= 0:
                continue
            px, py = (fx * fw - caixa[0]) * esc, (fy * fh - caixa[1]) * esc
            if not (30 < px < self.W - 30 and 30 < py < self.H - 30):
                continue
            img = self._rotulo_img(texto)
            # etiqueta acima do ponto (abaixo, se o ponto estiver no alto), fora da faixa da legenda
            acima = py > self.H * 0.32
            ey = py - 200 - img.height if acima else py + 200
            if ey + img.height > topo_legenda and ey < base_legenda:
                ey = topo_legenda - img.height - 10 if acima else base_legenda + 10
            ex = min(max(px - img.width / 2, 40), self.W - 40 - img.width)
            ax, ay = ex + img.width / 2, (ey + img.height - 8) if acima else ey + 8
            prog = ease(min(1.0, idade / 0.25))
            lx, ly = ax + (px - ax) * prog, ay + (py - ay) * prog
            d.line([(ax, ay), (lx, ly)], fill=(15, 15, 15), width=11)
            d.line([(ax, ay), (lx, ly)], fill=(255, 255, 255), width=5)
            if prog >= 1:
                d.ellipse([px - 15, py - 15, px + 15, py + 15], fill=(15, 15, 15))
                d.ellipse([px - 10, py - 10, px + 10, py + 10], fill=(255, 255, 255))
            s = 0.3 + 0.7 * ease_out_back(min(1.0, idade / 0.3))
            im = img if s >= 0.999 else img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))),
                                                   Image.BILINEAR)
            colar(quadro, im, ex + (img.width - im.width) / 2, ey + (img.height - im.height) / 2)
