"""Agente autônomo de Shorts: pesquisa, pensa, cria, se autoavalia, publica e aprende.

Fluxo de cada execução (como um workflow do n8n, mas com uma IA decidindo cada etapa):

 1. aprende com o canal  → atualiza views dos vídeos já publicados (memória)
 2. pesquisa tendências  → títulos e views dos Shorts que bombam no nicho (yt-dlp)
 3. gera 6 ideias        → IA cruza tendências, desempenho e temas já usados
 4. escolhe a melhor     → IA dá notas (curiosidade, visual, fatos, originalidade)
 5. escreve o roteiro    → estrutura magnética + o que mostrar em cada cena
 6. critica e reescreve  → editor de retenção dá nota; abaixo do mínimo, reescreve
 7. narra                → voz com tempo de cada palavra
 8. busca mídia grátis   → Pexels / Wikimedia / NASA / IA e "olha" os candidatos (visão)
 9. renderiza            → câmera, cor, legendas dinâmicas, trilha e efeitos
10. revisa o vídeo       → IA inspeciona quadros do vídeo pronto
11. empacota e publica   → título, descrição com créditos, tags, capa → YouTube
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from . import sound
from .animator import Animador
from .cinematic import CenaCine, preparar_imagem, preparar_video, renderizar_cine
from .config import Config
from .downloader import Baixador
from .llm import LLM
from .logger import ShortsError, banner, etapa, get_logger
from .media import Candidato, FontesMidia
from .qualidade import FORMULAS_GANCHO, ajustar_tags, ajustar_titulo, checar_roteiro, limpar_fala, melhor_gancho
from .research import Cena, Roteiro, slug, visual_por_palavras
from .textfx import emoji_safe, fonte
from .voice import Voz, salvar_srt
from .youtube import YouTube

log = get_logger("agente")
CAMERAS = ["zoom_in", "zoom_out", "pan_esquerda", "pan_direita", "subir", "descer", "orbita", "tremor"]


def _idioma_texto(cfg: Config) -> str:
    i = cfg.idioma.lower()
    if i.startswith("pt-pt"):
        return "português de Portugal"
    if i.startswith("pt"):
        return "português do Brasil"
    if i.startswith("es"):
        return "espanhol"
    return "inglês"


# ================================================================== memória
class Memoria:
    """Histórico do agente: temas usados, vídeos publicados e desempenho."""

    def __init__(self, cfg: Config):
        self.arquivo = cfg.caminho(cfg.agente_memoria)  # na nuvem fica em estado/ e é salvo no repositório
        self.arquivo.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.registros: list[dict] = json.loads(self.arquivo.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            self.registros = []

    def salvar(self) -> None:
        tmp = self.arquivo.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.registros, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.arquivo)

    def adicionar(self, registro: dict) -> None:
        self.registros.append(registro)
        self.salvar()

    def temas_recentes(self, n: int = 40) -> list[str]:
        return [r.get("tema", "") for r in self.registros[-n:] if r.get("tema")]

    def desempenho(self) -> tuple[list[dict], list[dict]]:
        com = [r for r in self.registros if (r.get("stats") or {}).get("views") is not None]
        com.sort(key=lambda r: r["stats"]["views"], reverse=True)
        return com[:3], com[-3:] if len(com) > 3 else []

    def atualizar_estatisticas(self, yt: YouTube) -> None:
        ids = [r["youtube"]["id"] for r in self.registros if (r.get("youtube") or {}).get("id")]
        if not ids:
            return
        stats = yt.estatisticas(ids[-50:])
        for r in self.registros:
            vid = (r.get("youtube") or {}).get("id")
            if vid in stats:
                r["stats"] = stats[vid]
        self.salvar()
        log.info(f"Desempenho atualizado de {len(stats)} vídeo(s) do canal.")


@dataclass
class ResultadoAgente:
    video: Path
    pasta: Path
    titulo: str
    nota_roteiro: float
    publicado: dict | None


# =================================================================== agente
class Agente:
    # problemas da checagem automática que sempre forçam reescrever o roteiro
    PROBLEMAS_GRAVES: tuple[str, ...] = ("abertura fraca", "pedido de inscrição")
    RODADAS_QA = 1  # quantas vezes o revisor pode mandar trocar imagens (e rever) antes de desistir
    DUAS_TOMADAS = False  # True: a escolha visual também indica um 2.º plano por cena (self._segundas)
    FORMATO = "misterio"
    GANHO_TRILHA, DUCKING = 0.18, 0.55  # volume da trilha (e ambiências) e quanto ela baixa quando a voz fala
    ESTILO_VOZ: str | None = None  # instrução de leitura da voz Gemini (None = a padrão)

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.llm = LLM(cfg, rodadas=3, espera_rodada=60)
        self.baixador = Baixador(cfg)
        self.fontes = FontesMidia(cfg)
        self.memoria = Memoria(cfg)
        self.yt = YouTube(cfg)
        lingua = _idioma_texto(cfg)
        self.system = (
            f"Você é o diretor criativo de um canal faceless de YouTube Shorts que cresce rápido. Pensa como "
            f"estrategista de retenção: os 2 primeiros segundos decidem tudo, cada frase precisa puxar a próxima. "
            f"Escreve em {lingua}, com frases curtas e linguagem falada. NUNCA inventa fatos: usa só informações "
            f"verdadeiras e verificáveis; se algo é lenda ou hipótese, diz isso no texto. Responde sempre em JSON."
        )
        self.qa_contexto = ""  # o formato explicativo explica ao revisor o estilo próprio (mapas, ilustrações)
        self.contexto_critica = ""  # idem, para o editor que critica o roteiro

    # ------------------------------------------------------------- execução
    def executar(self, nicho: str | None = None, tema: str | None = None, duracao: int = 45,
                 publicar: bool = True, privacidade: str | None = None,
                 publicar_em: datetime | None = None) -> ResultadoAgente:
        nicho = nicho or self.cfg.agente_nicho
        banner(f"AGENTE DE SHORTS · {nicho[:50]}")
        if not self.llm.disponivel:
            raise ShortsError("O agente precisa de uma IA para pensar. Coloque a chave grátis GEMINI_API_KEY no .env "
                              "(aistudio.google.com/apikey).")
        log.info(f"Cérebro: {self.llm.descricao} · visão: {'sim' if self.llm.tem_visao else 'não'} · "
                 f"mídia: {self.fontes.descricao()} · YouTube: {'conectado' if self.yt.conectado else 'não conectado'}")

        if self.yt.conectado:
            try:
                self.memoria.atualizar_estatisticas(self.yt)
            except Exception as exc:  # noqa: BLE001 - estatística não pode travar a produção
                log.warning(f"Não consegui ler o desempenho do canal: {exc}")

        retomada = None if tema else self._execucao_pendente()
        if retomada:  # uma execução anterior parou no meio: reaproveita roteiro (e voz, se houver)
            pasta, estado = retomada
            ideia, nota = estado["ideia"], float(estado.get("nota") or 0)
            roteiro = json.loads((pasta / "roteiro.json").read_text(encoding="utf-8"))
            log.info(f"♻️  Retomando a execução anterior ({estado['etapa']}): {ideia['tema']}")
        else:
            if tema:
                ideia = {"tema": tema, "angulo": "", "gancho": ""}
            else:
                with etapa(log, "Pesquisando tendências do nicho"):
                    tendencias = self._tendencias(nicho)
                with etapa(log, "Gerando e avaliando ideias"):
                    ideia = self._escolher_ideia(nicho, tendencias)
            log.info(f"💡 Tema: {ideia['tema']}" + (f" — ângulo: {ideia.get('angulo')}" if ideia.get("angulo") else ""))

            with etapa(log, "Escrevendo o roteiro"):
                roteiro = self._roteiro(ideia, duracao)
            with etapa(log, "Autocrítica e revisão do roteiro"):
                roteiro, nota = self._criticar_e_revisar(roteiro, duracao)

            pasta = self.cfg.output_dir / f"agente_{slug(roteiro['titulo'])}_{time.strftime('%Y%m%d-%H%M%S')}"
            pasta.mkdir(parents=True, exist_ok=True)
            (pasta / "roteiro.json").write_text(json.dumps(roteiro, ensure_ascii=False, indent=2), encoding="utf-8")
            self._marcar(pasta, "roteiro", ideia=ideia, nota=nota, canal=self.cfg.canal)
        for i, c in enumerate(roteiro["cenas"]):
            log.info(f"  {i + 1:>2}. {c['texto']}")

        texto = " ".join(c["texto"] for c in roteiro["cenas"])
        with etapa(log, "Narrando"):
            narr = self._narracao_salva(pasta, texto) or Voz(self.cfg, self.ESTILO_VOZ).sintetizar(texto, pasta / "narracao")
            narr.salvar_json(pasta / "narracao_tempos.json")
            # um Short narrado sem voz (ou com voz robótica) nunca deve ir ao ar: falha agora e o agendador tenta depois
            if narr.provedor.startswith(("silêncio", "espeak")):
                raise ShortsError(f"Narração indisponível (provedor: {narr.provedor}); vídeo cancelado para não publicar sem voz.")
            amostra = sound.carregar(self.cfg, narr.audio)
            if not len(amostra) or float((amostra ** 2).mean()) ** 0.5 < 0.005:
                raise ShortsError("A narração saiu muda; vídeo cancelado para não publicar sem voz.")
        self._marcar(pasta, "narracao")
        total = narr.duracao + 0.7
        tempos = self._tempos_cenas(roteiro["cenas"], narr.palavras, total)

        with etapa(log, "Buscando e avaliando mídia grátis para cada cena"):
            escolhidos = self._selecionar(roteiro, list(range(len(roteiro["cenas"]))), set())
            cenas_cine, creditos, usou_ia = self._preparar(roteiro, escolhidos, tempos, pasta)

        with etapa(log, "Mixando áudio"):
            voz = sound.carregar(self.cfg, narr.audio)
            efeitos = self._efeitos(roteiro, tempos)
            mix = sound.mixar(total, voz, self._trilha(total, len(texto)), efeitos,
                              ganho_trilha=self.GANHO_TRILHA, ducking=self.DUCKING)
            mix_wav = sound.normalizar_loudness(self.cfg, sound.salvar_wav(pasta / "audio_final.wav", mix))

        video = self.cfg.output_dir / f"{pasta.name}.mp4"
        capa = pasta / "capa.jpg"
        self._renderizar(cenas_cine, roteiro, narr, mix_wav, total, video, capa)
        with etapa(log, "Revisando o vídeo pronto"):
            qa = self._qa_video(video, total, roteiro, tempos)

        # autocorreção: troca a mídia das cenas com problema, renderiza e revisa de novo (1 rodada)
        rodadas_qa = 0
        while (cenas_cine and qa.get("cenas_ruins") and (not qa["aprovado"] or (qa.get("nota") or 10) < 8.5)
               and rodadas_qa < self.RODADAS_QA):
            rodadas_qa += 1
            ruins = qa["cenas_ruins"]
            with etapa(log, f"Corrigindo as cenas {', '.join(str(i + 1) for i in ruins)}"):
                usados = {c.chave for c in escolhidos if c}
                dica = "; ".join(map(str, qa.get("problemas", [])))[:700] or "imagem inadequada para a cena"
                novos = self._selecionar(roteiro, ruins, usados, dica)
                for i in ruins:
                    escolhidos[i] = novos.get(i)
                cenas_cine, creditos, usou_ia = self._preparar(roteiro, escolhidos, tempos, pasta)
            self._renderizar(cenas_cine, roteiro, narr, mix_wav, total, video, capa)
            with etapa(log, "Revisando de novo"):
                qa = self._qa_video(video, total, roteiro, tempos)
        if not cenas_cine and not qa["aprovado"]:
            # animação em papel reprovada: refaz o mapeamento das cenas com a crítica do revisor
            dica = "; ".join(map(str, qa.get("problemas", [])))[:700] or "cenários incoerentes com o tema"
            with etapa(log, "Corrigindo os cenários da animação"):
                self._render_papel(roteiro, narr, mix_wav, total, video, capa, dica)
            with etapa(log, "Revisando de novo"):
                qa = self._qa_video(video, total, roteiro, tempos)
        (pasta / "revisao.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")

        salvar_srt(narr.palavras, pasta / "legendas.srt")
        with etapa(log, "Criando título, descrição e tags"):
            meta = self._metadados(roteiro, creditos)
        (pasta / "publicacao.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        publicado = None
        if publicar:
            if not qa.get("aprovado", True):
                log.warning(f"Revisão reprovou o vídeo ({qa.get('problemas')}); NÃO publicado. Arquivo: {video}")
            elif not self.yt.conectado:
                log.warning("YouTube não conectado: vídeo pronto, mas não publicado (rode: python main.py youtube-login).")
            else:
                with etapa(log, "Publicando no YouTube"):
                    # publicar_em: o vídeo sobe já, em privado, e o YouTube torna-o público à hora marcada
                    publicado = self.yt.enviar(video, meta["titulo"], meta["descricao"], meta["tags"],
                                               privacidade, publicar_em=publicar_em, capa=capa, sintetico=usou_ia,
                                               legendas=pasta / "legendas.srt")

        self._marcar(pasta, "concluido" if (publicado or not publicar or not self.yt.conectado or qa.get("aprovado"))
                     else "reprovado")
        self.memoria.adicionar({
            "data": datetime.now().isoformat(timespec="minutes"), "tema": ideia["tema"], "formato": self.FORMATO,
            "titulo": meta["titulo"], "nota_roteiro": nota, "revisao": qa, "arquivo": str(video),
            "youtube": publicado,
        })
        log.info(f"🎬 Pronto: {video}")
        if publicado:
            log.info(f"🌐 {publicado['url']}")
        return ResultadoAgente(video, pasta, meta["titulo"], nota, publicado)

    def _trilha(self, total: float, seed: int):
        return sound.trilha_dark(total, seed=seed)

    def _efeitos(self, roteiro: dict, tempos: list[tuple[float, float]]) -> list:
        return [(0.0, sound.impacto(), 0.5)] + [(max(0.0, ini - 0.12), sound.whoosh(), 0.4) for ini, _ in tempos[1:]]

    # ------------------------------------------------------------- retomada
    @staticmethod
    def _marcar(pasta: Path, etapa_nome: str, **dados) -> None:
        """Checkpoint da execução (AgentTube): permite retomar sem gastar IA de novo se algo falhar depois."""
        arq = pasta / "estado.json"
        estado = json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else {}
        estado.update(dados, etapa=etapa_nome, atualizado=datetime.now().isoformat(timespec="seconds"))
        arq.write_text(json.dumps(estado, ensure_ascii=False, indent=2), encoding="utf-8")

    def _execucao_pendente(self, horas: float = 12.0) -> tuple[Path, dict] | None:
        candidatas = sorted(self.cfg.output_dir.glob("agente_*/estado.json"), key=lambda p: p.stat().st_mtime,
                            reverse=True)
        for arq in candidatas[:3]:
            try:
                estado = json.loads(arq.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            recente = time.time() - arq.stat().st_mtime < horas * 3600
            do_canal = estado.get("canal", "") == self.cfg.canal  # nunca retoma um vídeo de outro canal
            if recente and do_canal and estado.get("etapa") not in ("concluido", "reprovado") and estado.get("ideia") \
                    and (arq.parent / "roteiro.json").exists():
                return arq.parent, estado
        return None

    def _narracao_salva(self, pasta: Path, texto: str):
        """Reaproveita a narração já gerada (mesmo texto) numa retomada."""
        from .voice import Narracao, Palavra
        arq = pasta / "narracao_tempos.json"
        if not arq.exists():
            return None
        try:
            dados = json.loads(arq.read_text(encoding="utf-8"))
            audio = Path(dados["audio"])
            if not audio.exists():  # pasta copiada de outra máquina: o áudio está ao lado do json
                audio = pasta / audio.name
            palavras = [Palavra(**p) for p in dados["palavras"]]
            if audio.exists() and " ".join(p.texto for p in palavras) == " ".join(texto.split()):
                log.info("♻️  Reaproveitando a narração já gerada.")
                return Narracao(audio, palavras, float(dados["duracao"]), dados["provedor"])
        except (KeyError, OSError, ValueError, TypeError):
            return None
        return None

    # ------------------------------------------------------------- pesquisa
    def _tendencias(self, nicho: str) -> list[dict]:
        consulta = re.sub(r"[:,].*$", "", nicho).strip() or nicho
        itens = self.baixador.pesquisar_titulos(f"{consulta} #shorts", 30)
        curtos = [i for i in itens if (i["duracao"] or 0) <= 180]
        itens = curtos if len(curtos) >= 8 else itens  # poucos Shorts? estuda os vídeos longos também
        itens.sort(key=lambda i: i["views"] or 0, reverse=True)
        log.info(f"{len(itens)} Shorts analisados no nicho.")
        return itens[:15]

    def _escolher_ideia(self, nicho: str, tendencias: list[dict]) -> dict:
        lista = "\n".join(f"- {t['titulo']} ({t['views']:,} views)".replace(",", ".") for t in tendencias) or "(sem dados)"
        melhores, piores = self.memoria.desempenho()
        desempenho = ""
        if melhores:
            desempenho = ("\nNo NOSSO canal, os que mais performaram:\n" +
                          "\n".join(f"- {r['titulo']} ({r['stats']['views']} views)" for r in melhores) +
                          ("\nE os que menos performaram:\n" +
                           "\n".join(f"- {r['titulo']} ({r['stats']['views']} views)" for r in piores) if piores else ""))
        recentes = "\n".join(f"- {t}" for t in self.memoria.temas_recentes()) or "(nenhum)"
        dados = self.llm.json(f"""Nicho do canal: {nicho}

Shorts que estão bombando no nicho agora (inspiração; NÃO copie):
{lista}
{desempenho}
Temas que já fizemos (não repita nem faça variações próximas):
{recentes}

{self._pedido_ideias()}""", self.system)
        ideias = [i for i in (dados or {}).get("ideias", []) if isinstance(i, dict) and i.get("tema")]
        if not ideias:
            raise ShortsError("A IA não conseguiu gerar ideias agora (provável sobrecarga). Tente mais tarde.")
        avaliacao = self.llm.json(f"""Avalie estas ideias de Short como um editor exigente. Para cada uma dê notas de 0 a 10:
curiosidade (vontade de ver até o fim), {self._criterio_visual()}, fatos (quão sólido e
verificável é) e originalidade (diferente do que já fizemos: {", ".join(self.memoria.temas_recentes(15)) or "nada"}).
Ideias: {json.dumps(ideias, ensure_ascii=False)}
Responda: {{"avaliacoes": [{{"indice": 0, "nota": 0.0, "motivo": "..."}}], "escolhida": 0, "porque": "..."}}""",
                                  self.system) or {}
        try:
            idx = int(avaliacao.get("escolhida", 0))
            ideia = ideias[idx if 0 <= idx < len(ideias) else 0]
        except (TypeError, ValueError):
            ideia = ideias[0]
        if avaliacao.get("porque"):
            log.info(f"🧠 Por que esta ideia: {avaliacao['porque']}")
        return ideia

    def _pedido_ideias(self) -> str:
        return """Gere 6 ideias de Shorts de 35–50 segundos sobre FATOS REAIS contados como uma HISTÓRIA QUE EXPLICA algo:
por que algo é como é, como algo foi descoberto ou inventado, a origem de um costume, objeto, lugar ou expressão,
como funciona um fenômeno. Tom curioso e acessível, que o espectador sai sabendo algo novo. EVITE temas bizarros,
macabros, mortes misteriosas, crimes, assombrações e terror. Dê para ilustrar com imagens/vídeos reais de bancos
gratuitos (paisagens, natureza, espaço, cidades, objetos, fotos históricas).
Responda: {"ideias": [{"tema": "...", "angulo": "a virada que prende", "gancho": "frase de abertura (máx. 14 palavras)",
"visual": "o que dá para mostrar"}]}"""

    def _criterio_visual(self) -> str:
        return "visual (dá para ilustrar com mídia real gratuita?)"

    def _regras_roteiro(self) -> str:
        """Regras do formato que também valem nas reescritas (o formato explicativo usa para os visuais)."""
        return ""

    # -------------------------------------------------------------- roteiro
    def _formato_roteiro(self) -> str:
        return ('{"titulo": "título curto com 1-2 *palavras-chave*", '
                '"assunto_en": "assunto principal EM INGLÊS para achar fotos reais (ex.: Dyatlov Pass incident)", '
                '"contexto": "época, lugar e clima visual (ex.: Montes Urais, Rússia, 1959, inverno)", '
                '"estilo_visual": "UM estilo de imagem EM INGLÊS para todas as cenas (ex.: moody cinematic photo, '
                'cold blue tones, 35mm film grain)", '
                '"ganchos_alternativos": ["4 versões alternativas da fala da cena 1, cada uma com uma fórmula '
                'diferente"], "fontes": ["2 a 4 fontes confiáveis dos fatos (instituições/publicações, sem links)"], '
                '"cenas": [{"texto": "fala da cena", '
                '"busca_video": "2-4 palavras EM INGLÊS de uma cena filmável (ex.: stormy ocean night)", '
                '"busca_imagem": "assunto real EM INGLÊS para arquivos de fotos (ex.: Krakatoa 1883 eruption)", '
                '"prompt_ia": "prompt EM INGLÊS de ilustração cinematográfica vertical, sem texto", '
                '"destaque": "até 3 palavras ou número para piscar na tela (na cena 1: um texto curto DIFERENTE da '
                'fala, que funcione com o som desligado), ou vazio", '
                f'"camera": "uma de: {", ".join(CAMERAS)}"}}]}}')

    def _roteiro(self, ideia: dict, duracao: int) -> dict:
        palavras = int(duracao * 2.2)
        dados = self.llm.json(f"""Escreva o roteiro de um YouTube Short sobre: {ideia['tema']}
Ângulo: {ideia.get('angulo') or 'o fato mais surpreendente'}. Gancho sugerido: {ideia.get('gancho') or '(crie um)'}
Duração narrada: {duracao}s (≈ {palavras} palavras no total, nunca mais que {palavras + 15}).

ESTRUTURA MAGNÉTICA:
1. GANCHO (cena 1): até 14 palavras, começa direto no fato mais chocante e abre um loop de curiosidade.
   Proibido: "Olá", "Neste vídeo", "Hoje vamos", "Você já se perguntou".
2. DESENVOLVIMENTO (5 a 7 cenas): 1–2 frases curtas por cena, cada uma com informação nova ou virada; números concretos.
3. FECHAMENTO (última cena): revelação/virada final + frase marcante que volta ao gancho (loop) ou provoca comentário.
Escreva números como seriam falados. Cada cena precisa de um visual concreto e diferente das outras.
Use ponto final para criar pausas (vírgulas quase não pausam na voz). Frases de até 25 palavras.
Nada de "se inscreve"/"deixa o like" (corta a retenção). A ÚLTIMA frase pede um comentário de UMA só palavra
ligado ao tema (ex.: "Comenta SIM se sabias disto", "Comenta a palavra MISTÉRIO") e deixa o espectador com vontade de
rever o início (loop).
Fórmulas de gancho para a cena 1 e para os ganchos_alternativos: {json.dumps(FORMULAS_GANCHO, ensure_ascii=False)}

Responda só com JSON: {self._formato_roteiro()}""", self.system)
        return self._escolher_gancho(self._validar_roteiro(dados))

    def _escolher_gancho(self, roteiro: dict) -> dict:
        """Pontua o gancho atual e as alternativas (hookscore em português) e fica com o melhor."""
        atual = roteiro["cenas"][0]["texto"]
        candidatos = [atual] + [g for g in roteiro.get("ganchos_alternativos", []) if g and g != atual]
        if len(candidatos) < 2:
            return roteiro
        melhor, nota = melhor_gancho(candidatos)
        nota_atual = melhor_gancho([atual])[1]["nota"]
        if melhor != atual and nota["nota"] >= nota_atual + 5:
            roteiro["cenas"][0]["texto"] = melhor
            log.info(f"🎣 Gancho trocado ({nota_atual} → {nota['nota']}/100): {melhor}")
        else:
            log.info(f"🎣 Gancho mantido ({nota_atual}/100; ponto fraco: {melhor_gancho([atual])[1]['fraca']})")
        return roteiro

    def _validar_roteiro(self, dados) -> dict:
        if not isinstance(dados, dict) or not isinstance(dados.get("cenas"), list):
            raise ShortsError("A IA não devolveu um roteiro válido (provável sobrecarga). Tente mais tarde.")
        cenas = []
        for i, c in enumerate(dados["cenas"]):
            if not isinstance(c, dict) or not str(c.get("texto", "")).strip():
                continue
            camera = str(c.get("camera", "")).lower()
            cenas.append({
                "texto": limpar_fala(str(c["texto"])),
                "busca_video": str(c.get("busca_video") or "").strip()[:60],
                "busca_imagem": str(c.get("busca_imagem") or "").strip()[:80],
                "prompt_ia": str(c.get("prompt_ia") or "").strip()[:500],
                "destaque": emoji_safe(str(c.get("destaque") or "")).replace("*", "")[:28].upper(),
                "camera": camera if camera in CAMERAS else ("tremor" if i == 0 else CAMERAS[i % len(CAMERAS)]),
            })
        if len(cenas) < 4:
            raise ShortsError("Roteiro curto demais; a IA será consultada de novo na próxima execução.")
        return {"titulo": emoji_safe(str(dados.get("titulo") or cenas[0]["texto"][:50])),
                "assunto_en": str(dados.get("assunto_en") or "").strip()[:80],
                "contexto": str(dados.get("contexto") or "").strip()[:160],
                "estilo_visual": str(dados.get("estilo_visual") or "").strip()[:200],
                "ganchos_alternativos": [limpar_fala(str(g)) for g in dados.get("ganchos_alternativos") or []
                                         if str(g).strip()][:5],
                "fontes": [emoji_safe(str(f))[:80] for f in dados.get("fontes") or [] if str(f).strip()][:5],
                "cenas": cenas}

    def _checagens_extra(self, roteiro: dict) -> list[str]:
        """Problemas objetivos próprios do formato (lista vazia = passou)."""
        return []

    def _criticar_e_revisar(self, roteiro: dict, duracao: int) -> tuple[dict, float]:
        minimo = self.cfg.agente_nota_minima
        nota = 0.0
        for rodada in range(3):
            palavras = sum(len(c["texto"].split()) for c in roteiro["cenas"])
            alvo = int(duracao * 2.2)
            automaticos = checar_roteiro([c["texto"] for c in roteiro["cenas"]], alvo) + self._checagens_extra(roteiro)
            if automaticos:
                log.info(f"🔍 Checagem automática: {'; '.join(automaticos)[:220]}")
            critica = self.llm.json(f"""Você é um editor de retenção implacável. Avalie este roteiro de Short ({palavras} palavras;
qualquer tamanho entre {alvo - 30} e {alvo + 15} palavras é adequado, não penalize dentro dessa faixa).
Dê notas de 0 a 10 para: gancho, retencao, clareza, ritmo, precisao_factual.
Aponte frases fracas, fatos duvidosos ou inventados, e cenas com visual repetido ou impossível de ilustrar.
"fatos_duvidosos" é só o que for FALSO ou exagerado; um fato verdadeiro e surpreendente não é duvidoso.
{self.contexto_critica}
Problemas já detectados automaticamente (inclua-os): {json.dumps(automaticos, ensure_ascii=False) if automaticos else "nenhum"}
Roteiro: {json.dumps(roteiro, ensure_ascii=False)}
Responda: {{"notas": {{"gancho": 0, "retencao": 0, "clareza": 0, "ritmo": 0, "precisao_factual": 0}},
"media": 0.0, "problemas": ["..."], "fatos_duvidosos": ["..."]}}""", self.system) or {}
            try:
                notas = critica.get("notas") or {}
                nota = float(critica.get("media") or sum(map(float, notas.values())) / max(1, len(notas)))
                duvidosos = [f for f in critica.get("fatos_duvidosos") or [] if str(f).strip()]
                graves = [p for p in automaticos if p.startswith(self.PROBLEMAS_GRAVES)]
                if float(notas.get("precisao_factual", 10)) < 8 or duvidosos or graves:
                    nota = min(nota, minimo - 0.5)  # fato duvidoso ou abertura fraca sempre força reescrita
                if automaticos:
                    critica.setdefault("problemas", [])
                    critica["problemas"] = list(automaticos) + list(critica["problemas"])
            except (TypeError, ValueError, ZeroDivisionError):
                nota = minimo
            log.info(f"📝 Rodada {rodada + 1}: nota {nota:.1f}/10" +
                     (f" · problemas: {'; '.join(map(str, critica.get('problemas', [])[:3]))}" if critica.get("problemas") else ""))
            if nota >= minimo:
                break
            if rodada == 2:
                duvidosos = [f for f in critica.get("fatos_duvidosos") or [] if str(f).strip()]
                if duvidosos:  # última chance: corrige só os fatos, sem mexer no resto
                    corrigido = self.llm.json(f"""Corrija SOMENTE estas frases com fatos duvidosos ou exagerados, deixando-as
verdadeiras e verificáveis (suavize o exagero, ex.: "pouquíssimas pessoas conseguiram"). Não mude o resto do roteiro:
mesmas cenas, mesmo tamanho, mesma história e o mesmo visual de cada cena.
Fatos duvidosos: {json.dumps(duvidosos, ensure_ascii=False)}
Roteiro: {json.dumps(roteiro, ensure_ascii=False)}
{self._regras_roteiro()}
Responda só com JSON no mesmo formato: {self._formato_roteiro()}""", self.system)
                    try:
                        roteiro = self._validar_roteiro(corrigido)
                        log.info(f"🔧 Fatos corrigidos na versão final: {'; '.join(map(str, duvidosos))[:200]}")
                    except ShortsError:
                        log.warning("Correção final de fatos falhou; mantendo a versão anterior.")
                break
            revisado = self.llm.json(f"""Reescreva o roteiro corrigindo TODOS os problemas apontados, mantendo a estrutura
magnética (gancho → desenvolvimento → fechamento). TAMANHO: entre {alvo - 15} e {alvo + 10} palavras no total
(o atual tem {palavras}) e pelo menos {len(roteiro['cenas'])} cenas: não encurte a história para resolver problemas.
Corrija ou suavize qualquer fato duvidoso.
Crítica: {json.dumps(critica, ensure_ascii=False)}
Roteiro atual: {json.dumps(roteiro, ensure_ascii=False)}
{self._regras_roteiro()}
Responda só com JSON: {self._formato_roteiro()}""", self.system)
            try:
                roteiro = self._escolher_gancho(self._validar_roteiro(revisado))
            except ShortsError:
                log.warning("Revisão inválida; mantendo a versão anterior.")
                break
        return roteiro, round(nota, 1)

    # ----------------------------------------------------------------- tempo
    @staticmethod
    def _tempos_cenas(cenas: list[dict], palavras, total: float) -> list[tuple[float, float]]:
        inicios, cursor = [], 0
        for i, c in enumerate(cenas):
            if i == 0 or not palavras:
                inicios.append(0.0 if i == 0 else i * total / len(cenas))
            else:
                inicios.append(max(0.0, palavras[min(cursor, len(palavras) - 1)].inicio - 0.08))
            cursor += len(c["texto"].split())
        return [(ini, inicios[i + 1] if i + 1 < len(inicios) else total) for i, ini in enumerate(inicios)]

    # ----------------------------------------------------------------- mídia
    def _folha_contato(self, candidatos: list[Candidato], previas: list[bytes]) -> Image.Image:
        cols, w, h = 4, 240, 360
        linhas = (len(candidatos) + cols - 1) // cols
        folha = Image.new("RGB", (cols * w, linhas * h), (20, 20, 24))
        d = ImageDraw.Draw(folha)
        f = fonte(44)
        for i, (c, b) in enumerate(zip(candidatos, previas)):
            try:
                img = ImageOps.fit(Image.open(io.BytesIO(b)).convert("RGB"), (w - 6, h - 6), Image.LANCZOS)
            except Exception:  # noqa: BLE001
                continue
            x, y = (i % cols) * w + 3, (i // cols) * h + 3
            folha.paste(img, (x, y))
            rotulo = f"{i + 1}" + (" VIDEO" if c.tipo == "video" else "")
            d.rectangle([x, y, x + 34 + (110 if c.tipo == "video" else 0), y + 52], fill=(0, 0, 0))
            d.text((x + 6, y + 2), rotulo, font=f, fill=(255, 225, 77))
        return folha

    def _escolher_visual(self, cena: dict, roteiro: dict, candidatos: list[Candidato], dica: str = "",
                         previas_prontas: dict | None = None) -> Candidato | None:
        if not candidatos:
            return None
        previas = [(previas_prontas or {}).get(c.chave) or self.fontes.baixar_previa(c) for c in candidatos]
        validos = [(c, p) for c, p in zip(candidatos, previas) if p]
        if not validos:
            return None
        if not self.llm.tem_visao:
            return validos[0][0]
        cands, prevs = zip(*validos)
        folha = self._folha_contato(list(cands), list(prevs))
        # formatos com cortes rápidos pedem um 2.º plano por cena (outro candidato bom, de enquadramento diferente)
        pede_segunda = self.DUAS_TOMADAS and len(cands) > 2
        formato = ('{"escolha": número (0 = nenhum), "segunda": número de OUTRO candidato também bom, com '
                   'enquadramento diferente, para um 2.º plano da mesma cena (0 = nenhum), "motivo": "..."}'
                   if pede_segunda else '{"escolha": número (0 = nenhum), "motivo": "..."}')
        extra = f"\nATENÇÃO, o revisor reprovou a versão anterior por: {dica}\n" if dica else ""
        intencao = (f"\nO que esta cena deveria mostrar (ideal; vale o equivalente mais próximo): {cena['prompt_ia'][:300]}"
                    if cena.get("prompt_ia") else "")
        resposta = self.llm.json(f"""Vídeo: "{roteiro['titulo']}" — assunto: {roteiro.get('assunto_en') or roteiro['titulo']}
Contexto (época/lugar/clima): {roteiro.get('contexto') or 'não informado'}
Fala desta cena: "{cena['texto']}"{intencao}{extra}
A imagem mostra {len(cands)} candidatos numerados. Escolha o que melhor ILUSTRA A FALA num Short vertical, com clima
cinematográfico. REJEITE: texto/legendas/marcas d'água/logos; documentos, páginas escritas, recortes de jornal;
colagens/montagens/grades com várias fotos; mapas, imagens de satélite, gráficos, diagramas, telas;
qualquer coisa anacrônica (equipamento, roupas ou carros modernos numa história antiga); pessoas sorrindo para a câmera
em tema sombrio; imagens escuras demais ou de baixa qualidade; o que não tem relação com a fala.{self._regras_visuais()}
Foto real do próprio caso/lugar vale mais que imagem genérica. Em empate, prefira VIDEO. Se nenhum serve, responda 0 —
é melhor repetir a imagem de outra cena do que usar uma ruim.
Responda: {formato}""", self.system, imagens=[folha]) or {}
        try:
            n = int(resposta.get("escolha", 1))
        except (TypeError, ValueError):
            n = 1
        if n <= 0 or n > len(cands):
            log.info(f"   nenhum candidato serviu ({str(resposta.get('motivo', ''))[:90]})")
            return None
        if pede_segunda:
            try:
                n2 = int(resposta.get("segunda") or 0)
            except (TypeError, ValueError):
                n2 = 0
            if 1 <= n2 <= len(cands) and n2 != n and cands[n2 - 1].chave != cands[n - 1].chave:
                self.__dict__.setdefault("_segundas", {})[cena["texto"]] = cands[n2 - 1]
        return cands[n - 1]

    def _regras_visuais(self) -> str:
        """Regras extra do formato para a escolha das imagens (texto que começa com quebra de linha, ou vazio)."""
        return ""

    def _selecionar(self, roteiro: dict, indices: list[int], usados: set[str], dica: str = "") -> list | dict:
        """Escolhe a mídia das cenas em `indices`. Lista completa na 1ª vez; dicionário {cena: mídia} no reparo."""
        resultado: dict[int, Candidato | None] = {}
        modo = self.cfg.visual_modo if self.cfg.visual_modo in ("auto", "ia", "real") else "auto"
        usar_ia = self.fontes.tem_ia and modo != "real"
        buscas: dict[int, tuple[list[Candidato], dict]] = {}
        if not (modo == "ia" and usar_ia):
            # busca + prévias de TODAS as cenas em paralelo; só a avaliação visual (IA) fica em sequência
            def buscar(i: int):
                cena = roteiro["cenas"][i]
                cands = self.fontes.candidatos(cena["busca_video"], cena["busca_imagem"], roteiro.get("assunto_en", ""))
                with ThreadPoolExecutor(max_workers=6) as ex:
                    previas = dict(zip([c.chave for c in cands], ex.map(self.fontes.baixar_previa, cands)))
                return i, cands, previas
            inicio = time.time()
            with ThreadPoolExecutor(max_workers=4) as ex:
                for i, cands, previas in ex.map(buscar, indices):
                    buscas[i] = (cands, previas)
            log.info(f"   {sum(len(c) for c, _ in buscas.values())} candidatos de {len(indices)} cenas "
                     f"em {time.time() - inicio:.0f}s")
        for i in indices:
            cena = roteiro["cenas"][i]
            self.__dict__.setdefault("_segundas", {}).pop(cena["texto"], None)
            escolha = None
            if i in buscas:
                cands, previas = buscas[i]
                cands = [c for c in cands if c.chave not in usados]
                escolha = self._escolher_visual(cena, roteiro, cands, dica, previas)
            if escolha is None and usar_ia and cena.get("prompt_ia"):
                escolha = self._imagem_ia(cena, roteiro, dica)
            if escolha is None and i not in buscas and modo == "ia" and not getattr(self, "SO_IA", False):
                # modo IA: se a imagem falhou, procura mídia real para essa cena em vez de a deixar vazia
                cands = self.fontes.candidatos(cena["busca_video"], cena["busca_imagem"], roteiro.get("assunto_en", ""))
                cands = [c for c in cands if c.chave not in usados]
                escolha = self._escolher_visual(cena, roteiro, cands, dica)
            if escolha and escolha.fonte == "ia" and self.cfg.higgsfield_animar:
                animado = self.fontes.animar(escolha, f"{cena['prompt_ia']}. Slow cinematic camera movement, subtle "
                                                      f"natural motion, no text")
                escolha = animado or escolha
            if escolha:
                usados.add(escolha.chave)
                log.info(f"   cena {i + 1}: {escolha.fonte} · {escolha.credito[:70]}")
            else:
                log.info(f"   cena {i + 1}: sem mídia adequada")
            resultado[i] = escolha
        if dica:
            return resultado
        return [resultado.get(i) for i in range(len(roteiro["cenas"]))]

    def _imagem_ia(self, cena: dict, roteiro: dict, dica: str = "") -> Candidato | None:
        """Gera a imagem da cena no estilo único do vídeo; a IA com visão confere e, se reprovar, gera de novo."""
        estilo = roteiro.get("estilo_visual") or "moody cinematic photograph, dramatic lighting, film grain"
        base = (f"{cena['prompt_ia']}. Style: {estilo}. Vertical 9:16 composition, main subject centered, "
                f"highly detailed, no text, no letters, no watermark, no logo")
        for tentativa in range(2):
            prompt = base if tentativa == 0 else base + ", different composition, clearer subject"
            cand = self.fontes.gerar_ia(prompt)
            if cand is None:
                return None
            if not self.llm.tem_visao or self._escolher_visual(cena, roteiro, [cand], dica):
                return cand
            log.info("   imagem de IA reprovada pela revisão visual; gerando outra")
        return None

    def _preparar(self, roteiro: dict, escolhidos: list, tempos: list[tuple[float, float]], pasta: Path):
        trabalho = pasta / "midia"
        trabalho.mkdir(exist_ok=True)
        # com pouca mídia boa, a animação em papel (sempre consistente) fica mais profissional que repetir fotos
        if sum(1 for e in escolhidos if e) < max(2, round(len(escolhidos) * 0.6)):
            return [], [], False
        # cenas sem mídia reaproveitam a vizinha mais próxima (com outro movimento de câmera)
        final = list(escolhidos)
        for i in range(len(final)):
            if final[i] is None:
                final[i] = next((escolhidos[j] for j in sorted(range(len(escolhidos)), key=lambda j: abs(j - i))
                                 if escolhidos[j] is not None), None)
        cenas: list[CenaCine] = []
        creditos: list[str] = []
        usou_ia = False
        for i, (cena, cand, (ini, fim)) in enumerate(zip(roteiro["cenas"], final, tempos)):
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
                if not cenas:
                    return [], [], False
                anterior = cenas[-1]
                cenas.append(CenaCine(i, ini, fim, anterior.tipo, anterior.arquivo, CAMERAS[(i + 3) % len(CAMERAS)],
                                      cena["destaque"], anterior.credito))
                continue
            cenas.append(CenaCine(i, ini, fim, cand.tipo, preparado, camera, cena["destaque"], cand.credito))
            credito = cand.credito + (f" — {cand.pagina}" if cand.pagina else "")
            if cand.credito and credito not in creditos:
                creditos.append(credito)
            usou_ia = usou_ia or cand.fonte == "ia"
        return cenas, creditos, usou_ia

    def _renderizar(self, cenas_cine, roteiro, narr, mix_wav: Path, total: float, video: Path, capa: Path) -> None:
        with etapa(log, f"Renderizando {int(total * self.cfg.fps)} quadros"):
            if cenas_cine:
                renderizar_cine(self.cfg, cenas_cine, narr.palavras, mix_wav, total, video, capa)
            else:
                log.warning("Pouca mídia boa encontrada: usando a animação em papel 2.5D.")
                self._render_papel(roteiro, narr, mix_wav, total, video, capa)

    def _mapear_papel(self, roteiro: dict, dica: str = "") -> list[dict]:
        """A IA traduz cada cena para o catálogo da animação em papel, com coerência visual."""
        from .animator import CENARIOS, EMOCOES, OBJETOS
        dados = self.llm.json(f"""Este Short será animado no estilo papel 2.5D, com um catálogo LIMITADO.
Cenários: {json.dumps(CENARIOS, ensure_ascii=False)}
Objetos: {json.dumps(OBJETOS, ensure_ascii=False)}
Emoções do narrador: {", ".join(EMOCOES)}
Para cada cena escolha o cenário e o objeto que melhor representam a fala (literal ou simbolicamente) e a emoção do
narrador. Respeite a época e o lugar ({roteiro.get('contexto') or roteiro['titulo']}): "cidade" é moderna, não use em
temas antigos. Use de 2 a 3 cenários diferentes no vídeo (nunca um só) e varie os objetos entre cenas vizinhas.
{("O REVISOR REPROVOU a versão anterior por: " + dica + " — corrija isso.") if dica else ""}
Cenas: {json.dumps([c["texto"] for c in roteiro["cenas"]], ensure_ascii=False)}
Responda: {{"cenas": [{{"cenario": "...", "objeto": "...", "emocao": "..."}}]}} (uma por cena, na mesma ordem)""",
                              self.system) or {}
        mapa = dados.get("cenas") if isinstance(dados, dict) else None
        if not isinstance(mapa, list):
            log.warning("IA não mapeou as cenas; usando palavras-chave (com continuidade entre cenas).")
        res = []
        anterior = ("abismo", "interrogacao")
        for i, c in enumerate(roteiro["cenas"]):
            m = mapa[i] if isinstance(mapa, list) and i < len(mapa) and isinstance(mapa[i], dict) else {}
            cen_auto, obj_auto = visual_por_palavras(c["texto"] + " " + c.get("busca_video", ""), i, padrao=anterior)
            anterior = (m.get("cenario") if m.get("cenario") in CENARIOS else cen_auto, obj_auto)
            res.append({
                "cenario": m.get("cenario") if m.get("cenario") in CENARIOS else cen_auto,
                "objeto": m.get("objeto") if m.get("objeto") in OBJETOS else obj_auto,
                "emocao": m.get("emocao") if m.get("emocao") in EMOCOES else ("surpreso" if i == 0 else "pensativo"),
            })
        return res

    def _render_papel(self, roteiro: dict, narr, mix_wav: Path, total: float, video: Path, capa: Path,
                      dica: str = "") -> None:
        cenas = []
        for c, m in zip(roteiro["cenas"], self._mapear_papel(roteiro, dica)):
            cenas.append(Cena(c["texto"], m["cenario"], m["objeto"], m["emocao"], c["camera"], c["destaque"]))
        rot = Roteiro(roteiro["titulo"], roteiro["titulo"], cenas)
        anim = Animador(self.cfg)
        env = sound.envelope(sound.carregar(self.cfg, narr.audio), self.cfg.fps)
        anim.renderizar(anim.montar_cenas(rot, narr, total), narr, mix_wav, env, total, video, capa)

    # --------------------------------------------------------------- revisão
    def _qa_video(self, video: Path, total: float, roteiro: dict, tempos: list[tuple[float, float]]) -> dict:
        if not self.llm.tem_visao:
            return {"aprovado": True, "nota": None, "problemas": [], "cenas_ruins": [],
                    "obs": "sem IA com visão; revisão pulada"}
        fracoes = (0.02, 0.2, 0.38, 0.56, 0.74, 0.92)
        quadros, cena_do_quadro = [], []
        for frac in fracoes:
            t = total * frac
            destino = video.with_name(f".qa_{frac}.jpg")
            subprocess.run([self.cfg.ffmpeg, "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(video),
                            "-frames:v", "1", "-vf", "scale=300:533", str(destino)], check=False)
            if destino.exists():
                quadros.append(Image.open(destino).convert("RGB"))
                destino.unlink()
                cena_do_quadro.append(next((i for i, (a, b) in enumerate(tempos) if a <= t < b), len(tempos) - 1))
        if not quadros:
            return {"aprovado": False, "nota": 0, "problemas": ["não consegui ler quadros do vídeo"], "cenas_ruins": []}
        tira = Image.new("RGB", (300 * len(quadros), 533))
        d = ImageDraw.Draw(tira)
        for i, q in enumerate(quadros):
            tira.paste(q, (i * 300, 0))
            d.rectangle([i * 300, 0, i * 300 + 40, 44], fill=(0, 0, 0))
            d.text((i * 300 + 8, 2), str(i + 1), font=fonte(36), fill=(255, 225, 77))
        falas = "\n".join(f'{i + 1}: "{roteiro["cenas"][c]["texto"][:140]}"' for i, c in enumerate(cena_do_quadro)
                          if c < len(roteiro["cenas"]))
        r = self.llm.json(f"""Estes são {len(quadros)} quadros numerados, em ordem, de um YouTube Short sobre "{roteiro['titulo']}"
(contexto: {roteiro.get('contexto') or 'não informado'}). Revise como um editor antes de publicar:
legendas legíveis? quadros pretos, escuros demais, distorcidos, com marca d'água, texto estranho, conteúdo impróprio,
anacronismos ou imagens que não combinam com o tema? O quadro 1 prende a atenção?
O que a narração diz em cada quadro:
{falas}
Um quadro cuja IMAGEM contradiz a fala (ex.: mar quando a fala é sobre um avião a cair na selva; cascata de postal
quando a fala é sobre feridas) é um quadro ruim. Uma imagem que evoca o ambiente da fala sem a mostrar à letra é normal.
Seja exigente: um Short profissional não mostra documentos de texto ocupando a tela, colagens, gráficos, imagens
irrelevantes ou de baixa resolução. Se 2 ou mais quadros tiverem esses problemas, reprove.
ATENÇÃO: a legenda do meio da tela é dinâmica, palavra a palavra, em blocos de 2 a 4 palavras; ver só um pedaço da
frase num quadro (ex.: "a região na") é o comportamento normal, NÃO é erro. O texto do topo é o destaque da cena.
{self.qa_contexto}
Responda: {{"aprovado": true/false, "nota": 0-10, "problemas": ["..."], "quadros_ruins": [números dos quadros com problema de IMAGEM]}}
Reprove só por problema grave.""", self.system, imagens=[tira]) or {}
        ruins = set()
        for n in r.get("quadros_ruins") or []:
            try:
                if 1 <= int(n) <= len(cena_do_quadro):
                    ruins.add(cena_do_quadro[int(n) - 1])
            except (TypeError, ValueError):
                continue
        try:
            nota = float(r.get("nota")) if r.get("nota") is not None else None
        except (TypeError, ValueError):
            nota = None
        aprovado = bool(r.get("aprovado", True)) and (nota is None or nota >= 6)
        resultado = {"aprovado": aprovado, "nota": nota, "problemas": r.get("problemas", []), "cenas_ruins": sorted(ruins)}
        log.info(f"🔎 Revisão: nota {nota} · {'aprovado' if aprovado else 'REPROVADO'}"
                 + (f" · {'; '.join(map(str, resultado['problemas'][:3]))[:260]}" if resultado["problemas"] else ""))
        return resultado

    # -------------------------------------------------------------- pacote
    def _metadados(self, roteiro: dict, creditos: list[str]) -> dict:
        """Título, descrição e tags com as regras de SEO de Shorts (youtube-marketing-skills / yt-package)."""
        texto = " ".join(c["texto"] for c in roteiro["cenas"])
        dados = self.llm.json(f"""Crie a publicação deste YouTube Short em {_idioma_texto(self.cfg)}.
Roteiro: {texto}
Regras de SEO para Shorts:
- "palavra_chave": o termo que alguém pesquisaria para achar este vídeo (ex.: nome do lugar/caso);
- "titulo": CURTO, no máximo 6 palavras (até 50 caracteres), com a palavra-chave em MAIÚSCULAS; gera curiosidade
  sem mentir e sem repetir a primeira frase do vídeo; no máximo 2 palavras em MAIÚSCULAS; pode ter 1 emoji no fim;
- "descricao": a 1ª frase (os primeiros 150 caracteres, que aparecem antes do "mais") contém a palavra-chave e
  reforça o gancho; depois 1 ou 2 frases + uma pergunta para os comentários;
- "tags": 5 a 8 termos, do mais específico ao mais amplo, cada um com até 30 caracteres;
- "hashtags": 2 a 3 MUITO específicas do nicho/tema (hashtags genéricas confundem o público-alvo); #shorts é posto
  à parte.
Responda: {{"palavra_chave": "...", "titulo": "...", "descricao": "...", "tags": ["..."], "hashtags": ["#shorts"]}}""",
                              self.system) or {}
        titulo = ajustar_titulo(str(dados.get("titulo") or roteiro["titulo"]))
        hashtags = [h if str(h).startswith("#") else f"#{h}" for h in dados.get("hashtags", [])][:3] or ["#shorts"]
        hashtags = [re.sub(r"\s+", "", h) for h in hashtags]
        if "#shorts" not in [h.lower() for h in hashtags]:
            hashtags.append("#shorts")
        descricao = str(dados.get("descricao") or texto[:200]).strip()
        descricao += "\n\n" + " ".join(hashtags)
        if roteiro.get("fontes"):
            descricao += "\n\nFontes: " + "; ".join(roteiro["fontes"])
        if creditos:
            descricao += "\n\nCréditos das imagens/vídeos:\n" + "\n".join(f"• {c}" for c in creditos)
        descricao += "\n\nNarração com voz sintética. Trilha sonora original."
        palavra = str(dados.get("palavra_chave") or "").strip()
        tags = ajustar_tags(([palavra] if palavra else []) + [str(t) for t in dados.get("tags", [])])
        return {"titulo": titulo, "descricao": descricao, "tags": tags, "hashtags": hashtags, "palavra_chave": palavra}
