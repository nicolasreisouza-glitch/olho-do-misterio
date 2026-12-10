"""Agente de VÍDEOS LONGOS (8–12 min, 16:9) para o YouTube — canal faceless "dark".

Reaproveita o cérebro do agente de Shorts (voz, busca de mídia com visão, render cinematográfico,
publicação) e muda o que é diferente num vídeo longo. O que se aprendeu nos tutoriais estudados:
  • tema validado: parte de vídeos "outlier" do nicho (muito acima da média), não de ideias inventadas;
  • cold open de 20–30 s com comparação/estatística chocante ("Tu pesas 70 kg, ele pesava 300…");
  • promessa clara do que o espectador vai ganhar se ficar até ao fim;
  • capítulos curtos, cada um abre uma pergunta que só se fecha no seguinte (open loops) e há um
    "re-hook" a cada 60–90 s;
  • 1 cena (≈ 6–9 s) = 1 visual concreto; a mídia entra exatamente quando a voz fala dela;
  • miniatura com 2–4 palavras gigantes + imagem forte; título até 60–70 caracteres;
  • descrição com capítulos (00:00 …) para o Google/YouTube mostrarem os momentos-chave.
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace
import re
import subprocess
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from . import sound
from .agent import CAMERAS, Agente, ResultadoAgente, _idioma_texto
from .animator import colar
from .cinematic import renderizar_cine
from .config import Config
from .logger import ShortsError, banner, etapa, get_logger
from .qualidade import FORMULAS_GANCHO, ajustar_tags, ajustar_titulo, melhor_gancho
from .research import slug
from .textfx import emoji_safe, fonte, render_texto
from .voice import Voz, salvar_srt

log = get_logger("longo")
PALAVRAS_POR_MIN = 150  # yt-script: estimativa de duração a 150 palavras por minuto
MIN_MINUTOS = int(os.getenv("LONGO_MIN_MINUTOS", "13"))  # nenhum vídeo longo sai com menos do que isto
# canal do YouTube NÃO verificado só aceita vídeos até 15 min ("o vídeo é demasiado longo"): fica abaixo disso.
# Depois de verificar o canal (youtube.com/verify), sobe-se com a variável LONGO_MAX_MINUTOS (ex.: 25).
MAX_MINUTOS = float(os.getenv("LONGO_MAX_MINUTOS", "14.8"))
# o estilo do vídeo de referência (ilustração de BD, consistente em todas as cenas); muda com LONGO_ESTILO no .env
ESTILO_PADRAO = os.getenv("LONGO_ESTILO") or ("hand-drawn comic book illustration, bold ink outlines, textured "
                                              "paper, muted earthy colors with cold blue night tones, expressive "
                                              "cartoon characters, cinematic lighting")

# perfis dos canais de vídeos longos, cada um com a animação desenhada por código (modules/desenho.py)
PERFIS = {
    "guerra": {
        "nome": "Guerras e batalhas explicadas",
        "nicho": "história militar: guerras, batalhas, impérios e generais explicados com animação",
        "busca": "battle explained animated history",
        "minutos": 14,
        "ideias": "uma guerra, batalha, campanha ou invasão REAL e famosa (ou pouco conhecida mas épica), com forças, "
                  "líderes, mapas e uma viragem clara. Prefere: batalhas decisivas, cercos, invasões, erros de "
                  "generais, guerras que mudaram fronteiras",
        "regras": """FORMATO: documentário de história animado (estilo canais "Ampulheta"/Countryballs), em narrativa.
Explica a guerra/batalha como uma história: CONTEXTO (porque começou, quem são os lados, mapa) → FORÇAS (números de
soldados, armas, líderes) → FASES da batalha em ordem (movimentos de tropas, erros, golpes de génio) → VIRAGEM →
DESFECHO (baixas, quem ganhou) → CONSEQUÊNCIAS (fronteiras, impérios, o que mudou até hoje).
Usa números concretos (soldados, mortos, datas, distâncias) e detalhes humanos (fome, frio, medo, cartas, ordens).
O espectador tem de VER a batalha: descreve as posições e os movimentos (quem estava à esquerda, quem flanqueou, por
onde entrou a cavalaria) para que cada fase possa ser mostrada num mapa tático animado.
GANCHO LETAL (0–5 s): a primeira frase põe o espectador DENTRO do perigo, no pior momento da batalha (ex.: "Dez mil
homens. Uma ponte. E o rio a subir atrás deles."), sem apresentação; logo a seguir a pergunta que só o fim responde.
LENTE DE SOBREVIVÊNCIA: conta a batalha como um thriller de sobrevivência. Segue 1 ou 2 pessoas reais (um soldado, um
comandante) para o espectador sentir o frio, a fome, a lama, o medo e o peso de cada ordem; mostra as ESCOLHAS SOB
PRESSÃO (o que o general arriscou, o que podia ter corrido mal) e as consequências, com causa → efeito.
Cada capítulo é um ato com uma VIRAGEM e acaba num perigo em aberto; a tensão sobe até ao clímax. A cada 60–90 s um
re-hook ("Mas havia um problema que ninguém viu…").
Nada inventado: incerteza histórica = "os historiadores estimam". Tom firme e envolvente, frases curtas (até 22 palavras),
números escritos como se falam. Ponto final cria pausa.""",
    },
    "ese": {
        "nome": "E se…? (ciência)",
        "nicho": "cenários hipotéticos 'E se…?' explicados com ciência, matemática e história",
        "busca": "what if scenario explained animated",
        "minutos": 15,
        "ideias": "um cenário hipotético 'E se…?' com o ESPECTADOR no centro (ex.: 'E se fosses a última pessoa na Terra?', "
                  "'Podem 2 pessoas repovoar a Terra?', 'E se acordasses em 1500 com um telemóvel?'), respondido com "
                  "ciência real, contas simples, casos históricos e um número final surpreendente",
        "regras": """FORMATO: estilo Awaken Studios / Kurzgesagt simplificado. Começa com "Imagina que…/Acordas numa segunda
e…" (o espectador vive o cenário), faz a PERGUNTA central, e depois escala a complexidade: 1) a conta simples (contas
com números concretos), 2) o problema escondido (biologia, física, psicologia), 3) casos REAIS da história ou da natureza
que provam o ponto, 4) o número/resposta final surpreendente, 5) fecho irónico que volta ao início e uma pergunta ao
espectador ("e tu, quem levavas?"). Tom calmo, curioso, com humor leve; frases curtas (até 22 palavras), números
escritos como se falam. Nada inventado: estimativa = "os cientistas estimam". A cada 60–90 s um re-hook.""",
    },
}


class AgenteLongo(Agente):
    @staticmethod
    def _trilha_longa(total: float, tempos: list, inicio_cap: list[int], seed: int):
        """Música de tensão que sobe capítulo a capítulo (o penúltimo é o clímax; o final acalma) + vento baixo."""
        limites = [0.0] + [tempos[i][0] for i in inicio_cap] + [total]
        n_caps = len(limites) - 1
        tensao = []
        for k in range(n_caps):
            nivel = 2 if k == 0 else 2 if k == n_caps - 1 else min(5, 2 + round(3 * k / max(1, n_caps - 2)))
            tensao.append((limites[k], limites[k + 1], nivel))
        musica = sound.trilha_sobrevivencia(total, tensao, None, seed=seed % 1000, ritmo=0.5)
        vento = sound.ambiencia("vento", total, seed=seed % 997)
        mix = musica * 0.75 + vento * 0.35
        return (mix / (float(abs(mix).max()) or 1.0) * 0.9).astype("float32")

    def __init__(self, cfg: Config, perfil: str | None = None):
        self.perfil = PERFIS.get(perfil or "") if perfil else None
        self.perfil_id = perfil if self.perfil else None
        memoria = str(Path(cfg.agente_memoria).with_name(f"memoria_{perfil or 'longos'}.json"))
        # como no método do TikTok: ilustrações de IA num estilo único em TODAS as cenas quando há um gerador bom
        # (Cloudflare grátis ou Higgsfield); só com o Pollinations (lento) a IA cobre as cenas sem mídia real
        boa_ia = bool((cfg.cloudflare_account_id and cfg.cloudflare_api_token) or cfg.higgsfield_key)
        visual = os.getenv("LONGO_VISUAL") or ("ia" if boa_ia else "auto")
        fps = int(os.getenv("LONGO_FPS", "60"))
        crf = int(os.getenv("LONGO_CRF", "16"))
        # bitrate alto e constante (recomendação do YouTube para 1080p60: 12 Mbps): sem blocos no stock nem nos
        # degradês, e o YouTube recebe um original limpo para a sua própria compressão
        os.environ.setdefault("RENDER_BITRATE", os.getenv("LONGO_BITRATE", "12M"))
        os.environ.setdefault("RENDER_PRESET", "medium")
        # narração: voz neural do Gemini (grátis, expressiva) com o Edge como reserva
        tts = "gemini" if cfg.tts_provider == "auto" and cfg.gemini_api_key else cfg.tts_provider
        super().__init__(replace(cfg, width=1920, height=1080, fps=fps, crf=crf, agente_memoria=memoria,
                                 visual_modo=visual, tts_provider=tts))

    # ------------------------------------------------------------ execução
    def executar(self, nicho: str | None = None, tema: str | None = None, minutos: int | None = None,
                 publicar: bool = True, privacidade: str | None = None, preparar: bool = False,
                 retomar: Path | None = None, imagens: Path | None = None,
                 publicar_em: datetime | None = None) -> ResultadoAgente | Path:
        nicho = nicho or (self.perfil["nicho"] if self.perfil else self.cfg.agente_nicho)
        minutos = minutos or (self.perfil["minutos"] if self.perfil else 13)
        banner(f"AGENTE DE VÍDEOS LONGOS · {(self.perfil or {}).get('nome') or nicho[:45]}")
        if not self.llm.disponivel:
            raise ShortsError("O agente precisa da chave GEMINI_API_KEY no .env.")
        log.info(f"Cérebro: {self.llm.descricao} · mídia: {self.fontes.descricao()} · "
                 f"YouTube: {'conectado' if self.yt.conectado else 'não conectado'} · alvo: {minutos} min")

        if retomar:  # 2ª parte do fluxo do Google Flow: o roteiro já existe, as imagens vieram do navegador
            pasta = Path(retomar)
            roteiro = json.loads((pasta / "roteiro.json").read_text(encoding="utf-8"))
            ideia = {"tema": roteiro["titulo"]}
            log.info(f"♻️  Retomando: {roteiro['titulo']} ({len(roteiro['cenas'])} cenas)")
        elif tema:
            ideia = {"tema": tema, "angulo": "", "gancho": ""}
        else:
            with etapa(log, "Procurando vídeos outlier no nicho"):
                tendencias = self._tendencias_longas(nicho)
            with etapa(log, "Gerando e avaliando ideias"):
                ideia = self._ideia_longa(nicho, tendencias)
        if not retomar:
            log.info(f"💡 Tema: {ideia['tema']}")
            with etapa(log, "Escrevendo o roteiro por capítulos"):
                roteiro = self._roteiro_longo(ideia, minutos)
            with etapa(log, "Checando fatos"):
                roteiro = self._checar_fatos(roteiro)
            log.info(f"   {len(roteiro['cenas'])} cenas · {len(roteiro['capitulos'])} capítulos · "
                     f"{sum(len(c['texto'].split()) for c in roteiro['cenas'])} palavras")
            pasta = self.cfg.output_dir / f"longo_{slug(roteiro['titulo'])}_{time.strftime('%Y%m%d-%H%M%S')}"
            pasta.mkdir(parents=True, exist_ok=True)
            (pasta / "roteiro.json").write_text(json.dumps(roteiro, ensure_ascii=False, indent=2), encoding="utf-8")
            self._salvar_prompts(roteiro, pasta)
            if preparar:
                log.info(f"""📝 Prompts prontos: {pasta / 'prompts.txt'}
   1. Abre labs.google/flow, cola os prompts na extensão "Flow Automation" e gera as imagens.
   2. Quando estiverem todas nas Transferências, corre:
      python main.py longo --retomar "{pasta}" --imagens "PASTA_DAS_IMAGENS\"""")
                return pasta

        texto = " ".join(c["texto"] for c in roteiro["cenas"])
        with etapa(log, "Narrando"):
            narr = self._narracao_salva(pasta, texto) or Voz(self.cfg).sintetizar(texto, pasta / "narracao")
            if narr.provedor.startswith(("silêncio", "espeak")):
                raise ShortsError(f"Narração indisponível ({narr.provedor}); vídeo cancelado.")
            narr.salvar_json(pasta / "narracao_tempos.json")  # numa retomada não gasta TTS outra vez
        if narr.duracao + 1.5 > MAX_MINUTOS * 60:
            narr = self._caber_no_maximo(narr, pasta)
        if narr.duracao < MIN_MINUTOS * 60 - 20:
            raise ShortsError(f"Narração com {narr.duracao / 60:.1f} min (mínimo {MIN_MINUTOS} min); vídeo cancelado "
                              "para não publicar um longo curto demais (a tentativa seguinte escreve outro roteiro).")
        total = narr.duracao + 1.5
        tempos = self._tempos_cenas(roteiro["cenas"], narr.palavras, total)

        if self.perfil:  # animação desenhada por código + planos reais (stock) onde a realidade impressiona mais
            cenas_cine, creditos, usou_ia = self._cenas_desenho(roteiro, tempos), [], False
            if self.fontes.tem_pixabay and os.getenv("LONGO_STOCK", "true").lower() != "false":
                with etapa(log, "Escolhendo planos de vídeo reais (stock cinematográfico)"):
                    creditos = self._cenas_stock(roteiro, cenas_cine, pasta)
        elif imagens:
            with etapa(log, "Encaixando as imagens do Google Flow em cada cena"):
                escolhidos = self._imagens_numeradas(Path(imagens), len(roteiro["cenas"]))
                faltam = [i + 1 for i, e in enumerate(escolhidos) if e is None]
                if faltam:  # cenas sem imagem: tenta mídia real/IA só para essas
                    log.info(f"   sem imagem para as cenas {faltam[:15]}…; buscando mídia para elas")
                    extra = self._selecionar(roteiro, [i - 1 for i in faltam], set())
                    for i in faltam:
                        escolhidos[i - 1] = extra.get(i - 1) if isinstance(extra, dict) else extra[i - 1]
                cenas_cine, creditos, usou_ia = self._preparar(roteiro, escolhidos, tempos, pasta)
                usou_ia = True
        else:
            with etapa(log, f"Buscando mídia para {len(roteiro['cenas'])} cenas"):
                escolhidos = self._selecionar(roteiro, list(range(len(roteiro["cenas"]))), set())
                cenas_cine, creditos, usou_ia = self._preparar(roteiro, escolhidos, tempos, pasta)
        if not cenas_cine:
            raise ShortsError("Pouca mídia boa para este tema; vídeo cancelado (tenta outro tema).")

        with etapa(log, "Mixando áudio"):
            voz = sound.carregar(self.cfg, narr.audio)
            inicio_cap = sorted(i for i in {c["cena"] for c in roteiro["capitulos"]} if 0 < i < len(tempos))
            # entrada de cada capítulo: riser discreto que acaba seco + impacto grave (em vez de um whoosh)
            efeitos = [(0.0, sound.impacto(), 0.5)]
            for i in inicio_cap:
                efeitos += [(max(0.0, tempos[i][0] - 1.6), sound.riser(1.5), 0.16),
                            (tempos[i][0], sound.impacto(), 0.32)]
            mix = sound.mixar(total, voz, self._trilha_longa(total, tempos, inicio_cap, len(texto)), efeitos,
                              ganho_trilha=0.13, ducking=0.6)
            mix_wav = sound.normalizar_loudness(self.cfg, sound.salvar_wav(pasta / "audio_final.wav", mix))

        video = self.cfg.output_dir / f"{pasta.name}.mp4"
        quadro = pasta / "quadro.jpg"
        with etapa(log, f"Renderizando {int(total * self.cfg.fps)} quadros (pode demorar)"):
            if self.perfil:
                from .desenho import RenderizadorDesenho
                from .render import gravar
                r = RenderizadorDesenho(self.cfg, cenas_cine, narr.palavras, total, self.perfil_id,
                                        self.cfg.highlight_color)
                r.lados = roteiro.get("lados") or {}
                if self.perfil_id != "guerra":
                    intro = 1 if roteiro["capitulos"] and roteiro["capitulos"][0]["cena"] == 0 else 0
                    r.capitulos = {c["cena"]: (n + 1 - intro, c["titulo"]) for n, c in enumerate(roteiro["capitulos"])
                                   if 0 < c["cena"] < len(cenas_cine)}
                # história antiga/medieval: troca cenários modernos por cidades antigas e acampamentos
                ctx = f"{roteiro.get('contexto', '')} {roteiro['titulo']}"
                anos = [int(x) for x in re.findall(r"\b(\d{3,4})\b", ctx)]
                r.antigo = bool(re.search(r"a\.\s?C|antig|medieval|roman|romano|império mongol|cruzada", ctx, re.I)) or \
                    bool(anos and min(anos) < 1700)
                # Antiguidade (elmo de crista) vs. Idade Média/Moderna (elmo de ferro)
                r.era = "antiga" if (re.search(r"a\.\s?C|antig|roman|romano|grég|persa|cartag", ctx, re.I)
                                     or (anos and min(anos) < 500)) else "medieval"
                forte = next((c for c in cenas_cine if c.visual.get("tipo") in ("mapa", "bolas", "bonecos")),
                             cenas_cine[0])
                r.quadro(min(forte.fim - 0.1, forte.inicio + 2.5)).save(quadro, quality=92)
                self._render_guerra = r  # a miniatura do canal de batalhas desenha-se com o mesmo motor
                gravar(self.cfg, r, total, mix_wav, video)
                cenas_cine = [SimpleNamespace(tipo="imagem", arquivo=quadro)]
            else:
                renderizar_cine(self.cfg, cenas_cine, narr.palavras, mix_wav, total, video, quadro)
        with etapa(log, "Revisando o vídeo pronto"):
            qa = self._qa_longo(video, total, roteiro)
        (pasta / "revisao.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")

        salvar_srt(narr.palavras, pasta / "legendas.srt")
        with etapa(log, "Criando miniatura, título, descrição e capítulos"):
            meta = self._metadados_longos(roteiro, creditos, tempos)
            self._meta_atual = meta
            capa = self._miniatura(pasta, cenas_cine, meta.get("texto_miniatura") or roteiro["titulo"],
                                   meta.get("titulo") or roteiro["titulo"], meta.get("foco_miniatura", ""))
        (pasta / "publicacao.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        publicado = None
        if publicar:
            if not qa.get("aprovado", True):
                log.warning(f"Revisão reprovou o vídeo ({qa.get('problemas')}); NÃO publicado: {video}")
            elif not self.yt.conectado:
                log.warning("YouTube não conectado: vídeo pronto, mas não publicado.")
            else:
                with etapa(log, "Publicando no YouTube"):
                    publicado = self.yt.enviar(video, meta["titulo"], meta["descricao"], meta["tags"], privacidade,
                                               publicar_em=publicar_em, capa=capa, sintetico=usou_ia, legendas=pasta / "legendas.srt")
        self.memoria.adicionar({"data": datetime.now().isoformat(timespec="minutes"), "tema": ideia["tema"],
                                "titulo": meta["titulo"], "revisao": qa, "arquivo": str(video),
                                "youtube": publicado})
        log.info(f"🎬 Pronto: {video}")
        if publicado:
            log.info(f"🌐 {publicado['url']}")
        return ResultadoAgente(video, pasta, meta["titulo"], 0.0, publicado)

    def _cenas_desenho(self, roteiro: dict, tempos) -> list:
        from .desenho import CenaDesenho
        romanos = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
        inicio_cap = {c["cena"]: (n, c["titulo"]) for n, c in enumerate(roteiro["capitulos"]) if c["cena"] > 0}
        cenas = []
        for i, (cena, (ini, fim)) in enumerate(zip(roteiro["cenas"], tempos)):
            visual = cena.get("visual") if isinstance(cena.get("visual"), dict) else {}
            if i in inicio_cap and self.perfil_id == "guerra":  # cartão de capítulo, como no canal de referência
                n, titulo = inicio_cap[i]
                visual = {"tipo": "capitulo", "numero": romanos[n] if n < len(romanos) else str(n), "titulo": titulo}
            from .desenho import FUNDOS
            if visual.get("tipo") in FUNDOS:  # a IA às vezes põe o cenário no lugar do tipo
                visual = {**visual, "fundo": visual["tipo"], "tipo": "bonecos" if self.perfil_id == "ese" else "bolas"}
            if not visual.get("tipo"):
                visual = {"tipo": "bonecos", "fundo": "rua_noite"} if self.perfil_id == "ese" else \
                         {"tipo": "mapa", "regiao": "europa"}
            if self.perfil_id == "guerra" and visual.get("tipo") in ("bonecos", "multidao"):
                visual = {"tipo": "bolas", "fundo": visual.get("fundo") or "campo_batalha",
                          "bolas": [{"pais": "A", "expressao": "raiva"}, {"pais": "B", "expressao": "medo"}]}
            # destaque no ecrã com moderação: só em bonecos/bolas/mapa e no máximo 1 a cada 3 cenas
            destaque = cena.get("destaque", "") if visual["tipo"] in ("bolas", "bonecos", "mapa") else ""
            if destaque and cenas and any(c.destaque for c in cenas[-2:]):
                destaque = ""
            cenas.append(CenaDesenho(i, ini, fim, visual, destaque, cena.get("camera", "zoom_in")))
        if self.perfil_id == "guerra":
            self._continuidade_tatica(cenas)
        tipos = {}
        for c in cenas:
            tipos[c.visual["tipo"]] = tipos.get(c.visual["tipo"], 0) + 1
        log.info(f"🎨 Cenas animadas: {', '.join(f'{k} {v}' for k, v in sorted(tipos.items(), key=lambda x: -x[1]))}")
        return cenas

    def _caber_no_maximo(self, narr, pasta: Path):
        """Narração acima do máximo do YouTube: acelera-a um pouco (sem mudar o timbre) e reescala as legendas.
        Acima de 12% de aceleração soaria apressado: aí cancela, e a tentativa seguinte escreve outro roteiro."""
        from .voice import Narracao, Palavra
        fator = (narr.duracao + 1.5) / (MAX_MINUTOS * 60 - 4)
        if fator > 1.12:
            raise ShortsError(f"Narração com {narr.duracao / 60:.1f} min, acima do máximo de {MAX_MINUTOS} min do canal; "
                              "vídeo cancelado (a tentativa seguinte escreve outro roteiro).")
        saida = pasta / "narracao_ajustada.m4a"
        filtro = f"rubberband=tempo={fator:.4f}:formant=preserved:pitchq=quality:transients=smooth"
        r = subprocess.run([self.cfg.ffmpeg, "-y", "-loglevel", "error", "-i", str(narr.audio), "-af", filtro,
                            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", str(saida)], capture_output=True)
        if r.returncode != 0:
            subprocess.run([self.cfg.ffmpeg, "-y", "-loglevel", "error", "-i", str(narr.audio), "-af",
                            f"atempo={fator:.4f}", "-c:a", "aac", "-b:a", "192k", "-ar", "44100", str(saida)], check=True)
        from .voice import duracao_midia
        palavras = [Palavra(p.texto, round(p.inicio / fator, 3), round(p.fim / fator, 3)) for p in narr.palavras]
        nova = Narracao(saida, palavras, duracao_midia(self.cfg, saida), narr.provedor)
        nova.salvar_json(pasta / "narracao_tempos.json")
        log.info(f"   ⏱️  narração de {narr.duracao / 60:.1f} min ajustada para {nova.duracao / 60:.1f} min "
                 f"(máximo do canal {MAX_MINUTOS} min)")
        return nova

    @staticmethod
    def _continuidade_tatica(cenas: list) -> None:
        """Num mapa tático, as tropas que a cena não menciona continuam no terreno onde ficaram na cena anterior
        (paradas): o mapa nunca fica vazio e a batalha lê-se como um todo. O campo limpa-se em cada capítulo."""
        campo: dict = {}
        for c in cenas:
            v = c.visual
            if v.get("tipo") == "capitulo":
                campo = {}
                continue
            if v.get("tipo") != "tatico":
                continue
            atuais = [u for u in (v.get("unidades") or []) if isinstance(u, dict)]
            # "unidades" que são obstáculos (fossos, covas, estacas, muralhas) passam a obstáculos desenhados no terreno
            obst = re.compile(r"foss|cova|estaca|barreira|escava|trincheir|muralh|muro|paliçad|obra", re.I)
            for u in [u for u in atuais if obst.search(str(u.get("rotulo") or ""))]:
                atuais.remove(u)
                de = u.get("de") or u.get("para") or [5, 5]
                para = u.get("para") if u.get("para") and u.get("para") != de else [de[0], min(9.5, de[1] + 1.8)]
                tipo = "muralha" if re.search(r"muralh|muro", str(u.get("rotulo")), re.I) else (
                    "estacas" if re.search(r"estaca|paliçad", str(u.get("rotulo")), re.I) else "fosso")
                v.setdefault("obstaculos", []).append({"tipo": tipo, "de": de, "para": para, "rotulo": u.get("rotulo")})
            chaves = set()
            for k, u in enumerate(atuais):
                chave = (str(u.get("lado") or "A").upper(), str(u.get("rotulo") or u.get("tipo") or k).upper())
                if chave in campo and not u.get("de"):
                    u["de"] = campo[chave]["para"]
                chaves.add(chave)
            herdadas = [dict(u, de=u["para"], para=u["para"]) for ch, u in campo.items() if ch not in chaves]
            v["unidades"] = (atuais + herdadas)[:max(len(atuais), 7)]
            for k, u in enumerate(v.get("unidades") or []):
                chave = (str(u.get("lado") or "A").upper(), str(u.get("rotulo") or u.get("tipo") or k).upper())
                if u.get("perdas"):
                    campo.pop(chave, None)
                else:
                    campo[chave] = {**u, "para": u.get("para") or u.get("de")}

    # ------------------------------------------------- planos reais (stock)
    def _cenas_stock(self, roteiro: dict, cenas: list, pasta: Path) -> list[str]:
        """Troca ~1/3 das cenas por vídeo real HD da Pixabay (espaço, natureza, catástrofes, cidades)."""
        salvo = pasta / "stock.json"
        if salvo.exists():  # retomada: reaproveita os planos já escolhidos e preparados
            try:
                plano_salvo = json.loads(salvo.read_text(encoding="utf-8"))
                for k, v in plano_salvo["cenas"].items():
                    if int(k) < len(cenas) and Path(v["arquivo"]).exists():
                        cenas[int(k)].visual = {**cenas[int(k)].visual, "arquivo": v["arquivo"], "tipo": v["tipo"]}
                log.info(f"♻️  Reaproveitando {len(plano_salvo['cenas'])} planos reais já escolhidos.")
                return plano_salvo.get("creditos", [])
            except (OSError, ValueError, KeyError, TypeError):
                pass
        lista = "\n".join(f"{i}: [{(c.get('visual') or {}).get('tipo', '')}/{(c.get('visual') or {}).get('fundo', '')}] "
                          f"{c['texto'][:140]}" for i, c in enumerate(roteiro["cenas"]))
        if self.perfil_id == "guerra":
            regra_stock = ("Escolhe POUCAS cenas (no máximo 1 em cada 8) onde um PLANO DE VÍDEO REAL de PAISAGEM ajuda a "
                           "imaginar o lugar ou o momento: planícies, rios, montanhas, mar, céu de tempestade, nevoeiro, "
                           "fogo, fumo, neve. NUNCA pessoas, cidades, edifícios, estátuas, armas ou objetos de outra "
                           f"época (contexto: {roteiro.get('contexto', '')}). Nunca escolhas cenas tatico ou mapa.")
        else:
            regra_stock = ("Escolhe as cenas (cerca de 1 em cada 3, nunca duas seguidas de pessoas animadas a falar) onde um "
                           "PLANO DE VÍDEO REAL cinematográfico impressiona mais do que o desenho: espaço, Sol, planetas, "
                           "Terra vista do espaço, natureza, gelo, oceanos, tempestades, cidades, multidões, laboratórios, "
                           "máquinas, explosões, ruínas.")
        plano = self.llm.json(f"""Vídeo do YouTube: "{roteiro['titulo']}" ({roteiro.get('assunto_en', '')}).
Cada cena abaixo é uma animação 2D. {regra_stock}
{"A cena 0 (o gancho) deve ter sempre vídeo real. " if self.perfil_id != "guerra" else ""}Para cada uma, escreve a pesquisa em INGLÊS (2 a 4 palavras, coisas
filmáveis, ex.: "sun solar flare", "frozen ocean ice", "earth from space night") para um banco de vídeos.
Cenas:
{lista}
Responde: {{"cenas": [{{"cena": número, "busca": "..."}}]}}""", self.system) or {}
        pedidos = [(int(x["cena"]), str(x["busca"])) for x in (plano.get("cenas") or [])
                   if isinstance(x, dict) and str(x.get("cena", "")).isdigit() and x.get("busca")]
        if not pedidos:  # sem IA: regras simples pelo cenário
            regras = {"espaco": "galaxy stars space", "neve": "frozen landscape blizzard", "mar": "ocean waves dark",
                      "floresta": "forest aerial", "cidade_vazia": "empty city night", "deserto": "desert dunes"}
            pedidos = [(i, regras[f]) for i, c in enumerate(roteiro["cenas"])
                       if (f := (c.get("visual") or {}).get("fundo")) in regras and i % 2 == 0]
        sol = re.search(r"\bsol\b|\bsun\b", roteiro["titulo"], re.I)
        if not any(i == 0 for i, _ in pedidos) and self.perfil_id != "guerra":
            pedidos.insert(0, (0, "sun surface solar flare" if sol else roteiro.get("assunto_en") or "cinematic"))
        pedidos = [(i, b) for i, b in pedidos if 0 <= i < len(cenas)
                   and cenas[i].visual.get("tipo") not in ("capitulo", "mapa", "barras", "documento", "tatico")]
        pedidos = pedidos[:max(3, len(cenas) // 8)] if self.perfil_id == "guerra" else pedidos[:40]
        (pasta / "stock").mkdir(exist_ok=True)
        creditos, usados = [], set()
        for i, busca in pedidos:
            cena = cenas[i]
            try:
                cands = [c for c in self.fontes.pixabay_videos(busca, 6) if c.id not in usados]
                if not cands:
                    continue
                escolha = self._escolher_visual(roteiro["cenas"][i], roteiro, cands) if len(cands) > 1 else cands[0]
                if escolha is None:
                    continue
                bruto = self.fontes.baixar(escolha)
                dur = cena.fim - cena.inicio + 1.0
                pronto = pasta / "stock" / f"cena_{i:03d}.mp4"
                # 1920x1080 exato, no fps do vídeo, com um grade de cor leve (contraste e cor um pouco acima)
                r = subprocess.run([self.cfg.ffmpeg, "-y", "-loglevel", "error", "-stream_loop", "-1", "-i", str(bruto),
                                    "-t", f"{dur:.2f}", "-map", "0:v:0", "-an", "-sn", "-dn", "-vf",
                                    "scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080,"
                                    f"fps={self.cfg.fps},eq=contrast=1.06:saturation=1.10,format=yuv420p",
                                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", str(pronto)],
                                   capture_output=True, text=True, timeout=900)
                if r.returncode != 0:
                    raise RuntimeError(r.stderr[-200:])
            except Exception as exc:  # noqa: BLE001 - sem vídeo, a cena fica desenhada
                log.info(f"   cena {i + 1}: sem vídeo ({str(exc)[:80]})")
                continue
            usados.add(escolha.id)
            cena.visual = {**cena.visual, "arquivo": str(pronto),
                           "tipo": "numero" if cena.visual.get("tipo") == "numero" else "video"}
            if escolha.credito and escolha.credito not in creditos:
                creditos.append(escolha.credito)
            log.info(f"   🎞️  cena {i + 1}: \"{busca}\" → Pixabay {escolha.id}")
        log.info(f"   {sum(1 for c in cenas if c.visual.get('arquivo'))} cenas com vídeo real")
        salvo.write_text(json.dumps({"creditos": creditos, "cenas": {
            str(c.indice): {"arquivo": c.visual["arquivo"], "tipo": c.visual["tipo"]}
            for c in cenas if c.visual.get("arquivo")}}, ensure_ascii=False, indent=2), encoding="utf-8")
        return creditos

    # ------------------------------------------------- fluxo do Google Flow
    def _salvar_prompts(self, roteiro: dict, pasta: Path) -> None:
        """Um prompt por cena, numerado 001_, 002_… (o formato da extensão Flow Automation)."""
        estilo = roteiro.get("estilo_visual") or ESTILO_PADRAO
        linhas = [f"{i + 1:03d}_{c['prompt_ia']}. Style: {estilo}. 16:9, no text"
                  for i, c in enumerate(roteiro["cenas"])]
        (pasta / "prompts.txt").write_text("\n".join(linhas) + "\n", encoding="utf-8")

    @staticmethod
    def _imagens_numeradas(pasta: Path, n: int) -> list:
        """Liga cada ficheiro "007_....jpg" (ou "7.png") à cena 7, como o editor do vídeo do TikTok."""
        from .media import Candidato
        escolhidos: list = [None] * n
        for f in sorted(pasta.iterdir()):
            m = re.match(r"\D*?(\d{1,4})", f.name)
            if not m or f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            i = int(m.group(1)) - 1
            if 0 <= i < n and escolhidos[i] is None:
                escolhidos[i] = Candidato("ia", "imagem", f"flow_{i}", str(f), str(f),
                                          credito="Imagem gerada por IA (Google Flow)", local=f)
        log.info(f"   {sum(1 for e in escolhidos if e)} de {n} cenas com imagem do Google Flow")
        return escolhidos

    # -------------------------------------------------------------- ideias
    def _tendencias_longas(self, nicho: str) -> list[dict]:
        consulta = (self.perfil or {}).get("busca") or re.sub(r"[:,].*$", "", nicho).strip() or nicho
        itens = [i for i in self.baixador.pesquisar_titulos(consulta, 40) if (i["duracao"] or 0) >= 300]
        itens.sort(key=lambda i: i["views"] or 0, reverse=True)
        log.info(f"{len(itens)} vídeos longos analisados no nicho.")
        return itens[:15]

    def _ideia_longa(self, nicho: str, tendencias: list[dict]) -> dict:
        lista = "\n".join(f"- {t['titulo']} ({(t['views'] or 0):,} views)".replace(",", ".")
                          for t in tendencias) or "(sem dados)"
        recentes = "\n".join(f"- {t}" for t in self.memoria.temas_recentes()) or "(nenhum)"
        dados = self.llm.json(f"""Nicho do canal: {nicho}
Vídeos longos do nicho com MAIS views (os "outliers" provam que o tema tem procura; NÃO copie, faz melhor):
{lista}
Temas que já fizemos (não repitas): {recentes}

{f"Gera 5 ideias de vídeos de {self.perfil['minutos']}+ minutos. Cada ideia é {self.perfil['ideias']}."
 if self.perfil else """Gera 5 ideias de vídeos de 8–12 minutos sobre FATOS REAIS, com profundidade para vários capítulos e fáceis de
ilustrar com imagens/vídeos reais de bancos gratuitos. Prefere temas com comparação forte com o espectador
(escala, sobrevivência, "e se fosses tu"), mistério com resposta, ou história pouco conhecida."""}
Responde: {{"ideias": [{{"tema": "...", "angulo": "a promessa do vídeo", "gancho": "1ª frase (comparação ou número chocante)"}}],
"escolhida": índice da melhor, "porque": "..."}}""", self.system) or {}
        ideias = [i for i in dados.get("ideias", []) if isinstance(i, dict) and i.get("tema")]
        if not ideias:
            raise ShortsError("A IA não conseguiu gerar ideias agora. Tenta mais tarde.")
        try:
            ideia = ideias[int(dados.get("escolhida", 0))]
        except (TypeError, ValueError, IndexError):
            ideia = ideias[0]
        if dados.get("porque"):
            log.info(f"🧠 {dados['porque']}")
        return ideia

    # ------------------------------------------------------------- roteiro
    REGRAS_HISTORIA = """FORMATO: uma HISTÓRIA narrada (não uma lista de factos), como um documentário de sobrevivência.
O espectador é colocado DENTRO da história ("Imagina que és…", "Tu pesas 70 quilos, não tens garras e não vês no
escuro…"), com comparações constantes entre ele e o perigo/a época. Factos reais (nomes, datas, números, descobertas)
contados como cenas vivas (sons, frio, fome, medo). Nada inventado: hipótese = "os cientistas acreditam que".
Tom: narrador de documentário intenso, frases curtas (até 22 palavras), números escritos como se falam.
Ponto final cria pausa. A cada 60–90 s um re-hook ("mas isto ainda não é o pior…", "e foi aí que tudo mudou")."""

    @property
    def regras(self) -> str:
        return self.perfil["regras"] if self.perfil else self.REGRAS_HISTORIA

    def _pedido_lados(self) -> str:
        if self.perfil_id != "guerra":
            return ""
        from .tatico import EMBLEMAS
        return f""",
"lados": {{"A": {{"nome": "nome curto do lado A (quem ataca/vence ou o protagonista)", "bandeira": "código",
"paises": ["ISO2 dos países atuais onde este lado estava"]}}, "B": {{"nome": "...", "bandeira": "...", "paises": []}}}}
Para "bandeira" usa: um código ISO2 de país moderno (guerras dos séculos XIX-XXI, ex.: FR, DE, GB, RU, US, JP),
um destes para a Antiguidade/Idade Média: {', '.join(EMBLEMAS)}, ou "X:#corfundo:emblema:#cor" (emblema = spqr, tanit,
lambda, sol, aguia, triskel, cruz, crescente, estrela, torre, lis) para fações sem bandeira na lista. A bandeira tem de
ser a DA ÉPOCA: França antes de 1790 = FRANCA_REAL; Inglaterra antes de 1707 = INGLATERRA_MEDIEVAL; Alemanha nazi
(1933-45) = DE_IMP; Império Alemão (1871-1918) = DE_IMP; URSS = SU; Rússia antes de 1917 = RUSSIA_IMPERIAL; Sacro
Império = SACRO_IMPERIO. Os dois lados têm de ter cores bem diferentes."""

    def _formato_cena(self) -> str:
        if self.perfil:
            from .desenho import descricao_catalogo
            return ('{"texto": "fala (1-2 frases)", "destaque": "até 3 palavras/número no ecrã, ou vazio (só em ~1 de '
                    'cada 4 cenas)", "visual": {um objeto do catálogo abaixo}}\n' + descricao_catalogo(self.perfil_id))
        return ('{"texto": "fala (1-2 frases)", "busca_video": "2-4 palavras EM INGLÊS filmáveis", '
                '"busca_imagem": "assunto real EM INGLÊS", "prompt_ia": "descrição EM INGLÊS da ilustração desta '
                'cena (personagens, ação, cenário, enquadramento), sem texto", "destaque": "até 3 palavras/número no '
                f'ecrã, ou vazio (só em ~1 de cada 4 cenas)", "camera": "uma de: {", ".join(CAMERAS)}"}}')

    def _roteiro_longo(self, ideia: dict, minutos: int) -> dict:
        minutos = max(minutos, MIN_MINUTOS + 1)
        minutos = min(minutos, MAX_MINUTOS - 0.6)
        alvo = int(minutos * PALAVRAS_POR_MIN)
        # 1) o plano da história (como um argumentista): partes, factos e a viragem de cada capítulo
        plano = self.llm.json(f"""Planeia um vídeo de YouTube de {minutos} minutos em {_idioma_texto(self.cfg)} para um canal
faceless ({(self.perfil or {}).get('nome') or 'curiosidades dark'}), sobre: {ideia['tema']}
Ângulo/promessa: {ideia.get('angulo') or 'o lado mais surpreendente'}. Gancho sugerido: {ideia.get('gancho') or '(cria um)'}
{self.regras}
ESTRUTURA: parte 1 = "Introdução" (cold open de 20–30 s no momento mais tenso, com comparação direta com o espectador,
+ promessa do que ele descobre se ficar até ao fim, com um mapa claro do que vem ("em N momentos vais perceber…") que abre um loop; proibido "Olá", "Neste vídeo", "inscreve-te"); depois 6 a 8
CAPÍTULOS que avançam como atos (contexto → ameaça → tentativas → viragem → clímax), cada um a terminar numa pergunta
ou perigo que só se resolve no seguinte; a última parte = "Final" (revelação mais forte + reflexão que liga ao
espectador de hoje + convite a ver outro vídeo do canal, sem pedir like).
Responde só com JSON: {{"titulo": "título provisório", "assunto_en": "assunto principal EM INGLÊS",
"contexto": "época, lugar, clima visual", "fontes": ["2 a 5 fontes confiáveis, sem links"],
"ganchos": ["5 primeiras frases alternativas do vídeo, cada uma com uma fórmula diferente destas:
{json.dumps(FORMULAS_GANCHO, ensure_ascii=False)[:1500]}"],
"partes": [{{"titulo": "título curto", "resumo": "o que acontece", "factos": ["factos reais a usar"],
"gancho_final": "a pergunta/perigo com que termina"}}]{self._pedido_lados()}}}""", self.system) or {}
        if isinstance(plano, list):
            plano = {"partes": plano}
        partes = [p for p in plano.get("partes") or [] if isinstance(p, dict) and p.get("titulo")]
        if len(partes) < 4:
            raise ShortsError("A IA não conseguiu planear a história agora (sobrecarga?). Tenta mais tarde.")
        # yt-script: 5 ganchos, pontuados pelo hookscore; o melhor abre o vídeo
        ganchos = []
        for g in plano.get("ganchos") or []:  # às vezes vem {"fórmula": "frase"} em vez da frase
            g = " ".join(str(x) for x in g.values()) if isinstance(g, dict) else str(g)
            if g.strip():
                ganchos.append(g.strip())
        gancho = ""
        if ganchos:
            gancho, nota = melhor_gancho(ganchos)
            log.info(f"🎣 Gancho escolhido ({nota['nota']}/100): {gancho}")
        pesos = [0.6] + [1.0] * (len(partes) - 2) + [0.8]
        cenas, capitulos, blocos = [], [], []
        resumo_plano = json.dumps([{"titulo": p["titulo"], "resumo": p.get("resumo", "")} for p in partes],
                                  ensure_ascii=False)
        # 2) cada parte escrita à parte, com o número de palavras certo (uma só chamada fica sempre curta)
        for k, parte in enumerate(partes):
            palavras = int(alvo * pesos[k] / sum(pesos))
            anterior = " ".join(c["texto"] for c in cenas[-3:]) or "(é o início do vídeo)"
            for tentativa in range(2):
                dados = self.llm.json(f"""Escreve a parte {k + 1} de {len(partes)} do roteiro: "{parte['titulo']}".
Plano completo do vídeo: {resumo_plano}
Esta parte: {json.dumps(parte, ensure_ascii=False)}
Últimas frases da parte anterior (continua a partir daqui, sem repetir): {anterior}
{self.regras}
TAMANHO OBRIGATÓRIO: {palavras} palavras narradas (±10%), divididas em cerca de {max(4, round(palavras / 16))} cenas
de 1–2 frases (≈ 6–9 s cada). Cada cena = 1 visual concreto e diferente das outras.
{(f'A PRIMEIRA frase do vídeo é exatamente: "{gancho}". ' if gancho else "") + "Começa no momento mais tenso (cold open) e termina com a promessa do vídeo (o que o espectador ganha se ficar). Sem apresentação do canal." if k == 0 else ""}
{"Termina com a frase que convida a ver outro vídeo do canal." if k == len(partes) - 1 else "A última frase abre a pergunta/perigo do gancho_final."}
Responde só com JSON: {{"cenas": [{self._formato_cena()}]}}""", self.system) or {}
                lista = dados if isinstance(dados, list) else dados.get("cenas") or []  # às vezes vem a lista direta
                bloco = [c for c in lista if isinstance(c, dict) and str(c.get("texto", "")).strip()]
                n = sum(len(str(c["texto"]).split()) for c in bloco)
                if n >= palavras * 0.75 or tentativa == 1:
                    break
                log.info(f"   parte {k + 1} curta ({n}/{palavras} palavras); a reescrever mais longa")
            if not bloco:
                continue
            blocos.append((parte, bloco, palavras))
            cenas.extend(bloco)
            log.info(f"   ✍️  {k + 1}/{len(partes)} {parte['titulo'][:40]} · {len(bloco)} cenas")
        # 3) duração mínima garantida: enquanto faltar texto, a parte mais curta (face ao pedido) ganha mais cenas
        minimo = int(MIN_MINUTOS * PALAVRAS_POR_MIN * 1.05)
        for _ in range(10):
            total = sum(len(str(c["texto"]).split()) for _, b, _ in blocos for c in b)
            if total >= minimo or not blocos:
                break
            k = min(range(len(blocos)), key=lambda i: sum(len(str(c["texto"]).split()) for c in blocos[i][1]) / blocos[i][2])
            parte, bloco, pedido = blocos[k]
            falta = max(150, min(500, minimo - total + 80))
            log.info(f"   ⏱️  roteiro com {total}/{minimo} palavras: a acrescentar ~{falta} à parte \"{parte['titulo'][:30]}\"")
            dados = self.llm.json(f"""Este é o roteiro atual da parte "{parte['titulo']}" de um vídeo de YouTube:
{json.dumps([c["texto"] for c in bloco], ensure_ascii=False)}
{self.regras}
O vídeo está curto. Escreve {falta} palavras NOVAS para inserir no MEIO desta parte (depois da cena
{max(1, len(bloco) // 2)}): mais factos reais, exemplos concretos, números e consequências, sem repetir nada do que já
foi dito e sem encher chouriços. Divide em cenas de 1–2 frases, cada uma com um visual concreto.
Responde só com JSON: {{"cenas": [{self._formato_cena()}]}}""", self.system) or {}
            lista = dados if isinstance(dados, list) else dados.get("cenas") or []
            novas = [c for c in lista if isinstance(c, dict) and str(c.get("texto", "")).strip()]
            if not novas:
                break
            meio = max(1, len(bloco) // 2)
            blocos[k] = (parte, bloco[:meio] + novas + bloco[meio:], pedido + falta)
        cenas = []
        for parte, bloco, _ in blocos:
            capitulos.append({"titulo": emoji_safe(str(parte["titulo"]))[:60], "cena": len(cenas)})
            cenas.extend(bloco)
        roteiro = self._validar_roteiro({"titulo": plano.get("titulo") or ideia["tema"],
                                         "assunto_en": plano.get("assunto_en"), "contexto": plano.get("contexto"),
                                         "estilo_visual": ESTILO_PADRAO, "fontes": plano.get("fontes"),
                                         "cenas": cenas})
        roteiro["capitulos"] = capitulos
        lados = plano.get("lados") if isinstance(plano.get("lados"), dict) else {}
        roteiro["lados"] = {k: {"nome": str(v.get("nome") or k)[:28], "bandeira": str(v.get("bandeira") or "")[:40],
                                "paises": [str(x).upper()[:8] for x in (v.get("paises") or [])][:8]}
                            for k, v in lados.items() if k in ("A", "B", "C") and isinstance(v, dict)}
        for c, bruto in zip(roteiro["cenas"], cenas):  # o _validar_roteiro do Short não conhece o campo "visual"
            if isinstance(bruto.get("visual"), dict):
                c["visual"] = bruto["visual"]
        if len(roteiro["cenas"]) < 20:
            raise ShortsError("O roteiro saiu curto demais para um vídeo longo; tenta de novo.")
        return roteiro

    def _checar_fatos(self, roteiro: dict) -> dict:
        r = self.llm.json(f"""És verificador de factos. Lê este roteiro e lista SÓ as frases com factos falsos, inventados ou
exagerados, com a versão corrigida (verdadeira e verificável). Se estiver tudo bem, lista vazia.
Roteiro: {json.dumps([c['texto'] for c in roteiro['cenas']], ensure_ascii=False)}
Responde: {{"correcoes": [{{"indice": número da cena (0-based), "texto": "frase corrigida"}}]}}""", self.system) or {}
        n = 0
        for c in r.get("correcoes") or []:
            try:
                i = int(c["indice"])
                if 0 <= i < len(roteiro["cenas"]) and str(c.get("texto", "")).strip():
                    roteiro["cenas"][i]["texto"] = str(c["texto"]).strip()
                    n += 1
            except (KeyError, TypeError, ValueError):
                continue
        log.info(f"🔧 {n} frase(s) corrigida(s)" if n else "✔ factos sem problemas")
        return roteiro

    # ----------------------------------------------------------- mídia (16:9)
    def _imagem_ia(self, cena: dict, roteiro: dict, dica: str = ""):
        estilo = roteiro.get("estilo_visual") or "moody cinematic photograph, dramatic lighting, film grain"
        prompt = (f"{cena['prompt_ia']}. Style: {estilo}. Wide 16:9 cinematic composition, highly detailed, "
                  f"no text, no letters, no watermark, no logo")
        cand = self.fontes.gerar_ia(prompt)
        if cand and self.llm.tem_visao and not self._escolher_visual(cena, roteiro, [cand], dica):
            return None
        return cand

    def _qa_longo(self, video: Path, total: float, roteiro: dict) -> dict:
        if not self.llm.tem_visao:
            return {"aprovado": True, "nota": None, "problemas": []}
        quadros = []
        for k in range(8):
            destino = video.with_name(f".qa_{k}.jpg")
            subprocess.run([self.cfg.ffmpeg, "-v", "error", "-y", "-ss", f"{total * (0.02 + k * 0.12):.2f}",
                            "-i", str(video), "-frames:v", "1", "-vf", "scale=480:270", str(destino)], check=False)
            if destino.exists():
                quadros.append(Image.open(destino).convert("RGB"))
                destino.unlink()
        if not quadros:
            return {"aprovado": False, "nota": 0, "problemas": ["não consegui ler quadros do vídeo"]}
        folha = Image.new("RGB", (480 * 4, 270 * ((len(quadros) + 3) // 4)))
        for i, q in enumerate(quadros):
            folha.paste(q, ((i % 4) * 480, (i // 4) * 270))
        r = self.llm.json(f"""Quadros de um vídeo longo de YouTube sobre "{roteiro['titulo']}". Revê antes de publicar:
quadros pretos, distorcidos, com marca d'água, impróprios, anacrónicos ou sem relação com o tema? As legendas em baixo
são palavra a palavra (ver só um pedaço da frase é normal). Reprova só por problema grave em 3+ quadros.
Responde: {{"aprovado": true/false, "nota": 0-10, "problemas": ["..."]}}""", self.system, imagens=[folha]) or {}
        aprovado = bool(r.get("aprovado", True))
        log.info(f"🔎 Revisão: nota {r.get('nota')} · {'aprovado' if aprovado else 'REPROVADO'}")
        return {"aprovado": aprovado, "nota": r.get("nota"), "problemas": r.get("problemas", [])}

    # ------------------------------------------------------------- pacote
    @staticmethod
    def _tempo(seg: float) -> str:
        seg = int(seg)
        return f"{seg // 3600}:{seg % 3600 // 60:02d}:{seg % 60:02d}" if seg >= 3600 else f"{seg // 60:02d}:{seg % 60:02d}"

    @staticmethod
    def _nota_titulo(t: str) -> float:
        """Nota de um título de batalha, pelos padrões dos vídeos mais vistos do nicho (contraste de números,
        pergunta, superlativo, nome+ano, tamanho que cabe no telemóvel)."""
        nota = 0.0
        numeros = re.findall(r"\d[\d.,]*\s*(?:mil|milhões|mil\b)?", t, re.I)
        if len(numeros) >= 2:
            nota += 3
        elif numeros:
            nota += 1.5
        if "?" in t:
            nota += 1.5
        if re.search(r"\bmai(or|s)\b|pior|sangrent|genial|lend[aá]ri|imposs[ií]vel|perfeit|brutal|massacr|esmag|"
                     r"aniquil|humilh|erro|armadilha|nunca|incr[ií]vel", t, re.I):
            nota += 2
        if re.search(r"\b(1[0-9]{3}|[2-9][0-9]{2}|[0-9]{3,4} a\.?\s?C)\b", t):
            nota += 1
        n = len(t)
        nota += 1.5 if 40 <= n <= 72 else (-2 if n > 80 else -0.5)
        if sum(1 for p in t.split() if len(p) > 2 and p.isupper()) > 2:
            nota -= 1.5
        return nota

    def _pedido_meta_guerra(self, roteiro: dict | None = None) -> str:
        if self.perfil_id != "guerra":
            return ""
        lados = (roteiro or {}).get("lados") or {}
        lado_a = (lados.get("A") or {}).get("nome") or "o primeiro lado"
        lado_b = (lados.get("B") or {}).get("nome") or "o segundo lado"
        return """
- "titulos": 6 títulos DIFERENTES (até 72 caracteres, o gancho nos primeiros 45), cada um com uma fórmula:
  1) contraste de números + pergunta ("Como 6 mil portugueses esmagaram 30 mil castelhanos?"),
  2) superlativo verdadeiro ("A armadilha mais perfeita da história militar"),
  3) erro fatal ("O erro que custou 50 mil vidas a Roma"),
  4) génio/vilão ("A jogada genial de Aníbal que Roma nunca esqueceu"),
  5) consequência ("A batalha que criou um país em 1 hora"),
  6) mistério/pergunta ("Porque é que o maior exército da Europa fugiu?");
  junta o nome da batalha e o ano no fim quando couber (ex.: "… | Aljubarrota 1385");
- "forcas": {"A": "tamanho do exército do LADO A em 1-2 palavras, ex.: 6 MIL", "B": "do LADO B, ex.: 30 MIL"}
  (vazio se não se sabe) — LADO A = {lado_a}, LADO B = {lado_b}: não troques a ordem;
- "nome_batalha": nome curto da batalha/guerra + ano, em MAIÚSCULAS (ex.: "ALJUBARROTA 1385", "CANAS 216 A.C.");
- "frase_miniatura": 2 a 3 palavras superlativas e dramáticas para a miniatura (ex.: "ARMADILHA PERFEITA",
  "MASSACRE TOTAL", "O ERRO FATAL");""".replace("{lado_a}", lado_a).replace("{lado_b}", lado_b)

    def _metadados_longos(self, roteiro: dict, creditos: list[str], tempos) -> dict:
        texto = " ".join(c["texto"] for c in roteiro["cenas"])[:6000]
        dados = self.llm.json(f"""Cria a publicação deste vídeo LONGO de YouTube em {_idioma_texto(self.cfg)}.
Roteiro: {texto}
- "palavra_chave": o que alguém pesquisaria para achar o vídeo;
- "titulo": até 60 caracteres (o assunto nos primeiros 40, que é o que aparece no telemóvel), palavra-chave no
  início, um número/nome/data, curiosidade forte sem mentir, máx. 2 palavras em MAIÚSCULAS;
- "texto_miniatura": 2 a 3 palavras GIGANTES para a miniatura, que NÃO repitam palavras do título (mesma
  promessa, outras palavras; ex.: "ELE SOBREVIVEU?", "8 MINUTOS DEPOIS"); cria tensão ou urgência; um número, nome
  ou data vale mais que um adjetivo; a palavra mais forte fica no FIM (vai a amarelo);
- "foco_miniatura": DUAS pesquisas em INGLÊS separadas por ";" (2 a 3 palavras cada) num banco de fotos para o
  objeto focal da miniatura — a 1ª é o próprio sujeito do título, a 2ª a consequência — com o contexto que dá fundo
  escuro e dramático (ex.: "sun space; frozen earth space", "solar flare; dark earth", "black hole; galaxy");
- "descricao": 2–3 frases (a 1ª com a palavra-chave) + uma pergunta para os comentários;
- "tags": 8 a 12 termos do mais específico ao mais amplo; "hashtags": 3.{self._pedido_meta_guerra(roteiro)}
Responde: {{"palavra_chave": "", "titulo": "", "texto_miniatura": "", "foco_miniatura": "", "descricao": "", "tags": [],
"hashtags": []{', "titulos": [], "forcas": {}, "nome_batalha": "", "frase_miniatura": ""' if self.perfil_id == "guerra" else ""}}}""",
                              self.system) or {}
        candidatos = [str(t) for t in (dados.get("titulos") or []) if str(t).strip()] if self.perfil_id == "guerra" else []
        if candidatos:  # escolhe o título mais forte segundo os padrões do nicho
            notas = sorted(((self._nota_titulo(emoji_safe(t)), t) for t in candidatos), key=lambda x: -x[0])
            log.info("   títulos: " + " · ".join(f"{n:.1f} {t[:50]}" for n, t in notas[:3]))
            dados["titulo"] = notas[0][1]
        titulo = ajustar_titulo(emoji_safe(str(dados.get("titulo") or roteiro["titulo"]).replace(" | ", " – ")),
                                limite=75 if self.perfil_id == "guerra" else 60)
        caps, vistos = [], set()
        for c in roteiro["capitulos"]:
            ini = 0.0 if c["cena"] == 0 else tempos[c["cena"]][0]
            if not caps or ini - caps[-1][0] >= 10:  # o YouTube exige capítulos com 10 s ou mais
                caps.append((ini, c["titulo"]))
        descricao = str(dados.get("descricao") or texto[:300]).strip()
        if len(caps) >= 3:
            descricao += "\n\nCapítulos:\n" + "\n".join(f"{self._tempo(t)} {nome}" for t, nome in caps)
        hashtags = [("#" + re.sub(r"[#\s]+", "", str(h))) for h in dados.get("hashtags", [])][:3]
        if hashtags:
            descricao += "\n\n" + " ".join(hashtags)
        if roteiro.get("fontes"):
            descricao += "\n\nFontes: " + "; ".join(roteiro["fontes"])
        if creditos:
            descricao += "\n\nCréditos das imagens/vídeos:\n" + "\n".join(f"• {c}" for c in creditos[:40])
        descricao += "\n\nNarração com voz sintética. Trilha sonora original."
        palavra = str(dados.get("palavra_chave") or "").strip()
        tags = ajustar_tags(([palavra] if palavra else []) + [str(t) for t in dados.get("tags", [])])
        return {"titulo": titulo, "descricao": descricao, "tags": tags, "palavra_chave": palavra,
                "texto_miniatura": " ".join(emoji_safe(str(dados.get("texto_miniatura") or "")).upper().split()[:3]),
                "foco_miniatura": re.sub(r"[^A-Za-z ;]", "", str(dados.get("foco_miniatura") or ""))[:80].strip(),
                "forcas": {k: emoji_safe(str(v)).upper()[:12] for k, v in (dados.get("forcas") or {}).items()
                           if k in ("A", "B") and str(v).strip()} if isinstance(dados.get("forcas"), dict) else {},
                "nome_batalha": emoji_safe(str(dados.get("nome_batalha") or "")).upper()[:30],
                "frase_miniatura": " ".join(emoji_safe(str(dados.get("frase_miniatura") or "")).upper().split()[:3])}

    # ---------------------------------------------------------- miniatura
    def _frame_forte(self, pasta: Path, cenas_cine, titulo: str = "", foco: str = "") -> Image.Image | None:
        """O melhor quadro dos vídeos reais para a miniatura: as notas (contraste, cor, ponto de luz) escolhem
        6 finalistas (1 por clipe) e a IA com visão escolhe o que melhor vende o título."""
        import numpy as np
        clips = sorted((pasta / "stock").glob("cena_*.mp4"))
        finalistas = []
        for k, clip in enumerate(clips[:16]):
            melhor_clip = None
            for t in (0.6, 1.8, 3.2):
                destino = pasta / "stock" / f"_mini_{k}_{t}.jpg"
                subprocess.run([self.cfg.ffmpeg, "-v", "error", "-y", "-ss", str(t), "-i", str(clip),
                                "-frames:v", "1", "-q:v", "2", str(destino)], check=False)
                if not destino.exists():
                    continue
                img = Image.open(destino).convert("RGB")
                destino.unlink(missing_ok=True)
                a = np.asarray(img.resize((320, 180)), dtype=np.float32)
                lum = a.mean(axis=2)
                sat = (a.max(axis=2) - a.min(axis=2)) / 255
                rg, yb = a[..., 0] - a[..., 1], (a[..., 0] + a[..., 1]) / 2 - a[..., 2]
                cor = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2))
                nitidez = float(np.abs(np.diff(lum, axis=1)).mean())
                # contraste + cor + um ponto de luz; castiga imagens "queimadas" (muita área saturada) e borradas
                nota = (lum.std() + cor + 0.2 * float(np.percentile(lum, 99)) + 4 * nitidez
                        - 60 * float((sat > 0.85).mean()) + (20 if k == 0 else 0))
                if 12 < lum.mean() < 215 and (melhor_clip is None or nota > melhor_clip[0]):
                    melhor_clip = (nota, img)
            if melhor_clip:
                finalistas.append(melhor_clip)
        finalistas.sort(key=lambda x: -x[0])
        do_video = [img for _, img in finalistas[:2]]
        # fotos de alta resolução do objeto focal, procuradas só para a miniatura (como fazem os canais grandes);
        # vêm primeiro: uma foto HD vende mais do que um quadro de vídeo
        fotos = []
        for consulta in [c.strip() for c in foco.split(";") if c.strip()][:2] if self.fontes.tem_pixabay else []:
            try:
                for c in self.fontes.pixabay_fotos(consulta, 5)[:5]:
                    try:
                        img = Image.open(self.fontes.baixar(c)).convert("RGB")
                        if img.width >= 1200:
                            fotos.append(img)
                    except Exception:  # noqa: BLE001
                        continue
            except Exception as exc:  # noqa: BLE001
                log.info(f"   fotos para a miniatura indisponíveis ({str(exc)[:60]})")
        finalistas = fotos[:10] + do_video
        if not finalistas:
            fonte_img = next((c.arquivo for c in cenas_cine[:6] if getattr(c, "tipo", "") == "imagem"), None)
            return Image.open(fonte_img).convert("RGB") if fonte_img else None
        if len(finalistas) > 1 and self.llm.tem_visao:
            folha = Image.new("RGB", (1200, 230 * ((len(finalistas) + 2) // 3)), (0, 0, 0))
            d = ImageDraw.Draw(folha)
            for i, img in enumerate(finalistas):
                x, y = (i % 3) * 400, (i // 3) * 230
                folha.paste(self._cobrir(img, 396, 223), (x + 2, y + 2))
                d.rectangle([x + 2, y + 2, x + 60, y + 58], fill=(0, 0, 0))
                d.text((x + 14, y + 4), str(i + 1), font=fonte(48), fill=(255, 225, 77))
            r = self.llm.json(f"""Miniatura de YouTube para o vídeo "{titulo}".
A imagem mostra {len(finalistas)} quadros numerados. Escolhe o que dá a melhor miniatura com alta taxa de cliques:
UM objeto focal claro e ligado DIRETAMENTE ao tema do título (o próprio objeto de que o título fala), luminoso,
nítido, realista, com fundo simples e escuro; prefere fotos HD reais. REJEITA animações ou renders de baixa
qualidade (cores chapadas, aspeto de desenho), animais, pessoas genéricas, ruas, lojas, imagens borradas, confusas ou
que só têm relação indireta com o título.
Responde: {{"escolha": número, "motivo": "..."}}""", self.system, imagens=[folha]) or {}
            try:
                n = int(r.get("escolha", 1))
            except (TypeError, ValueError):
                n = 1
            if 1 <= n <= len(finalistas):
                log.info(f"   miniatura: quadro {n} ({str(r.get('motivo', ''))[:80]})")
                return finalistas[n - 1]
        return finalistas[0]

    @staticmethod
    def _cobrir(img: Image.Image, W: int, H: int) -> Image.Image:
        esc = max(W / img.width, H / img.height)
        img = img.resize((int(img.width * esc) + 1, int(img.height * esc) + 1), Image.LANCZOS)
        return img.crop(((img.width - W) // 2, (img.height - H) // 2, (img.width - W) // 2 + W,
                         (img.height - H) // 2 + H))

    def _enquadrar_foco(self, img: Image.Image, W: int, H: int, alvo=(0.68, 0.45), altura_foco: float = 0.74
                        ) -> Image.Image:
        """Põe o objeto focal (a zona clara e saturada) no ponto alvo, com ~74% da altura da miniatura: se for
        grande demais a câmara afasta-se (fundos escuros estendem-se sem se notar); o texto fica com o outro lado."""
        import numpy as np
        a = np.asarray(img.convert("HSV").resize((160, 90)), dtype=np.float32)
        peso = (a[..., 2] / 255) ** 2 * (0.3 + a[..., 1] / 255)
        mascara = peso > 0.35 * float(peso.max() or 1)
        if mascara.sum() < 4:
            return self._cobrir(img, W, H)
        ys, xs = np.nonzero(mascara)
        fx = float((xs * peso[ys, xs]).sum() / peso[ys, xs].sum() / 160)
        fy = float((ys * peso[ys, xs]).sum() / peso[ys, xs].sum() / 90)
        alt_obj = (np.percentile(ys, 97) - np.percentile(ys, 3) + 1) / 90 * img.height
        larg_obj = (np.percentile(xs, 97) - np.percentile(xs, 3) + 1) / 160 * img.width
        if alvo[0] > 0.5 and fx < 0.5:  # foco à esquerda: espelha para ficar do lado oposto ao texto
            img, fx = img.transpose(Image.FLIP_LEFT_RIGHT), 1 - fx
        # cor da borda: fundo escuro (espaço, noite) pode ser estendido; claro/colorido não
        arr = np.asarray(img)
        borda = np.concatenate([arr[[0, -1]].reshape(-1, 3), arr[:, [0, -1]].reshape(-1, 3)])
        cor_borda = tuple(int(v) for v in np.median(borda, 0))
        escuro = sum(cor_borda) / 3 <= 45
        esc = min(altura_foco * H / max(alt_obj, 1), 0.62 * W / max(larg_obj, 1))
        cobrir = max(W / img.width, H / img.height)
        esc = min(esc, cobrir * 1.6)  # nunca amplia demais (fica pixelizado)
        if not escuro:
            esc = max(esc, cobrir)  # sem fundo escuro não pode haver bordas vazias
        grande = img.resize((max(1, int(img.width * esc)), max(1, int(img.height * esc))), Image.LANCZOS)
        tela = Image.new("RGB", (grande.width + 2 * W, grande.height + 2 * H), cor_borda)
        tela.paste(grande, (W, H))
        if escuro:  # suaviza a emenda entre a foto e o fundo estendido
            mascara_img = Image.new("L", tela.size, 0)
            mascara_img.paste(255, (W + 10, H + 10, W + grande.width - 10, H + grande.height - 10))
            tela = Image.composite(tela, Image.new("RGB", tela.size, cor_borda),
                                   mascara_img.filter(ImageFilter.GaussianBlur(30)))
        x0 = int(fx * grande.width - alvo[0] * W) + W
        y0 = int(fy * grande.height - alvo[1] * H) + H
        if not escuro:
            x0 = min(max(W, x0), grande.width)
            y0 = min(max(H, y0), grande.height)
        return tela.crop((x0, y0, x0 + W, y0 + H))

    @staticmethod
    def _sticker(spr: Image.Image, borda: int = 10) -> Image.Image:
        """Contorno branco grosso à volta da personagem (o "recorte" que salta à vista nas miniaturas)."""
        a = spr.getchannel("A")
        grande = Image.new("RGBA", (spr.width + 4 * borda, spr.height + 4 * borda), (0, 0, 0, 0))
        mascara = Image.new("L", grande.size, 0)
        mascara.paste(a, (2 * borda, 2 * borda))
        mascara = mascara.filter(ImageFilter.MaxFilter(2 * borda + 1)).point(lambda v: 255 if v > 20 else 0)
        sombra = mascara.filter(ImageFilter.GaussianBlur(borda))
        grande.paste((0, 0, 0, 160), (borda // 2, borda), sombra)
        grande.paste((255, 255, 255, 255), (0, 0), mascara)
        grande.alpha_composite(spr, (2 * borda, 2 * borda))
        return grande

    def _texto_mini(self, base: Image.Image, texto: str, x: int, largura: int, y_centro: float,
                    tamanho: int = 190, uma_linha: bool = False) -> None:
        """2 linhas no máximo: a 1ª branca, a 2ª (a palavra que dá o clique) no amarelo do canal."""
        palavras = texto.upper().split()[:4]
        if len(palavras) >= 3 and not uma_linha:
            meio = (len(palavras) + 1) // 2
            linhas = [" ".join(palavras[:meio]), " ".join(palavras[meio:])]
        else:
            linhas = [" ".join(palavras)]
        imgs = [render_texto(l, tamanho, "#FFFFFF" if k == 0 and len(linhas) > 1 else "#FFD21F",
                             largura_max=largura) for k, l in enumerate(linhas)]
        total = sum(i.height for i in imgs) - 30 * (len(imgs) - 1)
        y = y_centro - total / 2
        for img in imgs:
            # sombra dura por baixo para o texto "levantar" do fundo
            sombra = Image.new("RGBA", img.size, (0, 0, 0, 0))
            sombra.putalpha(img.getchannel("A").point(lambda v: int(v * 0.7)))
            xx = (base.width - img.width) / 2 if uma_linha else x
            colar(base, sombra.filter(ImageFilter.GaussianBlur(6)), xx + 8, y + 10)
            colar(base, img, xx, y)
            y += img.height - 30

    def _pilula(self, texto: str, cor: tuple, tamanho: int) -> Image.Image:
        """Texto branco gigante numa placa da cor da fação (lê-se bem com qualquer cor de bandeira)."""
        t = render_texto(texto, tamanho, "#FFFFFF", largura_max=900)
        caixa = t.getchannel("A").point(lambda v: 255 if v > 90 else 0).getbbox()
        if caixa:
            t = t.crop(caixa)
        pad_x, pad_y = 34, 18
        im = Image.new("RGBA", (t.width + 2 * pad_x + 12, t.height + 2 * pad_y + 12), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([12, 12, im.width - 1, im.height - 1], radius=22, fill=(0, 0, 0, 150))  # sombra
        d.rounded_rectangle([0, 0, im.width - 13, im.height - 13], radius=22, fill=tuple(cor[:3]),
                            outline=(255, 255, 255), width=7)
        im.alpha_composite(t, (pad_x, pad_y))
        return im

    def _faixa(self, texto: str, tamanho: int, fundo=(178, 18, 27)) -> Image.Image:
        t = render_texto(texto, tamanho, "#FFFFFF", largura_max=1100)
        caixa = t.getchannel("A").point(lambda v: 255 if v > 90 else 0).getbbox()
        if caixa:
            t = t.crop(caixa)
        im = Image.new("RGBA", (t.width + 60, t.height + 28), tuple(fundo) + (255,))
        im.alpha_composite(t, (30, 14))
        return im

    def _miniatura_guerra(self, pasta: Path, texto: str) -> Path | None:
        """Miniatura do canal de batalhas, pelos padrões dos vídeos mais vistos do nicho:
        A) duelo de números "6 MIL VS 30 MIL" nas cores das fações + nome da batalha + countryballs frente a frente,
           sobre o momento do cerco no mapa tático;
        B) nome da batalha gigante (amarelo) + frase superlativa numa faixa vermelha + bandeiras VS."""
        from .desenho import _bandeira, cor_pais, countryball
        r = getattr(self, "_render_guerra", None)
        if r is None:
            return None
        meta = getattr(self, "_meta_atual", {}) or {}
        W, H = 1280, 720
        taticas = [c for c in r.cenas if c.visual.get("tipo") == "tatico"]
        # o mapa tático mais "cheio" (mais tropas, setas de manobra e choque) é o fundo mais dramático
        alvo = max(taticas, key=lambda c: len(c.visual.get("unidades") or []) + 2 * len(c.visual.get("setas") or [])
                   + 3 * bool(c.visual.get("choque"))) if taticas else None
        if alvo is not None:
            fundo = r._quadro_cena(alvo, alvo.inicio + (alvo.fim - alvo.inicio) * 0.85, 0)
        else:
            mapa = next((c for c in r.cenas if c.visual.get("tipo") == "mapa"), r.cenas[0])
            fundo = r._quadro_cena(mapa, mapa.fim - 0.2, 0)
        # estilo dos canais de countryballs que viralizam: cor saturada, duas bolas GIGANTES e expressivas a sair
        # pelos cantos, texto curto com contorno grosso e o meio livre para o mapa/números
        fundo = ImageEnhance.Contrast(ImageEnhance.Color(fundo.convert("RGB").resize((W, H), Image.LANCZOS))
                                      .enhance(1.9)).enhance(1.2)
        fundo = fundo.filter(ImageFilter.GaussianBlur(1.2))
        if not r.lados:
            r.lados = {"A": {"bandeira": "FR"}, "B": {"bandeira": "GB"}}
        cod_a, cod_b = r.cod("A"), r.cod("B")  # já com a bandeira da época
        cor_a, cor_b = cor_pais(cod_a), cor_pais(cod_b)
        if sum(abs(x - y) for x, y in zip(cor_a, cor_b)) < 140:  # dois lados da mesma cor: o B fica escuro
            cor_b = (38, 40, 48)
        chapeu = r.chapeu("elmo") if getattr(r, "antigo", False) else ""
        forcas = meta.get("forcas") or {}
        nome = meta.get("nome_batalha") or ""
        frase = meta.get("frase_miniatura") or texto

        def vinheta(img: Image.Image, forca: float = 0.5) -> Image.Image:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            d = np.sqrt(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H / 2) / (H * 0.85)) ** 2)
            luz = np.clip(1.0 - forca * d ** 2.2, 0.45, 1.0)[..., None]
            return Image.fromarray(np.clip(np.asarray(img, dtype=np.float32) * luz, 0, 255).astype(np.uint8))

        def titulo(base: Image.Image, txt: str, y: float, tam: int, cor: str = "#FFFFFF", largura: int = 1180) -> None:
            t = render_texto(txt.upper(), tam, cor, largura_max=largura)
            sombra = Image.new("RGBA", t.size, (0, 0, 0, 0))
            sombra.putalpha(t.getchannel("A").filter(ImageFilter.MaxFilter(15)).point(lambda v: min(255, v * 2)))
            colar(base, sombra, (W - t.width) / 2 + 6, y + 9)
            colar(base, t, (W - t.width) / 2, y)

        def bola(cod: str, expr: str, olhar: int, raio: int) -> Image.Image:
            return self._sticker(countryball(cod, raio, expr, chapeu, olhar), borda=12)

        # ---- A: duelo de números sobre o mapa, bolas gigantes a atacar / a gritar
        def viva(c: tuple) -> tuple:
            mx = max(c) or 1
            return tuple(min(255, int(v * 225 / mx)) for v in c)

        def palco(ca: tuple, cb: tuple) -> Image.Image:
            """Fundo limpo: duas metades nas cores das fações com degradê suave e um brilho no centro."""
            im = Image.new("RGB", (W, H), viva(ca))
            ImageDraw.Draw(im).polygon([(W * 0.54, 0), (W, 0), (W, H), (W * 0.46, H)], fill=viva(cb))
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            d = np.sqrt(((xx - W / 2) / (W * 0.55)) ** 2 + ((yy - H * 0.55) / (H * 0.8)) ** 2)
            luz = np.clip(1.12 - 0.5 * d ** 1.5, 0.55, 1.12)[..., None]
            return Image.fromarray(np.clip(np.asarray(im, dtype=np.float32) * luz, 0, 255).astype(np.uint8))

        def num(txt: str) -> int:
            m = re.search(r"\d[\d.\s]*", txt or "")
            v = int(re.sub(r"\D", "", m.group()) or 0) if m else 0
            return v * 1000 if v and v < 1000 and "MIL" in (txt or "").upper() else v

        def exercito(base: Image.Image, cod: str, n: int, lado: int, expr: str) -> None:
            """Fileiras de bolinhas atrás da bola grande: mostra de relance quem é mais numeroso."""
            pos = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (3, 0), (3, 1), (0, 2), (1, 2), (2, 2), (4, 0), (4, 1), (3, 2)]
            for k, (cx, cy) in enumerate(pos[:n]):
                mini = self._sticker(countryball(cod, 46, expr, chapeu, lado), borda=5)
                x = (40 + cx * 105) if lado > 0 else (W - 40 - mini.width - cx * 105)
                colar(base, mini, x, 262 + cy * 62 - 60 * (cx % 2) * 0)

        def linhas_acao(base: Image.Image) -> None:
            """Raios de velocidade convergindo no centro, em branco translúcido."""
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)
            cx, cy = W / 2, H * 0.62
            for g in range(0, 360, 12):
                a1, a2 = np.radians(g), np.radians(g + 3)
                d.polygon([(cx + 120 * np.cos(a1), cy + 120 * np.sin(a1)), (cx + 1600 * np.cos(a1), cy + 1600 * np.sin(a1)),
                           (cx + 1600 * np.cos(a2), cy + 1600 * np.sin(a2)), (cx + 120 * np.cos(a2), cy + 120 * np.sin(a2))],
                          fill=(255, 255, 255, 38))
            base.paste(ov, (0, 0), ov)

        def duelo(base: Image.Image, raio: int = 235, na: int = 0, nb: int = 0) -> None:
            """Duas bolas grandes viradas uma para a outra, exércitos atrás, brilho e VS no meio."""
            linhas_acao(base)
            if na and nb:
                exercito(base, cod_a, na, 1, "raiva")
                exercito(base, cod_b, nb, -1, "medo")
            ba, bb = bola(cod_a, "raiva", 1, raio), bola(cod_b, "medo", -1, raio)
            y = H - ba.height + 150
            dx = (ba.width - 2 * raio) // 2
            colar(base, ba, 20 - dx, y)
            colar(base, bb, W - 20 - ba.width + dx, y)
            vs = render_texto("VS", 170, "#FFD21F", largura_max=320)
            brilho = Image.new("RGBA", (460, 460), (0, 0, 0, 0))
            ImageDraw.Draw(brilho).ellipse([80, 80, 380, 380], fill=(255, 255, 255, 190))
            colar(base, brilho.filter(ImageFilter.GaussianBlur(40)), (W - 460) / 2, H * 0.60 - 130)
            sombra = Image.new("RGBA", vs.size, (0, 0, 0, 0))
            sombra.putalpha(vs.getchannel("A").filter(ImageFilter.MaxFilter(15)).point(lambda v: min(255, v * 2)))
            colar(base, sombra, (W - vs.width) / 2 + 5, H * 0.58 + 7)
            colar(base, vs, (W - vs.width) / 2, H * 0.58)

        # ---- A: números em destaque ("6 MIL VS 30 MIL") + nome da batalha
        A = palco(cor_a, cor_b)
        na_, nb_ = num(forcas.get("A", "")), num(forcas.get("B", ""))
        if na_ and nb_:  # bolinhas proporcionais (1–5 para cada lado)
            m = max(na_, nb_)
            ca, cb = max(1, round(5 * na_ / m)), max(1, round(5 * nb_ / m))
        else:
            ca = cb = 0
        duelo(A, 235)  # (exércitos de bolinhas desligados: ficavam escondidos atrás das bolas grandes)
        if forcas.get("A") and forcas.get("B"):
            pa, pb = self._pilula(forcas["A"], cor_a, 112), self._pilula(forcas["B"], cor_b, 112)
            colar(A, pa, 40, 30)
            colar(A, pb, W - pb.width - 40, 30)
            titulo(A, nome or frase, 200, 96, "#FFD21F", 1000)
        else:
            titulo(A, frase, 34, 140, "#FFD21F", 1180)
        saida = pasta / "miniatura.jpg"
        A.save(saida, quality=95)

        # ---- B: título gigante + frase superlativa (lados trocados para variar o teste A/B)
        B = palco(cor_b, cor_a).transpose(Image.FLIP_LEFT_RIGHT)
        B = palco(cor_a, cor_b)
        duelo(B, 250)
        titulo(B, nome or texto, 34, 150, "#FFFFFF", 1180)
        B.save(pasta / "miniatura_b.jpg", quality=95)
        return saida

    def _miniatura(self, pasta: Path, cenas_cine, texto: str, titulo: str = "", foco: str = "") -> Path:
        """Miniaturas 1280x720 seguindo os padrões dos vídeos mais vistos do nicho "E se…":
        um foco gigante e luminoso sobre fundo escuro, 2–4 palavras em letra condensada com contorno,
        e uma personagem com emoção forte. Gera também a variante B "antes/depois" para o teste A/B do YouTube."""
        from .desenho import boneco
        if self.perfil_id == "guerra":
            feita = self._miniatura_guerra(pasta, texto)
            if feita:
                return feita
        W, H = 1280, 720
        quadro = self._frame_forte(pasta, cenas_cine, titulo, foco)
        if quadro is None:
            quadro = Image.new("RGB", (W, H), (12, 14, 20))
        def graduar(img: Image.Image) -> Image.Image:
            img = ImageEnhance.Contrast(ImageEnhance.Color(img).enhance(1.7)).enhance(1.3)
            img = ImageEnhance.Sharpness(img).enhance(1.6)
            # brilho ("bloom") quente nas zonas claras: o foco parece emitir luz
            from PIL import ImageChops
            claro = img.point(lambda v: max(0, v - 140) * 2).filter(ImageFilter.GaussianBlur(30))
            claro = ImageChops.multiply(claro, Image.new("RGB", img.size, (255, 140, 60)))
            return ImageChops.screen(img, claro)

        base = graduar(self._enquadrar_foco(quadro, W, H))
        A = base.copy()
        # escurece o lado do texto (esquerda) e a base, mantendo o foco luminoso à direita
        sombra = Image.new("L", (W, H), 0)
        ImageDraw.Draw(sombra).polygon([(0, 0), (int(W * 0.62), 0), (int(W * 0.45), H), (0, H)], fill=200)
        A.paste(Image.new("RGB", (W, H), (0, 0, 0)), mask=sombra.filter(ImageFilter.GaussianBlur(90)))
        # personagem do canal, assustada, grande e recortada no canto inferior direito
        spr = self._sticker(boneco("#C62828", "medo", altura=760), borda=12)
        colar(A, spr, W - spr.width * 0.80, H - spr.height * 0.50)
        self._texto_mini(A, texto, 46, int(W * 0.58), H * 0.47)
        saida = pasta / "miniatura.jpg"
        A.save(saida, quality=95)

        # variante B: antes | depois — o foco ao centro, metade normal e metade "apagada" (fria e escura)
        B = graduar(self._enquadrar_foco(quadro, W, H, alvo=(0.5, 0.56), altura_foco=0.72))
        depois = ImageEnhance.Brightness(ImageEnhance.Color(B).enhance(0.1)).enhance(0.5)
        depois = Image.blend(depois, Image.new("RGB", (W, H), (10, 35, 90)), 0.3)
        B.paste(depois.crop((W // 2, 0, W, H)), (W // 2, 0))
        d = ImageDraw.Draw(B)
        d.rectangle([W // 2 - 6, int(H * 0.27), W // 2 + 6, H], fill="#FFD21F")  # abaixo do texto
        self._texto_mini(B, texto, 0, W, H * 0.13, tamanho=125, uma_linha=True)
        B.save(pasta / "miniatura_b.jpg", quality=95)
        return saida
