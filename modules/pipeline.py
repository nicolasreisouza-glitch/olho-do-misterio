"""Orquestração dos dois modelos de vídeo (usado pelo main.py)."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import sound
from .animator import Animador
from .config import Config
from .downloader import Baixador
from .editor import EditorRanking, ItemRanking, ordem_personalizada, validar_ordem
from .llm import LLM
from .logger import ShortsError, banner, etapa, get_logger
from .research import Pesquisador, Roteiro, roteiro_de_texto, slug
from .voice import Voz

log = get_logger("pipeline")


def _carimbo() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _sem_marcacao(titulo: str) -> str:
    return re.sub(r"\s+", " ", titulo.replace("*", "").replace("|", " ").replace("[", "").replace("]", "")).strip()


def _parse_ordem(texto: str | list[int] | None) -> list[int] | None:
    if not texto:
        return None
    if isinstance(texto, list):
        return texto
    try:
        return [int(x) for x in re.split(r"[,\s;>→-]+", texto.strip()) if x]
    except ValueError as exc:
        raise ShortsError(f"Ordem inválida: {texto!r}. Use algo como 4,2,5,3,1") from exc


# ============================================================ Modelo A
def gerar_ranking(cfg: Config, tema: str | None = None, titulo: str | None = None, top: int = 5,
                  urls: list[str] | None = None, clipes_dir: str | Path | None = None, busca: str | None = None,
                  ordem: str | list[int] | None = None, legendas: list[str] | None = None,
                  max_seg: float | None = None, fundo: str = "blur", musica: str | Path | None = None,
                  efeitos: bool = True, nicho: str = "", seed: int | None = None) -> Path:
    banner("MODELO A · Short de Ranking")
    llm = LLM(cfg)
    log.info(f"IA: {llm.descricao}")
    pesq, baix, editor = Pesquisador(llm), Baixador(cfg), EditorRanking(cfg)

    if not (tema or titulo or urls or clipes_dir or busca):
        with etapa(log, "Pesquisando ideia viral de ranking"):
            ideia = pesq.ideias_ranking(nicho, 1, top)[0]
        tema, titulo, busca = _sem_marcacao(ideia.titulo), ideia.titulo, ideia.busca
        log.info(f"Ideia escolhida: {_sem_marcacao(ideia.titulo)}  (busca: {ideia.busca})")

    with etapa(log, "Obtendo clipes"):
        if clipes_dir:
            clipes = baix.importar_pasta(Path(clipes_dir))[:top]
        elif urls:
            clipes = baix.baixar_varios(urls[:top])
        else:
            consulta = busca or f"{tema} shorts"
            resultados = baix.buscar(consulta, top)
            clipes = baix.baixar_varios([r["url"] for r in resultados])
            for c, r in zip(clipes, resultados):
                c.views = c.views or r.get("views")
            clipes.sort(key=lambda c: c.views or 0, reverse=True)
    if len(clipes) < 2:
        dica = "" if clipes_dir else " Veja os erros de download acima (ou use --clipes-dir com vídeos seus)."
        raise ShortsError(f"Preciso de pelo menos 2 clipes para montar um ranking; consegui {len(clipes)}.{dica}")
    n = len(clipes)

    with etapa(log, "Planejando título e legendas"):
        plano = pesq.planejar_ranking(tema or _sem_marcacao(titulo or ""), [c.to_dict() for c in clipes],
                                      titulo, legendas)
    log.info(f"Título: {plano.titulo}")
    itens = [ItemRanking(i + 1, c, plano.legendas[i]) for i, c in enumerate(clipes)]
    for it in itens:
        log.info(f"  #{it.posicao}: {it.legenda}  ←  {it.clipe.caminho.name}")

    ordem_final = validar_ordem(_parse_ordem(ordem), n) if ordem else ordem_personalizada(n, seed)
    max_seg = max_seg or max(4.0, min(10.0, 55.0 / n))
    nome = f"ranking_{slug(_sem_marcacao(plano.titulo))}_{_carimbo()}"
    saida = cfg.output_dir / f"{nome}.mp4"

    with etapa(log, "Editando o vídeo 9:16"):
        editor.montar(itens, plano.titulo, saida, ordem_final, plano.palavras_chave, max_seg, fundo,
                      Path(musica) if musica else None, efeitos)

    meta = {
        "titulo": plano.titulo, "ordem": ordem_final, "descricao": plano.descricao, "hashtags": plano.hashtags,
        "itens": [{"posicao": it.posicao, "legenda": it.legenda, **it.clipe.to_dict()} for it in itens],
    }
    saida.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    creditos = "\n".join(f"#{it.posicao}: {it.clipe.url}" for it in itens if it.clipe.url)
    saida.with_name(f"{nome}_publicacao.txt").write_text(
        f"TÍTULO: {_sem_marcacao(plano.titulo)}\n\nDESCRIÇÃO: {plano.descricao}\n\n"
        f"HASHTAGS: {' '.join(plano.hashtags)}\n" + (f"\nCRÉDITOS DOS CLIPES:\n{creditos}\n" if creditos else ""),
        encoding="utf-8")
    log.info(f"🎬 Pronto: {saida}")
    return saida


# ============================================================ Modelo B
def _srt(palavras, caminho: Path, por_linha: int = 4) -> None:
    def ts(t: float) -> str:
        h, r = divmod(max(0.0, t), 3600)
        m, s = divmod(r, 60)
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"
    linhas = []
    for i in range(0, len(palavras), por_linha):
        bloco = palavras[i:i + por_linha]
        linhas.append(f"{len(linhas) + 1}\n{ts(bloco[0].inicio)} --> {ts(bloco[-1].fim)}\n"
                      f"{' '.join(p.texto for p in bloco)}\n")
    caminho.write_text("\n".join(linhas), encoding="utf-8")


def gerar_animado(cfg: Config, tema: str | None = None, duracao: int = 45, roteiro_arquivo: str | Path | None = None,
                  nicho: str = "", musica: str | Path | None = None, sem_musica: bool = False) -> Path:
    banner("MODELO B · Short Animado (estilo papel 2.5D)")
    llm = LLM(cfg)
    log.info(f"IA: {llm.descricao}")
    pesq = Pesquisador(llm)

    with etapa(log, "Criando o roteiro"):
        if roteiro_arquivo:
            caminho = Path(roteiro_arquivo)
            if not caminho.exists():
                raise ShortsError(f"Arquivo de roteiro não encontrado: {caminho}")
            roteiro = (Roteiro.carregar(caminho) if caminho.suffix.lower() == ".json"
                       else roteiro_de_texto(caminho.read_text(encoding="utf-8"), tema or ""))
        else:
            if not tema and llm.disponivel:
                tema = pesq.ideias_animado(nicho, 1)[0]
                log.info(f"Tema escolhido pela IA: {tema}")
            roteiro = pesq.roteiro_animado(tema or "", duracao)
    log.info(f"Roteiro: “{_sem_marcacao(roteiro.titulo)}” · {len(roteiro.cenas)} cenas · {roteiro.palavras} palavras")
    for i, c in enumerate(roteiro.cenas):
        log.info(f"  {i + 1:>2}. [{c.cenario}/{c.objeto or '-'}/{c.emocao}/{c.camera}] {c.texto}")

    nome = f"animado_{slug(_sem_marcacao(roteiro.titulo))}_{_carimbo()}"
    pasta = cfg.output_dir / nome
    pasta.mkdir(parents=True, exist_ok=True)
    roteiro.salvar(pasta / "roteiro.json")

    with etapa(log, "Gerando a narração"):
        narr = Voz(cfg).sintetizar(roteiro.texto, pasta / "narracao")
        narr.salvar_json(pasta / "narracao_tempos.json")
    total = narr.duracao + 0.7

    animador = Animador(cfg)
    with etapa(log, "Montando cenas e cenários"):
        cenas = animador.montar_cenas(roteiro, narr, total)
        for c in cenas:
            log.debug(f"cena {c.indice}: {c.inicio:.2f}–{c.fim:.2f}s {c.cenario.nome}")

    with etapa(log, "Mixando áudio (voz + trilha dark + efeitos)"):
        voz = sound.carregar(cfg, narr.audio)
        env = sound.envelope(voz, cfg.fps)
        trilha = None
        if musica:
            trilha = sound.carregar(cfg, Path(musica))
        elif not sem_musica:
            trilha = sound.trilha_dark(total, seed=len(roteiro.texto))
        efeitos = [(0.0, sound.impacto(), 0.55)]
        whoosh = sound.whoosh()
        efeitos += [(max(0.0, c.inicio - 0.12), whoosh, 0.42) for c in cenas[1:]]
        mix = sound.mixar(total, voz, trilha, efeitos, ganho_trilha=0.20, ducking=0.55)
        mix_wav = sound.normalizar_loudness(cfg, sound.salvar_wav(pasta / "audio_final.wav", mix))

    saida = cfg.output_dir / f"{nome}.mp4"
    with etapa(log, f"Renderizando {int(total * cfg.fps)} quadros"):
        animador.renderizar(cenas, narr, mix_wav, env, total, saida, miniatura=pasta / "capa.jpg")
    _srt(narr.palavras, pasta / "legendas.srt")
    (pasta / "publicacao.txt").write_text(
        f"TÍTULO: {_sem_marcacao(roteiro.titulo)}\n\nDESCRIÇÃO: {roteiro.descricao}\n\n"
        f"HASHTAGS: {' '.join(roteiro.hashtags or ['#shorts', '#curiosidades'])}\n\nROTEIRO:\n{roteiro.texto}\n",
        encoding="utf-8")
    log.info(f"🎬 Pronto: {saida}")
    log.info(f"   Arquivos de apoio (roteiro, capa, legendas .srt, áudio): {pasta}")
    return saida
