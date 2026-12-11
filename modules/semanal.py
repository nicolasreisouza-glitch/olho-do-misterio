"""Análise semanal: estuda o mercado de Shorts do nicho + o desempenho do próprio canal e grava lições que o agente
usa a seguir nas ideias e nos guiões. Corre sozinha uma vez por semana (workflow semanal-shorts.yml).

Ficheiros (no repositório, para a nuvem os guardar):
  estado/aprendizado_<canal>.json   → {"atual": {...}, "historico": [...]}  (lido pelo agente)
  estado/relatorio_<canal>.md       → resumo legível da semana
"""
from __future__ import annotations

import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

from .config import Config
from .logger import ShortsError, get_logger

log = get_logger("semanal")
VALIDADE_DIAS = 35  # lições mais velhas que isto deixam de ser aplicadas (análise parada = melhor ignorar)


def arquivo(cfg: Config, extensao: str = "json") -> Path:
    nome = "aprendizado" if extensao == "json" else "relatorio"
    return cfg.caminho(f"estado/{nome}_{cfg.canal or 'misterio'}.{extensao}")


def carregar_licoes(cfg: Config) -> dict:
    """Lições da última análise (ou {} se não houver ou estiverem velhas)."""
    try:
        atual = json.loads(arquivo(cfg).read_text(encoding="utf-8")).get("atual") or {}
        dias = (datetime.now(timezone.utc) - datetime.fromisoformat(atual["data"])).days
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return atual if dias <= VALIDADE_DIAS else {}


def _lista(valor, maximo: int = 6) -> list[str]:
    itens = valor if isinstance(valor, list) else []
    return [re.sub(r"\s+", " ", str(i)).strip() for i in itens if str(i).strip()][:maximo]


# Playbook fixo, extraído de 139 canais / 78 Shorts outlier (yt-dlp, dez/2026).
PLAYBOOK_VIRAL = """PLAYBOOK VIRAL (medido em 1063 Shorts de canais dark/survival; os outliers >4x a mediana do canal):
- Os Shorts de sobrevivência que explodem (25M-100M) mostram UMA ação concreta e visível já no 1.º segundo (apanhar, atar, construir, escapar), não uma história narrada por cima de imagens de stock.
- Títulos vencedores são CURTOS (mediana 39 caracteres contra 50 nos fracos), sem hashtags (27% contra 38%) e quase sem números: verbo forte + objeto concreto + superlativo ('GIANT', 'Barehanded', 'Worlds BEST', 'Strange but GENIUS').
- Ganchos que repetem nos outliers: ação extrema à mão ('apanhar com as mãos'), 'isto salvou vidas / usa com CUIDADO', curiosidade incompleta ('Road Block', 'They did WHAT...?'), pergunta 'Porque/Como/O que acontece quando...'.
- Narração por cima de stock genérico tem mediana baixa em quase todos os canais (1-8k views); só vence com mistério/desaparecimento específico e um facto chocante nos primeiros 3 s.
- Estrutura: gancho (0-3 s) com o resultado ou a pergunta; 1 mudança visual a cada 2-3 s; 1 ideia por vídeo; final que fecha o loop ou volta ao início (para ver outra vez).
- Retenção > tudo: o primeiro frame tem de mostrar perigo/ação, a primeira frase tem de ser uma promessa ou um choque, nunca 'Olá' nem contexto.
- NexLev (Shorts faceless de sobrevivência, canais pequenos de 1k-20k subs, 600k-7M views, nov/2026): títulos como 'NEVER Sleep On The Forest Floor' (6,1M), 'How to Survive Falling Out of a Plane' (2,2M), 'You Would Not Survive Being A Salmon' (0,8M), '41 Days Alone After a Hurricane Flipped Her Yacht' (0,85M), 'Never Ration Water in the Desert' (1,9M), 'she kept them alive for 40 days' (0,64M, minúsculas, emocional).
- Três fórmulas que repetem: (1) regra de sobrevivência absoluta 'NEVER/Never + ação' ; (2) 'How to Survive + perigo extremo concreto' ; (3) história humana/animal de lealdade ou salvamento com número de dias ('X dias sozinha', 'ela salvou 100 vidas').
- Quase todos são animação 2D/ilustração ou imagens muito consistentes, não stock aleatório; duração real dos vencedores: 25-35 s ou 80-140 s, nunca >3 min.
- Lições de um criador que monetizou vários canais dark (RunnyIA, 1M+ views, R$12 mil num vídeo): (1) o YouTube avalia CADA vídeo à parte, os inscritos não garantem views, por isso cada vídeo tem de se vender sozinho com gancho e embalagem fortes; (2) a meta é consistência (vários vídeos seguidos a render 8-30 mil), não um viral; (3) título e miniatura só ajudam se o vídeo for bom: edição e retenção primeiro; (4) o vídeo é um jogo: quem clica é o jogador e o narrador é o NPC que o conduz, por isso dar sempre a missão seguinte e um motivo para continuar; (5) abertura que funciona: cena concreta e vívida ('acordas e o vídeo tem 300 mil views'), prova, dor com que o espectador se identifica, promessa e mapa claro ('em N pontos'), que cria um loop aberto; (6) seguir sempre o mesmo processo/checklist em todos os vídeos para não ficar perdido.
- Lições de um canal de Shorts com IA (Matheus Celtic: 14 Shorts passaram 1M views em 10 dias): (1) no feed ninguém vê a miniatura, o PRIMEIRO FRAME é a capa: abrir com o rosto/figura a encher o ecrã já a reagir (63,8% -> 82,2% de retenção) e o título escrito por cima; (2) nunca pedir 'subscreve' a meio (derruba a curva de retenção); no fim pedir um comentário de UMA palavra ('comenta GELO'), que passou de 2 para 2.800 comentários; (3) título começa com 'E se'/'Quem'/'Como' + a ideia, até 50 caracteres, uma palavra em MAIÚSCULAS, sem hashtags; (4) miniatura própria em todos os Shorts (mesma cara, mesmo fundo, 2 linhas, personagem em choque), porque aparece no separador de Shorts, na pesquisa e nos sugeridos; (5) Shorts de história vivem do feed (96% das views), por isso descrição simples sem hashtags nem tags; (6) agendar sempre à mesma hora; (7) ao fim de 48 h ver a % que ficou a ver (meta 75%), a duração média (ideal = duração total) e o segundo exato em que a curva cai; (8) não apagar um Short parado: quando um explode puxa os antigos; (9) o teste de originalidade: se o vídeo pudesse estar noutro canal sem ninguém notar, é substituível; o YouTube penaliza conteúdo em massa quase idêntico ('inauthentic content'), não o uso de IA."""


def texto_para_agente(cfg: Config) -> str:
    """Bloco curto para os prompts de ideias e de guião ('' sem lições)."""
    licoes = carregar_licoes(cfg)
    if not licoes:
        return "\n\n" + PLAYBOOK_VIRAL
    partes = []
    for chave, titulo in (("o_que_funciona", "O QUE ESTÁ A FUNCIONAR (mercado e canal)"),
                          ("formulas_gancho", "FÓRMULAS DE GANCHO EM ALTA"),
                          ("temas_prioritarios", "TEMAS A PRIORIZAR ESTA SEMANA"),
                          ("evitar", "EVITAR"),
                          ("experimentos", "EXPERIÊNCIAS DESTA SEMANA (aplica uma por vídeo)")):
        itens = _lista(licoes.get(chave))
        if itens:
            partes.append(f"{titulo}:\n" + "\n".join(f"- {i}" for i in itens))
    base = "\n\n" + PLAYBOOK_VIRAL
    return base + ("\n\nLIÇÕES DA ANÁLISE SEMANAL (dados reais do mercado e do canal; segue-as sem copiar vídeos; a duração do Short é fixa, ignora o que sugira mudá-la):\n" +
            "\n".join(partes)) if partes else base


def _padroes(itens: list[dict]) -> dict:
    """Estatísticas simples dos títulos do mercado (o LLM interpreta; aqui só se conta)."""
    if not itens:
        return {}
    titulos = [i["titulo"] for i in itens]
    n = len(titulos)
    topo = itens[: max(5, n // 4)]
    pct = lambda xs, f: round(100 * sum(1 for x in xs if f(x)) / max(1, len(xs)))  # noqa: E731
    return {
        "amostra": n,
        "titulos_com_numero_%": pct(titulos, lambda t: bool(re.search(r"\d", t))),
        "titulos_com_pergunta_%": pct(titulos, lambda t: "?" in t),
        "tamanho_mediano_titulo": int(statistics.median(len(t) for t in titulos)),
        "duracao_mediana_s": int(statistics.median(i["duracao"] for i in itens if i["duracao"]) or 0)
        if any(i["duracao"] for i in itens) else 0,
        "topo_com_numero_%": pct([i["titulo"] for i in topo], lambda t: bool(re.search(r"\d", t))),
        "topo_duracao_mediana_s": int(statistics.median(i["duracao"] for i in topo if i["duracao"]) or 0)
        if any(i["duracao"] for i in topo) else 0,
    }


def analisar(cfg: Config) -> dict:
    from .explicativo import criar_agente
    agente = criar_agente(cfg)
    if not agente.llm.disponivel:
        raise ShortsError("A análise semanal precisa de uma IA (GEMINI_API_KEY).")
    agente.llm.visao_forte = True  # nada aqui usa imagens; garante os modelos fortes primeiro

    # ---- mercado: o que está a bombar agora no nicho (todas as pesquisas do formato, sem sorteio)
    vistos, itens = set(), []
    for consulta in getattr(agente, "CONSULTAS", [f"{cfg.agente_nicho[:40]} #shorts"]):
        for i in agente.baixador.pesquisar_titulos(consulta, 25):
            if i["titulo"] not in vistos and 0 < (i["duracao"] or 0) <= 180:
                vistos.add(i["titulo"])
                itens.append(i)
    itens.sort(key=lambda i: i["views"] or 0, reverse=True)
    log.info(f"Mercado: {len(itens)} Shorts analisados.")
    padroes = _padroes(itens)
    mercado = "\n".join(f"- {i['titulo']} · {i['views']:,} views · {i['duracao']}s · {i['canal']}".replace(",", ".")
                        for i in itens[:30]) or "(sem dados: a pesquisa falhou)"

    # ---- canal: o que publicámos e como correu
    if agente.yt.conectado:
        try:
            agente.memoria.atualizar_estatisticas(agente.yt)
        except Exception as exc:  # noqa: BLE001 - sem estatísticas a análise continua só com o mercado
            log.warning(f"Não consegui ler o desempenho do canal: {exc}")
    proprios = [r for r in agente.memoria.registros if r.get("formato") == agente.FORMATO and r.get("stats")]
    proprios.sort(key=lambda r: r["stats"].get("views", 0), reverse=True)
    canal_txt = "\n".join(
        f"- {r.get('titulo') or r.get('tema')} · {r['stats'].get('views', 0)} views · {r['stats'].get('likes', 0)} gostos"
        f" · {r['stats'].get('comentarios', 0)} comentários · tema: {r.get('tema', '')[:70]}" for r in proprios[:20]
    ) or "(ainda sem Shorts deste formato com estatísticas)"

    antes = {}
    try:
        antes = json.loads(arquivo(cfg).read_text(encoding="utf-8")).get("atual") or {}
    except (OSError, ValueError):
        pass
    anterior = (f"Experiências que propus na semana passada: {json.dumps(_lista(antes.get('experimentos')), ensure_ascii=False)}"
                f"\nLições da semana passada: {json.dumps(_lista(antes.get('o_que_funciona')), ensure_ascii=False)}"
                if antes else "(primeira análise)")

    dados = agente.llm.json(f"""És o analista de crescimento de um canal faceless de YouTube Shorts. Nicho: {cfg.agente_nicho}.
Faz a análise DE TENDÊNCIAS (de 3 em 3 dias) e decide como melhorar os Shorts dos próximos 3 dias. Só conclusões que os dados sustentam.

MERCADO AGORA (Shorts do nicho, por visualizações):
{mercado}
Padrões contados nos títulos: {json.dumps(padroes, ensure_ascii=False)}

O NOSSO CANAL (formato atual):
{canal_txt}

{anterior}

A duração dos nossos Shorts é fixa (≈ 45 s): NÃO sugiras mudá-la; trabalha ganchos, temas, estrutura, números e títulos.
Compara: que temas, ganchos, números, durações e ângulos aparecem nos que mais vendem? Que erros evitar? Se houver dados
do canal, que experiências da análise anterior resultaram? Escreve em português de Portugal, direto e concreto.
Responde só com JSON: {{"resumo": "5 a 8 linhas: o que mudou no mercado, o que funcionou e o que não",
"o_que_funciona": ["3 a 6 padrões concretos (ex.: 'gancho com número + local nos 3 primeiros segundos')"],
"formulas_gancho": ["2 a 4 modelos de abertura em alta, com exemplo curto"],
"temas_prioritarios": ["4 a 6 tipos de caso/cenário a fazer nos próximos 3 dias (concretos, filmáveis em bancos de vídeo)"],
"evitar": ["2 a 5 coisas que não rendem ou arriscam o canal"],
"experimentos": ["2 a 3 experiências pequenas e mensuráveis para os próximos 3 dias (ex.: 'duração 35 s em vez de 45 s')"]}}""",
                          agente.system) or {}
    if not isinstance(dados, dict) or not dados.get("o_que_funciona"):
        raise ShortsError("A IA não devolveu a análise; nada foi alterado.")

    atual = {"data": datetime.now(timezone.utc).isoformat(timespec="minutes"),
             "resumo": re.sub(r"[ \t]+", " ", str(dados.get("resumo", ""))).strip()[:1500],
             **{k: _lista(dados.get(k)) for k in ("o_que_funciona", "formulas_gancho", "temas_prioritarios",
                                                  "evitar", "experimentos")},
             "mercado": {"amostra": len(itens), "padroes": padroes, "topo": [
                 {"titulo": i["titulo"], "views": i["views"], "duracao": i["duracao"]} for i in itens[:10]]},
             "canal": {"videos_com_stats": len(proprios), "melhor": (proprios[0].get("titulo") if proprios else None),
                       "views_medianas": int(statistics.median(r["stats"].get("views", 0) for r in proprios))
                       if proprios else None}}
    historico: list = []
    try:
        historico = json.loads(arquivo(cfg).read_text(encoding="utf-8")).get("historico") or []
    except (OSError, ValueError):
        pass
    if antes:
        historico.append({k: antes.get(k) for k in ("data", "resumo", "experimentos", "canal")})
    destino = arquivo(cfg)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps({"atual": atual, "historico": historico[-12:]}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    md = [f"# Análise semanal · {cfg.canal or 'misterio'} · {atual['data'][:10]}", "", atual["resumo"], ""]
    for chave, titulo in (("o_que_funciona", "O que funciona"), ("formulas_gancho", "Fórmulas de gancho"),
                          ("temas_prioritarios", "Temas prioritários"), ("evitar", "Evitar"),
                          ("experimentos", "Experiências desta semana")):
        md += [f"## {titulo}", *[f"- {i}" for i in atual[chave]], ""]
    arquivo(cfg, "md").write_text("\n".join(md), encoding="utf-8")
    log.info(f"Análise semanal gravada em {destino.name} ({len(atual['o_que_funciona'])} lições, "
             f"{len(atual['experimentos'])} experiências).")
    return atual
