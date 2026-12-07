"""Checagens determinísticas (rápidas, sem IA) de roteiro, gancho e metadados.

Inspirado no benchmarking:
- youtube-agent-skill (hookscore.py): 5 propriedades do gancho e veredito "elo mais fraco"
  (60% média + 40% a pior nota), e as fórmulas de gancho;
- ai-youtube-shorts-automation (script_quality.py): aberturas fracas, palavras de enchimento,
  tamanho do roteiro e pergunta final;
- youtube-marketing-skills + yt-package (title.py): regras de título, descrição e tags de Shorts;
- AgentTube: nada de colchetes, links ou marcações internas na fala.
"""
from __future__ import annotations

import re
import unicodedata

# Fórmulas de gancho (adaptadas das 21 do youtube-agent-skill às curiosidades em português)
FORMULAS_GANCHO = {
    "estatistica": "um número que o espectador não sabia, dito seco, e a consequência",
    "afirmacao_impossivel": "algo que parece mentira, dito como fato (e depois provado)",
    "superlativo": "o maior/mais antigo/mais perigoso de uma categoria",
    "pergunta": "a pergunta exata que o espectador faria, sem responder",
    "revelacao": "promete mostrar algo específico e escondido",
    "alerta": "um perigo ou custo que o espectador nem imagina",
    "relogio": "um prazo ou tempo curto e concreto (em 11 dias, em 3 segundos)",
    "origem": "de onde algo famoso realmente veio",
    "endereco_direto": "fala com o espectador nas 6 primeiras palavras (você está…)",
}

_ABERTURAS_FRACAS = ("olá", "oi ", "fala galera", "e aí", "bem-vindo", "bem vindo", "neste vídeo", "nesse vídeo",
                     "hoje vamos", "hoje eu", "hoje vou", "você já se perguntou", "voce ja se perguntou", "vamos falar")
_ENCHIMENTO = ("basicamente", "literalmente", "na verdade", "tipo assim", "meio que", "sabe?", "galera", "né?")
_CTA = ("inscreva", "se inscreve", "deixa o like", "deixe o like", "curta o vídeo", "ative o sininho", "compartilhe")
_VAGO = {"incrível", "incrivel", "insano", "absurdo", "chocante", "surreal", "louco", "impressionante",
         "inacreditável", "inacreditavel", "épico", "epico", "bizarro", "assustador", "perturbador"}
_ENDERECO = re.compile(r"\b(você|voce|vocês|seu|sua|seus|suas|te|contigo|tu|teu|tua|teus|tuas|ti)\b", re.I)
_RISCO = re.compile(r"\b(morr\w*|mort\w*|perig\w*|perd\w*|nunca|ningu[eé]m|sum\w*|desapare\w*|mat\w*|fatal|"
                    r"risco|proibid\w*|pare|antes|jamais|sozinh\w*|preso|presa|caiu|queda|gelo|congel\w*|afog\w*|"
                    r"sede|fome|hipotermia|tempestade|naufr\w*|deriva|sobreviv\w*|soterrad\w*|ferid\w*)\b", re.I)
_CURIOSIDADE = re.compile(r"\b(por ?que|como|o que|qual|quais|at[eé]|mas|ningu[eé]m|quase|exceto|motivo|verdade|"
                          r"segredo|escondid\w*|ainda)\b", re.I)
_FECHADO = re.compile(r"\b(porque|por isso|o que significa|ou seja)\b", re.I)
_NUMERO = re.compile(r"\b(\d[\d.,]*|um|uma|dois|duas|tr[eê]s|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|vinte|"
                     r"trinta|quarenta|cinquenta|cem|cento|mil|milh[õo]es|milh[ãa]o|bilh[õo]es|bilh[ãa]o)\b", re.I)


def _palavras(t: str) -> list[str]:
    return re.findall(r"[\wÀ-ÿ'%$]+", t.lower())


def limpar_fala(texto: str) -> str:
    """Remove o que não deve ser falado: [marcações], {variáveis}, links, hashtags, emojis e asteriscos."""
    t = re.sub(r"\[[^\]]*\]|\{[^}]*\}", " ", texto)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"(?<!\w)#\w+", " ", t)
    t = "".join(ch for ch in t if not unicodedata.category(ch).startswith("So"))
    t = t.replace("*", "").replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


# ------------------------------------------------------------------ gancho
def pontuar_gancho(texto: str) -> dict:
    """Nota 0-100 do gancho (veredito = 60% média + 40% a pior propriedade)."""
    t = texto.strip()
    w = _palavras(t)
    n = len(w)
    nums = len(_NUMERO.findall(t))
    proprios = sum(1 for x in t.split()[1:] if x[:1].isupper())
    especificidade = max(0, min(100, 34 + nums * 22 + min(18, proprios * 6) - 16 * sum(1 for x in w if x in _VAGO)))
    endereco = max(0, min(100, 30 + 20 * len(_ENDERECO.findall(t)) + (30 if _ENDERECO.search(" ".join(t.split()[:6])) else 0)))
    risco = max(0, min(100, 24 + 26 * len(_RISCO.findall(t)) + (14 if nums else 0)))
    curiosidade = max(0, min(100, 26 + 17 * len(_CURIOSIDADE.findall(t)) + (18 if t.endswith("?") else 0)
                             - (18 if _FECHADO.search(t) else 0)))
    # Shorts: o gancho cabe em ~2-4 s de fala (6 a 14 palavras)
    brevidade = 100 if 6 <= n <= 14 else max(30, 100 - (6 - n) * 12) if n < 6 else max(10, 100 - (n - 14) * 8)
    partes = {"especificidade": especificidade, "endereco": endereco, "risco": risco,
              "curiosidade": curiosidade, "brevidade": brevidade}
    vals = list(partes.values())
    nota = round(0.6 * sum(vals) / len(vals) + 0.4 * min(vals))
    if any(t.lower().startswith(a) for a in _ABERTURAS_FRACAS):
        nota = min(nota, 35)
    return {"nota": nota, "partes": partes, "fraca": min(partes, key=partes.get)}


def melhor_gancho(candidatos: list[str]) -> tuple[str, dict]:
    pontuados = [(c, pontuar_gancho(c)) for c in candidatos if c and c.strip()]
    pontuados.sort(key=lambda x: -x[1]["nota"])
    return pontuados[0]


# ----------------------------------------------------------------- roteiro
def checar_roteiro(textos: list[str], alvo_palavras: int) -> list[str]:
    """Problemas objetivos do roteiro (lista vazia = passou)."""
    problemas: list[str] = []
    tudo = " ".join(textos)
    total = len(tudo.split())
    if total < alvo_palavras - 30:
        problemas.append(f"roteiro curto demais ({total} palavras; mínimo {alvo_palavras - 30})")
    if total > alvo_palavras + 20:
        problemas.append(f"roteiro longo demais ({total} palavras; máximo {alvo_palavras + 20})")
    gancho = textos[0] if textos else ""
    if any(gancho.lower().strip().startswith(a) for a in _ABERTURAS_FRACAS):
        problemas.append(f"abertura fraca no gancho: '{gancho[:40]}'")
    if len(gancho.split()) > 16:
        problemas.append(f"gancho longo ({len(gancho.split())} palavras; o ideal é até 14)")
    for frase in re.split(r"(?<=[.!?…])\s+", tudo):
        if len(frase.split()) > 25:
            problemas.append(f"frase longa demais ({len(frase.split())} palavras): '{frase[:50]}…'")
    achados = [e for e in _ENCHIMENTO if e in tudo.lower()]
    if achados:
        problemas.append(f"palavras de enchimento: {', '.join(achados)}")
    if any(c in " ".join(textos[:-1]).lower() for c in _CTA):
        problemas.append("pedido de inscrição/like fora da última cena (só no fim)")
    return problemas


# ---------------------------------------------------------------- metadados
def ajustar_titulo(titulo: str, limite: int = 70) -> str:
    """Título limpo: sem marcações, no máximo 2 palavras em MAIÚSCULAS e até ~70 caracteres."""
    t = re.sub(r"\s+", " ", titulo.replace("*", "").replace("|", " ")).strip()
    tokens = t.split()
    caps = [i for i, p in enumerate(tokens) if len(re.sub(r"[^\wÀ-ÿ]", "", p)) > 2 and p.isupper()]
    if len(caps) > 2:  # mais que 2 palavras gritando parece spam: mantém só as 2 primeiras em destaque
        manter = set(caps[:2])
        tokens = [p if i in manter or not p.isupper() else p.lower() for i, p in enumerate(tokens)]
        if tokens and tokens[0].islower():
            tokens[0] = tokens[0].capitalize()
    t = " ".join(tokens)
    if len(t) > limite:
        t = t[:limite].rsplit(" ", 1)[0].rstrip(",;:-–")
    return t


def ajustar_tags(tags: list[str], maximo: int = 8) -> list[str]:
    """Shorts: 5 a 8 tags, cada uma com até 30 caracteres, soma abaixo de 500, sem repetição."""
    vistas, saida, total = set(), [], 0
    for tag in tags:
        t = re.sub(r"\s+", " ", str(tag).lstrip("#")).strip()[:30]
        chave = t.lower()
        if not t or chave in vistas or total + len(t) > 480:
            continue
        vistas.add(chave)
        saida.append(t)
        total += len(t)
        if len(saida) >= maximo:
            break
    return saida
