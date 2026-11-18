"""Narração (TTS) com tempo de cada palavra, para legendas e lip-sync.

Ordem automática: ElevenLabs (se houver chave) → Edge-TTS (grátis) →
espeak-ng (offline) → áudio silencioso com tempos estimados.
"""
from __future__ import annotations

import asyncio
import base64
import difflib
import json
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

from .config import Config
from .logger import ShortsError, get_logger

log = get_logger("voz")


@dataclass
class Palavra:
    texto: str
    inicio: float
    fim: float


@dataclass
class Narracao:
    audio: Path
    palavras: list[Palavra]
    duracao: float
    provedor: str

    def salvar_json(self, caminho: Path) -> None:
        caminho.write_text(json.dumps({
            "audio": str(self.audio), "duracao": self.duracao, "provedor": self.provedor,
            "palavras": [asdict(p) for p in self.palavras],
        }, ensure_ascii=False, indent=2), encoding="utf-8")


def duracao_midia(cfg: Config, caminho: Path) -> float:
    try:
        out = subprocess.run(
            [cfg.ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(caminho)],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout.strip()
        return float(out)
    except (subprocess.SubprocessError, ValueError) as exc:
        raise ShortsError(f"Não consegui ler a duração de {caminho.name}: {exc}") from exc


def _tokens(texto: str) -> list[str]:
    return [t for t in re.split(r"\s+", texto.strip()) if t]


def estimar_tempos(texto: str, duracao: float, inicio: float = 0.15) -> list[Palavra]:
    """Distribui as palavras no tempo pelo tamanho de cada uma (+ pausas na pontuação)."""
    toks = _tokens(texto)
    if not toks:
        return []
    pesos = []
    for t in toks:
        p = len(re.sub(r"\W", "", t)) + 2.0
        if re.search(r"[.!?…]$", t):
            p += 5
        elif re.search(r"[,;:]$", t):
            p += 2.5
        pesos.append(p)
    util = max(0.5, duracao - inicio - 0.2)
    escala = util / sum(pesos)
    palavras, t0 = [], inicio
    for tok, p in zip(toks, pesos):
        dur = p * escala
        fala = min(dur, (len(re.sub(r"\W", "", tok)) + 2.0) * escala)
        palavras.append(Palavra(tok, round(t0, 3), round(t0 + fala, 3)))
        t0 += dur
    return palavras


def alinhar_com_texto(texto: str, palavras_tts: list[Palavra]) -> list[Palavra]:
    """Usa as palavras do roteiro (com pontuação) com os tempos vindos do TTS."""
    toks = _tokens(texto)
    if not palavras_tts:
        return []

    def norm(s: str) -> str:
        return re.sub(r"[^\w]", "", s.lower())

    a = [norm(t) for t in toks]
    b = [norm(p.texto) for p in palavras_tts]
    tempos: list[tuple[float, float] | None] = [None] * len(toks)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                p = palavras_tts[j1 + k]
                tempos[i1 + k] = (p.inicio, p.fim)
            continue
        if i2 == i1:  # palavra só no áudio (ex.: número lido por extenso): ignora
            continue
        # trecho divergente: distribui o tempo correspondente do áudio entre as palavras do roteiro
        if j2 > j1:
            ini, fim = palavras_tts[j1].inicio, palavras_tts[j2 - 1].fim
        else:
            ini = palavras_tts[j1 - 1].fim if j1 > 0 else 0.0
            fim = palavras_tts[j1].inicio if j1 < len(palavras_tts) else ini + 0.3 * (i2 - i1)
        passo = max(0.05, fim - ini) / (i2 - i1)
        for k in range(i1, i2):
            tempos[k] = (ini + passo * (k - i1), ini + passo * (k - i1 + 1))
    return [Palavra(t, round(s, 3), round(e, 3)) for t, (s, e) in zip(toks, tempos)]  # type: ignore[misc]


def salvar_srt(palavras: list[Palavra], caminho: Path, por_linha: int = 4) -> Path:
    """Legendas .srt a partir dos tempos de cada palavra (também enviadas ao YouTube como faixa de legenda)."""
    def ts(t: float) -> str:
        t = max(0.0, t)
        h, r = divmod(t, 3600)
        m, s = divmod(r, 60)
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)) % 1000:03d}"
    linhas = []
    for i in range(0, len(palavras), por_linha):
        bloco = palavras[i:i + por_linha]
        linhas.append(f"{len(linhas) + 1}\n{ts(bloco[0].inicio)} --> {ts(bloco[-1].fim)}\n"
                      f"{' '.join(p.texto for p in bloco)}\n")
    caminho.write_text("\n".join(linhas), encoding="utf-8")
    return caminho


class Voz:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def ordem(self) -> list[str]:
        p = self.cfg.tts_provider
        if p in {"elevenlabs", "edge", "espeak", "none"}:
            return [p] + (["edge", "espeak", "none"] if p == "elevenlabs" else ["espeak", "none"] if p == "edge" else [])
        ordem = []
        if self.cfg.elevenlabs_api_key:
            ordem.append("elevenlabs")
        ordem += ["edge", "espeak", "none"]
        return ordem

    def sintetizar(self, texto: str, saida_base: Path) -> Narracao:
        texto = re.sub(r"\s+", " ", texto).strip()
        if not texto:
            raise ShortsError("Roteiro vazio: nada para narrar.")
        for provedor in self.ordem():
            try:
                narr = getattr(self, f"_{provedor}")(texto, saida_base)
                if narr is None:
                    continue
                log.info(f"Narração: {provedor} · {narr.duracao:.1f}s · {len(narr.palavras)} palavras")
                return narr
            except Exception as exc:  # noqa: BLE001 - cai para o próximo provedor
                log.warning(f"TTS '{provedor}' falhou: {exc}")
        raise ShortsError("Nenhum provedor de voz funcionou.")

    # -------------------------------------------------------------- provedores
    def _elevenlabs(self, texto: str, base: Path) -> Narracao | None:
        if not self.cfg.elevenlabs_api_key:
            return None
        url = (f"https://api.elevenlabs.io/v1/text-to-speech/{self.cfg.elevenlabs_voice_id}/with-timestamps"
               "?output_format=mp3_44100_128")
        r = requests.post(url, headers={"xi-api-key": self.cfg.elevenlabs_api_key, "Content-Type": "application/json"},
                          json={
                              "text": texto,
                              "model_id": self.cfg.elevenlabs_model,
                              "voice_settings": {"stability": 0.4, "similarity_boost": 0.8, "style": 0.35,
                                                 "use_speaker_boost": True},
                          }, timeout=180)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        dados = r.json()
        audio = base.with_suffix(".mp3")
        audio.write_bytes(base64.b64decode(dados["audio_base64"]))
        al = dados.get("alignment") or dados.get("normalized_alignment") or {}
        palavras: list[Palavra] = []
        atual, ini, fim = "", None, 0.0
        for ch, s, e in zip(al.get("characters", []), al.get("character_start_times_seconds", []),
                            al.get("character_end_times_seconds", [])):
            if ch.isspace():
                if atual:
                    palavras.append(Palavra(atual, ini, fim))
                atual, ini = "", None
            else:
                if ini is None:
                    ini = s
                atual += ch
                fim = e
        if atual:
            palavras.append(Palavra(atual, ini or 0.0, fim))
        dur = duracao_midia(self.cfg, audio)
        return Narracao(audio, alinhar_com_texto(texto, palavras) or estimar_tempos(texto, dur), dur, "elevenlabs")

    def _edge(self, texto: str, base: Path) -> Narracao | None:
        try:
            import edge_tts
        except ImportError as exc:
            raise RuntimeError("pacote edge-tts não instalado (pip install edge-tts)") from exc
        audio = base.with_suffix(".mp3")
        cfg = self.cfg

        async def _run() -> list[Palavra]:
            kwargs = dict(rate=cfg.edge_rate, pitch=cfg.edge_pitch, boundary="WordBoundary")
            if cfg.proxy:
                kwargs["proxy"] = cfg.proxy
            try:
                comm = edge_tts.Communicate(texto, cfg.edge_voice, **kwargs)
            except TypeError:  # versões antigas do edge-tts
                kwargs.pop("boundary", None)
                comm = edge_tts.Communicate(texto, cfg.edge_voice, **kwargs)
            palavras: list[Palavra] = []
            with open(audio, "wb") as fh:
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        fh.write(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        ini = chunk["offset"] / 1e7
                        palavras.append(Palavra(chunk["text"], ini, ini + chunk["duration"] / 1e7))
            return palavras

        palavras: list[Palavra] = []
        for tentativa in range(3):  # o serviço do Edge às vezes falha por instantes ("No audio was received")
            try:
                palavras = asyncio.run(_run())
                if audio.exists() and audio.stat().st_size >= 1000:
                    break
            except Exception as exc:  # noqa: BLE001
                log.info(f"Edge-TTS falhou ({str(exc)[:80]}); nova tentativa {tentativa + 2}/3…")
            time.sleep(3 + 4 * tentativa)
        if not audio.exists() or audio.stat().st_size < 1000:
            raise RuntimeError("Edge-TTS não devolveu áudio depois de 3 tentativas (sem internet?)")
        dur = duracao_midia(cfg, audio)
        palavras = alinhar_com_texto(texto, palavras) if palavras else estimar_tempos(texto, dur)
        return Narracao(audio, palavras, dur, f"edge ({cfg.edge_voice})")

    def _espeak(self, texto: str, base: Path) -> Narracao | None:
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not exe:
            return None
        audio = base.with_suffix(".wav")
        voz = "pt-br" if self.cfg.idioma.lower().startswith("pt") else "en"
        subprocess.run([exe, "-v", voz, "-s", "165", "-w", str(audio), texto], check=True,
                       capture_output=True, timeout=120)
        dur = duracao_midia(self.cfg, audio)
        return Narracao(audio, estimar_tempos(texto, dur, inicio=0.05), dur, "espeak")

    def _none(self, texto: str, base: Path) -> Narracao:
        log.warning("Sem voz disponível: gerando narração silenciosa (só legendas).")
        dur = max(6.0, len(_tokens(texto)) / 2.6 + 0.6)
        audio = base.with_suffix(".wav")
        subprocess.run([self.cfg.ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        "anullsrc=r=44100:cl=stereo", "-t", f"{dur:.2f}", str(audio)], check=True)
        return Narracao(audio, estimar_tempos(texto, dur), dur, "silêncio")
