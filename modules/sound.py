"""Áudio procedural (numpy): trilha ambiente dark, whoosh, impacto e pop.

Tudo é sintetizado por código, então não há problema de direitos autorais.
Também faz a mixagem final com "ducking" (a trilha abaixa quando a voz fala)
e calcula o envelope de volume usado no lip-sync das animações.
"""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

from .config import Config
from .logger import ShortsError, get_logger

log = get_logger("som")
SR = 44100


# ------------------------------------------------------------------ E/S
def carregar(cfg: Config, caminho: Path, sr: int = SR) -> np.ndarray:
    """Decodifica qualquer áudio/vídeo para float32 estéreo (n, 2)."""
    try:
        bruto = subprocess.run(
            [cfg.ffmpeg, "-v", "error", "-i", str(caminho), "-f", "f32le", "-ac", "2", "-ar", str(sr), "pipe:1"],
            capture_output=True, check=True, timeout=300,
        ).stdout
    except subprocess.CalledProcessError as exc:
        raise ShortsError(f"Não consegui decodificar o áudio {caminho.name}: {exc.stderr.decode()[:200]}") from exc
    return np.frombuffer(bruto, dtype=np.float32).reshape(-1, 2).copy()


def carregar_trecho(cfg: Config, caminho: Path, inicio: float, duracao: float, sr: int = SR) -> np.ndarray:
    """Áudio de um trecho do arquivo; devolve silêncio se o vídeo não tiver som."""
    n = int(duracao * sr)
    try:
        bruto = subprocess.run(
            [cfg.ffmpeg, "-v", "error", "-ss", f"{inicio:.3f}", "-t", f"{duracao:.3f}", "-i", str(caminho),
             "-vn", "-f", "f32le", "-ac", "2", "-ar", str(sr), "pipe:1"],
            capture_output=True, check=True, timeout=300,
        ).stdout
        audio = np.frombuffer(bruto, dtype=np.float32).reshape(-1, 2).copy()
    except subprocess.CalledProcessError:
        audio = np.zeros((0, 2), dtype=np.float32)
    if len(audio) < n:
        audio = np.vstack([audio, np.zeros((n - len(audio), 2), dtype=np.float32)])
    return audio[:n]


def normalizar_volume(audio: np.ndarray, rms_alvo: float = 0.12, pico: float = 0.95) -> np.ndarray:
    """Nivela o volume (RMS) sem estourar picos."""
    if not len(audio):
        return audio
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 1e-4:
        return audio
    out = audio * (rms_alvo / rms)
    m = float(np.max(np.abs(out)))
    if m > pico:  # limitador suave
        out = np.tanh(out / pico * 1.2) * pico / np.tanh(1.2)
    return out.astype(np.float32)


def melhor_trecho(cfg: Config, caminho: Path, duracao_total: float, janela: float) -> float:
    """Início do trecho de `janela` segundos com mais energia sonora (o "momento" do clipe)."""
    if duracao_total <= janela + 0.5:
        return 0.0
    try:
        bruto = subprocess.run(
            [cfg.ffmpeg, "-v", "error", "-i", str(caminho), "-vn", "-f", "f32le", "-ac", "1", "-ar", "8000", "pipe:1"],
            capture_output=True, check=True, timeout=300,
        ).stdout
    except subprocess.CalledProcessError:
        return 0.0
    mono = np.abs(np.frombuffer(bruto, dtype=np.float32))
    if len(mono) < 8000:
        return 0.0
    passo = 800  # 0,1 s
    blocos = mono[: len(mono) // passo * passo].reshape(-1, passo).mean(axis=1)
    w = max(1, int(janela * 10))
    if len(blocos) <= w:
        return 0.0
    soma = np.convolve(blocos, np.ones(w), mode="valid")
    soma[: min(len(soma), 5)] *= 0.9  # leve preferência por não começar no frame 0
    return float(np.argmax(soma)) / 10.0


def salvar_wav(caminho: Path, audio: np.ndarray, sr: int = SR) -> Path:
    audio = np.clip(audio, -1.0, 1.0)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    pcm = (audio * 32767).astype("<i2")
    with wave.open(str(caminho), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return caminho


# ------------------------------------------------------------ utilitários
def _t(dur: float) -> np.ndarray:
    return np.arange(int(dur * SR), dtype=np.float32) / SR


def _filtro_fft(sinal: np.ndarray, f_low: float, f_high: float) -> np.ndarray:
    espectro = np.fft.rfft(sinal)
    freqs = np.fft.rfftfreq(len(sinal), 1 / SR)
    mascara = ((freqs >= f_low) & (freqs <= f_high)).astype(np.float32)
    # bordas suaves
    largura = max(1, int(len(freqs) * 0.002))
    mascara = np.convolve(mascara, np.ones(largura) / largura, mode="same")
    return np.fft.irfft(espectro * mascara, n=len(sinal)).astype(np.float32)


def _normalizar(x: np.ndarray, pico: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(x))) or 1.0
    return (x / m * pico).astype(np.float32)


def _estereo(esq: np.ndarray, dir_: np.ndarray | None = None) -> np.ndarray:
    return np.stack([esq, esq if dir_ is None else dir_], axis=1).astype(np.float32)


# ------------------------------------------------------------- geradores
def trilha_dark(duracao: float, seed: int = 7) -> np.ndarray:
    """Drone grave + vento + batida de coração + sinos distantes (tom menor)."""
    rng = np.random.default_rng(seed)
    t = _t(duracao)
    raiz = float(rng.choice([49.0, 55.0, 58.27, 61.74]))
    lfo = 0.6 + 0.4 * np.sin(2 * np.pi * 0.07 * t + rng.uniform(0, 6))
    esq = (np.sin(2 * np.pi * raiz * t) * 0.5
           + np.sin(2 * np.pi * raiz * 1.5 * t) * 0.22
           + np.sin(2 * np.pi * raiz * 2.003 * t) * 0.18
           + np.sin(2 * np.pi * raiz * 2.378 * t) * 0.10) * lfo
    dir_ = (np.sin(2 * np.pi * raiz * 1.002 * t) * 0.5
            + np.sin(2 * np.pi * raiz * 1.5 * 1.003 * t) * 0.22
            + np.sin(2 * np.pi * raiz * 2.0 * t) * 0.18
            + np.sin(2 * np.pi * raiz * 2.381 * t) * 0.10) * lfo

    vento = _filtro_fft(rng.normal(0, 1, len(t)).astype(np.float32), 150, 900)
    vento = _normalizar(vento, 0.25) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.05 * t + 1.3))
    esq, dir_ = esq + vento, dir_ + np.roll(vento, 2200)

    # batida de coração (lub-dub) a ~62 bpm, começa depois do gancho
    batida = np.zeros_like(t)
    thump = np.sin(2 * np.pi * 52 * _t(0.35)) * np.exp(-_t(0.35) * 14)
    periodo = 60 / 62
    inicio = 2.5
    while inicio + 0.6 < duracao:
        for off, ganho in ((0.0, 0.55), (0.24, 0.35)):
            i = int((inicio + off) * SR)
            batida[i:i + len(thump)] += thump[: len(batida) - i] * ganho
        inicio += periodo
    esq, dir_ = esq + batida, dir_ + batida

    # sinos distantes em escala menor pentatônica
    escala = [1, 1.189, 1.335, 1.498, 1.782]
    tempo = 3.0
    while tempo < duracao - 2:
        f = raiz * 8 * float(rng.choice(escala))
        n = int(2.5 * SR)
        tt = _t(2.5)
        sino = (np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(2 * np.pi * f * 2.76 * tt)) * np.exp(-tt * 2.2) * 0.12
        i = int(tempo * SR)
        fim = min(len(t), i + n)
        pan = rng.uniform(0.2, 0.8)
        esq[i:fim] += sino[: fim - i] * (1 - pan)
        dir_[i:fim] += sino[: fim - i] * pan
        tempo += rng.uniform(3.5, 7.0)

    audio = _estereo(esq, dir_)
    fade = min(int(1.5 * SR), len(t) // 4)
    audio[:fade] *= np.linspace(0, 1, fade)[:, None]
    audio[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return _normalizar(audio, 0.8)


def trilha_leve(duracao: float, seed: int = 7) -> np.ndarray:
    """Trilha curiosa e leve para vídeos explicativos: marimba em arpejo, baixo, chimbal e bumbo suaves (tom maior)."""
    rng = np.random.default_rng(seed)
    n_total = int(duracao * SR)
    esq = np.zeros(n_total, dtype=np.float32)
    dir_ = np.zeros(n_total, dtype=np.float32)
    bpm = float(rng.choice([96, 100, 104, 108]))
    colcheia = 60 / bpm / 2
    raiz = float(rng.choice([220.0, 233.08, 246.94, 261.63]))
    semitom = 2 ** (1 / 12)
    # I – V – vi – IV, 2 compassos cada acorde (16 colcheias)
    acordes = [[0, 4, 7, 12], [7, 11, 14, 19], [9, 12, 16, 21], [5, 9, 12, 17]]
    padrao = [0, 2, 1, 3, 2, 1, 3, 2]

    def marimba(f: float, dur: float = 0.45) -> np.ndarray:
        tt = _t(dur)
        env = np.exp(-tt * 9.0)
        return ((np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(2 * np.pi * f * 3.93 * tt) * np.exp(-tt * 30))
                * env).astype(np.float32)

    def somar(sinal: np.ndarray, inicio: float, ganho: float, pan: float = 0.5) -> None:
        i = int(inicio * SR)
        if i >= n_total:
            return
        fim = min(n_total, i + len(sinal))
        esq[i:fim] += sinal[: fim - i] * ganho * (1 - pan) * 2
        dir_[i:fim] += sinal[: fim - i] * ganho * pan * 2

    bumbo = (np.sin(2 * np.pi * (45 + 70 * np.exp(-_t(0.3) * 25)) * _t(0.3)) * np.exp(-_t(0.3) * 12)).astype(np.float32)
    ruido = rng.normal(0, 1, int(0.06 * SR)).astype(np.float32)
    chimbal = (np.diff(ruido, prepend=0) * np.exp(-_t(0.06) * 60)).astype(np.float32)
    passo, tempo = 0, 1.2  # deixa o gancho respirar antes da batida
    while tempo < duracao:
        acorde = acordes[(passo // 16) % 4]
        nota = acorde[padrao[passo % 8]]
        f = raiz * semitom ** nota
        somar(marimba(f), tempo, 0.16, pan=0.35 + 0.3 * (passo % 2))
        if passo % 16 in (0, 6, 10):
            somar(marimba(raiz / 2 * semitom ** acorde[0], 0.8), tempo, 0.20)  # baixo
        if passo % 4 == 0:
            somar(bumbo, tempo, 0.30)
        if passo % 2 == 1:
            somar(chimbal, tempo, 0.05, pan=0.65)
        passo += 1
        tempo += colcheia

    audio = _estereo(esq, dir_)
    fade = min(int(1.0 * SR), len(audio) // 4)
    if fade:
        audio[:fade] *= np.linspace(0, 1, fade)[:, None]
        audio[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return _normalizar(audio, 0.8)


def whoosh(duracao: float = 0.55, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(duracao * SR)
    ruido = rng.normal(0, 1, n).astype(np.float32)
    grave = _filtro_fft(ruido, 120, 900)
    agudo = _filtro_fft(ruido, 900, 6000)
    x = np.linspace(0, 1, n, dtype=np.float32)
    peso = np.clip(x * 1.6, 0, 1)
    env = np.where(x < 0.65, (x / 0.65) ** 2, np.exp(-(x - 0.65) * 12))
    sinal = ((1 - peso) * grave + peso * agudo * 0.7) * env
    return _estereo(*(_normalizar(sinal, 0.8) * g for g in (np.linspace(1, 0.6, n), np.linspace(0.6, 1, n))))


def impacto(duracao: float = 1.4, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _t(duracao)
    freq = 35 + 95 * np.exp(-t * 6)
    fase = 2 * np.pi * np.cumsum(freq) / SR
    sub = np.sin(fase) * np.exp(-t * 2.8)
    estalo = _filtro_fft(rng.normal(0, 1, len(t)).astype(np.float32), 60, 2500) * np.exp(-t * 22)
    return _estereo(_normalizar(sub + _normalizar(estalo, 0.6), 0.95))


def pop(duracao: float = 0.22) -> np.ndarray:
    t = _t(duracao)
    f = 660 + 600 * np.exp(-t * 30)
    sinal = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 18)
    return _estereo(_normalizar(sinal, 0.6))


# ------------------------------------------------------------- loudness
def normalizar_loudness(cfg: Config, wav: Path, alvo_lufs: float = -14.0, pico_db: float = -1.5) -> Path:
    """Loudness integrado em -14 LUFS (padrão do YouTube) com pico máximo de -1,5 dBTP, em duas passagens.

    Sem isso o vídeo soa mais baixo que os vizinhos no feed (shorts-kit, §8). Em caso de erro mantém o original.
    """
    import json as _json
    filtro = f"loudnorm=I={alvo_lufs}:TP={pico_db}:LRA=11"
    try:
        medir = subprocess.run([cfg.ffmpeg, "-hide_banner", "-nostats", "-i", str(wav), "-af",
                                f"{filtro}:print_format=json", "-f", "null", "-"],
                               capture_output=True, text=True, timeout=300)
        bloco = medir.stderr[medir.stderr.rfind("{"): medir.stderr.rfind("}") + 1]
        m = _json.loads(bloco)
        saida = wav.with_name(wav.stem + "_norm.wav")
        aplicar = (f"{filtro}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:"
                   f"measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
        r = subprocess.run([cfg.ffmpeg, "-y", "-v", "error", "-i", str(wav), "-af", aplicar, "-ar", str(SR),
                            "-ac", "2", str(saida)], capture_output=True, text=True, timeout=300)
        if r.returncode != 0 or not saida.exists():
            raise RuntimeError(r.stderr[-200:])
        saida.replace(wav)
        log.info(f"Áudio normalizado: {float(m['input_i']):.1f} → {alvo_lufs:.0f} LUFS")
    except Exception as exc:  # noqa: BLE001 - normalização é melhoria, não pode derrubar o vídeo
        log.warning(f"Não consegui normalizar o volume ({exc}); seguindo com o áudio original.")
    return wav


# ---------------------------------------------------------------- mixagem
def envelope(audio: np.ndarray, fps: int, suavizar: int = 2) -> np.ndarray:
    """Volume normalizado (0..1) por quadro de vídeo, para o lip-sync."""
    mono = np.abs(audio).mean(axis=1) if audio.ndim == 2 else np.abs(audio)
    hop = SR // fps
    n = len(mono) // hop
    if n == 0:
        return np.zeros(1, dtype=np.float32)
    rms = np.sqrt((mono[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    if suavizar > 1:
        rms = np.convolve(rms, np.ones(suavizar) / suavizar, mode="same")
    ref = np.percentile(rms[rms > 0], 95) if np.any(rms > 0) else 1.0
    return np.clip(rms / (ref or 1.0), 0, 1).astype(np.float32)


def mixar(duracao: float, voz: np.ndarray | None, trilha: np.ndarray | None,
          efeitos: list[tuple[float, np.ndarray, float]] | None = None,
          ganho_trilha: float = 0.22, ducking: float = 0.6) -> np.ndarray:
    n = int(duracao * SR)
    saida = np.zeros((n, 2), dtype=np.float32)
    env_voz = None
    if voz is not None and len(voz):
        voz = voz[:n]
        pico = float(np.max(np.abs(voz))) or 1.0
        saida[: len(voz)] += voz / pico * 0.92
        mono = np.abs(voz).mean(axis=1)
        janela = int(0.12 * SR)
        env_voz = np.convolve(mono, np.ones(janela) / janela, mode="same")
        env_voz = np.clip(env_voz / (np.percentile(env_voz, 90) or 1.0), 0, 1)
    if trilha is not None and len(trilha):
        if len(trilha) < n:  # repete a trilha se for curta
            trilha = np.tile(trilha, (int(np.ceil(n / len(trilha))), 1))
        tr = trilha[:n] * ganho_trilha
        if env_voz is not None:
            ganho = np.ones(n, dtype=np.float32)
            ganho[: len(env_voz)] = 1 - ducking * env_voz
            tr = tr * ganho[:, None]
        saida += tr
    for tempo, clip, ganho in efeitos or []:
        i = max(0, int(tempo * SR))
        if i >= n:
            continue
        fim = min(n, i + len(clip))
        saida[i:fim] += clip[: fim - i] * ganho
    pico = float(np.max(np.abs(saida))) or 1.0
    if pico > 0.98:
        saida *= 0.98 / pico
    return saida
