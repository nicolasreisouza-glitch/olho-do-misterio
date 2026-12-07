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


# ============================================================ sobrevivência
# Ambiências e efeitos sintetizados para o formato de sobrevivência (vento, nevasca, mar, selva, gelo a estalar,
# respiração, coração, riser…). Tudo procedural: sem direitos de autor e sempre disponível na nuvem.
AMBIENTES = ("vento", "nevasca", "montanha", "gelo", "chuva", "tempestade", "mar", "mar_tempestade", "selva",
             "floresta", "deserto", "caverna", "fogo", "subaquatico", "silencio")
SFX = ("respiracao", "ofegante", "coracao", "gelo_estalar", "galho", "trovao", "onda", "passos_neve", "rangido",
       "impacto", "agua", "zumbido")


def _ruido(n: int, rng, cor: str = "rosa") -> np.ndarray:
    branco = rng.normal(0, 1, n).astype(np.float32)
    if cor == "branco" or n < 4:
        return branco
    esp = np.fft.rfft(branco)
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    esp = esp / (np.sqrt(f) if cor == "rosa" else f)
    return _normalizar(np.fft.irfft(esp, n=n).astype(np.float32), 0.9)


def _banda(x: np.ndarray, lo: float, hi: float, borda: float = 0.35) -> np.ndarray:
    """Passa-banda por FFT com bordas suaves (rampas de `borda` oitavas)."""
    n = len(x)
    if n < 4:
        return x.astype(np.float32)
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1.0)
    lf = np.log2(f)
    g = np.clip((lf - np.log2(max(lo, 1.0))) / borda + 0.5, 0, 1) * np.clip((np.log2(hi) - lf) / borda + 0.5, 0, 1)
    return np.fft.irfft(np.fft.rfft(x) * g, n=n).astype(np.float32)


def _curva(n: int, rng, passo: float, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Curva aleatória suave (interpolação cosseno entre pontos a cada `passo` segundos)."""
    pts = max(2, int(n / (passo * SR)) + 2)
    v = rng.uniform(lo, hi, pts).astype(np.float32)
    pos = np.arange(n, dtype=np.float64) / (passo * SR)
    i = np.minimum(pos.astype(np.int64), pts - 2)
    w = ((1 - np.cos(np.pi * (pos - i))) / 2).astype(np.float32)
    return v[i] * (1 - w) + v[i + 1] * w


def _convolver(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    n = len(x) + len(k) - 1
    m = 1 << max(1, (n - 1).bit_length())
    return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(k, m), m)[:len(x)].astype(np.float32)


def _reverb(x: np.ndarray, tempo: float = 1.6, mix: float = 0.3, seed: int = 9) -> np.ndarray:
    """Reverberação simples (ruído com decaimento exponencial) — dá 'espaço' aos efeitos."""
    rng = np.random.default_rng(seed)
    m = int(tempo * SR)
    ir = rng.normal(0, 1, m).astype(np.float32) * np.exp(-np.arange(m, dtype=np.float32) / SR * 6.9 / tempo)
    ir = _banda(ir, 150, 7000)
    ir /= float(np.sqrt((ir ** 2).sum())) or 1.0
    seco = np.concatenate([x, np.zeros(m, np.float32)])
    return (seco * (1 - mix) + _convolver(seco, ir) * mix * 3.0).astype(np.float32)


def _impulsos(n: int, rng, por_segundo: float, lo: float = 0.2, hi: float = 1.0, margem: int = 0) -> np.ndarray:
    imp = np.zeros(n, np.float32)
    k = max(0, int(n / SR * por_segundo))
    if k and n > margem + 1:
        np.add.at(imp, rng.integers(0, n - margem - 1, k), rng.uniform(lo, hi, k).astype(np.float32))
    return imp


def _vento(n: int, rng, forca: float = 1.0, assobio: bool = True) -> np.ndarray:
    rajada = _curva(n, rng, 2.3, 0.2, 1.0) ** 1.6
    brilho = _curva(n, rng, 3.4, 0.0, 1.0)
    grave = _normalizar(_banda(_ruido(n, rng, "castanho"), 50, 420), 1.0)
    medio = _normalizar(_banda(_ruido(n, rng, "rosa"), 380, 2600), 1.0)
    sinal = grave * (0.5 + 0.5 * rajada) + medio * 0.55 * forca * rajada * (0.3 + 0.7 * brilho)
    if assobio:  # o vento "canta" nas rajadas (ruído de banda estreita)
        for fc in rng.uniform(520, 1150, 2):
            canto = _normalizar(_banda(_ruido(n, rng, "branco"), fc * 0.985, fc * 1.015, 0.04), 1.0)
            sinal += canto * 0.10 * forca * (_curva(n, rng, 1.9, 0, 1) ** 3) * rajada
    if forca > 1.1:  # nevasca: chiado de neve a bater
        sinal += _normalizar(_banda(_ruido(n, rng, "branco"), 2500, 9000), 1.0) * 0.18 * rajada ** 2
    return _normalizar(sinal, 0.9)


def _chuva(n: int, rng, forca: float = 1.0) -> np.ndarray:
    chiado = _normalizar(_banda(_ruido(n, rng, "rosa"), 900, 9500), 1.0) * (0.75 + 0.25 * _curva(n, rng, 4.0))
    gota = (np.exp(-np.arange(260) / 22.0) * np.sin(np.arange(260) * 2 * np.pi * 2600 / SR)).astype(np.float32)
    gotas = _normalizar(_convolver(_impulsos(n, rng, 70 * forca, 0.05, 1.0), gota), 1.0)
    grave = _normalizar(_banda(_ruido(n, rng, "castanho"), 35, 260), 1.0)
    return _normalizar(chiado * 0.65 + gotas * 0.35 + grave * 0.3 * forca, 0.9)


def _mar(n: int, rng, forca: float = 1.0) -> np.ndarray:
    env = np.zeros(n, np.float32)
    pos = 0
    while pos < n:
        m = int(rng.uniform(5.0, 8.5) / (0.7 + 0.3 * forca) * SR)
        u = np.linspace(0, 1, m, endpoint=False, dtype=np.float32)
        onda = np.where(u < 0.32, (u / 0.32) ** 2, np.exp(-(u - 0.32) * 3.6)).astype(np.float32)
        fim = min(n, pos + m)
        env[pos:fim] += onda[: fim - pos] * rng.uniform(0.55, 1.0)
        pos += int(m * rng.uniform(0.75, 0.95))
    env = np.clip(env, 0, 1.3)
    rebentacao = _normalizar(_banda(_ruido(n, rng, "rosa"), 280, 8000), 1.0) * env ** 1.6
    fundo = _normalizar(_banda(_ruido(n, rng, "castanho"), 25, 380), 1.0) * (0.45 + 0.55 * env)
    return _normalizar(rebentacao * 0.7 + fundo * 0.6 * forca, 0.9)


def _selva(n: int, rng) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / SR
    insetos = np.zeros(n, np.float32)
    for f in rng.uniform(3400, 6400, 3):
        trem = (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(16, 38) * t)) ** 4
        insetos += np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * trem * _curva(n, rng, 2.6, 0.1, 1.0) * 0.12
    aves = np.zeros(n, np.float32)
    for _ in range(max(1, int(n / SR / 2.5))):
        i = int(rng.integers(0, max(1, n - SR)))
        for rep in range(int(rng.integers(1, 4))):
            d = float(rng.uniform(0.07, 0.2))
            m = int(d * SR)
            u = np.arange(m, dtype=np.float32) / SR
            f0 = rng.uniform(1700, 3400)
            freq = f0 + f0 * rng.uniform(0.2, 0.8) * (u / d)
            chilreio = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.sin(np.pi * u / d) ** 2 * rng.uniform(0.08, 0.25)
            j = i + int(rep * (d + 0.06) * SR)
            fim = min(n, j + m)
            if j < n:
                aves[j:fim] += chilreio[: fim - j].astype(np.float32)
    fundo = _normalizar(_banda(_ruido(n, rng, "rosa"), 180, 2800), 1.0) * 0.18 * _curva(n, rng, 3.0, 0.5, 1.0)
    return _normalizar(insetos + aves + fundo, 0.8)


def _fogo(n: int, rng) -> np.ndarray:
    ronco = _normalizar(_banda(_ruido(n, rng, "castanho"), 40, 650), 1.0) * (0.6 + 0.4 * _curva(n, rng, 0.7))
    estalo = (rng.normal(0, 1, 500) * np.exp(-np.arange(500) / 45.0)).astype(np.float32)
    estalos = _normalizar(_banda(_convolver(_impulsos(n, rng, 22, 0.1, 1.0) ** 2, estalo), 900, 9000), 1.0)
    return _normalizar(ronco * 0.55 + estalos * 0.6, 0.9)


def _caverna(n: int, rng) -> np.ndarray:
    fundo = _normalizar(_banda(_ruido(n, rng, "castanho"), 28, 170), 1.0) * 0.5
    u = np.arange(int(0.05 * SR), dtype=np.float32) / SR
    gota = (np.sin(2 * np.pi * np.cumsum(900 + 1600 * u / u[-1]) / SR) * np.exp(-u * 70)).astype(np.float32)
    gotas = _convolver(_impulsos(n, rng, 0.45, 0.3, 1.0), gota)
    gotas = _reverb(gotas, 2.4, 0.55)[:n]
    return _normalizar(fundo + _normalizar(gotas, 1.0) * 0.5, 0.8)


def _subaquatico(n: int, rng) -> np.ndarray:
    ronco = _normalizar(_banda(_ruido(n, rng, "castanho"), 18, 240), 1.0) * (0.7 + 0.3 * _curva(n, rng, 3.0))
    bolhas = np.zeros(n, np.float32)
    for _ in range(max(1, int(n / SR * 0.8))):
        i = int(rng.integers(0, max(1, n - SR)))
        for b in range(int(rng.integers(2, 7))):
            d = float(rng.uniform(0.025, 0.06))
            u = np.arange(int(d * SR), dtype=np.float32) / SR
            f0 = rng.uniform(350, 700)
            bolha = np.sin(2 * np.pi * np.cumsum(f0 + f0 * 1.6 * u / d) / SR) * np.exp(-u * 45) * rng.uniform(0.2, 0.6)
            j = i + int(b * rng.uniform(0.04, 0.12) * SR)
            fim = min(n, j + len(bolha))
            if j < n:
                bolhas[j:fim] += bolha[: fim - j].astype(np.float32)
    return _normalizar(ronco * 0.85 + bolhas * 0.35, 0.85)


def ambiencia(tipo: str, duracao: float, seed: int = 11) -> np.ndarray:
    """Cama de som de um ambiente (estéreo, pico 0,8)."""
    rng = np.random.default_rng(seed)
    n = max(4, int(duracao * SR))
    if tipo == "nevasca":
        mono = _vento(n, rng, forca=1.5)
    elif tipo == "montanha":
        mono = _vento(n, rng, forca=1.1)
    elif tipo == "gelo":
        mono = _vento(n, rng, forca=0.6) * 0.8
    elif tipo == "chuva":
        mono = _chuva(n, rng, 0.8)
    elif tipo == "tempestade":
        mono = _chuva(n, rng, 1.3) * 0.75 + _vento(n, rng, forca=1.2) * 0.5
    elif tipo == "mar":
        mono = _mar(n, rng, 0.8)
    elif tipo == "mar_tempestade":
        mono = _mar(n, rng, 1.4) * 0.75 + _vento(n, rng, forca=1.3) * 0.45 + _chuva(n, rng, 0.8) * 0.25
    elif tipo == "selva":
        mono = _selva(n, rng)
    elif tipo == "floresta":
        mono = _vento(n, rng, forca=0.5, assobio=False) * 0.5 + _selva(n, rng) * 0.35
    elif tipo == "deserto":
        mono = _vento(n, rng, forca=0.7, assobio=False) * 0.8 + \
            _normalizar(_banda(_ruido(n, rng, "branco"), 3500, 12000), 1.0) * 0.12 * _curva(n, rng, 2.0, 0.1, 1.0) ** 2
    elif tipo == "caverna":
        mono = _caverna(n, rng)
    elif tipo == "fogo":
        mono = _fogo(n, rng)
    elif tipo == "subaquatico":
        mono = _subaquatico(n, rng)
    elif tipo == "silencio":
        mono = _normalizar(_banda(_ruido(n, rng, "rosa"), 60, 900), 1.0) * 0.15
    else:  # vento
        mono = _vento(n, rng, forca=0.9)
    # estéreo largo: o canal direito é o mesmo som ligeiramente atrasado
    atraso = int(0.012 * SR)
    dir_ = np.concatenate([np.zeros(atraso, np.float32), mono[:-atraso]]) if n > atraso else mono
    audio = _estereo(mono, dir_)
    fade = min(int(0.4 * SR), n // 4)
    if fade:
        audio[:fade] *= np.linspace(0, 1, fade)[:, None]
        audio[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return _normalizar(audio, 0.8)


def respiracao(duracao: float, ofegante: bool = False, seed: int = 4) -> np.ndarray:
    """Respiração humana: calma (frio, concentração) ou ofegante (pânico, esforço)."""
    rng = np.random.default_rng(seed)
    n = int(duracao * SR)
    saida = np.zeros(n, np.float32)
    ins, exp_, pausa = (0.32, 0.42, 0.06) if ofegante else (1.0, 1.3, 0.7)
    pos = 0.1
    while pos < duracao - 0.3:
        for fase, dur, lo, hi, g in (("in", ins, 380, 2800, 0.7), ("out", exp_, 260, 1700, 1.0)):
            m = int(dur * SR * rng.uniform(0.9, 1.1))
            u = np.linspace(0, 1, m, dtype=np.float32)
            env = np.sin(np.pi * u ** (0.7 if fase == "in" else 1.3)) ** 2
            som = _normalizar(_banda(_ruido(m, rng, "rosa"), lo, hi), 1.0) * env * g
            i = int(pos * SR)
            fim = min(n, i + m)
            if i < n:
                saida[i:fim] += som[: fim - i]
            pos += m / SR
        pos += pausa * rng.uniform(0.8, 1.3)
    return _estereo(_normalizar(saida, 0.8))


def coracao(duracao: float, bpm: float = 72.0) -> np.ndarray:
    n = int(duracao * SR)
    saida = np.zeros(n, np.float32)
    tt = _t(0.32)
    thump = (np.sin(2 * np.pi * (48 + 30 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 13)).astype(np.float32)
    t = 0.05
    while t < duracao - 0.3:
        for off, g in ((0.0, 1.0), (0.22, 0.65)):
            i = int((t + off) * SR)
            fim = min(n, i + len(thump))
            if i < n:
                saida[i:fim] += thump[: fim - i] * g
        t += 60.0 / bpm
    return _estereo(_normalizar(saida, 0.9))


def gelo_estalar(seed: int = 5) -> np.ndarray:
    """Gelo a rachar: estalo seco + o 'piu' metálico do gelo (chirp dispersivo) + gemido grave."""
    rng = np.random.default_rng(seed)
    dur = 1.6
    t = _t(dur)
    n = len(t)
    sinal = np.zeros(n, np.float32)
    for k, (atraso, g) in enumerate(((0.0, 1.0), (0.13, 0.5), (0.31, 0.3))):
        tt = np.clip(t - atraso, 0, None)
        ativo = (t >= atraso).astype(np.float32)
        freq = 180 + rng.uniform(2600, 4200) * np.exp(-tt * rng.uniform(14, 22))
        piu = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-tt * 7) * ativo
        sinal += piu.astype(np.float32) * g
        estalo = _banda(rng.normal(0, 1, n).astype(np.float32), 1500, 9000) * np.exp(-tt * 140) * ativo
        sinal += estalo * 0.6 * g
    gemido = np.sin(2 * np.pi * (70 + 25 * np.sin(2 * np.pi * 1.3 * t)) * t) * np.exp(-t * 2.5) * 0.35
    sinal = _reverb(sinal + gemido.astype(np.float32), 1.8, 0.35)
    return _estereo(_normalizar(sinal, 0.9))


def galho(seed: int = 6) -> np.ndarray:
    """Galho a partir: estalos secos em rajada + ressonância de madeira."""
    rng = np.random.default_rng(seed)
    n = int(0.6 * SR)
    t = _t(0.6)
    imp = np.zeros(n, np.float32)
    for k in range(int(rng.integers(4, 8))):
        imp[int(rng.uniform(0, 0.045) * SR)] += rng.uniform(0.4, 1.0)
    grao = (rng.normal(0, 1, 400) * np.exp(-np.arange(400) / 35.0)).astype(np.float32)
    estalo = _banda(_convolver(imp, grao), 700, 7000)
    madeira = np.sin(2 * np.pi * 420 * t) * np.exp(-t * 60) * 0.5 + np.sin(2 * np.pi * 860 * t) * np.exp(-t * 90) * 0.3
    return _estereo(_normalizar(_reverb(_normalizar(estalo, 1.0) + madeira.astype(np.float32), 0.9, 0.2), 0.9))


def trovao(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dur = 4.5
    n = int(dur * SR)
    t = _t(dur)
    estalo = _normalizar(_banda(_ruido(n, rng, "branco"), 250, 5000), 1.0) * np.exp(-t * 7) * 0.5
    ronco = _normalizar(_banda(_ruido(n, rng, "castanho"), 22, 240), 1.0) * np.exp(-t * 0.75) * \
        (0.55 + 0.45 * _curva(n, rng, 0.3))
    sinal = (estalo + ronco) * np.clip(t / 0.04, 0, 1)
    return _estereo(_normalizar(sinal.astype(np.float32), 0.95))


def onda(seed: int = 8) -> np.ndarray:
    """Uma onda a rebentar (ou água a entrar com força)."""
    rng = np.random.default_rng(seed)
    dur = 2.6
    n = int(dur * SR)
    t = _t(dur)
    env = np.where(t < 0.7, (t / 0.7) ** 2.5, np.exp(-(t - 0.7) * 2.2))
    sinal = _normalizar(_banda(_ruido(n, rng, "rosa"), 200, 9000), 1.0) * env + \
        _normalizar(_banda(_ruido(n, rng, "castanho"), 30, 300), 1.0) * env * 0.6
    return _estereo(_normalizar(sinal.astype(np.float32), 0.9))


def passos_neve(passos: int = 4, intervalo: float = 0.55, seed: int = 10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int((passos * intervalo + 0.5) * SR)
    saida = np.zeros(n, np.float32)
    for p in range(passos):
        m = int(0.16 * SR)
        grao = _impulsos(m, rng, 260, 0.1, 1.0)
        som = _banda(_convolver(grao, rng.normal(0, 1, 90).astype(np.float32)), 500, 6000)
        som *= np.clip(np.sin(np.pi * np.linspace(0, 1, m, dtype=np.float32)), 0, None) ** 0.6
        i = int((p * intervalo * rng.uniform(0.92, 1.08) + 0.05) * SR)
        fim = min(n, i + m)
        saida[i:fim] += som[: fim - i]
    return _estereo(_normalizar(saida, 0.85))


def rangido(seed: int = 12) -> np.ndarray:
    """Rangido de madeira/metal sob tensão (barco, cabana, destroços): pulsos de atrito."""
    rng = np.random.default_rng(seed)
    dur = 1.5
    n = int(dur * SR)
    t = _t(dur)
    freq = 38 + 30 * _curva(n, rng, 0.35)
    fase = np.cumsum(freq) / SR
    pulsos = (np.diff(np.floor(fase), prepend=0) > 0).astype(np.float32)
    som = _banda(_convolver(pulsos, (rng.normal(0, 1, 260) * np.exp(-np.arange(260) / 40.0)).astype(np.float32)),
                 180, 1800)
    som *= np.clip(np.sin(np.pi * t / dur), 0, None) ** 0.8
    return _estereo(_normalizar(_reverb(som, 1.0, 0.25), 0.85))


def agua(seed: int = 13) -> np.ndarray:
    """Mergulho/salpico: corpo a entrar na água."""
    rng = np.random.default_rng(seed)
    dur = 1.4
    n = int(dur * SR)
    t = _t(dur)
    corpo = _normalizar(_banda(_ruido(n, rng, "rosa"), 300, 7000), 1.0) * np.exp(-t * 5) * np.clip(t / 0.01, 0, 1)
    sub = np.sin(2 * np.pi * (60 + 80 * np.exp(-t * 12)) * t) * np.exp(-t * 6) * 0.6
    return _estereo(_normalizar((corpo + sub).astype(np.float32) + _subaquatico(n, rng) * 0.3 * np.clip(t - 0.3, 0, 1), 0.9))


def zumbido(duracao: float = 2.5) -> np.ndarray:
    """Zumbido no ouvido depois de um impacto (tinnitus)."""
    t = _t(duracao)
    sinal = np.sin(2 * np.pi * 3700 * t) * np.exp(-t * 1.4) * np.clip(t / 0.05, 0, 1)
    return _estereo(_normalizar(sinal.astype(np.float32), 0.5))


def riser(duracao: float = 2.2, seed: int = 14) -> np.ndarray:
    """Subida de tensão discreta que acaba seca (antes do silêncio e do impacto)."""
    rng = np.random.default_rng(seed)
    n = int(duracao * SR)
    t = _t(duracao)
    u = t / duracao
    bandas = [_normalizar(_banda(_ruido(n, rng, "rosa"), lo, lo * 2.5), 1.0) for lo in (150, 400, 1000, 2600)]
    pos = u * 3
    sinal = np.zeros(n, np.float32)
    for k, b in enumerate(bandas):
        sinal += b * np.clip(1 - np.abs(pos - k), 0, 1)
    tom = np.sin(2 * np.pi * np.cumsum(70 + 260 * u ** 2) / SR) * 0.35
    env = u ** 2.2 * (0.8 + 0.2 * np.sin(2 * np.pi * (4 + 14 * u) * t))
    return _estereo(_normalizar(((sinal * 0.6 + tom) * env).astype(np.float32), 0.85))


def efeito(nome: str, seed: int = 1, duracao: float = 3.0) -> np.ndarray | None:
    """Efeito pelo nome do catálogo SFX (None se o nome não existir)."""
    if nome == "respiracao":
        return respiracao(duracao, False, seed)
    if nome == "ofegante":
        return respiracao(duracao, True, seed)
    if nome == "coracao":
        return coracao(duracao, 96.0)
    if nome == "gelo_estalar":
        return gelo_estalar(seed)
    if nome == "galho":
        return galho(seed)
    if nome == "trovao":
        return trovao(seed)
    if nome == "onda":
        return onda(seed)
    if nome == "passos_neve":
        return passos_neve(max(2, int(duracao / 0.6)), 0.6, seed)
    if nome == "rangido":
        return rangido(seed)
    if nome == "impacto":
        return impacto()
    if nome == "agua":
        return agua(seed)
    if nome == "zumbido":
        return zumbido(duracao)
    return None


def trilha_sobrevivencia(duracao: float, tensao: list[tuple[float, float, int]], climax: float | None = None,
                         seed: int = 7, ritmo: float = 1.0) -> np.ndarray:
    """Música de tensão que segue o perigo de cada cena e que se OUVE num telemóvel (que não reproduz abaixo de
    ~150 Hz): drone grave com corpo nos médios, ostinato de cordas abafadas que acelera com o perigo, tique-taque de
    relógio na tensão alta, coração com "estalo" audível, cordas dissonantes no auge e silêncio de 0,45 s antes do
    clímax. `ritmo` < 1 (vídeos longos): o ostinato só entra no perigo alto, mais baixo, e sem tique-taque — 14
    minutos de pulso constante cansam."""
    rng = np.random.default_rng(seed)
    n = int(duracao * SR)
    limiar_ostinato = 0.2 if ritmo >= 1 else 0.7
    t = _t(duracao)
    nivel = np.zeros(n, np.float32)
    for ini, fim, v in tensao:
        nivel[int(ini * SR):int(fim * SR)] = (min(5, max(1, v)) - 1) / 4
    k = int(0.8 * SR)  # suaviza as mudanças de nível
    if n > 2 * k:
        c = np.cumsum(np.concatenate([[0.0], nivel]))
        nivel = ((c[k:] - c[:-k]) / k).astype(np.float32)
        nivel = np.concatenate([nivel, np.full(n - len(nivel), nivel[-1], np.float32)])
    raiz = float(rng.choice([41.2, 43.65, 46.25, 49.0]))
    esq = np.zeros(n, np.float32)
    dir_ = np.zeros(n, np.float32)
    # drone: o grave para os auscultadores + o "corpo" (2 oitavas acima, rico em harmónicos) para o telemóvel
    for h, g in ((1, 0.16), (2, 0.08), (3, 0.05)):
        esq += (np.sin(2 * np.pi * raiz * h * t) * g).astype(np.float32)
        dir_ += (np.sin(2 * np.pi * raiz * h * 1.003 * t + 0.7) * g).astype(np.float32)
    corpo = np.zeros(n, np.float32)
    for h in range(1, 9):  # harmónicos já pesados pela banda 140–1400 Hz (sem FFT: 14 min de áudio pesam GBs)
        f = raiz * 4 * h
        banda = min(1.0, max(0.0, (np.log2(f / 140) / 0.35) + 0.5)) * min(1.0, max(0.0, (np.log2(1400 / f) / 0.35) + 0.5))
        if banda > 0:
            corpo += (np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * (banda / h ** 1.3)).astype(np.float32)
    corpo *= (0.5 + 0.5 * _curva(n, rng, 3.0, 0.3, 1.0)).astype(np.float32)
    drone = 0.45 + 0.55 * nivel
    esq = (esq + corpo * 0.24) * drone
    dir_ = (dir_ + np.roll(corpo, 1300) * 0.24) * drone
    # cordas em cluster (segunda menor) com tremolo, só quando o perigo é alto
    cordas = np.zeros(n, np.float32)
    for f in (raiz * 8, raiz * 8 * 1.0595, raiz * 8 * 1.1892):
        fase = rng.uniform(0, 6)
        cordas += (np.sin(2 * np.pi * f * t + fase) + 0.35 * np.sin(4 * np.pi * f * t + fase)).astype(np.float32)
    cordas *= (0.55 + 0.45 * np.sin(2 * np.pi * 7.5 * t)).astype(np.float32) * np.clip((nivel - 0.45) * 2, 0, 1) * 0.10
    esq += cordas
    dir_ += np.roll(cordas, 900)
    # ostinato: cordas abafadas em colcheias (raiz 2 oitavas acima) — o "motor" do thriller; acelera com o perigo
    tn = _t(0.24)
    nota = sum(np.sin(2 * np.pi * raiz * 4 * h * tn) / h ** 1.2 for h in range(1, 7)).astype(np.float32)
    nota *= np.exp(-tn * 16) * np.clip(tn / 0.004, 0, 1)
    nota5 = sum(np.sin(2 * np.pi * raiz * 6 * h * tn) / h ** 1.2 for h in range(1, 6)).astype(np.float32)
    nota5 *= np.exp(-tn * 16) * np.clip(tn / 0.004, 0, 1)
    # tique-taque: estalido de ruído agudo e curtíssimo
    tc = _t(0.03)
    tique = _banda(rng.normal(0, 1, len(tc)).astype(np.float32), 2500, 7000) * np.exp(-tc * 260)
    tique = tique / (float(np.max(np.abs(tique))) or 1.0)
    # coração/tambor: grave + "estalo" do batente que o telemóvel consegue tocar
    tt = _t(0.5)
    bumbo = (np.sin(2 * np.pi * (42 + 55 * np.exp(-tt * 28)) * tt) * np.exp(-tt * 9)).astype(np.float32)
    clique = _banda(rng.normal(0, 1, len(tt)).astype(np.float32), 700, 3500) * np.exp(-tt * 90)
    bumbo = bumbo + clique / (float(np.max(np.abs(clique))) or 1.0) * 0.45
    pos, passo_n = 0.9, 0
    while pos < duracao - 0.6:
        i = int(pos * SR)
        v = float(nivel[min(i, n - 1)])
        bpm = 66 + 64 * v
        colcheia = 30.0 / bpm
        tempo_forte = passo_n % 2 == 0
        # ostinato só a partir de tensão média; o 5.º grau a cada 4 tempos dá movimento
        if v > limiar_ostinato:
            som = nota5 if passo_n % 8 == 6 else nota
            g = (0.22 + 0.35 * v) * (1.0 if tempo_forte else 0.62) * min(1.0, ritmo + 0.1)
            fim = min(n, i + len(som))
            esq[i:fim] += som[: fim - i] * g
            dir_[i:fim] += som[: fim - i] * g * 0.9
        if v > 0.45 and tempo_forte and ritmo >= 1:
            fim = min(n, i + len(tique))
            esq[i:fim] += tique[: fim - i] * (0.08 + 0.16 * v)
            dir_[i:fim] += tique[: fim - i] * (0.07 + 0.14 * v)
        if passo_n % 4 == 0:
            fim = min(n, i + len(bumbo))
            g = 0.14 + 0.30 * v
            esq[i:fim] += bumbo[: fim - i] * g
            dir_[i:fim] += bumbo[: fim - i] * g
        pos += colcheia
        passo_n += 1
    audio = _estereo(esq, dir_)
    env = np.ones(n, np.float32)
    if climax and 0.6 < climax < duracao:
        a, b = int((climax - 0.45) * SR), int(climax * SR)
        env[max(0, a - int(0.08 * SR)):a] = np.linspace(1, 0.04, a - max(0, a - int(0.08 * SR)))
        env[a:b] = 0.04
        volta = min(n, b + int(0.25 * SR))
        env[b:volta] = np.linspace(0.04, 1, volta - b)
    fade = min(int(1.2 * SR), n // 4)
    env[:fade] *= np.linspace(0.3, 1, fade)
    env[-fade:] *= np.linspace(1, 0, fade)
    return _normalizar(audio * env[:, None], 0.85)
