"""Gravação do vídeo em paralelo: cada núcleo do processador desenha um trecho dos quadros.

Ideia do super-video-agent (render com vários workers). Os quadros são independentes
(cada um é calculado só a partir do tempo t), então o vídeo é dividido em N trechos
contínuos, cada processo grava o seu com o FFmpeg e no fim os trechos são unidos sem
recodificar, junto com o áudio. No Linux (e no GitHub Actions) usa `fork`; nos outros
sistemas grava num processo só, com o mesmo resultado.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .config import Config
from .logger import ShortsError, get_logger

log = get_logger("render")
_RENDERIZADOR = None  # herdado pelos processos filhos via fork


def workers_padrao() -> int:
    pedido = os.environ.get("RENDER_WORKERS", "").strip()
    if pedido.isdigit():
        return max(1, int(pedido))
    if sys.platform != "linux":  # fork só é seguro no Linux
        return 1
    return max(1, min(4, os.cpu_count() or 1))


def _cmd_ffmpeg(cfg: Config, destino: Path) -> list[str]:
    bitrate = os.environ.get("RENDER_BITRATE", "").strip().upper()  # ex.: 12M → taxa fixa alta (vídeos longos)
    if re.fullmatch(r"\d+(\.\d+)?M", bitrate):
        mbps = float(bitrate[:-1])
        qualidade = ["-b:v", bitrate, "-minrate", f"{mbps * 0.8:g}M", "-maxrate", f"{mbps * 1.5:g}M",
                     "-bufsize", f"{mbps * 2:g}M"]
    else:
        qualidade = ["-crf", str(cfg.crf)]
    return [cfg.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{cfg.width}x{cfg.height}", "-r", str(cfg.fps), "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-preset", os.environ.get("RENDER_PRESET", "faster"), *qualidade,
            "-profile:v", "high", "-g", str(cfg.fps * 2), "-pix_fmt", "yuv420p", str(destino)]


def _gravar_trecho(cfg: Config, renderizador, inicio: int, fim: int, destino: Path, rotulo: str) -> None:
    proc = subprocess.Popen(_cmd_ffmpeg(cfg, destino), stdin=subprocess.PIPE)
    passo = max(1, (fim - inicio) // 4)
    try:
        for n in range(inicio, fim):
            proc.stdin.write(renderizador.quadro(n / cfg.fps).tobytes())
            if (n - inicio) % passo == 0 and n > inicio:
                log.info(f"  {rotulo}: {100 * (n - inicio) // max(1, fim - inicio)}%")
        proc.stdin.close()
    except BrokenPipeError as exc:
        raise ShortsError("O FFmpeg encerrou durante a renderização.") from exc
    finally:
        if hasattr(renderizador, "fechar"):
            renderizador.fechar()
    if proc.wait() != 0:
        raise ShortsError(f"O FFmpeg falhou ao gravar {destino.name}.")


def _trabalho(args) -> str:
    cfg, inicio, fim, destino, rotulo = args
    _gravar_trecho(cfg, _RENDERIZADOR, inicio, fim, Path(destino), rotulo)
    return destino


def gravar(cfg: Config, renderizador, duracao: float, audio: Path, saida: Path, workers: int | None = None) -> Path:
    """Desenha todos os quadros de `renderizador.quadro(t)` e grava o MP4 final com o áudio."""
    global _RENDERIZADOR
    total = int(round(duracao * cfg.fps))
    workers = max(1, min(workers or workers_padrao(), total // (cfg.fps * 2) or 1))
    inicio_t = time.time()
    if hasattr(renderizador, "fechar"):
        renderizador.fechar()  # nada de leitores de vídeo abertos antes do fork
    with tempfile.TemporaryDirectory(prefix="render_", dir=cfg.cache_dir) as tmp:
        tmpd = Path(tmp)
        limites = [round(i * total / workers) for i in range(workers + 1)]
        tarefas = [(cfg, limites[i], limites[i + 1], str(tmpd / f"trecho_{i:02d}.mp4"), f"parte {i + 1}/{workers}")
                   for i in range(workers)]
        if workers == 1:
            _gravar_trecho(cfg, renderizador, 0, total, Path(tarefas[0][3]), "render")
            trechos = [tarefas[0][3]]
        else:
            _RENDERIZADOR = renderizador
            try:
                with mp.get_context("fork").Pool(workers) as pool:
                    trechos = pool.map(_trabalho, tarefas)
            finally:
                _RENDERIZADOR = None
        lista = tmpd / "lista.txt"
        lista.write_text("".join(f"file '{Path(t).as_posix()}'\n" for t in trechos), encoding="utf-8")
        r = subprocess.run([cfg.ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lista),
                            "-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                            "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(saida)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise ShortsError(f"Falha ao juntar o vídeo final: {r.stderr[-300:]}")
    log.info(f"Render: {total} quadros com {workers} núcleo(s) em {time.time() - inicio_t:.0f}s "
             f"({total / max(0.1, time.time() - inicio_t):.0f} quadros/s)")
    return saida
