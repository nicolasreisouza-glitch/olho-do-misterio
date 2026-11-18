"""Logs coloridos e legíveis no terminal."""
from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import contextmanager

_COLORS = {
    "DEBUG": "\033[90m",
    "INFO": "\033[36m",
    "WARNING": "\033[33m",
    "ERROR": "\033[31m",
    "CRITICAL": "\033[41m",
}
_RESET = "\033[0m"
_BOLD = "\033[1m"


def _supports_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if sys.platform == "win32":
        os.system("")  # ativa sequências ANSI no console do Windows 10+
    return hasattr(sys.stderr, "isatty") and sys.stderr.isatty()


class _Formatter(logging.Formatter):
    def __init__(self, color: bool):
        super().__init__()
        self.color = color

    def format(self, record: logging.LogRecord) -> str:
        ts = time.strftime("%H:%M:%S", time.localtime(record.created))
        level = record.levelname
        msg = record.getMessage()
        if record.exc_info and logging.getLogger().isEnabledFor(logging.DEBUG):
            msg += "\n" + self.formatException(record.exc_info)
        tag = {"INFO": "•", "WARNING": "!", "ERROR": "✖", "DEBUG": "·", "CRITICAL": "✖"}.get(level, "•")
        if self.color:
            c = _COLORS.get(level, "")
            return f"\033[90m{ts}{_RESET} {c}{tag}{_RESET} {msg}"
        return f"{ts} {tag} {msg}"


_configured = False


def setup_logging(verbose: bool = False) -> None:
    global _configured
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    if not _configured:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_Formatter(_supports_color()))
        root.handlers[:] = [handler]
        _configured = True
    for noisy in ("urllib3", "httpx", "httpx2", "httpcore", "PIL", "asyncio", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"shorts.{name}")


def banner(text: str) -> None:
    color = _supports_color()
    line = "─" * max(20, len(text) + 4)
    if color:
        print(f"\n{_BOLD}\033[35m{line}\n  {text}\n{line}{_RESET}", file=sys.stderr)
    else:
        print(f"\n{line}\n  {text}\n{line}", file=sys.stderr)


@contextmanager
def etapa(log: logging.Logger, nome: str):
    """Mede e registra uma etapa do pipeline."""
    inicio = time.time()
    log.info(f"▶ {nome}…")
    try:
        yield
    except Exception:
        log.error(f"Falhou: {nome} ({time.time() - inicio:.1f}s)")
        raise
    else:
        log.info(f"✔ {nome} ({time.time() - inicio:.1f}s)")


class ShortsError(RuntimeError):
    """Erro esperado, com mensagem amigável para o usuário final."""
