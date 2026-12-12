"""Trinco de processo único (ficheiro ``<base de dados>.lock``) — Linux/macOS e Windows.

O livro de quotas só pode baixar o consumo com uma sonda gratuita se nenhum outro processo
estiver a gastar ao mesmo tempo (ver ``SqliteQuotaLedger.rebase_from_probe``): o orquestrador
recusa arrancar se outro já tiver o trinco. O sistema operativo liberta-o se o processo morrer.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import TracebackType
from typing import IO

from evquant.core_contracts.errors import ConfigurationError


class LockBusyError(ConfigurationError):
    """Outro processo do orquestrador está a correr com esta base de dados."""


class RunLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle: IO[bytes] | None = None

    def __enter__(self) -> RunLock:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self._path, "a+b")  # fica aberto enquanto o trinco dura
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise LockBusyError(
                f"outro processo do orquestrador está a usar {self._path.name}"
            ) from None
        handle.seek(0)
        handle.truncate()
        handle.write(f"{os.getpid()}\n".encode())
        handle.flush()
        self._handle = handle
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()
