"""Execução automática em horários fixos (equivalente ao "Schedule Trigger" do n8n).

`python main.py agente --agendar 10:00,19:00` deixa o agente rodando: em cada
horário ele cria e publica um Short; se falhar (ex.: IA sobrecarregada), tenta
de novo 30 minutos depois. Uma trava impede duas execuções ao mesmo tempo.
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Callable

from .config import Config
from .logger import ShortsError, get_logger

log = get_logger("agenda")


def _parse(horarios: list[str]) -> list[tuple[int, int]]:
    res = []
    for h in horarios:
        try:
            hh, mm = h.strip().split(":")
            res.append((int(hh) % 24, int(mm) % 60))
        except ValueError as exc:
            raise ShortsError(f"Horário inválido: {h!r} (use HH:MM, ex.: 10:00,19:30)") from exc
    if not res:
        raise ShortsError("Informe pelo menos um horário (ex.: --agendar 10:00,19:00).")
    return sorted(set(res))


def proxima_execucao(horarios: list[str], agora: datetime | None = None) -> datetime:
    agora = agora or datetime.now()
    for hh, mm in _parse(horarios):
        alvo = agora.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if alvo > agora:
            return alvo
    hh, mm = _parse(horarios)[0]
    return (agora + timedelta(days=1)).replace(hour=hh, minute=mm, second=0, microsecond=0)


@contextmanager
def trava(cfg: Config, validade_horas: float = 3.0):
    arquivo = cfg.output_dir / "agente" / ".trava"
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    if arquivo.exists() and time.time() - arquivo.stat().st_mtime < validade_horas * 3600:
        raise ShortsError(f"Já existe uma execução do agente em andamento (trava em {arquivo}). "
                          "Se não houver, apague esse arquivo.")
    arquivo.write_text(f"{os.getpid()} {datetime.now().isoformat()}", encoding="utf-8")
    try:
        yield
    finally:
        arquivo.unlink(missing_ok=True)


def _dormir_ate(alvo: datetime) -> None:
    while True:
        falta = (alvo - datetime.now()).total_seconds()
        if falta <= 0:
            return
        time.sleep(min(falta, 30))


def agendar(cfg: Config, horarios: list[str], tarefa: Callable[[], None], repetir_em_min: int = 30) -> None:
    log.info(f"⏰ Agente agendado para: {', '.join(f'{h:02d}:{m:02d}' for h, m in _parse(horarios))} "
             "(Ctrl+C para parar)")
    while True:
        alvo = proxima_execucao(horarios)
        log.info(f"Próxima execução: {alvo:%d/%m %H:%M}")
        _dormir_ate(alvo)
        for tentativa in (1, 2):
            try:
                with trava(cfg):
                    tarefa()
                break
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # noqa: BLE001 - o agendador nunca deve morrer por uma falha
                log.error(f"Execução falhou ({exc}).")
                if tentativa == 1:
                    log.info(f"Nova tentativa em {repetir_em_min} min.")
                    _dormir_ate(datetime.now() + timedelta(minutes=repetir_em_min))
