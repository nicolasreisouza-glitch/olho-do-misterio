"""Hash determinístico de configuração e de conteúdo, para rastreabilidade e replay.

``canonical_json`` produz exatamente o mesmo texto para objetos semanticamente iguais,
independentemente da ordem de inserção em dicionários/conjuntos e da forma Unicode das
strings (normalização NFC). Os tipos contam: ``1`` e ``1.0`` têm hashes diferentes. Tipos
não suportados levantam ``TypeError`` (fail-closed: nunca se usa ``repr`` implícito).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import unicodedata
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from enum import Enum

import numpy as np
from pydantic import BaseModel

from evquant.core_contracts.timeutils import to_db_text

JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]

HASH_PREFIX = "sha256:"


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _canonicalize(obj: object) -> JsonValue:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, Enum):
        return _canonicalize(obj.value)
    if isinstance(obj, int | np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        value = float(obj)
        if not math.isfinite(value):
            raise ValueError(f"valor não finito não é serializável de forma canónica: {value}")
        return 0.0 if value == 0.0 else value  # -0.0 -> 0.0
    if isinstance(obj, str):
        return _nfc(obj)
    if isinstance(obj, datetime):
        return to_db_text(obj)
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, timedelta):
        return obj // timedelta(microseconds=1)
    if isinstance(obj, BaseModel):
        return _canonicalize(obj.model_dump(mode="python"))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _canonicalize({f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)})
    if isinstance(obj, np.ndarray):
        return _canonicalize(obj.tolist())
    if isinstance(obj, Mapping):
        out: dict[str, JsonValue] = {}
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError(f"chaves têm de ser str, recebido {type(key).__name__}")
            norm = _nfc(key)
            if norm in out:
                raise ValueError(f"chaves colidem após normalização NFC: {key!r}")
            out[norm] = _canonicalize(value)
        return out
    if isinstance(obj, list | tuple):
        return [_canonicalize(v) for v in obj]
    if isinstance(obj, set | frozenset):
        items = [_canonicalize(v) for v in obj]
        return sorted(items, key=_dumps)
    raise TypeError(f"tipo sem forma canónica: {type(obj).__name__}")


def _dumps(value: JsonValue) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def canonical_json(obj: object) -> str:
    """JSON canónico: chaves ordenadas, sem espaços, UTF-8, NFC, datas UTC de largura fixa."""
    return _dumps(_canonicalize(obj))


def config_hash(obj: object) -> str:
    """``sha256:<hex>`` do JSON canónico de ``obj``."""
    digest = hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
    return HASH_PREFIX + digest


def content_sha256(data: bytes | bytearray | memoryview) -> str:
    """Hash hexadecimal (64 caracteres) dos bytes brutos de uma resposta."""
    if not isinstance(data, bytes | bytearray | memoryview):
        raise TypeError(f"esperado bytes, recebido {type(data).__name__}")
    return hashlib.sha256(bytes(data)).hexdigest()
