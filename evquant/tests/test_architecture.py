"""Regras de arquitetura verificadas por AST sobre ``src/`` (sem importar os módulos).

* Camadas só importam camadas anteriores (ou a própria):
  ``core_contracts -> ingestion_cache -> normalization_alignment -> modeling_calibration
  -> risk_bankroll -> presentation_alerts -> orchestration``.
* Só ``ingestion_cache/clock.py`` lê o relógio do sistema.
* Zero stubs: nenhum ``pass``, ``...`` solto ou ``NotImplementedError``.
* Nenhum segredo literal com aspeto de chave de API.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "evquant"
LAYERS = (
    "core_contracts",
    "ingestion_cache",
    "normalization_alignment",
    "modeling_calibration",
    "risk_bankroll",
    "presentation_alerts",
    "orchestration",
)
CLOCK_MODULE = SRC / "ingestion_cache" / "clock.py"
CLOCK_CALLS = {"now", "utcnow", "today", "time", "monotonic", "perf_counter", "time_ns"}
CLOCK_OWNERS = {"datetime", "date", "time"}
FILES = sorted(SRC.rglob("*.py"))


def _layer(path: Path) -> str | None:
    rel = path.relative_to(SRC).parts
    return rel[0] if len(rel) > 1 else None


def _ids(paths: list[Path]) -> list[str]:
    return [str(p.relative_to(SRC)) for p in paths]


def test_source_tree_is_not_empty() -> None:
    assert len(FILES) > 20
    assert {_layer(p) for p in FILES} >= set(LAYERS[:5])


@pytest.mark.parametrize("path", FILES, ids=_ids(FILES))
def test_layers_only_import_downwards(path: Path) -> None:
    layer = _layer(path)
    if layer is None:
        return
    allowed = set(LAYERS[: LAYERS.index(layer) + 1])
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        for name in names:
            parts = name.split(".")
            if parts[0] == "evquant" and len(parts) > 1:
                assert parts[1] in allowed, f"{layer} importa {name} (camada superior)"


@pytest.mark.parametrize("path", FILES, ids=_ids(FILES))
def test_no_system_clock_outside_clock_module(path: Path) -> None:
    if path == CLOCK_MODULE:
        return
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in CLOCK_CALLS
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in CLOCK_OWNERS
        ):
            raise AssertionError(f"relógio do sistema em {path.name}:{node.lineno}")
        if isinstance(node, ast.ImportFrom) and node.module == "time":
            raise AssertionError(f"import de time em {path.name}:{node.lineno}")


@pytest.mark.parametrize("path", FILES, ids=_ids(FILES))
def test_no_stubs(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Pass), f"pass em {path.name}:{node.lineno}"
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            assert node.value.value is not Ellipsis, f"... em {path.name}:{node.lineno}"
        if isinstance(node, ast.Name):
            assert node.id != "NotImplementedError", f"stub em {path.name}:{node.lineno}"


SECRET_PATTERN = re.compile(r"[\"'][A-Za-z0-9]{32,}[\"']")


@pytest.mark.parametrize("path", FILES, ids=_ids(FILES))
def test_no_literal_secrets(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert SECRET_PATTERN.search(text) is None, f"literal com aspeto de chave em {path.name}"
