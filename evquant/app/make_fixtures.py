"""Gera fixtures do núcleo Python para validar a porta JS (app/quant.js)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from evquant.core_contracts.errors import DevigNumericalError
from evquant.modeling_calibration.devig import DevigMethod, devig
from evquant.risk_bankroll.kelly import BetCandidate, KellyConfig, size_stakes


def main(out: Path) -> None:
    rng = np.random.default_rng(20_261_210)
    markets: list[list[float]] = [
        [2.10, 3.40, 3.60], [1.90, 1.95], [2.0, 4.0, 4.0], [2.10, 3.90, 4.20],
        [2.05, 2.10], [2.0, 2.0], [1.001, 500.0], [1.0000001, 1e300], [1.5, 1.5],
    ]  # fmt: skip
    for n in (2, 3, 3, 3, 4):
        for _ in range(60):
            p = rng.dirichlet(np.full(n, 2.0))
            p = np.clip(p, 0.01, None)
            p /= p.sum()
            implied = p * (1.0 + rng.uniform(-0.03, 0.12))
            if implied.max() < 0.97:
                markets.append((1.0 / implied).round(3).tolist())
    devig_cases = []
    for odds in markets:
        for method in (DevigMethod.SHIN, DevigMethod.POWER, DevigMethod.MULTIPLICATIVE):
            try:
                r = devig(odds, method)
                devig_cases.append({
                    "odds": odds, "method": method.value, "p": r.probabilities.tolist(),
                    "used": r.method_used.value, "param": r.parameter,
                    "flags": sorted(f.value for f in r.flags), "error": None,
                })  # fmt: skip
            except DevigNumericalError:
                devig_cases.append({"odds": odds, "method": method.value, "error": "degenerate"})
    kelly_cases = []
    cfg = KellyConfig()
    for _ in range(400):
        p = float(rng.uniform(0.05, 0.9))
        o = float(1.02 + rng.exponential(1.5))
        (d,) = size_stakes([BetCandidate("a", "E", "R", p, o)], cfg)
        kelly_cases.append({
            "p": p, "o": o, "ev": d.expected_value, "kf": d.kelly_full,
            "stake": d.stake_pct, "adj": sorted(a.value for a in d.adjustments),
        })  # fmt: skip
    out.write_text(json.dumps({"devig": devig_cases, "kelly": kelly_cases}))
    print(f"{len(devig_cases)} devig, {len(kelly_cases)} kelly -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
