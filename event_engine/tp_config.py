from __future__ import annotations

import math
import os


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    try:
        value = float(raw) if raw not in (None, "") else float(default)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {raw!r}")
    return value


TP1_PCT = _env_float("TP1_PCT", 3.0)
TP2_PCT = _env_float("TP2_PCT", 6.0)
TP1_FRACTION = _env_float("TP1_FRACTION", 0.50)
TP2_FRACTION = _env_float("TP2_FRACTION", 0.50)

if not (0.0 < TP1_PCT < TP2_PCT):
    raise ValueError("TP percentages must satisfy 0 < TP1_PCT < TP2_PCT")
if not (0.0 < TP1_FRACTION < 1.0 and 0.0 < TP2_FRACTION < 1.0):
    raise ValueError("TP fractions must each be between 0 and 1")
if not math.isclose(TP1_FRACTION + TP2_FRACTION, 1.0, rel_tol=0.0, abs_tol=1e-9):
    raise ValueError("TP1_FRACTION + TP2_FRACTION must equal 1.0")

NEW_ENTRY_TP_CLOSE_FRACTIONS = (TP1_FRACTION, TP2_FRACTION)
