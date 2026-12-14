from __future__ import annotations

import hashlib
import math
import os
from typing import Any, Literal

import numpy as np
import pandas as pd

from event_engine.tp_config import TP1_PCT, TP2_PCT, TP1_FRACTION, TP2_FRACTION

# =============================================================================
# Ajay R5.41 — parameters copied from the supplied Pine source
# =============================================================================
ALMA_TIMEFRAME_MINUTES = 480  # 1H chart * intRes(8) = 480m = 8H
ALMA_TIMEFRAME_HOURS = 8
ALMA_BASIS_TYPE = "ALMA"
ALMA_BASIS_LEN = 2
ALMA_SIGMA = 5.0
ALMA_OFFSET = 0.85
DELAY_OFFSET = 0
USE_ALTERNATE_SIGNALS = True
INT_RES = 8

SWING_LEN = 10
ZONE_HISTORY = 20
BOX_WIDTH = 2.5

STRATEGY_VERSION = (
    "zone-midpoint-v5-5m-visit-no-zone-age-limit-stop10-"
    f"tp1-{TP1_PCT:g}-{TP1_FRACTION * 100:g}pct-"
    f"tp2-{TP2_PCT:g}-{TP2_FRACTION * 100:g}pct-2tp-be-on-tp1-"
    "demand-short-supply-long"
)

MIN_BARS = 70
# Production entry filters selected from the last completed audit. Keep them
# explicit and small so their effect remains observable in the new trade set.
FIXED_STOP_PCT = float(os.environ.get("FIXED_STOP_PCT", "10.00"))
if not (0.0 < FIXED_STOP_PCT <= 10.0):
    raise ValueError("FIXED_STOP_PCT must be in (0, 10]")
MAX_SIGNAL_RISK_PCT = min(float(os.environ.get("MAX_SIGNAL_RISK_PCT", str(FIXED_STOP_PCT))), FIXED_STOP_PCT)
MIN_STRUCTURE_ROOM_R = float(os.environ.get("MIN_STRUCTURE_ROOM_R", "1.20"))
REQUIRE_DIRECTIONAL_CANDLE = os.environ.get("REQUIRE_DIRECTIONAL_CANDLE", "false").lower() == "true"
REQUIRE_STRUCTURE_OBSTACLE = os.environ.get("REQUIRE_STRUCTURE_OBSTACLE", "false").lower() == "true"

# Pine visual S/R settings (diagnostic layer; not an entry filter)
SR_ENABLE = True
SR_STRENGTH = 2
SR_RB = 10
SR_PRD = 284
SR_CHANNEL_W = 10
SR_LABEL_LOC = 55
SR_ZONE_WIDTH_PCT = 2
SR_USE_ZONES = True
SR_USE_HL_ZONES = True
SR_EXPAND = True
SR_SUPPORT_COLOR = "#00DBFF"
SR_RESISTANCE_COLOR = "#E91E63"



def _safe_num(value: Any, default: float = 0.0) -> float:
    try:
        x = float(value)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _wilder_rma(series: pd.Series, length: int) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").astype(float)
    out = pd.Series(np.nan, index=s.index, dtype=float)
    if len(s) < length:
        return out
    first = s.iloc[:length].mean()
    out.iloc[length - 1] = first
    alpha = 1.0 / float(length)
    for i in range(length, len(s)):
        prev = out.iloc[i - 1]
        value = s.iloc[i]
        out.iloc[i] = prev + alpha * (value - prev) if pd.notna(value) else prev
    return out


def calc_atr(df: pd.DataFrame, length: int) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return _wilder_rma(tr, length)




def _wma(series: pd.Series, length: int) -> pd.Series:
    length = max(1, int(length))
    weights = np.arange(1, length + 1, dtype=float)
    numeric = pd.to_numeric(series, errors="coerce").astype(float)
    return numeric.rolling(length, min_periods=length).apply(
        lambda x: float(np.dot(x, weights) / weights.sum()), raw=True
    )


def calc_hma(series: pd.Series, length: int) -> pd.Series:
    """Legacy helper retained only for backwards-compatible tests; not used by Ajay trigger."""
    length = max(1, int(length))
    half = max(1, length // 2)
    sqrt_len = max(1, int(round(math.sqrt(length))))
    return _wma(2.0 * _wma(series, half) - _wma(series, length), sqrt_len)


def calc_alma(series: pd.Series, length: int = 2, offset: float = 0.85, sigma: float = 5.0) -> pd.Series:
    """Port of TradingView ta.alma() with the Pine defaults from Ajay R5.41."""
    length = max(1, int(length))
    numeric = pd.to_numeric(series, errors="coerce").astype(float)
    if length == 1:
        return numeric.copy()
    # TradingView ta.alma() applies the ALMA weights from the OLDEST sample
    # in the window to the NEWEST sample. With pandas rolling(), x[0] is the
    # oldest value and x[-1] is the newest, so this dot product matches Pine.
    m = float(offset) * (length - 1)
    s = length / max(float(sigma), 1e-12)
    weights = np.array(
        [math.exp(-((i - m) ** 2) / (2.0 * s * s)) for i in range(length)],
        dtype=float,
    )
    weights /= weights.sum()
    return numeric.rolling(length, min_periods=length).apply(
        lambda x: float(np.dot(x, weights)), raw=True
    )


def _ema(series: pd.Series, length: int) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").astype(float)
    return numeric.ewm(span=int(length), adjust=False, min_periods=1).mean()


def compute_pine_keltner_channels(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the eight visible channel lines from Ajay R5.41.

    Pine: ta.kc(close, 80, multiplier), followed by ta.ema(..., 50).
    """
    out = _normalize_1h(df)
    prev_close = out["close"].shift(1)
    tr = pd.concat([
        out["high"] - out["low"],
        (out["high"] - prev_close).abs(),
        (out["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    basis = _ema(out["close"], 80)
    span = _ema(tr, 80)
    bands = {}
    for name, mult in (("kc1", 10.5), ("kc2", 9.5), ("kc3", 8.0), ("kc4", 3.0)):
        upper = _ema(basis + span * mult, 50)
        lower = _ema(basis - span * mult, 50)
        bands[f"{name}_upper"] = upper
        bands[f"{name}_lower"] = lower
    return pd.DataFrame(bands, index=out.index)


def _make_zone_id(symbol: str, kind: str, zone: dict[str, Any]) -> str:
    """Return a stable identity for one economic zone.

    Do not use the rolling DataFrame integer index as the identity.  The same
    historical candle can have a different integer position when the API
    window changes. Identity is symbol + kind + origin timestamp only; rolling
    ATR-derived bounds are mutable geometry and must not reset a zone visit.
    """
    origin_ts_ms = int(zone.get("origin_ts_ms", -1) or -1)
    # Zone bounds can drift when rolling ATR/indicator windows advance. They
    # describe the current geometry, not the identity of the originating zone.
    raw = f"ZONE:{symbol.upper()}:{kind.upper()}:{origin_ts_ms}"
    return "ZID_" + hashlib.sha256(raw.encode("utf-8")).hexdigest().upper()[:24]


def _make_event_id(symbol: str, direction: str, timestamp: int, zone_origin_ts_ms: int | None, entry: float) -> str:
    # The trigger timestamp keeps each visit event unique; the zone component
    # uses the stable zone-origin timestamp rather than a rolling DataFrame index.
    raw = f"AJAY_R541:{symbol.upper()}:{direction.upper()}:{timestamp}:{zone_origin_ts_ms if zone_origin_ts_ms is not None else -1}:{entry:.12f}"
    return "ZONE_" + hashlib.sha256(raw.encode()).hexdigest().upper()[:24]


def _normalize_1h(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"Missing candle columns: {sorted(missing)}")

    raw_ts = out["timestamp"]
    # Exchange APIs in this project return epoch milliseconds.  Calling
    # pd.to_datetime() without a unit silently interprets those integers as
    # nanoseconds, turning 2026 timestamps into dates around 1970.
    # Preserve already-datetime values, otherwise infer the epoch unit from
    # the magnitude of numeric timestamps.
    if pd.api.types.is_datetime64_any_dtype(raw_ts):
        out["timestamp"] = pd.to_datetime(raw_ts, utc=True, errors="coerce")
    else:
        numeric_ts = pd.to_numeric(raw_ts, errors="coerce")
        numeric_ratio = float(numeric_ts.notna().mean()) if len(numeric_ts) else 0.0
        if numeric_ratio >= 0.99:
            finite = numeric_ts.dropna().abs()
            magnitude = float(finite.median()) if not finite.empty else 0.0
            if magnitude >= 1e17:
                unit = "ns"
            elif magnitude >= 1e14:
                unit = "us"
            elif magnitude >= 1e11:
                unit = "ms"
            elif magnitude >= 1e8:
                unit = "s"
            else:
                unit = None
            if unit is not None:
                out["timestamp"] = pd.to_datetime(numeric_ts, unit=unit, utc=True, errors="coerce")
            else:
                out["timestamp"] = pd.to_datetime(raw_ts, utc=True, errors="coerce")
        else:
            out["timestamp"] = pd.to_datetime(raw_ts, utc=True, errors="coerce")

    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "close_time" in out.columns:
        raw_close = out["close_time"]
        if pd.api.types.is_datetime64_any_dtype(raw_close):
            out["close_time"] = pd.to_datetime(raw_close, utc=True, errors="coerce")
        else:
            numeric_close = pd.to_numeric(raw_close, errors="coerce")
            finite_close = numeric_close.dropna().abs()
            magnitude_close = float(finite_close.median()) if not finite_close.empty else 0.0
            close_unit = "ns" if magnitude_close >= 1e17 else "us" if magnitude_close >= 1e14 else "ms" if magnitude_close >= 1e11 else "s" if magnitude_close >= 1e8 else None
            out["close_time"] = pd.to_datetime(numeric_close, unit=close_unit, utc=True, errors="coerce") if close_unit else pd.to_datetime(raw_close, utc=True, errors="coerce")
    else:
        out["close_time"] = out["timestamp"] + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    out = out.dropna(subset=["timestamp", "close_time", "open", "high", "low", "close", "volume"])
    out = out.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)

    # A 1H candle sequence compressed into milliseconds is always a malformed
    # timestamp conversion, not valid market data. Fail loudly instead of
    # allowing all candles to land in one 8H bucket and suppress signals.
    if len(out) >= 3:
        deltas = out["timestamp"].diff().dropna()
        if not deltas.empty and deltas.median() < pd.Timedelta(minutes=30):
            raise ValueError(
                "Invalid 1H timestamp spacing after normalization: "
                f"median_delta={deltas.median()}"
            )
    return out


def _drop_incomplete_1h(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Ajay strategy has calc_on_every_tick=false; use only closed chart bars."""
    out = _normalize_1h(df)
    if out.empty:
        return out
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
    last_ts = out["timestamp"].iloc[-1]
    # Binance timestamp is candle-open time. A 1H bar is complete one hour after start.
    if last_ts + pd.Timedelta(hours=1) > now:
        out = out.iloc[:-1].reset_index(drop=True)
    return out


def _aggregate_8h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 1h bars and explicitly identify complete UTC 8h candles.

    A missing entire 8h bucket must not be silently skipped before ALMA(2),
    otherwise bars 16 hours apart are treated as adjacent HTF observations.
    """
    x = _normalize_1h(df_1h)
    x["bucket"] = x["timestamp"].dt.floor("8h")
    g = x.groupby("bucket", sort=True, observed=True)
    tf = g.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        bars=("close", "size"),
        first_ts=("timestamp", "first"),
        last_ts=("timestamp", "last"),
    ).reset_index()
    complete = []
    for row in tf.itertuples(index=False):
        expected = [row.bucket + pd.Timedelta(hours=offset) for offset in range(8)]
        actual = x.loc[x["bucket"] == row.bucket, "timestamp"].tolist()
        complete.append(actual == expected)
    tf["complete"] = complete
    return tf


def _aggregate_complete_3h_bars(df_1h: pd.DataFrame, decision_boundary: Any) -> pd.DataFrame:
    """Aggregate only complete, contiguous UTC 3-hour bars available at a decision boundary."""
    boundary = pd.to_datetime(decision_boundary, utc=True, errors="coerce")
    if pd.isna(boundary):
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    x = _normalize_1h(df_1h)
    # Exchange close_time is authoritative when available (Binance commonly
    # reports :59.999). Fall back to the exact one-hour close for older inputs.
    if "close_time" in x.columns:
        close_time = pd.to_datetime(x["close_time"], utc=True, errors="coerce")
    else:
        close_time = x["timestamp"] + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    x = x.loc[close_time <= boundary].copy()
    if x.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    x["bucket"] = x["timestamp"].dt.floor("3h")
    rows: list[dict[str, Any]] = []
    for bucket, group in x.groupby("bucket", sort=True, observed=True):
        group = group.sort_values("timestamp")
        expected = [bucket + pd.Timedelta(hours=offset) for offset in range(3)]
        if group["timestamp"].tolist() != expected:
            continue
        rows.append({
            "timestamp": bucket,
            "open": float(group.iloc[0]["open"]),
            "high": float(group["high"].max()),
            "low": float(group["low"].min()),
            "close": float(group.iloc[-1]["close"]),
            "volume": float(group["volume"].sum()),
        })
    result = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    if len(result) > 1:
        gaps = result["timestamp"].diff().ne(pd.Timedelta(hours=3))
        gap_positions = np.flatnonzero(gaps.to_numpy())
        # _pine_zone_walk interprets adjacent rows as adjacent candles. Keep only
        # the latest contiguous suffix rather than compressing missing 3h bars
        # into a fictitious continuous series.
        if gap_positions.size:
            result = result.iloc[int(gap_positions[-1]):].reset_index(drop=True)
    return result


def add_3h_zone_confluence(
    signal: dict[str, Any],
    df_1h: pd.DataFrame,
    *,
    max_distance_pct: float | None = None,
    snapshot_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Attach informational same-side 1h/3h zone confluence without changing entry eligibility.

    ``snapshot_cache`` is deliberately caller-scoped (normally one symbol scan),
    so multiple fresh signals at the same decision boundary share one 3h zone walk
    without retaining DataFrames or market state across symbols/runs.
    """
    try:
        tolerance = (
            max(0.0, float(max_distance_pct))
            if max_distance_pct is not None
            else max(0.0, float(os.environ.get("MTF_ZONE_CONFLUENCE_MAX_DISTANCE_PCT", "3.0")))
        )
    except (TypeError, ValueError):
        tolerance = 3.0

    zone = signal.get("zone") if isinstance(signal.get("zone"), dict) else {}
    confirmation = signal.setdefault("confirmation", {})
    if not isinstance(confirmation, dict):
        confirmation = {}
        signal["confirmation"] = confirmation
    kind = str(zone.get("kind") or ("DEMAND" if str(signal.get("type", "")).upper() == "LONG" else "SUPPLY")).upper()
    try:
        poi_1h = float(zone.get("poi"))
        top_1h = float(zone.get("top"))
        bottom_1h = float(zone.get("btm", zone.get("bottom")))
    except (TypeError, ValueError):
        confirmation["mtf_zone_confluence"] = {"status": "unavailable", "reason": "invalid_1h_zone"}
        return signal
    if kind not in {"DEMAND", "SUPPLY"} or not all(math.isfinite(v) and v > 0 for v in (poi_1h, top_1h, bottom_1h)) or top_1h < bottom_1h:
        confirmation["mtf_zone_confluence"] = {"status": "unavailable", "reason": "invalid_1h_zone"}
        return signal

    boundary = signal.get("decision_boundary_ts") or signal.get("trigger_bar_close_time")
    if not boundary:
        confirmation["mtf_zone_confluence"] = {"status": "unavailable", "reason": "missing_decision_boundary"}
        return signal

    boundary_ts = pd.to_datetime(boundary, utc=True, errors="coerce")
    cache_key = f"{id(df_1h)}|{boundary_ts.floor('3h') if not pd.isna(boundary_ts) else 'NaT'}"
    snapshot = snapshot_cache.get(cache_key) if isinstance(snapshot_cache, dict) else None
    if not isinstance(snapshot, dict):
        try:
            bars_3h = _aggregate_complete_3h_bars(df_1h, boundary)
            if len(bars_3h) < MIN_BARS:
                snapshot = {
                    "status": "unavailable", "reason": "insufficient_complete_3h_history",
                    "complete_3h_bars": len(bars_3h), "as_of": str(boundary),
                }
            else:
                bars_3h["atr50"] = calc_atr(bars_3h, 50)
                active_supply, active_demand, _, _, _ = _pine_zone_walk(bars_3h.reset_index(drop=True))
                snapshot = {
                    "status": "ok", "supply": active_supply, "demand": active_demand,
                    "complete_3h_bars": len(bars_3h), "as_of": str(boundary),
                }
        except Exception as exc:
            snapshot = {"status": "unavailable", "reason": type(exc).__name__, "as_of": str(boundary)}
        if isinstance(snapshot_cache, dict):
            snapshot_cache[cache_key] = snapshot

    if snapshot.get("status") != "ok":
        confirmation["mtf_zone_confluence"] = {
            key: value for key, value in snapshot.items() if key not in {"supply", "demand"}
        }
        return signal

    candidates = snapshot.get("demand" if kind == "DEMAND" else "supply") or []
    if not candidates:
        confirmation["mtf_zone_confluence"] = {
            "status": "no_3h_zone", "kind": kind,
            "one_hour": {"poi": poi_1h, "top": top_1h, "bottom": bottom_1h},
            "complete_3h_bars": snapshot.get("complete_3h_bars"),
            "as_of": str(boundary),
        }
        return signal

    try:
        nearest = min(candidates, key=lambda candidate: abs(float(candidate.get("poi", 0.0)) - poi_1h))
        poi_3h = float(nearest["poi"])
        top_3h = float(nearest["top"])
        bottom_3h = float(nearest["btm"])
        if not all(math.isfinite(v) and v > 0 for v in (poi_3h, top_3h, bottom_3h)) or top_3h < bottom_3h:
            raise ValueError("invalid_3h_zone")
        overlap = max(bottom_1h, bottom_3h) <= min(top_1h, top_3h)
        poi_distance_pct = abs(poi_3h - poi_1h) / poi_1h * 100.0
        status = "confluent" if overlap or poi_distance_pct <= tolerance else "not_confluent"
        confirmation["mtf_zone_confluence"] = {
            "status": status,
            "kind": kind,
            "one_hour": {"poi": poi_1h, "top": top_1h, "bottom": bottom_1h},
            "three_hour": {"poi": poi_3h, "top": top_3h, "bottom": bottom_3h},
            "overlap": bool(overlap),
            "poi_distance_pct": poi_distance_pct,
            "max_distance_pct": tolerance,
            "complete_3h_bars": snapshot.get("complete_3h_bars"),
            "as_of": str(boundary),
        }
    except Exception as exc:
        confirmation["mtf_zone_confluence"] = {
            "status": "unavailable", "reason": type(exc).__name__, "as_of": str(boundary),
        }
    return signal


def _attach_exact_alternate_series(df: pd.DataFrame, mode: Literal["historical", "live"] = "live") -> pd.DataFrame:
    """Attach Ajay R5.41 ``request.security(..., 480, ..., lookahead_on)`` values.

    ``historical`` reproduces TradingView's stable historical HTF mapping: the
    final 8H ALMA value is repeated on every 1H bar belonging to that 8H bucket.

    ``live`` reproduces the important realtime distinction without corrupting
    historical bars: every *completed* 8H bucket uses the historical mapping,
    while only the current 8H bucket is reconstructed as a developing HTF bar.
    Thus, for the current 8H bucket, each closed 1H bar gets its own developing
    ALMA state and consecutive bars inside that bucket can legitimately cross.
    Earlier 8H buckets are never rebuilt as developing bars, which prevents the
    large number of synthetic historical BUY/SELL markers seen in earlier builds.
    """
    out = _normalize_1h(df)
    out = out.drop(
        columns=["alma_close_alt", "alma_open_alt", "pine_buy", "pine_sell", "alternate_mode"],
        errors="ignore",
    ).copy()
    out["_bucket"] = out["timestamp"].dt.floor("8h")

    tf = _aggregate_8h(out)
    tf_idx = tf.set_index("bucket")

    # ALMA(2) for an 8h bucket is valid only when this bucket and its immediately
    # preceding UTC 8h bucket are both complete. Never compress a missing bucket.
    hist_close: dict[pd.Timestamp, float] = {}
    hist_open: dict[pd.Timestamp, float] = {}
    for row in tf.itertuples(index=False):
        previous = tf_idx.loc[row.bucket - pd.Timedelta(hours=8)] if row.bucket - pd.Timedelta(hours=8) in tf_idx.index else None
        if not bool(row.complete) or previous is None or not bool(previous["complete"]):
            continue
        hist_close[row.bucket] = float(calc_alma(pd.Series([float(previous["close"]), float(row.close)]), ALMA_BASIS_LEN, ALMA_OFFSET, ALMA_SIGMA).iloc[-1])
        hist_open[row.bucket] = float(calc_alma(pd.Series([float(previous["open"]), float(row.open)]), ALMA_BASIS_LEN, ALMA_OFFSET, ALMA_SIGMA).iloc[-1])

    mapped_close = pd.Series(hist_close, dtype=float, name="alma_close_alt")
    mapped_open = pd.Series(hist_open, dtype=float, name="alma_open_alt")
    out = out.join(mapped_close, on="_bucket")
    out = out.join(mapped_open, on="_bucket")

    if mode == "historical":
        out["alternate_mode"] = "historical_lookahead_on"
    else:
        # Rebuild only the latest developing 8h bucket. It must be a contiguous
        # prefix from the UTC bucket open and must follow a complete prior bucket.
        latest_bucket = out["_bucket"].iloc[-1]
        mask = out["_bucket"].eq(latest_bucket)
        current_rows = out.loc[mask].sort_values("timestamp")
        previous_bucket = latest_bucket - pd.Timedelta(hours=8)
        previous = tf_idx.loc[previous_bucket] if previous_bucket in tf_idx.index else None
        current_expected = [latest_bucket + pd.Timedelta(hours=offset) for offset in range(len(current_rows))]
        current_actual = current_rows["timestamp"].tolist()
        current_prefix_complete = current_actual == current_expected
        if previous is not None and bool(previous["complete"]) and current_prefix_complete and len(current_rows) > 0:
            m = ALMA_OFFSET * (ALMA_BASIS_LEN - 1)
            sigma_scale = ALMA_BASIS_LEN / ALMA_SIGMA
            weights = np.array([math.exp(-((j - m) ** 2) / (2.0 * sigma_scale * sigma_scale)) for j in range(ALMA_BASIS_LEN)], dtype=float)
            weights /= weights.sum()
            prev_close = float(previous["close"])
            prev_open = float(previous["open"])
            current_close = pd.to_numeric(current_rows["close"], errors="coerce").to_numpy(dtype=float)
            current_open = float(current_rows["open"].iloc[0])
            out.loc[mask, "alma_close_alt"] = weights[0] * prev_close + weights[1] * current_close
            out.loc[mask, "alma_open_alt"] = weights[0] * prev_open + weights[1] * current_open

        out["alternate_mode"] = "live_current_8h_developing"

    out.drop(columns=["_bucket"], inplace=True, errors="ignore")

    # Pine ta.crossover()/ta.crossunder() are evaluated bar-by-bar using the
    # current value and the immediately previous chart-bar value.
    out["pine_buy"] = (
        (out["alma_close_alt"] > out["alma_open_alt"])
        & (out["alma_close_alt"].shift(1) <= out["alma_open_alt"].shift(1))
    ).fillna(False)
    out["pine_sell"] = (
        (out["alma_close_alt"] < out["alma_open_alt"])
        & (out["alma_close_alt"].shift(1) >= out["alma_open_alt"].shift(1))
    ).fillna(False)
    return out


def _pine_overlap_check(new_poi: float, zones: list[dict[str, Any]], atr: float) -> bool:
    """Literal behavior of the supplied Pine f_check_overlapping()."""
    if not zones:
        return True
    atr_threshold = atr * 2.0
    okay = True
    for zone in zones:
        top = float(zone["top"])
        bottom = float(zone["btm"])
        poi = (top + bottom) / 2.0
        upper = poi + atr_threshold
        lower = poi - atr_threshold
        if new_poi >= lower and new_poi <= upper:
            okay = False
            break
        else:
            okay = True
    return okay


def _build_zone(
    top_or_bottom: float,
    box_type: int,
    atr: float,
    start: int,
    *,
    origin_ts_ms: int | None = None,
    symbol: str = "",
) -> dict[str, Any]:
    if not math.isfinite(float(top_or_bottom)):
        raise ValueError(f"zone anchor must be finite, got {top_or_bottom!r}")
    if not math.isfinite(float(atr)) or float(atr) <= 0:
        raise ValueError(f"zone ATR must be finite and > 0, got {atr!r}")
    buffer = atr * (BOX_WIDTH / 10.0)
    if box_type == 1:
        top = top_or_bottom
        bottom = top - buffer
    else:
        bottom = top_or_bottom
        top = bottom + buffer
    zone = {
        "top": top,
        "btm": bottom,
        "poi": (top + bottom) / 2.0,
        "start": int(start),
        "origin_ts_ms": int(origin_ts_ms) if origin_ts_ms is not None else -1,
    }
    if symbol:
        kind = "SUPPLY" if box_type == 1 else "DEMAND"
        zone["zone_id"] = _make_zone_id(symbol, kind, zone)
    return zone


def _pine_zone_walk(df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    supply: list[dict[str, Any]] = []
    demand: list[dict[str, Any]] = []
    supply_bos: list[dict[str, Any]] = []
    demand_bos: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []

    n = len(df)
    for i in range(SWING_LEN * 2, n):
        p = i - SWING_LEN
        h = float(df.loc[p, "high"])
        l = float(df.loc[p, "low"])
        atr_raw = float(df.loc[i, "atr50"])
        atr_valid = math.isfinite(atr_raw) and atr_raw > 0
        atr = atr_raw if atr_valid else 0.0
        origin_ts_ms = int(pd.Timestamp(df.loc[p, "timestamp"]).timestamp() * 1000)

        is_ph = all(h >= float(df.loc[p-k, "high"]) for k in range(1, SWING_LEN+1)) and all(
            h >= float(df.loc[p+k, "high"]) for k in range(1, SWING_LEN+1)
        )
        is_pl = all(l <= float(df.loc[p-k, "low"]) for k in range(1, SWING_LEN+1)) and all(
            l <= float(df.loc[p+k, "low"]) for k in range(1, SWING_LEN+1)
        )

        # Pine is if swing_high, else if swing_low.
        if is_ph and atr_valid:
            zone = _build_zone(h, 1, atr, p, origin_ts_ms=origin_ts_ms)
            if _pine_overlap_check(zone["poi"], supply, atr):
                supply.insert(0, zone)
                del supply[ZONE_HISTORY:]
        elif is_pl and atr_valid:
            zone = _build_zone(l, -1, atr, p, origin_ts_ms=origin_ts_ms)
            if _pine_overlap_check(zone["poi"], demand, atr):
                demand.insert(0, zone)
                del demand[ZONE_HISTORY:]

        close = float(df.loc[i, "close"])
        # Logical representation of f_sd_to_bos(): broken boxes are removed
        # from the active list and an immutable BOS record is retained for plots/logs.
        kept_supply = []
        for z in supply:
            if close >= float(z["top"]):
                supply_bos.append({**z, "break_idx": i, "break_time": df.loc[i, "timestamp"].isoformat(), "type": "SUPPLY_BOS"})
            else:
                kept_supply.append(z)
        supply = kept_supply

        kept_demand = []
        for z in demand:
            if close <= float(z["btm"]):
                demand_bos.append({**z, "break_idx": i, "break_time": df.loc[i, "timestamp"].isoformat(), "type": "DEMAND_BOS"})
            else:
                kept_demand.append(z)
        demand = kept_demand

        snapshots.append(
            {
                "idx": i,
                "time": df.loc[i, "timestamp"].isoformat(),
                "supply": [dict(z) for z in supply],
                "demand": [dict(z) for z in demand],
            }
        )

    return supply, demand, supply_bos, demand_bos, snapshots


def _zone_context(zone: dict[str, Any], current_idx: int, df: pd.DataFrame) -> dict[str, Any]:
    start = int(zone["start"])
    move_idx = min(start + 6, current_idx)
    base = _safe_num(df.loc[start, "close"])
    end_close = _safe_num(df.loc[move_idx, "close"])
    atr_raw = _safe_num(df.loc[start, "atr50"], float("nan"))
    impulse_atr = (
        round(abs(end_close - base) / atr_raw, 3)
        if math.isfinite(atr_raw) and atr_raw > 0 else None
    )
    return {
        "start_idx": start,
        "origin_ts_ms": int(zone.get("origin_ts_ms", -1) or -1),
        "zone_id": zone.get("zone_id"),
        "age_bars": max(0, current_idx - start),
        "impulse_atr": impulse_atr,
    }


def _signal_forensics(
    direction: str,
    cur_o: float,
    cur_h: float,
    cur_l: float,
    cur_c: float,
    atr: float,
    zone: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic, pre-entry observations for later forensic analysis.

    This helper only records measurements from the signal candle and the zone.
    It never rejects a setup and never changes the strategy trigger.
    """
    safe_atr = max(float(atr), 1e-12)
    rng = max(float(cur_h) - float(cur_l), 0.0)
    body = abs(float(cur_c) - float(cur_o))
    upper_wick = max(0.0, float(cur_h) - max(float(cur_o), float(cur_c)))
    lower_wick = max(0.0, min(float(cur_o), float(cur_c)) - float(cur_l))
    close_location = ((float(cur_c) - float(cur_l)) / rng) if rng > 0 else 0.5
    directional_close_location = close_location if direction == "LONG" else 1.0 - close_location
    directional_wick = lower_wick if direction == "LONG" else upper_wick

    zone_top = _safe_num(zone.get("top"), 0.0)
    zone_bottom = _safe_num(zone.get("btm"), 0.0)
    zone_width = max(0.0, zone_top - zone_bottom)
    if direction == "LONG":
        penetration_raw = (zone_top - float(cur_l)) / zone_width if zone_width > 0 else 0.0
        close_vs_edge_atr = (float(cur_c) - zone_top) / safe_atr
        directional_rejection_side = "lower_wick"
    else:
        penetration_raw = (float(cur_h) - zone_bottom) / zone_width if zone_width > 0 else 0.0
        close_vs_edge_atr = (zone_bottom - float(cur_c)) / safe_atr
        directional_rejection_side = "upper_wick"

    return {
        "range_atr": round(rng / safe_atr, 6),
        "body_atr": round(body / safe_atr, 6),
        "body_to_range": round(body / rng, 6) if rng > 0 else 0.0,
        "upper_wick_ratio": round(upper_wick / rng, 6) if rng > 0 else 0.0,
        "lower_wick_ratio": round(lower_wick / rng, 6) if rng > 0 else 0.0,
        "directional_wick_ratio": round(directional_wick / rng, 6) if rng > 0 else 0.0,
        "directional_wick_to_body": round(directional_wick / body, 6) if body > 0 else None,
        "close_location": round(close_location, 6),
        "directional_close_location": round(directional_close_location, 6),
        "zone_width_abs": round(zone_width, 12),
        "zone_width_atr": round(zone_width / safe_atr, 6) if zone_width > 0 else 0.0,
        "zone_penetration_ratio_raw": round(penetration_raw, 6),
        "zone_penetration_pct_capped": round(max(0.0, min(1.0, penetration_raw)) * 100.0, 4),
        "zone_close_vs_entry_edge_atr": round(close_vs_edge_atr, 6),
        "zone_close_to_poi_atr": round(abs(float(cur_c) - _safe_num(zone.get("poi"), float(cur_c))) / safe_atr, 6),
        "directional_rejection_side": directional_rejection_side,
    }


def _find_directional_zone(direction: str, cur_l: float, cur_h: float, cur_c: float, demand: list[dict[str, Any]], supply: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the first Demand/Supply zone whose 50% midpoint is touched.

    A touch is intrabar: the candle high/low range must contain the midpoint.
    The close does not need to remain inside the zone.
    """
    zones = demand if direction == "LONG" else supply
    candidates = []
    for z in zones:
        top = float(z["top"])
        bottom = float(z["btm"])
        midpoint = (top + bottom) / 2.0
        if cur_l <= midpoint <= cur_h:
            candidates.append(z)
    return candidates[0] if candidates else None


def _nearest_zone(direction: str, cur_c: float, demand: list[dict[str, Any]], supply: list[dict[str, Any]]) -> dict[str, Any] | None:
    zones = demand if direction == "LONG" else supply
    return min(zones, key=lambda z: abs(cur_c - float(z["poi"])), default=None)



def _pivot_series_pine(df: pd.DataFrame, rb: int = SR_RB) -> tuple[pd.Series, pd.Series]:
    """Series of pivot prices at their Pine confirmation bar (not pivot bar)."""
    x = _normalize_1h(df)
    n = len(x)
    ph = pd.Series(np.nan, index=x.index, dtype=float)
    pl = pd.Series(np.nan, index=x.index, dtype=float)
    for confirm in range(2 * rb, n):
        p = confirm - rb
        h = float(x.loc[p, "high"])
        l = float(x.loc[p, "low"])
        left_h = x.loc[p-rb:p-1, "high"].to_numpy(dtype=float)
        right_h = x.loc[p+1:p+rb, "high"].to_numpy(dtype=float)
        left_l = x.loc[p-rb:p-1, "low"].to_numpy(dtype=float)
        right_l = x.loc[p+1:p+rb, "low"].to_numpy(dtype=float)
        if np.all(h >= left_h) and np.all(h >= right_h):
            ph.iloc[confirm] = h
        if np.all(l <= left_l) and np.all(l <= right_l):
            pl.iloc[confirm] = l
    return ph, pl


def _pine_sr_event_levels(x: pd.DataFrame, event_i: int, ph: pd.Series, pl: pd.Series) -> dict[str, Any]:
    """Recreate the supplied Pine SR clustering at one bar where ph/pl fires."""
    start = max(0, event_i - SR_PRD + 1)
    window = x.iloc[start:event_i + 1]
    window_high = float(window["high"].max())
    window_low = float(window["low"].min())
    cwidth = (window_high - window_low) * SR_CHANNEL_W / 100.0
    zone_start = max(0, event_i - 300 + 1)
    zone_window = x.iloc[zone_start:event_i + 1]
    zone_perc = (float(zone_window["high"].max()) - float(zone_window["low"].min())) * SR_ZONE_WIDTH_PCT / 100.0

    pivots = []
    for xx in range(0, SR_PRD + 1):
        idx = event_i - xx
        if idx < 0:
            break
        if pd.notna(ph.iloc[idx]):
            pivots.append((idx, float(ph.iloc[idx]), "H"))
        if pd.notna(pl.iloc[idx]):
            pivots.append((idx, float(pl.iloc[idx]), "L"))
        if len(pivots) >= 41:
            break

    highestph = window_low
    lowestpl = window_high
    for _, price, _ in pivots:
        highestph = max(highestph, price)
        lowestpl = min(lowestpl, price)

    aas = [True] * 41
    sr_levels = [None] * 21
    countpp = 0
    for _, pivot_price, ptype in pivots:
        countpp += 1
        if countpp > 40:
            break
        if not aas[countpp]:
            continue
        upl = pivot_price + cwidth
        dnl = pivot_price - cwidth
        tmp = [True] * 41
        tpoint = 0
        cnt = 0
        for _, price2, _ in pivots:
            cnt += 1
            if cnt > 40:
                break
            if aas[cnt] and dnl <= price2 <= upl:
                tpoint += 1
                tmp[cnt] = False
        if tpoint >= SR_STRENGTH:
            for g in range(41):
                if not tmp[g]:
                    aas[g] = False
            if countpp < 21:
                sr_levels[countpp] = pivot_price

    levels = [v for v in sr_levels if v is not None and math.isfinite(v)]
    return {
        "levels": levels,
        "highestph": highestph,
        "lowestpl": lowestpl,
        "cwidth": cwidth,
        "zonePerc": zone_perc,
        "event_idx": event_i,
    }


def compute_pine_sr_visual(df: pd.DataFrame) -> dict[str, Any]:
    """Visual/diagnostic reproduction of the supplied Pine Ajay R5.41 S/R block."""
    x = _normalize_1h(df)
    if len(x) < SR_PRD:
        return {"levels": [], "highestph": None, "lowestpl": None, "cwidth": None, "zonePerc": None, "event_idx": None, "events": []}
    ph, pl = _pivot_series_pine(x, SR_RB)
    current = None
    events = []
    for i in range(len(x)):
        if pd.notna(ph.iloc[i]) or pd.notna(pl.iloc[i]):
            current = _pine_sr_event_levels(x, i, ph, pl)
            current["timestamp"] = x.iloc[i]["timestamp"]
            events.append(dict(current))
    if current is None:
        current = {"levels": [], "highestph": None, "lowestpl": None, "cwidth": None, "zonePerc": None, "event_idx": None}
    current = dict(current)
    current["events"] = events
    current["ph"] = ph
    current["pl"] = pl
    return current

def compute_pine_zone_records(df: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Return historical Supply/Demand box lifetimes and BOS records for plotting."""
    x = _normalize_1h(df)
    if len(x) < MIN_BARS:
        return {"supply": [], "demand": [], "supply_bos": [], "demand_bos": []}
    x["atr50"] = calc_atr(x, 50)
    supply, demand, supply_bos, demand_bos, snapshots = _pine_zone_walk(x)
    records: dict[str, dict[tuple, dict[str, Any]]] = {"supply": {}, "demand": {}}
    for snap in snapshots:
        idx = int(snap["idx"])
        for kind, key in (("supply", "supply"), ("demand", "demand")):
            for z in snap[key]:
                ident = (kind, int(z["start"]), round(float(z["top"]), 12), round(float(z["btm"]), 12))
                rec = records[kind].get(ident)
                if rec is None:
                    rec = {**z, "kind": kind.upper(), "active_from_idx": idx, "end_idx": None}
                    records[kind][ident] = rec
    for bos in supply_bos:
        ident = ("supply", int(bos["start"]), round(float(bos["top"]), 12), round(float(bos["btm"]), 12))
        if ident in records["supply"]:
            records["supply"][ident]["end_idx"] = int(bos["break_idx"])
    for bos in demand_bos:
        ident = ("demand", int(bos["start"]), round(float(bos["top"]), 12), round(float(bos["btm"]), 12))
        if ident in records["demand"]:
            records["demand"][ident]["end_idx"] = int(bos["break_idx"])
    return {
        "supply": list(records["supply"].values()),
        "demand": list(records["demand"].values()),
        "supply_bos": supply_bos,
        "demand_bos": demand_bos,
    }


def compute_ajay_trigger(df: pd.DataFrame, mode: Literal["historical", "live"] = "live") -> pd.DataFrame:
    """Return 1H data with Ajay R5.41 alternate-timeframe ALMA trigger fields."""
    out = _drop_incomplete_1h(df)
    return _attach_exact_alternate_series(out, mode=mode)


def _nearest_opposing_level(
    direction: str,
    entry: float,
    active_demand: list[dict[str, Any]],
    active_supply: list[dict[str, Any]],
    df: pd.DataFrame,
    current_idx: int,
) -> dict[str, Any] | None:
    """Find the nearest structural obstacle in the profit direction.

    Primary source is the opposite Demand/Supply zone. If none exists, use the
    most recent confirmed swing level from the same 10/10 pivot structure.
    """
    candidates: list[dict[str, Any]] = []
    if direction == "LONG":
        for z in active_supply:
            level = _safe_num(z.get("btm"), 0.0)
            if level > entry:
                candidates.append({"price": level, "source": "supply_zone", "zone": dict(z)})
        # confirmed pivot highs only; the pivot must be fully confirmed before i
        for p in range(max(SWING_LEN, current_idx - 120), current_idx - SWING_LEN + 1):
            h = _safe_num(df.loc[p, "high"], 0.0)
            if h <= entry:
                continue
            if all(h >= _safe_num(df.loc[p-k, "high"], 0.0) for k in range(1, SWING_LEN + 1)) and all(
                h >= _safe_num(df.loc[p+k, "high"], 0.0) for k in range(1, SWING_LEN + 1)
            ):
                candidates.append({"price": h, "source": "pivot_high", "pivot_idx": p})
        if not candidates:
            return None
        return min(candidates, key=lambda x: float(x["price"]))

    for z in active_demand:
        level = _safe_num(z.get("top"), 0.0)
        if 0 < level < entry:
            candidates.append({"price": level, "source": "demand_zone", "zone": dict(z)})
    for p in range(max(SWING_LEN, current_idx - 120), current_idx - SWING_LEN + 1):
        l = _safe_num(df.loc[p, "low"], 0.0)
        if l >= entry or l <= 0:
            continue
        if all(l <= _safe_num(df.loc[p-k, "low"], 0.0) for k in range(1, SWING_LEN + 1)) and all(
            l <= _safe_num(df.loc[p+k, "low"], 0.0) for k in range(1, SWING_LEN + 1)
        ):
            candidates.append({"price": l, "source": "pivot_low", "pivot_idx": p})
    if not candidates:
        return None
    return max(candidates, key=lambda x: float(x["price"]))


def _targets_from_nearest_obstacle(
    direction: str,
    entry: float,
    stop: float,
    atr: float,
    obstacle: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Build fixed percentage targets from entry; obstacle is diagnostic only.

    Production strategy contract: two fixed-percentage targets; SL is handled separately.
    """
    risk = abs(entry - stop)
    if risk <= 0 or entry <= 0:
        return None
    tp1_distance = entry * TP1_PCT / 100.0
    tp2_distance = entry * TP2_PCT / 100.0
    if direction == "LONG":
        tp1 = entry + tp1_distance
        tp2 = entry + tp2_distance
    else:
        tp1 = entry - tp1_distance
        tp2 = entry - tp2_distance
    tp1_rr = tp1_distance / risk
    tp2_rr = tp2_distance / risk
    return {
        "tp1": tp1,
        "tp2": tp2,
        "tp1_rr": tp1_rr,
        "tp2_rr": tp2_rr,
        "target_source": "fixed_entry_percentage",
        "obstacle_price": float(obstacle["price"]) if obstacle and obstacle.get("price") is not None else None,
        "obstacle_source": obstacle.get("source") if obstacle else None,
    }


def generate_zone_signals(
    df: pd.DataFrame,
    symbol: str = "",
    mode: Literal["historical", "live"] = "live",
    *,
    production_zones_only: bool = False,
) -> tuple[pd.DataFrame, list[dict], list[dict], list[dict]]:
    """Build active 1H zones and, by default, historical diagnostics/signals.

    ``production_zones_only`` is the narrow runtime fast path used by the 5m
    execution engine. It preserves the normalized candle frame, ATR50 values,
    and the exact active Supply/Demand zone walk, but skips the independent
    historical 1H signal/ALMA diagnostic layer. The production caller creates
    its executable candidates separately from closed 5m zone visits. The
    default remains fully backward compatible for diagnostics and tests.
    """
    df = _drop_incomplete_1h(df)
    if len(df) < MIN_BARS:
        return df, [], [], []

    df["atr50"] = calc_atr(df, 50)
    if not production_zones_only:
        # These columns support the optional historical 1H signal/diagnostic
        # output. They are not inputs to 1H zone construction or 5m execution.
        df["atr30"] = calc_atr(df, 30)
        df["vol_sma20"] = df["volume"].rolling(20, min_periods=20).mean()
        df["body_atr"] = (df["close"] - df["open"]).abs() / df["atr50"].replace(0, np.nan)
        df["range_atr"] = (df["high"] - df["low"]) / df["atr50"].replace(0, np.nan)

        # Keep ALMA columns available for diagnostics/backward-compatible analytics,
        # but they are deliberately NOT an entry condition in this version.
        df = _attach_exact_alternate_series(df, mode=mode)

    # Columns are immutable during the zone walk. Cache their values once rather
    # than doing tens of thousands of DataFrame.loc scalar lookups. Both
    # normalization helpers reset to a RangeIndex, so array index i is the same
    # row as df.loc[i, ...]. Entry comparisons and formulas remain unchanged.
    timestamps = df["timestamp"].array
    opens = df["open"].to_numpy(dtype=float, copy=False)
    highs = df["high"].to_numpy(dtype=float, copy=False)
    lows = df["low"].to_numpy(dtype=float, copy=False)
    closes = df["close"].to_numpy(dtype=float, copy=False)
    volumes = df["volume"].to_numpy(dtype=float, copy=False)
    atr50_values = df["atr50"].to_numpy(dtype=float, copy=False)
    if not production_zones_only:
        vol_sma20_values = df["vol_sma20"].to_numpy(dtype=float, copy=False)
        body_atr_values = df["body_atr"].to_numpy(dtype=float, copy=False)
        range_atr_values = df["range_atr"].to_numpy(dtype=float, copy=False)

    active_supply: list[dict[str, Any]] = []
    active_demand: list[dict[str, Any]] = []
    signals: list[dict[str, Any]] = []

    for i in range(SWING_LEN * 2, len(df)):
        p = i - SWING_LEN
        h = float(highs[p])
        l = float(lows[p])
        atr_raw = float(atr50_values[i])
        atr_valid = math.isfinite(atr_raw) and atr_raw > 0
        atr = atr_raw if atr_valid else 0.0
        origin_ts_ms = int(pd.Timestamp(timestamps[p]).timestamp() * 1000)

        is_ph = all(h >= float(highs[p-k]) for k in range(1, SWING_LEN+1)) and all(
            h >= float(highs[p+k]) for k in range(1, SWING_LEN+1)
        )
        is_pl = all(l <= float(lows[p-k]) for k in range(1, SWING_LEN+1)) and all(
            l <= float(lows[p+k]) for k in range(1, SWING_LEN+1)
        )
        if is_ph and atr_valid:
            zone = _build_zone(h, 1, atr, p, origin_ts_ms=origin_ts_ms, symbol=symbol or "")
            if _pine_overlap_check(zone["poi"], active_supply, atr):
                active_supply.insert(0, zone)
                del active_supply[ZONE_HISTORY:]
        elif is_pl and atr_valid:
            zone = _build_zone(l, -1, atr, p, origin_ts_ms=origin_ts_ms, symbol=symbol or "")
            if _pine_overlap_check(zone["poi"], active_demand, atr):
                active_demand.insert(0, zone)
                del active_demand[ZONE_HISTORY:]

        close = float(closes[i])
        active_supply = [z for z in active_supply if close < float(z["top"])]
        active_demand = [z for z in active_demand if close > float(z["btm"])]
        if production_zones_only:
            # The live 5m state machine is the sole production trigger path.
            # Zone creation, break invalidation and final active-zone state are
            # already updated above; the remaining 1H historical signal walk
            # is independent and intentionally omitted in this mode.
            continue
        cur_l, cur_h, cur_c, cur_o = float(lows[i]), float(highs[i]), float(closes[i]), float(opens[i])

        demand_zone = _find_directional_zone("LONG", cur_l, cur_h, cur_c, active_demand, active_supply) if atr_valid else None
        supply_zone = _find_directional_zone("SHORT", cur_l, cur_h, cur_c, active_demand, active_supply) if atr_valid else None
        if demand_zone is not None and supply_zone is not None:
            # Ambiguous overlap: do not guess a direction.
            continue
        direction = "LONG" if demand_zone is not None else "SHORT" if supply_zone is not None else None
        trade_zone = demand_zone if direction == "LONG" else supply_zone
        if direction is None or trade_zone is None:
            continue

        # Fresh midpoint touch: the current candle must touch the exact 50%
        # level of the selected zone, while the previous candle must not have
        # touched that midpoint. This creates one deterministic event per touch.
        midpoint = (float(trade_zone["top"]) + float(trade_zone["btm"])) / 2.0
        prev_l = float(lows[i - 1])
        prev_h = float(highs[i - 1])
        prev_midpoint_touch = prev_l <= midpoint <= prev_h
        current_midpoint_touch = cur_l <= midpoint <= cur_h
        if not current_midpoint_touch or prev_midpoint_touch:
            continue

        # Record zone age for analytics only. Zone age never invalidates an
        # otherwise-valid midpoint touch; an active zone may be traded regardless
        # of how long it has remained untouched, until the zone itself is broken.
        zone_age_bars = max(0, int(i - int(trade_zone.get("start", i))))
        if REQUIRE_DIRECTIONAL_CANDLE:
            # Require a real directional close. Doji candles are neutral and
            # must not qualify as confirmation for either side.
            if direction == "LONG" and cur_c <= cur_o:
                continue
            if direction == "SHORT" and cur_c >= cur_o:
                continue

        if not math.isfinite(atr) or atr <= 0:
            continue

        zone_top = float(trade_zone["top"])
        zone_bottom = float(trade_zone["btm"])
        risk = cur_c * FIXED_STOP_PCT / 100.0
        if direction == "LONG":
            stop = cur_c - risk
        else:
            stop = cur_c + risk

        obstacle = _nearest_opposing_level(direction, cur_c, active_demand, active_supply, df, i)
        if REQUIRE_STRUCTURE_OBSTACLE and obstacle is None:
            continue
        if obstacle is not None:
            obstacle_price = float(obstacle["price"])
            structural_distance = (obstacle_price - cur_c) if direction == "LONG" else (cur_c - obstacle_price)
            if risk <= 0 or structural_distance <= 0 or (structural_distance / risk) < MIN_STRUCTURE_ROOM_R:
                continue
        risk_pct = (risk / cur_c) * 100.0
        if risk_pct > MAX_SIGNAL_RISK_PCT:
            continue
        targets = _targets_from_nearest_obstacle(direction, cur_c, stop, atr, obstacle)
        if targets is None:
            continue
        tp1 = float(targets["tp1"])
        tp2 = float(targets["tp2"])
        tp1_rr = float(targets["tp1_rr"])
        tp2_rr = float(targets["tp2_rr"])
        avg_vol = _safe_num(vol_sma20_values[i], 0.0)
        vol_ratio = (_safe_num(volumes[i]) / avg_vol) if avg_vol > 0 else None
        event_ts = int(timestamps[i].timestamp() * 1000)
        zone_origin_ts_ms = int(trade_zone.get("origin_ts_ms", -1) or -1)
        event_id = _make_event_id(symbol or "UNKNOWN", direction, event_ts, zone_origin_ts_ms, cur_c)
        zone_ctx = {
            **trade_zone,
            **_zone_context(trade_zone, i, df),
            "kind": "DEMAND" if direction == "LONG" else "SUPPLY",
        }
        entry_bar = {
            "timestamp": timestamps[i].isoformat(),
            "open": round(cur_o, 12),
            "high": round(cur_h, 12),
            "low": round(cur_l, 12),
            "close": round(cur_c, 12),
            "volume": round(_safe_num(volumes[i]), 12),
        }
        previous_bar = {
            "timestamp": timestamps[i - 1].isoformat(),
            "open": round(_safe_num(opens[i - 1]), 12),
            "high": round(prev_h, 12),
            "low": round(prev_l, 12),
            "close": round(_safe_num(closes[i - 1]), 12),
            "volume": round(_safe_num(volumes[i - 1]), 12),
        }
        zone_midpoint = (zone_top + zone_bottom) / 2.0
        zone_width_abs = max(0.0, zone_top - zone_bottom)
        signals.append(
            {
                "event_id": event_id,
                "idx": i,
                "time": timestamps[i].isoformat(),
                "type": direction,
                "symbol": symbol.upper(),
                "entry": cur_c,
                "sl": round(stop, 8),
                "tp1": round(tp1, 8),
                "tp2": round(tp2, 8),
                "risk_pct": round(risk_pct, 4),
                "risk_abs": round(risk, 8),
                "atr": round(float(atr), 8),
                "tp1_rr": round(tp1_rr, 4),
                "tp2_rr": round(tp2_rr, 4),
                "strategy": "Demand/Supply Zone First",
                "strategy_version": STRATEGY_VERSION,
                "entry_bar": entry_bar,
                "previous_bar": previous_bar,
                "trigger": {
                    "type": "ZONE_TOUCH",
                    "alma_required": False,
                    "alternate_timeframe": "8h",
                    "mode": mode,
                    "zone_touch": True,
                    "zone_entry_rule": "fresh_midpoint_touch",
                    "zone_midpoint": round(zone_midpoint, 12),
                    "zone_midpoint_pct": 50.0,
                    "previous_bar_midpoint_touch": bool(prev_midpoint_touch),
                },
                "zone": zone_ctx,
                "zone_counts": {"demand": len(active_demand), "supply": len(active_supply)},
                "target": {
                    "source": targets["target_source"],
                    "obstacle_source": targets["obstacle_source"],
                    "obstacle_price": targets["obstacle_price"],
                    "tp1_pct": TP1_PCT,
                    "tp2_pct": TP2_PCT,
                    "tp1_close_fraction": TP1_FRACTION,
                    "tp2_close_fraction": TP2_FRACTION,
                    "be_rule": "after_tp1_filled",
                },
                "risk_model": {
                    "sl_source": "fixed_percent_from_entry",
                    "fixed_stop_pct": FIXED_STOP_PCT,
                    "max_signal_risk_pct": MAX_SIGNAL_RISK_PCT,
                    "initial_risk_pct": round(risk_pct, 6),
                },
                "confirmation": {
                    "alma_cross": False,
                    "directional_candle_required": REQUIRE_DIRECTIONAL_CANDLE,
                    "directional_candle_ok": (cur_c >= cur_o) if direction == "LONG" else (cur_c <= cur_o),
                    "zone_age_bars": zone_age_bars,
                    "minimum_structure_room_r": MIN_STRUCTURE_ROOM_R,
                    "zone_touch": True,
                    "midpoint_touch": True,
                    "volume_ratio": round(vol_ratio, 3) if vol_ratio is not None else None,
                    "candle_body_atr": round(_safe_num(body_atr_values[i]), 3),
                    "range_atr": round(_safe_num(range_atr_values[i]), 3),
                    "bullish_candle": cur_c >= cur_o,
                    "bearish_candle": cur_c <= cur_o,
                },
                "source_bar_close": cur_c,
                "zone_midpoint": round(zone_midpoint, 12),
                "zone_width_abs": round(zone_width_abs, 12),
                "zone_width_pct_of_entry": round((zone_width_abs / cur_c) * 100.0, 6) if cur_c > 0 else None,
                "signal_forensics": _signal_forensics(
                    direction, cur_o, cur_h, cur_l, cur_c, atr, zone_ctx
                ),
            }
        )

    return df, active_supply, active_demand, signals

def score_zone_signal(signal: dict[str, Any]) -> float:
    """Research-only setup score; never changes the zone entry trigger."""
    confirmation = signal.get("confirmation", {})
    zone = signal.get("zone", {})
    score = 50.0
    if confirmation.get("zone_touch"):
        score += 10.0
    vol_ratio = _safe_num(confirmation.get("volume_ratio"), 0.0)
    if vol_ratio >= 2.0:
        score += 10.0
    elif vol_ratio >= 1.2:
        score += 5.0
    body = _safe_num(confirmation.get("candle_body_atr"), 0.0)
    if body >= 0.8:
        score += 5.0
    if int(zone.get("age_bars", 9999) or 9999) <= 36:
        score += 5.0
    return min(score, 100.0)
