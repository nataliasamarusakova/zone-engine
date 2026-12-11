#!/usr/bin/env python3
"""Stage-1 MTF research data collector and causal zone replay.

Read-only public market-data research. No account endpoints, credentials, or orders.
The replay deliberately labels its first-touch and limit-fill assumptions; it is
not a tick/L2 execution simulator and does not claim production-equivalent fills.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sqlite3
import sys
import time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BINANCE_BASE = "https://api.binance.com"
BINGX_BASE = "https://open-api.bingx.com"
BINANCE_KLINES = "/api/v3/klines"
BINGX_CONTRACT = "/openApi/swap/v3/quote/klines"
BINGX_MARK = "/openApi/swap/v1/market/markPriceKlines"
BINGX_FUNDING = "/openApi/swap/v2/quote/fundingRate"
TF_MS = {"5m": 300_000, "1h": 3_600_000}
PAGE_LIMIT = {"binance_spot": 1000, "bingx_contract": 1440, "bingx_mark_price": 1440, "bingx_funding": 1000}


def utc_ms(value: Any) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.tz_convert("UTC").timestamp() * 1000)


def finite(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite number: {value!r}")
    return number


def db_connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=FULL")
    con.execute("PRAGMA busy_timeout=30000")
    con.executescript("""
      CREATE TABLE IF NOT EXISTS bars (
        source TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL,
        open_time INTEGER NOT NULL, close_time INTEGER NOT NULL,
        open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL,
        close REAL NOT NULL, volume REAL NOT NULL, raw_json TEXT NOT NULL,
        PRIMARY KEY(source,symbol,timeframe,open_time));
      CREATE INDEX IF NOT EXISTS idx_bars_lookup ON bars(symbol,source,timeframe,open_time);
      CREATE TABLE IF NOT EXISTS funding (
        symbol TEXT NOT NULL, funding_time INTEGER NOT NULL, funding_rate REAL NOT NULL,
        mark_price REAL, raw_json TEXT NOT NULL, PRIMARY KEY(symbol,funding_time));
      CREATE TABLE IF NOT EXISTS checkpoints (
        series_key TEXT PRIMARY KEY, next_ms INTEGER NOT NULL,
        window_start_ms INTEGER, updated_at TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS collection_pages (
        id INTEGER PRIMARY KEY AUTOINCREMENT, series_key TEXT NOT NULL,
        start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, row_count INTEGER NOT NULL,
        fetched_at TEXT NOT NULL);
    """)
    checkpoint_columns = {row[1] for row in con.execute("PRAGMA table_info(checkpoints)")}
    if "window_start_ms" not in checkpoint_columns:
        con.execute("ALTER TABLE checkpoints ADD COLUMN window_start_ms INTEGER")
    return con


def get_checkpoint(con: sqlite3.Connection, key: str, default: int,
                   requested_start_ms: int | None = None) -> int:
    row = con.execute("SELECT next_ms,window_start_ms FROM checkpoints WHERE series_key=?", (key,)).fetchone()
    if not row:
        return default
    saved_start = row[1]
    # A wider requested history must restart from its earlier boundary; a
    # rolling daily window with a later start can safely resume the old cursor.
    if requested_start_ms is not None and saved_start is not None and requested_start_ms < int(saved_start):
        return requested_start_ms
    return max(default, int(row[0]))


def save_page(con: sqlite3.Connection, key: str, next_ms: int, start_ms: int,
              end_ms: int, rows: list[dict[str, Any]], source: str,
              symbol: str, timeframe: str | None,
              window_start_ms: int | None = None) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with con:
        if source == "bingx_funding":
            for row in rows:
                con.execute("""INSERT OR REPLACE INTO funding
                    (symbol,funding_time,funding_rate,mark_price,raw_json) VALUES(?,?,?,?,?)""",
                    (symbol, row["funding_time"], row["funding_rate"], row.get("mark_price"),
                     json.dumps(row.get("raw", row), separators=(",", ":"))))
        else:
            for row in rows:
                con.execute("""INSERT OR REPLACE INTO bars
                    (source,symbol,timeframe,open_time,close_time,open,high,low,close,volume,raw_json)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                    (source, symbol, timeframe, row["open_time"], row["close_time"],
                     row["open"], row["high"], row["low"], row["close"], row["volume"],
                     json.dumps(row.get("raw", row), separators=(",", ":"))))
        con.execute("INSERT OR REPLACE INTO checkpoints(series_key,next_ms,window_start_ms,updated_at) VALUES(?,?,?,?)",
                    (key, next_ms, window_start_ms, now))
        con.execute("INSERT INTO collection_pages(series_key,start_ms,end_ms,row_count,fetched_at) VALUES(?,?,?,?,?)",
                    (key, start_ms, end_ms, len(rows), now))


def request_json(session: requests.Session, url: str, params: dict[str, Any],
                 timeout: float, attempts: int = 6) -> Any:
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            response = session.get(url, params=params, timeout=timeout)
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else min(30.0, 0.75 * (2 ** attempt))
                time.sleep(delay)
                continue
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and str(payload.get("code")) in {"100410", "100429"}:
                last = RuntimeError(f"exchange rate-limit response: {payload.get('code')} {payload.get('msg')}")
                time.sleep(min(30.0, 0.75 * (2 ** attempt)))
                continue
            return payload
        except Exception as exc:
            last = exc
            if attempt + 1 < attempts:
                time.sleep(min(30.0, 0.75 * (2 ** attempt)))
    raise RuntimeError(f"request failed after {attempts} attempts: {last}")


def normalize_binance_kline(row: list[Any]) -> dict[str, Any] | None:
    if not isinstance(row, list) or len(row) < 6:
        return None
    try:
        return {"open_time": int(row[0]), "close_time": int(row[6]) if len(row) > 6 else int(row[0]) + 1,
                "open": finite(row[1]), "high": finite(row[2]), "low": finite(row[3]),
                "close": finite(row[4]), "volume": finite(row[5]), "raw": row}
    except (TypeError, ValueError, OverflowError):
        return None


def normalize_bingx_kline(row: Any, source: str, interval_ms: int) -> dict[str, Any] | None:
    try:
        if isinstance(row, (list, tuple)):
            ts = int(row[0]); op, hi, lo, cl, vol = map(finite, row[1:6])
            close_ts = int(row[6]) if len(row) > 6 else ts + interval_ms - 1
        elif isinstance(row, dict):
            ts = int(row.get("openTime", row.get("time", row.get("timestamp"))))
            op, hi, lo, cl = (finite(row[k]) for k in ("open", "high", "low", "close"))
            vol = finite(row.get("volume", 0) or 0)
            close_ts = int(row.get("closeTime", row.get("close_time", ts + interval_ms - 1)))
        else:
            return None
        return {"open_time": ts, "close_time": close_ts, "open": op, "high": hi,
                "low": lo, "close": cl, "volume": vol, "raw": row}
    except (TypeError, ValueError, OverflowError):
        return None


def fetch_bar_page(session: requests.Session, source: str, symbol: str, timeframe: str,
                   start_ms: int, end_ms: int, limit: int, timeout: float) -> list[dict[str, Any]]:
    if source == "binance_spot":
        url = BINANCE_BASE + BINANCE_KLINES
        params = {"symbol": symbol.replace("-", "").upper(), "interval": timeframe,
                  "startTime": start_ms, "endTime": end_ms, "limit": limit}
        payload = request_json(session, url, params, timeout)
        if not isinstance(payload, list):
            raise RuntimeError(f"Binance kline response must be a list, got {type(payload).__name__}")
        rows = [normalize_binance_kline(x) for x in payload]
    else:
        path = BINGX_CONTRACT if source == "bingx_contract" else BINGX_MARK
        params = {"symbol": symbol, "interval": timeframe, "startTime": start_ms,
                  "endTime": end_ms, "limit": limit}
        payload = request_json(session, BINGX_BASE + path, params, timeout)
        if not isinstance(payload, dict) or int(payload.get("code", -1)) != 0:
            raise RuntimeError(f"BingX {source} API error: {payload!r}")
        data = payload.get("data")
        if not isinstance(data, list):
            raise RuntimeError(f"BingX {source} data must be list")
        rows = [normalize_bingx_kline(x, source, TF_MS[timeframe]) for x in data]
    out = [x for x in rows if x is not None and start_ms <= x["open_time"] <= end_ms]
    out.sort(key=lambda x: x["open_time"])
    return out


def fetch_funding_page(session: requests.Session, symbol: str, start_ms: int,
                       end_ms: int, limit: int, timeout: float) -> list[dict[str, Any]]:
    payload = request_json(session, BINGX_BASE + BINGX_FUNDING,
                           {"symbol": symbol, "startTime": start_ms, "endTime": end_ms, "limit": limit}, timeout)
    if not isinstance(payload, dict) or int(payload.get("code", -1)) != 0:
        raise RuntimeError(f"BingX funding API error: {payload!r}")
    data = payload.get("data")
    if not isinstance(data, list):
        raise RuntimeError("BingX funding data must be list")
    out = []
    for raw in data:
        try:
            ts = int(raw.get("fundingTime"))
            rate = finite(raw.get("fundingRate"))
            mark = finite(raw.get("markPrice")) if raw.get("markPrice") not in (None, "") else None
            if start_ms <= ts <= end_ms:
                out.append({"funding_time": ts, "funding_rate": rate, "mark_price": mark, "raw": raw})
        except (TypeError, ValueError, OverflowError):
            continue
    out.sort(key=lambda x: x["funding_time"])
    return out


def collect_one(con: sqlite3.Connection, session: requests.Session, *, source: str,
                symbol: str, timeframe: str | None, start_ms: int, end_ms: int,
                timeout: float, bingx_pause: float, binance_pause: float) -> dict[str, Any]:
    is_funding = source == "bingx_funding"
    step = TF_MS[timeframe] if timeframe else None
    key = f"{source}|{symbol}|{timeframe or 'funding'}"
    limit = PAGE_LIMIT[source]
    cursor = get_checkpoint(con, key, start_ms, requested_start_ms=start_ms)
    # Never trust a checkpoint outside this requested collection window.
    cursor = max(start_ms, min(cursor, end_ms + 1))
    pages = 0
    while cursor <= end_ms:
        if is_funding:
            page_end = end_ms
            rows = fetch_funding_page(session, symbol, cursor, page_end, limit, timeout)
            if rows:
                next_cursor = max(x["funding_time"] for x in rows) + 1
            else:
                next_cursor = end_ms + 1
        else:
            assert step is not None
            page_end = min(end_ms, cursor + step * (limit - 1))
            rows = fetch_bar_page(session, source, symbol, timeframe or "5m", cursor, page_end, limit, timeout)
            next_cursor = (max(x["open_time"] for x in rows) + step) if rows else page_end + step
        if next_cursor <= cursor:
            raise RuntimeError(f"pagination did not advance for {key}: cursor={cursor}, next={next_cursor}")
        save_page(con, key, min(next_cursor, end_ms + 1), cursor, page_end, rows,
                  source, symbol, timeframe, window_start_ms=start_ms)
        pages += 1
        cursor = next_cursor
        if not rows and is_funding:
            break
        time.sleep(max(0.0, binance_pause if source == "binance_spot" else bingx_pause))
    if is_funding:
        count = con.execute("SELECT COUNT(*) FROM funding WHERE symbol=? AND funding_time BETWEEN ? AND ?",
                            (symbol, start_ms, end_ms)).fetchone()[0]
        return {"series": key, "rows": count, "pages_this_run": pages, "start_ms": start_ms, "end_ms": end_ms}
    count, first, last, off_grid = con.execute("""SELECT COUNT(*),MIN(open_time),MAX(open_time),
        SUM(CASE WHEN ((open_time - ?) % ?) != 0 THEN 1 ELSE 0 END)
        FROM bars WHERE source=? AND symbol=? AND timeframe=? AND open_time BETWEEN ? AND ?""",
        (start_ms, step, source, symbol, timeframe, start_ms, end_ms)).fetchone()
    expected = ((end_ms - start_ms) // step) + 1
    return {"series": key, "rows": count, "pages_this_run": pages, "expected_rows": expected,
            "first_open_ms": first, "last_open_ms": last,
            "off_grid_rows": int(off_grid or 0),
            "grid_complete": count == expected and first == start_ms and last == end_ms and int(off_grid or 0) == 0}


def collect_mtf(symbols: list[str], days: int, db_path: Path, timeout: float,
                bingx_pause: float, binance_pause: float) -> dict[str, Any]:
    now = int(time.time() * 1000)
    end_5m = (now // TF_MS["5m"]) * TF_MS["5m"] - TF_MS["5m"]
    utc_day = (now // 86_400_000) * 86_400_000
    start_5m = utc_day - days * 86_400_000
    end_1h = (now // TF_MS["1h"]) * TF_MS["1h"] - TF_MS["1h"]
    start_1h = utc_day - days * 86_400_000
    reports = []
    for symbol in symbols:
        # Four independent read-only lanes: Binance Spot (5m then 1h), BingX
        # Contract, BingX MARK_PRICE, and BingX Funding. Each worker owns its
        # own Session/SQLite connection; WAL + page transactions allow safe resume.
        def worker(kind: str) -> list[dict[str, Any]]:
            con = db_connect(db_path)
            out = []
            with requests.Session() as session:
                session.headers.update({"User-Agent": "zone-engine-research/1.0"})
                if kind == "binance_spot":
                    out.append(collect_one(con, session, source=kind, symbol=symbol, timeframe="5m",
                        start_ms=start_5m, end_ms=end_5m, timeout=timeout, bingx_pause=bingx_pause, binance_pause=binance_pause))
                    out.append(collect_one(con, session, source=kind, symbol=symbol, timeframe="1h",
                        start_ms=start_1h, end_ms=end_1h, timeout=timeout, bingx_pause=bingx_pause, binance_pause=binance_pause))
                elif kind == "bingx_funding":
                    out.append(collect_one(con, session, source=kind, symbol=symbol, timeframe=None,
                        start_ms=start_5m, end_ms=end_5m, timeout=timeout, bingx_pause=bingx_pause, binance_pause=binance_pause))
                else:
                    out.append(collect_one(con, session, source=kind, symbol=symbol, timeframe="5m",
                        start_ms=start_5m, end_ms=end_5m, timeout=timeout, bingx_pause=bingx_pause, binance_pause=binance_pause))
            con.close()
            return out
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, source) for source in ("binance_spot", "bingx_contract", "bingx_mark_price", "bingx_funding")]
            for future in futures:
                reports.extend(future.result())
    return {"days": days, "symbols": symbols, "database": str(db_path), "series": reports,
            "all_candle_grids_complete": all(x.get("grid_complete", True) for x in reports)}


def read_bars(con: sqlite3.Connection, source: str, symbol: str, timeframe: str) -> pd.DataFrame:
    rows = con.execute("""SELECT open_time,close_time,open,high,low,close,volume FROM bars
        WHERE source=? AND symbol=? AND timeframe=? ORDER BY open_time""", (source, symbol, timeframe)).fetchall()
    if not rows:
        return pd.DataFrame(columns=["timestamp", "close_time", "open", "high", "low", "close", "volume"])
    frame = pd.DataFrame(rows, columns=["open_time", "close_time_ms", "open", "high", "low", "close", "volume"])
    frame["timestamp"] = pd.to_datetime(frame.pop("open_time"), unit="ms", utc=True)
    frame["close_time"] = pd.to_datetime(frame.pop("close_time_ms"), unit="ms", utc=True)
    return frame[["timestamp", "close_time", "open", "high", "low", "close", "volume"]]


def read_funding(con: sqlite3.Connection, symbol: str) -> list[dict[str, Any]]:
    rows = con.execute("SELECT funding_time,funding_rate,mark_price FROM funding WHERE symbol=? ORDER BY funding_time", (symbol,)).fetchall()
    return [{"time": int(t), "rate": float(r), "mark": float(m) if m is not None else None} for t, r, m in rows]


def aggregate_complete(df: pd.DataFrame, hours: int) -> pd.DataFrame:
    if hours == 1:
        return df.copy().reset_index(drop=True)
    x = df.copy().sort_values("timestamp").reset_index(drop=True)
    x["bucket"] = x["timestamp"].dt.floor(f"{hours}h")
    rows = []
    for bucket, group in x.groupby("bucket", sort=True):
        group = group.sort_values("timestamp")
        expected = [bucket + pd.Timedelta(hours=i) for i in range(hours)]
        if group["timestamp"].tolist() != expected:
            continue
        rows.append({"timestamp": bucket, "close_time": bucket + pd.Timedelta(hours=hours) - pd.Timedelta(milliseconds=1),
                     "open": float(group.iloc[0].open), "high": float(group.high.max()),
                     "low": float(group.low.min()), "close": float(group.iloc[-1].close),
                     "volume": float(group.volume.sum())})
    return pd.DataFrame(rows)


def zone_snapshots(df: pd.DataFrame) -> tuple[list[int], list[dict[str, Any]]]:
    """Use the repository's Pine-equivalent zone walk; snapshots become available only at bar close."""
    from event_engine.signals import SWING_LEN, calc_atr, _pine_zone_walk
    x = df.copy().sort_values("timestamp").reset_index(drop=True)
    if len(x) < 110:
        return [], []
    x["atr50"] = calc_atr(x, 50)
    _, _, _, _, snaps = _pine_zone_walk(x)
    available, snapshots = [], []
    for snap in snaps:
        idx = int(snap["idx"])
        close_ts = x.loc[idx, "close_time"]
        available_ms = int(close_ts.timestamp() * 1000)
        available.append(available_ms)
        # A pivot at p is only confirmed at i=p+SWING_LEN. The zone's ATR50
        # is sampled at that confirmation bar i; it is never recalculated
        # from a later rolling ATR value. Store that activation boundary on
        # each zone so every downstream entry path can enforce it explicitly.
        def activated(zones: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = []
            for zone in zones:
                activation_idx = int(zone["start"]) + SWING_LEN
                if activation_idx > idx or activation_idx >= len(x):
                    continue
                activation_ms = int(x.loc[activation_idx, "close_time"].timestamp() * 1000)
                out.append({**zone, "activation_ts_ms": activation_ms})
            return out
        snapshots.append({"supply": activated(snap["supply"]),
                          "demand": activated(snap["demand"])})
    return available, snapshots


def atr14_from_tail(frame: pd.DataFrame, at: pd.Timestamp) -> float | None:
    x = frame.loc[frame.timestamp <= at].tail(15)
    if len(x) < 15 or not x.timestamp.diff().dropna().eq(pd.Timedelta(minutes=5)).all():
        return None
    prev = x.close.shift(1)
    tr = pd.concat([x.high - x.low, (x.high - prev).abs(), (x.low - prev).abs()], axis=1).max(axis=1)
    vals = tr.tail(14).dropna()
    return float(vals.mean()) if len(vals) == 14 else None


def funding_cost_pct(funding: list[dict[str, Any]], entry_ms: int, exit_ms: int,
                     direction: str, entry_price: float, tp1_ms: int | None) -> float:
    side = 1.0 if direction == "LONG" else -1.0
    cost = 0.0
    for row in funding:
        if entry_ms < row["time"] <= exit_ms:
            remaining_at_settlement = 0.5 if tp1_ms is not None and row["time"] > tp1_ms else 1.0
            px = row.get("mark") or entry_price
            cost += side * row["rate"] * remaining_at_settlement * (px / entry_price) * 100.0
    return cost


def simulate_trade(entry: dict[str, Any], mark: pd.DataFrame, contract: pd.DataFrame,
                   funding: list[dict[str, Any]], *, stop_price: float, tp1_price: float,
                   tp2_price: float, maker_fee_rate: float, taker_fee_rate: float,
                   slippage_bps: float, time_exit_hours: float | None,
                   fill_kind: str) -> dict[str, Any] | None:
    if mark.empty or contract.empty:
        return None
    entry_ms = int(entry["entry_ms"])
    # Limit fills are touch-assumed inside the signal candle. Include that
    # candle in the outcome path and resolve any same-candle stop touch first;
    # OHLC cannot prove whether the stop preceded or followed the fill.
    entry_bar_ms = int(entry.get("entry_bar_ms", entry_ms))
    replay_start_ms = entry_bar_ms if "limit" in fill_kind else entry_ms
    later = mark.loc[mark.timestamp >= pd.to_datetime(replay_start_ms, unit="ms", utc=True)].copy()
    if later.empty:
        return None
    contract_by_ts = {int(r.timestamp.timestamp() * 1000): r for r in contract.itertuples(index=False)}
    direction = entry["direction"]
    side = 1.0 if direction == "LONG" else -1.0
    raw_entry = float(entry["entry_price"])
    slip = max(0.0, slippage_bps) / 10_000.0
    entry_slip = 0.0 if "limit" in fill_kind else slip
    entry_fill = raw_entry * (1.0 + entry_slip if direction == "LONG" else 1.0 - entry_slip)
    stop = float(stop_price)
    tp1, tp2 = float(tp1_price), float(tp2_price)
    remaining, gross, exit_fees = 1.0, 0.0, 0.0
    entry_fee_rate = maker_fee_rate if "limit" in fill_kind else taker_fee_rate
    entry_fee = entry_fee_rate * 100.0
    tp1_hit = False
    tp1_ms: int | None = None
    exit_reason = "OPEN_AT_END"
    exit_ms = int(later.iloc[-1].timestamp.timestamp() * 1000)
    time_deadline = entry_ms + int(time_exit_hours * 3_600_000) if time_exit_hours else None
    for row in later.itertuples(index=False):
        ts = int(row.timestamp.timestamp() * 1000)
        if time_deadline is not None and ts >= time_deadline:
            exit_reason = f"TIME_EXIT_{time_exit_hours:g}H"
            exit_ms = ts + 300_000
            c = contract_by_ts.get(ts)
            px = float(c.close) if c else float(row.close)
            fill = px * (1.0 - slip if direction == "LONG" else 1.0 + slip)
            gross += remaining * side * (fill / entry_fill - 1.0) * 100.0
            exit_fees += remaining * taker_fee_rate * (fill / entry_fill) * 100.0
            remaining = 0.0
            break
        stop_hit = row.low <= stop if direction == "LONG" else row.high >= stop
        t1_hit = row.high >= tp1 if direction == "LONG" else row.low <= tp1
        t2_hit = row.high >= tp2 if direction == "LONG" else row.low <= tp2
        # MARK_PRICE triggers, Contract close/trigger level proxies execution.
        if stop_hit:
            trigger_px = float(row.open) if (direction == "LONG" and row.open < stop) or (direction == "SHORT" and row.open > stop) else stop
            cbar = contract_by_ts.get(ts)
            contract_px = float(cbar.close) if cbar else trigger_px
            trigger_px = min(trigger_px, contract_px) if direction == "LONG" else max(trigger_px, contract_px)
            fill = trigger_px * (1.0 - slip if direction == "LONG" else 1.0 + slip)
            gross += remaining * side * (fill / entry_fill - 1.0) * 100.0
            exit_fees += remaining * taker_fee_rate * (fill / entry_fill) * 100.0
            remaining = 0.0; exit_reason = "STOP_AFTER_TP1" if tp1_hit else "STOP"; exit_ms = ts + 300_000
            break
        if not tp1_hit and t1_hit:
            cbar = contract_by_ts.get(ts)
            contract_px = float(cbar.close) if cbar else tp1
            tp1_fill = min(tp1, contract_px) if direction == "LONG" else max(tp1, contract_px)
            fill = tp1_fill * (1.0 - slip if direction == "LONG" else 1.0 + slip)
            gross += 0.5 * side * (fill / entry_fill - 1.0) * 100.0
            exit_fees += 0.5 * taker_fee_rate * (fill / entry_fill) * 100.0
            remaining = 0.5; tp1_hit = True; tp1_ms = ts; stop = entry_fill
        if tp1_hit and t2_hit and remaining > 0:
            cbar = contract_by_ts.get(ts)
            contract_px = float(cbar.close) if cbar else tp2
            tp2_fill = min(tp2, contract_px) if direction == "LONG" else max(tp2, contract_px)
            fill = tp2_fill * (1.0 - slip if direction == "LONG" else 1.0 + slip)
            gross += remaining * side * (fill / entry_fill - 1.0) * 100.0
            exit_fees += remaining * taker_fee_rate * (fill / entry_fill) * 100.0
            remaining = 0.0; exit_reason = "TP2"; exit_ms = ts + 300_000
            break
    right_censored = remaining > 0
    if remaining > 0:
        last = later.iloc[-1]
        ts = int(last.timestamp.timestamp() * 1000)
        exit_ms = ts + 300_000
        c = contract_by_ts.get(ts)
        px = float(c.close) if c else float(last.close)
        gross += remaining * side * (px / entry_fill - 1.0) * 100.0
    funding_cost = funding_cost_pct(funding, entry_ms, exit_ms, direction, entry_fill, tp1_ms)
    net = gross - entry_fee - exit_fees - funding_cost
    return {**entry, "entry_fill": entry_fill, "exit_ms": exit_ms, "exit_reason": exit_reason,
            "tp1_hit": tp1_hit, "right_censored": right_censored, "gross_pct": gross, "entry_fee_pct": entry_fee,
            "exit_fee_pct": exit_fees, "funding_cost_pct": funding_cost,
            "net_pct": net, "remaining_fraction": remaining,
            "entry_slippage_bps": 0.0 if "limit" in fill_kind else slippage_bps,
            "exit_slippage_bps": slippage_bps, "slippage_bps_per_side_scenario": slippage_bps,
            "fill_kind": fill_kind, "trigger_source": "BINGX_MARK_PRICE_5M",
            "execution_price_source": "BINGX_CONTRACT_5M_CLOSE_OR_TRIGGER_LEVEL",
            "fill_model": "OHLC_STOP_FIRST; NO_L2_OR_QUEUE_RECONSTRUCTION"}


def build_entries(symbol: str, tf_hours: int, spot_5m: pd.DataFrame, spot_htf: pd.DataFrame,
                  contract: pd.DataFrame, mark: pd.DataFrame, *, entry_mode: str,
                  inside_4h: str | None = None, zones4: tuple[list[int], list[dict[str, Any]]] | None = None) -> list[dict[str, Any]]:
    avail, snaps = zone_snapshots(spot_htf)
    if not avail or spot_5m.empty:
        return []
    avail4, snaps4 = zones4 if zones4 else ([], [])
    contract_map = {int(r.timestamp.timestamp() * 1000): r for r in contract.itertuples(index=False)}
    seen: set[str] = set()
    entries = []
    for bar in spot_5m.itertuples(index=False):
        ts = int(bar.timestamp.timestamp() * 1000)
        snap_idx = bisect_right(avail, ts) - 1
        if snap_idx < 0:
            continue
        snap = snaps[snap_idx]
        candidates = []
        for direction, key in (("LONG", "demand"), ("SHORT", "supply")):
            for zone in snap[key]:
                zid = str(zone.get("zone_id") or f"{key}:{zone.get('start')}:{zone.get('top')}:{zone.get('btm')}")
                if zid in seen:
                    continue
                activation_ms = int(zone.get("activation_ts_ms", avail[snap_idx]))
                # No order may be staged or filled before the HTF confirmation
                # candle has closed, including the first 5m bar after a pivot.
                if ts < activation_ms:
                    continue
                if float(bar.low) <= float(zone["top"]) and float(bar.high) >= float(zone["btm"]):
                    candidates.append((direction, zone, zid))
        if len(candidates) != 1:
            continue
        direction, zone, zid = candidates[0]
        cbar = contract_map.get(ts)
        if cbar is None:
            continue
        signal_px = float(bar.close)
        entry_px = float(cbar.close)
        width = max(1e-12, float(zone["top"]) - float(zone["btm"]))
        penetration = ((float(zone["top"]) - float(bar.low)) / width) if direction == "LONG" else ((float(bar.high) - float(zone["btm"])) / width)
        if inside_4h:
            idx4 = bisect_right(avail4, ts) - 1
            if idx4 < 0:
                continue
            z4s = snaps4[idx4]
            zones4_side = z4s["demand" if direction == "LONG" else "supply"]
            if inside_4h == "F1":
                # Both the 1H and 4H zones are generated from Binance Spot;
                # use the Spot signal price for this strict same-venue test.
                if not any(float(z["btm"]) <= signal_px <= float(z["top"]) for z in zones4_side):
                    continue
            elif inside_4h == "F2":
                if not any(max(float(zone["btm"]), float(z["btm"])) <= min(float(zone["top"]), float(z["top"])) for z in zones4_side):
                    continue
        if entry_mode == "midpoint_limit":
            px = (float(zone["top"]) + float(zone["btm"])) / 2.0
            if not (float(cbar.low) <= px <= float(cbar.high)):
                continue
            entry_px = px
        elif entry_mode == "near_edge_limit":
            px = float(zone["top"]) if direction == "LONG" else float(zone["btm"])
            if not (float(cbar.low) <= px <= float(cbar.high)):
                continue
            entry_px = px
        # First touch per zone lifetime is deliberate: no re-arm/visit-state inference.
        seen.add(zid)
        entries.append({"symbol": symbol, "direction": direction, "entry_bar_ms": ts,
                        "entry_ms": ts + 300_000,
                        "entry_ts": (bar.timestamp + pd.Timedelta(minutes=5)).isoformat(), "entry_price": entry_px, "signal_price": signal_px,
                        "zone_id": zid, "zone_top": float(zone["top"]), "zone_btm": float(zone["btm"]),
                        "penetration_ratio": penetration, "zone_tf_hours": tf_hours, "entry_mode": entry_mode,
                        "entry_fill_assumption": "TOUCH_ASSUMED_LIMIT_NO_QUEUE" if "limit" in entry_mode else "5M_CLOSE_MARKET_PROXY"})
    return entries


def bootstrap_ci(trades: list[dict[str, Any]], reps: int = 10_000, seed: int = 20261211) -> dict[str, Any]:
    if not trades:
        return {"days": 0, "reps": reps, "mean_net_pct": None, "ci95": [None, None]}
    by_day: dict[str, list[float]] = defaultdict(list)
    for row in trades:
        day = datetime.fromtimestamp(int(row["entry_ms"]) / 1000, tz=timezone.utc).date().isoformat()
        by_day[day].append(float(row["net_pct"]))
    days = list(by_day)
    if not days:
        return {"days": 0, "reps": reps, "mean_net_pct": None, "ci95": [None, None]}
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        chosen = [rng.choice(days) for _ in days]
        sample = [v for day in chosen for v in by_day[day]]
        vals.append(sum(sample) / len(sample) if sample else 0.0)
    vals.sort()
    point = sum(float(x["net_pct"]) for x in trades) / len(trades)
    return {"days": len(days), "reps": reps, "mean_net_pct": point,
            "ci95": [vals[int(0.025 * (reps - 1))], vals[int(0.975 * (reps - 1))]],
            "bootstrap_unit": "UTC_DAY_CLUSTER"}


def run_mtf_backtest(db_path: Path, symbols: list[str], output_dir: Path,
                     maker_fee_rate: float, taker_fee_rate: float,
                     slippage_bps: float, reps: int) -> dict[str, Any]:
    from event_engine.signals import _normalize_1h
    con = db_connect(db_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_trades: list[dict[str, Any]] = []
    scenarios: dict[str, list[dict[str, Any]]] = defaultdict(list)
    data_lo: int | None = None
    data_hi: int | None = None
    data_quality: dict[str, Any] = {}
    for symbol in symbols:
        spot5 = read_bars(con, "binance_spot", symbol, "5m")
        spot1 = read_bars(con, "binance_spot", symbol, "1h")
        contract = read_bars(con, "bingx_contract", symbol, "5m")
        mark = read_bars(con, "bingx_mark_price", symbol, "5m")
        funding = read_funding(con, symbol)
        data_quality[symbol] = {
            "binance_spot_5m_rows": len(spot5), "binance_spot_1h_rows": len(spot1),
            "bingx_contract_5m_rows": len(contract), "bingx_mark_price_5m_rows": len(mark),
            "bingx_funding_records": len(funding), "funding_available": bool(funding),
        }
        if min(len(spot5), len(spot1), len(contract), len(mark)) == 0:
            continue
        symbol_lo = int(spot5.timestamp.iloc[0].timestamp() * 1000)
        symbol_hi = int((spot5.timestamp.iloc[-1] + pd.Timedelta(minutes=5)).timestamp() * 1000)
        data_lo = symbol_lo if data_lo is None else min(data_lo, symbol_lo)
        data_hi = symbol_hi if data_hi is None else max(data_hi, symbol_hi)
        spot1 = _normalize_1h(spot1)
        htf4 = aggregate_complete(spot1, 4)
        zones4 = zone_snapshots(htf4)
        htf3 = aggregate_complete(spot1, 3)
        variants = [
            ("A_1H_BASELINE_0M_MARKET", 1, spot1, "market", None, None),
            ("A_1H_NEAR_EDGE_LIMIT", 1, spot1, "near_edge_limit", None, None),
            ("A_1H_MIDPOINT_LIMIT", 1, spot1, "midpoint_limit", None, None),
            ("A_1H_PENETRATION_LE1", 1, spot1, "market", None, "penetration_le1"),
            ("B_1H_TIME_EXIT_6H", 1, spot1, "market", 6.0, None),
            ("B_1H_TIME_EXIT_12H", 1, spot1, "market", 12.0, None),
            ("C_1H_STRUCTURAL_SL_R1.5", 1, spot1, "market", None, "structural_1.5R"),
            ("C_1H_STRUCTURAL_SL_R2.0", 1, spot1, "market", None, "structural_2R"),
            ("D_3H_ZONES_R1.5", 3, htf3, "market", None, "structural_1.5R"),
            ("D_3H_ZONES_R2.0", 3, htf3, "market", None, "structural_2R"),
            ("D_3H_ZONES_R2.5", 3, htf3, "market", None, "structural_2.5R"),
            ("E_4H_ZONES_MARKET_R1.5", 4, htf4, "market", None, "structural_1.5R"),
            ("E_4H_ZONES_MARKET_R2.0", 4, htf4, "market", None, "structural_2R"),
            ("E_4H_ZONES_MARKET_R2.5", 4, htf4, "market", None, "structural_2.5R"),
            ("E_4H_ZONES_NEAR_EDGE_LIMIT_R1.5", 4, htf4, "near_edge_limit", None, "structural_1.5R"),
            ("E_4H_ZONES_NEAR_EDGE_LIMIT_R2.0", 4, htf4, "near_edge_limit", None, "structural_2R"),
            ("E_4H_ZONES_NEAR_EDGE_LIMIT_R2.5", 4, htf4, "near_edge_limit", None, "structural_2.5R"),
            ("E_4H_ZONES_MIDPOINT_LIMIT_R1.5", 4, htf4, "midpoint_limit", None, "structural_1.5R"),
            ("E_4H_ZONES_MIDPOINT_LIMIT_R2.0", 4, htf4, "midpoint_limit", None, "structural_2R"),
            ("E_4H_ZONES_MIDPOINT_LIMIT_R2.5", 4, htf4, "midpoint_limit", None, "structural_2.5R"),
            ("F1_1H_INSIDE_4H_ENTRY_PRICE", 1, spot1, "market", None, "F1"),
            ("F2_1H_INSIDE_4H_ZONE_OVERLAP", 1, spot1, "market", None, "F2"),
        ]
        for name, tf, frame, mode, time_exit, stop_mode in variants:
            scenarios.setdefault(name, [])
            inside = stop_mode if stop_mode in ("F1", "F2") else None
            entries = build_entries(symbol, tf, spot5, frame, contract, mark,
                                    entry_mode=mode, inside_4h=inside, zones4=zones4 if inside else None)
            for ent in entries:
                if stop_mode == "penetration_le1" and ent.get("penetration_ratio", float("inf")) > 1.0:
                    continue
                at = pd.to_datetime(ent["entry_ms"], unit="ms", utc=True)
                atr = atr14_from_tail(spot5, at)
                far_edge = ent["zone_btm"] if ent["direction"] == "LONG" else ent["zone_top"]
                if stop_mode and str(stop_mode).startswith("structural"):
                    if atr is None:
                        continue
                    stop = far_edge - 0.5 * atr if ent["direction"] == "LONG" else far_edge + 0.5 * atr
                    risk = abs(ent["entry_price"] - stop)
                    if risk <= 0 or (tf == 1 and not (1.0 <= risk / ent["entry_price"] * 100.0 <= 6.0)):
                        continue
                    if (ent["direction"] == "LONG" and stop >= ent["entry_price"]) or (ent["direction"] == "SHORT" and stop <= ent["entry_price"]):
                        continue
                    r_mult = 1.5 if "1.5" in str(stop_mode) or stop_mode == "structural" else 2.5 if "2.5" in str(stop_mode) else 2.0
                    tp1 = ent["entry_price"] + risk * r_mult if ent["direction"] == "LONG" else ent["entry_price"] - risk * r_mult
                    tp2 = tp1  # Stage-1 R-target scenario exits the full position at the selected R multiple.
                    stop_px = stop
                else:
                    risk = ent["entry_price"] * 0.10
                    stop_px = ent["entry_price"] - risk if ent["direction"] == "LONG" else ent["entry_price"] + risk
                    tp1 = ent["entry_price"] * (1.03 if ent["direction"] == "LONG" else 0.97)
                    tp2 = ent["entry_price"] * (1.06 if ent["direction"] == "LONG" else 0.94)
                # Structural stop variants use R targets; fixed-stop variants use production % targets.
                if stop_mode in ("F1", "F2", "penetration_le1"):
                    risk = ent["entry_price"] * 0.10
                    stop_px = ent["entry_price"] - risk if ent["direction"] == "LONG" else ent["entry_price"] + risk
                    tp1 = ent["entry_price"] * (1.03 if ent["direction"] == "LONG" else 0.97)
                    tp2 = ent["entry_price"] * (1.06 if ent["direction"] == "LONG" else 0.94)
                result = simulate_trade(ent, mark, contract, funding, stop_price=stop_px,
                    tp1_price=tp1, tp2_price=tp2, maker_fee_rate=maker_fee_rate,
                    taker_fee_rate=taker_fee_rate, slippage_bps=slippage_bps,
                    time_exit_hours=time_exit, fill_kind=mode)
                if result:
                    result["variant"] = name
                    scenarios[name].append(result)
                    all_trades.append(result)
    con.close()
    # Fixed chronological split with 24h purge/embargo at each boundary.
    if data_lo is not None and data_hi is not None:
        lo, hi = data_lo, data_hi
    elif all_trades:
        lo = min(int(x["entry_ms"]) for x in all_trades)
        hi = max(int(x["entry_ms"]) for x in all_trades)
    else:
        lo = hi = 0
    duration = max(1, hi - lo)
    b1, b2 = lo + int(duration * 0.60), lo + int(duration * 0.80)
    embargo = 24 * 3_600_000
    summary = {"db": str(db_path), "symbols": symbols,
               "maker_fee_rate_per_side": maker_fee_rate,
               "taker_fee_rate_per_side": taker_fee_rate,
               "slippage_bps_per_side": slippage_bps, "train_validation_blind": "60/20/20 chronological",
               "embargo_hours": 24, "bootstrap_reps": reps,
               "data_coverage": {"start_ms": data_lo, "end_ms": data_hi,
                                 "start_utc": datetime.fromtimestamp(data_lo / 1000, tz=timezone.utc).isoformat() if data_lo is not None else None,
                                 "end_utc": datetime.fromtimestamp(data_hi / 1000, tz=timezone.utc).isoformat() if data_hi is not None else None},
               "data_quality": data_quality,
               "funding_missing_symbols": [sym for sym, quality in data_quality.items() if not quality["funding_available"]],
               "symbols_missing_required_candles": [sym for sym, quality in data_quality.items()
                   if min(quality["binance_spot_5m_rows"], quality["binance_spot_1h_rows"],
                          quality["bingx_contract_5m_rows"], quality["bingx_mark_price_5m_rows"]) == 0],
               "important_limitations": [
                   "First-touch-per-zone-lifetime is a conservative simplified 5m visit model; production re-arm/state-machine is not replayed.",
                   "Market entry uses same 5m Contract close proxy; a 3-minute cron delay cannot be resolved from 5m bars and requires the later 1m data stage.",
                   "4H entries currently replay on 5m only; a separate 15m trigger variant is not included in Stage-1.",
                   "Limit fills are touch-assumed and optimistic: no queue position, cancellations, or partial-fill model; limit levels are derived from Binance Spot zones and transferred unchanged to BingX.",
                   "MARK_PRICE 5m triggers with Contract 5m price proxy; intrabar ordering is stop-first.",
                   "Historical spread/L2 is unavailable from OHLCV; no historical spread filter is asserted. A penetration<=1 variant is included, but a spread<=0.4% variant is not fabricated.",
                   "Funding is charged at recorded settlement timestamps using full notional before TP1 and half notional after TP1; a settlement inside the same 5m bar as any exit/partial exit remains intrabar-ambiguous.",
                   "For touch-assumed limit entries, the entry candle is included in replay and any same-candle stop touch is resolved as an immediate stop (conservative OHLC tie-break); exact intrabar fill/settlement ordering remains unknown.",
                   "Right-censored trades and trades whose outcomes extend into the final 24h coverage window are excluded from split metrics.",
                   "Zone generation reuses Pine-equivalent swing/ATR walk, but 5m visit re-arm is not production-identical. Treat as research prototype, not final strategy edge test.",
                   "The symbol universe is caller-supplied; using today's top-50/100 list creates survivorship bias unless a point-in-time listing/liquidity universe is supplied.",
                   "Trade-sequence drawdown is not portfolio drawdown: simultaneous exposure, capital allocation, leverage, and position-count limits are not modeled."
               ], "variants": {}}
    for name, trades in scenarios.items():
        splits = {"train": [], "validation": [], "blind_holdout": []}
        for row in trades:
            ts = int(row["entry_ms"]); ex = int(row["exit_ms"])
            # Exclude right-censored positions and require the outcome to finish
            # before the split boundary / final 24h coverage window.
            if row.get("right_censored") or ex > hi - embargo:
                continue
            if ts < b1 - embargo and ex < b1 - embargo:
                splits["train"].append(row)
            elif b1 + embargo <= ts < b2 - embargo and ex < b2 - embargo:
                splits["validation"].append(row)
            elif ts >= b2 + embargo:
                splits["blind_holdout"].append(row)
        summary["variants"][name] = {}
        for split, rows in splits.items():
            vals = [float(r["net_pct"]) for r in rows]
            positive = sum(x for x in vals if x > 0)
            negative = abs(sum(x for x in vals if x < 0))
            ordered = sorted(rows, key=lambda x: int(x["entry_ms"]))
            equity = peak = 1.0
            max_dd = 0.0
            for item in ordered:
                equity *= max(0.0, 1.0 + float(item["net_pct"]) / 100.0)
                peak = max(peak, equity)
                if peak > 0:
                    max_dd = min(max_dd, (equity / peak - 1.0) * 100.0)
            holding = [(int(r["exit_ms"]) - int(r["entry_ms"])) / 3_600_000 for r in rows]
            summary["variants"][name][split] = {
                "trades": len(rows), "long_trades": sum(r["direction"] == "LONG" for r in rows),
                "short_trades": sum(r["direction"] == "SHORT" for r in rows),
                "net_sum_pct": sum(vals),
                "mean_net_pct": sum(vals) / len(vals) if vals else None,
                "win_rate_pct": 100.0 * sum(x > 0 for x in vals) / len(vals) if vals else None,
                "profit_factor": positive / negative if negative > 0 else (None if positive == 0 else "INF"),
                "trade_sequence_max_drawdown_pct": max_dd if rows else None,
                "mean_holding_hours": sum(holding) / len(holding) if holding else None,
                "fees_sum_pct": sum(float(r["entry_fee_pct"]) + float(r["exit_fee_pct"]) for r in rows),
                "funding_cost_sum_pct": sum(float(r["funding_cost_pct"]) for r in rows),
                "cluster_bootstrap": bootstrap_ci(rows, reps=reps),
            }
    trades_path = output_dir / "mtf_stage1_trades.csv"
    fields = sorted({k for row in all_trades for k in row})
    with trades_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields); writer.writeheader(); writer.writerows(all_trades)
    summary_path = output_dir / "mtf_stage1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"trades": len(all_trades), "summary": str(summary_path), "trades_csv": str(trades_path),
            "variants": {k: len(v) for k, v in scenarios.items()}, "split_boundaries_ms": [b1, b2]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("collect-mtf", help="collect Binance Spot 5m/1H + BingX Contract/Mark 5m + Funding")
    collect.add_argument("--symbols", required=True, help="comma-separated BASE-USDT symbols, e.g. BTC-USDT,ETH-USDT")
    collect.add_argument("--days", type=int, choices=(90, 120, 150, 180), default=90)
    collect.add_argument("--db", type=Path, default=Path("research_cache/mtf_stage1.sqlite"))
    collect.add_argument("--timeout", type=float, default=15.0)
    collect.add_argument("--bingx-pause", type=float, default=1.05)
    collect.add_argument("--binance-pause", type=float, default=0.05)
    backtest = sub.add_parser("backtest-mtf", help="run stage-1 1H/3H/4H and 1H-inside-4H replay")
    backtest.add_argument("--symbols", required=True)
    backtest.add_argument("--db", type=Path, default=Path("research_cache/mtf_stage1.sqlite"))
    backtest.add_argument("--output-dir", type=Path, default=Path("research_cache/mtf_stage1"))
    backtest.add_argument("--maker-fee-per-side", type=float, required=True,
                          help="actual account maker fee as decimal, e.g. 0.0002")
    backtest.add_argument("--taker-fee-per-side", type=float, required=True,
                          help="actual account taker fee as decimal, e.g. 0.0005")
    backtest.add_argument("--slippage-bps-per-side", type=float, default=5.0,
                          help="scenario assumption; historical L2 slippage is not available from OHLCV")
    backtest.add_argument("--bootstrap-reps", type=int, default=10_000)
    args = parser.parse_args(argv)
    symbols = sorted({x.strip().upper() for x in args.symbols.split(",") if x.strip()})
    if not symbols:
        parser.error("at least one symbol is required")
    if args.command == "collect-mtf":
        if not 0 <= args.bingx_pause <= 60 or not 0 <= args.binance_pause <= 60:
            parser.error("pause values must be between 0 and 60 seconds")
        result = collect_mtf(symbols, args.days, args.db, args.timeout, args.bingx_pause, args.binance_pause)
        print(json.dumps(result, indent=2)); return 0 if result["all_candle_grids_complete"] else 2
    if (args.maker_fee_per_side < 0 or args.taker_fee_per_side < 0
            or args.slippage_bps_per_side < 0 or args.bootstrap_reps < 100):
        parser.error("fees/slippage must be non-negative and bootstrap reps >=100")
    result = run_mtf_backtest(args.db, symbols, args.output_dir,
                              args.maker_fee_per_side, args.taker_fee_per_side,
                              args.slippage_bps_per_side, args.bootstrap_reps)
    print(json.dumps(result, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
