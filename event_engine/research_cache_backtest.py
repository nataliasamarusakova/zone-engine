#!/usr/bin/env python3
"""Build continuous BingX Contract/MARK_PRICE 1m/5m caches and replay a 2-TP grid.

This is a read-only research utility. It never authenticates, submits orders, or
changes exchange state. Legacy commands replay explicit entry events (JSONL).
Stage-1 MTF commands (`collect-mtf`, `backtest-mtf`) collect Binance Spot and
BingX Contract/MARK_PRICE/Funding history, then replay Pine-equivalent 1H/3H/4H
zone snapshots on 5m bars with explicit execution-model limitations.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any
from urllib.parse import urlencode

import requests

CONTRACT_KLINE_PATH = "/openApi/swap/v3/quote/klines"
MARK_KLINE_PATH = "/openApi/swap/v1/market/markPriceKlines"
INTERVAL_MS = {"1m": 60_000, "5m": 300_000}
MAX_LIMIT = 1440
TP_GRID = ((2.0, 4.0), (2.5, 5.0), (3.0, 6.0), (3.0, 8.0), (4.0, 8.0), (5.0, 10.0))
FRACTION_GRID = ((0.5, 0.5), (0.6, 0.4), (0.7, 0.3))


def _utc_ms(value: Any) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    ts = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return int(ts.timestamp() * 1000)


def _finite(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"non-finite numeric field: {value!r}")
    return result


def _normalize_candle(row: Any, source: str, interval: str) -> dict[str, Any] | None:
    step = INTERVAL_MS[interval]
    if source == "contract":
        if isinstance(row, (list, tuple)):
            if len(row) < 6:
                return None
            ts = int(row[0])
            close_time = int(row[6]) if len(row) > 6 and row[6] not in (None, "") else ts + step - 1
            values = row[1:6]
            open_value, high_value, low_value, close_value, volume_value = values
        elif isinstance(row, dict):
            def pick(*names: str) -> Any:
                for name in names:
                    if name in row and row[name] not in (None, ""):
                        return row[name]
                return None

            raw_ts = pick("openTime", "open_time", "time")
            if raw_ts is None:
                return None
            ts = int(raw_ts)
            raw_close_time = pick("closeTime", "close_time")
            close_time = int(raw_close_time) if raw_close_time is not None else ts + step - 1
            open_value = pick("open")
            high_value = pick("high")
            low_value = pick("low")
            close_value = pick("close")
            volume_value = pick("volume")
        else:
            return None
        return {
            "timestamp": ts, "close_time": close_time,
            "open": _finite(open_value), "high": _finite(high_value),
            "low": _finite(low_value), "close": _finite(close_value),
            "volume": _finite(volume_value), "source": "bingx_contract",
            "interval": interval,
        }
    if not isinstance(row, dict):
        return None
    ts = row.get("openTime", row.get("time", row.get("timestamp")))
    if ts in (None, ""):
        return None
    ts = int(ts)
    return {
        "timestamp": ts, "close_time": ts + step - 1,
        "open": _finite(row.get("open")), "high": _finite(row.get("high")),
        "low": _finite(row.get("low")), "close": _finite(row.get("close")),
        "volume": _finite(row.get("volume", 0) or 0),
        "source": "bingx_mark_price", "interval": interval,
    }


def _fetch_page(
    session: requests.Session, base_url: str, symbol: str, interval: str,
    source: str, start_ms: int, end_ms: int, limit: int, timeout: float,
) -> list[dict[str, Any]]:
    path = CONTRACT_KLINE_PATH if source == "contract" else MARK_KLINE_PATH
    params = {
        "symbol": symbol, "interval": interval, "startTime": start_ms,
        "endTime": end_ms, "limit": limit,
    }
    url = f"{base_url.rstrip('/')}{path}?{urlencode(params)}"
    last_error: Exception | None = None
    for attempt in range(5):
        try:
            response = session.get(url, headers={"X-SOURCE-KEY": "BX-AI-SKILL"}, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or int(payload.get("code", -1)) != 0:
                raise RuntimeError(f"BingX {source} {interval} error: {payload!r}")
            data = payload.get("data")
            if not isinstance(data, list):
                raise RuntimeError(f"unexpected candle response envelope: {type(data).__name__}")
            rows = []
            for raw in data:
                try:
                    candle = _normalize_candle(raw, source, interval)
                except (TypeError, ValueError, OverflowError):
                    candle = None
                if candle is not None and start_ms <= candle["timestamp"] <= end_ms:
                    rows.append(candle)
            rows.sort(key=lambda item: item["timestamp"])
            return rows
        except Exception as exc:  # bounded retries for public, idempotent GET
            last_error = exc
            if attempt < 4:
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
    raise RuntimeError(f"BingX candle page failed after retries: {last_error}")


def collect_series(
    symbol: str, interval: str, source: str, *, days: int, output_dir: Path,
    base_url: str, timeout: float = 15.0, pause: float = 1.05,
) -> dict[str, Any]:
    if interval not in INTERVAL_MS:
        raise ValueError(f"unsupported interval {interval}")
    step = INTERVAL_MS[interval]
    # Never request or count the currently-forming candle as closed history.
    end_ms = (int(time.time() * 1000) // step) * step - step
    start_ms = end_ms - int(days) * 24 * 60 * 60 * 1000
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{symbol.replace('-', '')}__{source}__{interval}.jsonl"
    tmp = target.with_suffix(target.suffix + ".tmp")
    seen: dict[int, dict[str, Any]] = {}
    cursor = start_ms
    page_count = 0
    with requests.Session() as session:
        while cursor <= end_ms:
            page_end = min(end_ms, cursor + step * (MAX_LIMIT - 1))
            page = _fetch_page(session, base_url, symbol, interval, source, cursor, page_end, MAX_LIMIT, timeout)
            page_count += 1
            for candle in page:
                seen[candle["timestamp"]] = candle
            if not page:
                # An empty page is a real gap; move forward by one request window
                # rather than stopping and silently truncating the historical range.
                cursor = page_end + step
            else:
                last_ts = max(item["timestamp"] for item in page)
                next_cursor = last_ts + step
                if next_cursor <= cursor:
                    raise RuntimeError(f"pagination did not advance: {symbol} {source} {interval} cursor={cursor}")
                cursor = next_cursor
            if cursor <= end_ms:
                time.sleep(max(0.0, pause))
    ordered = [seen[key] for key in sorted(seen)]
    expected_first = ((start_ms + step - 1) // step) * step
    expected_last = (end_ms // step) * step
    expected = list(range(expected_first, expected_last + 1, step))
    actual = set(seen)
    missing = [ts for ts in expected if ts not in actual]
    with tmp.open("w", encoding="utf-8") as handle:
        for row in ordered:
            handle.write(json.dumps({"symbol": symbol, **row}, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(target)
    manifest = {
        "symbol": symbol, "source": source, "interval": interval,
        "start_ms": start_ms, "end_ms": end_ms, "days_requested": days,
        "rows": len(ordered), "pages": page_count,
        "expected_grid_rows": len(expected), "missing_grid_rows": len(missing),
        "first_bar_ms": ordered[0]["timestamp"] if ordered else None,
        "last_bar_ms": ordered[-1]["timestamp"] if ordered else None,
        "continuous": bool(ordered) and not missing,
        "missing_sample_ms": missing[:50], "path": str(target),
        "base_url": base_url,
    }
    (output_dir / f"{symbol.replace('-', '')}__{source}__{interval}.manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{path}:{line_no}: malformed JSON") from exc
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _adverse_price(price: float, direction: str, bps: float, *, entry: bool) -> float:
    factor = max(0.0, bps) / 10_000.0
    buy = (direction == "LONG") if entry else (direction == "SHORT")
    return price * (1.0 + factor if buy else 1.0 - factor)


def _validate_replay_config(
    *, tp1: float, tp2: float, frac1: float, frac2: float,
    stop_pct: float, fee_rate: float, slippage_bps: float,
) -> None:
    values = {
        "tp1": tp1, "tp2": tp2, "frac1": frac1, "frac2": frac2,
        "stop_pct": stop_pct, "fee_rate": fee_rate, "slippage_bps": slippage_bps,
    }
    normalized: dict[str, float] = {}
    for name, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite number") from exc
        if not math.isfinite(number):
            raise ValueError(f"{name} must be a finite number")
        normalized[name] = number

    if not (0.0 < normalized["tp1"] < normalized["tp2"]):
        raise ValueError("TP percentages must satisfy 0 < tp1 < tp2")
    if not (0.0 < normalized["frac1"] < 1.0 and 0.0 < normalized["frac2"] < 1.0):
        raise ValueError("TP close fractions must each be between 0 and 1")
    if not math.isclose(normalized["frac1"] + normalized["frac2"], 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("TP close fractions must sum to 1.0")
    if not (0.0 < normalized["stop_pct"] < 100.0):
        raise ValueError("stop_pct must be greater than 0 and less than 100")
    if normalized["fee_rate"] < 0.0:
        raise ValueError("fee_rate must be non-negative")
    if not (0.0 <= normalized["slippage_bps"] < 10_000.0):
        raise ValueError("slippage_bps must be between 0 and 10000 (exclusive)")


def replay_one(
    entry: dict[str, Any], candles: list[dict[str, Any]], *, tp1: float, tp2: float,
    frac1: float, frac2: float, stop_pct: float, fee_rate: float,
    slippage_bps: float, be_after_tp1: bool,
) -> dict[str, Any] | None:
    _validate_replay_config(
        tp1=tp1, tp2=tp2, frac1=frac1, frac2=frac2, stop_pct=stop_pct,
        fee_rate=fee_rate, slippage_bps=slippage_bps,
    )
    direction = str(entry.get("direction", entry.get("type", ""))).upper()
    if direction not in {"LONG", "SHORT"}:
        return None
    entry_ms = _utc_ms(entry.get("entry_ts_ms", entry.get("entry_ts", entry.get("timestamp"))))
    entry_price = _finite(entry.get("entry_price", entry.get("entry")))
    if entry_price <= 0:
        return None
    side = 1.0 if direction == "LONG" else -1.0
    entry_fill = _adverse_price(entry_price, direction, slippage_bps, entry=True)
    stop = entry_fill * (1.0 - side * stop_pct / 100.0)
    target1 = entry_fill * (1.0 + side * tp1 / 100.0)
    target2 = entry_fill * (1.0 + side * tp2 / 100.0)
    remaining = 1.0
    gross_return = 0.0
    exit_fees = 0.0
    tp1_hit = False
    exit_reason = "OPEN_AT_END"
    exit_ms = None
    # Entry fee is charged on the initial notional. The configured fee is a
    # per-side rate, not a round-trip rate.
    fees = fee_rate
    relevant = [c for c in candles if int(c["timestamp"]) >= entry_ms]
    for bar in relevant:
        o, h, l = (_finite(bar[k]) for k in ("open", "high", "low"))
        ts = int(bar["timestamp"])
        stop_hit = l <= stop if direction == "LONG" else h >= stop
        tp1_hit_now = h >= target1 if direction == "LONG" else l <= target1
        tp2_hit_now = h >= target2 if direction == "LONG" else l <= target2
        # OHLC cannot reveal intrabar ordering. Use conservative stop-first
        # treatment whenever the stop and any target are both touched in one bar.
        if stop_hit:
            fill = o if (direction == "LONG" and o < stop) or (direction == "SHORT" and o > stop) else stop
            fill = _adverse_price(fill, direction, slippage_bps, entry=False)
            gross_return += remaining * (side * (fill / entry_fill - 1.0))
            exit_fees += remaining * fee_rate * (fill / entry_fill)
            remaining = 0.0
            exit_reason = "STOP_AFTER_TP1" if tp1_hit else "STOP"
            exit_ms = ts
            break
        if not tp1_hit and tp1_hit_now:
            close_fraction = frac1
            fill = _adverse_price(target1, direction, slippage_bps, entry=False)
            gross_return += close_fraction * side * (fill / entry_fill - 1.0)
            exit_fees += close_fraction * fee_rate * (fill / entry_fill)
            remaining -= close_fraction
            tp1_hit = True
            if be_after_tp1:
                stop = entry_fill
        if tp1_hit and tp2_hit_now and remaining > 1e-12:
            close_fraction = min(remaining, frac2)
            fill = _adverse_price(target2, direction, slippage_bps, entry=False)
            gross_return += close_fraction * side * (fill / entry_fill - 1.0)
            exit_fees += close_fraction * fee_rate * (fill / entry_fill)
            remaining -= close_fraction
            exit_reason = "TP2"
            exit_ms = ts
            if remaining <= 1e-12:
                remaining = 0.0
                break
    if remaining > 1e-12 and relevant:
        last = relevant[-1]
        mark = _finite(last["close"])
        gross_return += remaining * side * (mark / entry_fill - 1.0)
        exit_reason = "OPEN_AT_END_AFTER_TP1" if tp1_hit else "OPEN_AT_END"
    net_return = gross_return - fees - exit_fees
    return {
        "event_id": entry.get("event_id"), "symbol": entry.get("symbol"),
        "direction": direction, "entry_ts_ms": entry_ms, "entry_price": entry_price,
        "tp1_pct": tp1, "tp2_pct": tp2, "tp1_fraction": frac1, "tp2_fraction": frac2,
        "stop_pct": stop_pct, "be_after_tp1": be_after_tp1,
        "gross_return_pct": gross_return * 100.0, "fees_pct": (fees + exit_fees) * 100.0,
        "net_return_pct": net_return * 100.0, "tp1_hit": tp1_hit,
        "exit_reason": exit_reason, "exit_ts_ms": exit_ms,
        "remaining_fraction": remaining, "trigger_source": "mark_price_or_contract_ohlc",
        "fill_model": "trigger_price_plus_adverse_slippage_not_actual_fill",
    }


def run_grid(entries_path: Path, cache_dir: Path, output_path: Path, *, source: str,
             stop_pct: float, fee_rate: float, slippage_bps: float, be_after_tp1: bool) -> int:
    _validate_replay_config(
        tp1=TP_GRID[0][0], tp2=TP_GRID[0][1], frac1=FRACTION_GRID[0][0],
        frac2=FRACTION_GRID[0][1], stop_pct=stop_pct, fee_rate=fee_rate,
        slippage_bps=slippage_bps,
    )
    entries = _read_jsonl(entries_path)
    candles_by_symbol: dict[str, list[dict[str, Any]]] = {}
    for symbol in sorted({str(row.get("symbol", "")).upper() for row in entries if row.get("symbol")}):
        path = cache_dir / f"{symbol.replace('-', '')}__{source}__1m.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"missing {source} 1m cache for {symbol}: {path}")
        candles_by_symbol[symbol] = _read_jsonl(path)
    rows = []
    for entry in entries:
        symbol = str(entry.get("symbol", "")).upper()
        candles = candles_by_symbol.get(symbol, [])
        for tp1, tp2 in TP_GRID:
            for frac1, frac2 in FRACTION_GRID:
                result = replay_one(
                    entry, candles, tp1=tp1, tp2=tp2, frac1=frac1, frac2=frac2,
                    stop_pct=stop_pct, fee_rate=fee_rate, slippage_bps=slippage_bps,
                    be_after_tp1=be_after_tp1,
                )
                if result is not None:
                    rows.append(result)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    # Compact aggregate by configuration, with no ranking on tiny samples.
    aggregate = []
    groups: dict[tuple[float, float, float, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["tp1_pct"], row["tp2_pct"], row["tp1_fraction"], row["tp2_fraction"])].append(row)
    for config, items in sorted(groups.items()):
        values = [float(item["net_return_pct"]) for item in items]
        aggregate.append({
            "tp1_pct": config[0], "tp2_pct": config[1], "tp1_fraction": config[2], "tp2_fraction": config[3],
            "trades": len(values), "mean_net_return_pct": sum(values) / len(values) if values else None,
            "median_net_return_pct": median(values) if values else None,
            "win_rate_pct": 100.0 * sum(value > 0 for value in values) / len(values) if values else None,
        })
    aggregate_path = output_path.with_name(output_path.stem + "_aggregate.json")
    aggregate_path.write_text(json.dumps({
        "source": source, "stop_pct": stop_pct, "fee_rate_per_side": fee_rate,
        "slippage_bps_per_side": slippage_bps, "be_after_tp1": be_after_tp1,
        "funding_included": False, "entry_events": len(entries), "results": aggregate,
        "limitations": [
            "Entries are supplied externally; this is not a full regeneration of the 1H zone/5m trigger strategy.",
            "Intrabar stop/target ambiguity is resolved conservatively as stop-first.",
            "Fills are modeled at trigger prices plus configured slippage; actual order-book fills are not reconstructed.",
            "Funding is not included. Do not treat net returns as a production expectancy estimate until funding and execution slippage are added.",
        ],
    }, indent=2), encoding="utf-8")
    print(json.dumps({"entry_events": len(entries), "scenario_rows": len(rows), "csv": str(output_path), "aggregate": str(aggregate_path)}, indent=2))
    return 0


def main() -> int:
    # Stage-1 MTF research is isolated from the legacy entry-overlay commands.
    if len(sys.argv) > 1 and sys.argv[1] in {"collect-mtf", "backtest-mtf"}:
        try:
            from event_engine.mtf_stage1 import main as mtf_main
        except ModuleNotFoundError:
            from mtf_stage1 import main as mtf_main
        return mtf_main(sys.argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("collect", help="collect Contract and MARK_PRICE 1m/5m history")
    collect.add_argument("--symbols", required=True, help="comma-separated BingX symbols, e.g. BTC-USDT,ETH-USDT")
    collect.add_argument("--days", type=int, choices=(90, 120, 150, 180), default=90)
    collect.add_argument("--base-url", default=os.environ.get("BINGX_BASE_URL", "https://open-api.bingx.com"))
    collect.add_argument("--output-dir", type=Path, default=Path("research_cache"))
    collect.add_argument("--timeout", type=float, default=15.0)
    collect.add_argument("--pause", type=float, default=1.05)
    backtest = sub.add_parser("backtest", help="evaluate the 2-TP/weight grid on supplied entries")
    backtest.add_argument("--entries", type=Path, required=True, help="JSONL entry events with symbol,direction,entry_ts,entry_price")
    backtest.add_argument("--cache-dir", type=Path, default=Path("research_cache"))
    backtest.add_argument("--output", type=Path, default=Path("research_cache/backtest_grid.csv"))
    backtest.add_argument("--source", choices=("mark_price", "contract"), default="mark_price")
    backtest.add_argument("--stop-pct", type=float, default=10.0)
    backtest.add_argument("--fee-per-side", type=float, default=0.0005)
    backtest.add_argument("--slippage-bps-per-side", type=float, default=0.0)
    backtest.add_argument("--no-be-after-tp1", action="store_true")
    args = parser.parse_args()

    if args.command == "backtest":
        try:
            _validate_replay_config(
                tp1=TP_GRID[0][0], tp2=TP_GRID[0][1],
                frac1=FRACTION_GRID[0][0], frac2=FRACTION_GRID[0][1],
                stop_pct=args.stop_pct, fee_rate=args.fee_per_side,
                slippage_bps=args.slippage_bps_per_side,
            )
        except ValueError as exc:
            parser.error(str(exc))

    if args.command == "collect":
        if args.days <= 0:
            parser.error("--days must be positive")
        symbols = sorted({item.strip().upper() for item in args.symbols.split(",") if item.strip()})
        manifests = []
        for symbol in symbols:
            for source in ("contract", "mark_price"):
                for interval in ("1m", "5m"):
                    manifests.append(collect_series(
                        symbol, interval, source, days=args.days, output_dir=args.output_dir,
                        base_url=args.base_url, timeout=args.timeout, pause=args.pause,
                    ))
        summary = {"days": args.days, "symbols": symbols, "manifests": manifests,
                   "all_series_continuous": all(item["continuous"] for item in manifests)}
        (args.output_dir / "collection_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0 if summary["all_series_continuous"] else 2
    return run_grid(
        args.entries, args.cache_dir, args.output, source=args.source,
        stop_pct=args.stop_pct, fee_rate=args.fee_per_side,
        slippage_bps=args.slippage_bps_per_side, be_after_tp1=not args.no_be_after_tp1,
    )


if __name__ == "__main__":
    raise SystemExit(main())
