from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest


def test_accounting_exit_role_exit_does_not_relabel_tp1_plus_manual_or_emergency_close():
    from event_engine.tracker import _resolve_accounting_exit_reason

    common = dict(
        complete_fill_based_close=True, has_be_exit=False, has_sl_exit=False,
        has_tp_exit=True, accounting_exit_roles={"TP1", "EXIT"},
        protection_cleanup_pending=False,
    )
    assert _resolve_accounting_exit_reason(
        "EMERGENCY_CLOSE_AFTER_BE_FAILURE", persisted_exit_reason="EMERGENCY_CLOSE_AFTER_BE_FAILURE", **common,
    ) == "EMERGENCY_CLOSE_AFTER_BE_FAILURE"
    assert _resolve_accounting_exit_reason(
        "MANUAL_CLOSE_RECONCILED", persisted_exit_reason="MANUAL_CLOSE_RECONCILED", **common,
    ) == "MANUAL_CLOSE_RECONCILED"
    assert _resolve_accounting_exit_reason(
        "MANUAL_CLOSE_RECONCILED", persisted_exit_reason="MANUAL_CLOSE_RECONCILED",
        **{**common, "protection_cleanup_pending": True},
    ) == "MANUAL_CLOSE_RECONCILED"


def test_current_close_price_uses_ticker_when_klines_raise(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "fetch_klines", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("klines timeout")))
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "AAA-USDT")
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 0, "data": {"symbol": "AAA-USDT", "lastPrice": "123.45"}})
    assert bingx._current_close_price("AAA-USDT") == pytest.approx(123.45)


def test_depth_quote_timestamp_diagnostics_inspect_depth_response(monkeypatch):
    from event_engine import bingx

    responses = iter([
        {"code": 0, "data": {"symbol": "AAA-USDT", "bidPrice": "1", "askPrice": "1.1"}},
        {"code": 0, "data": {"bids": [["1", "2"]], "asks": [["1.1", "2"]], "depthTime": 123}},
    ])
    seen = []
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "AAA-USDT")
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: next(responses))
    monkeypatch.setattr(bingx, "_parse_top_of_book_payload", lambda *a, **k: None)
    monkeypatch.setattr(bingx, "_parse_depth_top", lambda _resp: (1.0, 1.1, None))
    monkeypatch.setattr(bingx, "_quote_acceptance", lambda *a, **k: (False, {}, "execution_quote_missing_exchange_timestamp"))
    monkeypatch.setattr(bingx, "_quote_timestamp_field_names", lambda resp, symbol: seen.append(resp) or sorted(resp.get("data", {})))
    monkeypatch.setattr(bingx.time, "sleep", lambda *_: None)
    monkeypatch.setattr(bingx, "_LAST_BOOK_TICKER_TS", 0.0)

    result = bingx.get_execution_quote("AAA-USDT", min_interval_sec=0)
    assert result["status"] == "error"
    assert len(seen) == 1
    assert "depthTime" in seen[0]["data"]


def test_compact_data_apply_accepts_line_number_and_row_for_mark_price_journals(tmp_path, monkeypatch):
    from event_engine import data_retention

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    now = pd.Timestamp.now(tz="UTC")
    row = {"timestamp": now.isoformat(), "symbol": "AAA-USDT", "timeframe": "1m", "provider": "bingx_mark_price"}
    for name in ("mark_price_bars_1m.jsonl", "mark_price_bars_5m.jsonl"):
        (data_dir / name).write_text(json.dumps(row) + "\n", encoding="utf-8")

    monkeypatch.setattr(data_retention, "DATA_DIR", data_dir)
    monkeypatch.setattr(data_retention, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(data_retention, "REPO_RETENTION_ARCHIVE_ROOT", data_dir / "retention_archive")
    monkeypatch.setattr(data_retention, "_validate_state_before", lambda: {})
    monkeypatch.setattr(data_retention, "_validate_state_unchanged", lambda _state: None)
    monkeypatch.setattr(data_retention, "_pending_observations", lambda: [])
    monkeypatch.setattr(data_retention, "_active_trade_refs", lambda: set())
    monkeypatch.setattr(data_retention, "_closed_position_times", lambda: {})
    monkeypatch.setattr(data_retention, "_pending_bar_cutoffs", lambda **_kwargs: {})
    monkeypatch.setattr(data_retention, "_max_jsonl_timestamp", lambda *a, **k: None)
    monkeypatch.setattr(data_retention, "_reconciliation_last_healthy_lines", lambda *a, **k: set())

    result = data_retention.compact_data(apply=True, archive_dir=data_dir / "archive", now=now.to_pydatetime())
    assert result["mode"] == "apply"
    assert result["files"]["mark_price_bars_1m.jsonl"]["after"] > 0
    assert result["files"]["mark_price_bars_5m.jsonl"]["after"] > 0


def test_mark_price_persistence_batches_both_timeframes_and_skips_empty(tmp_path, monkeypatch):
    from event_engine import research

    for name in ("MARK_PRICE_BARS_1M_PATH", "MARK_PRICE_BARS_5M_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH"):
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    monkeypatch.setattr(research, "_PERSISTENCE_BATCH", None)
    monkeypatch.setattr(research, "_MARKET_BAR_INDEX_CACHE", {})
    ts = pd.Timestamp.now(tz="UTC").floor("min") - pd.Timedelta(minutes=10)
    bar = {
        "timestamp": ts.isoformat(), "close_time": int((ts + pd.Timedelta(minutes=1)).timestamp() * 1000) - 1,
        "open": 100, "high": 102, "low": 99, "close": 101, "volume": 0,
        "price_source": "MARK_PRICE",
    }
    with research.batch_persistence() as state:
        assert research.persist_mark_price_bars("AAA-USDT", "1m", []) == 0
        assert research.persist_mark_price_bars("AAA-USDT", "1m", [bar]) == 1
        assert research.persist_mark_price_bars("AAA-USDT", "5m", [{**bar, "close_time": int((ts + pd.Timedelta(minutes=5)).timestamp() * 1000) - 1}]) == 1
        assert not research.MARK_PRICE_BARS_1M_PATH.exists()
        assert not research.MARK_PRICE_BARS_5M_PATH.exists()
    assert len(research.MARK_PRICE_BARS_1M_PATH.read_text().splitlines()) == 1
    assert len(research.MARK_PRICE_BARS_5M_PATH.read_text().splitlines()) == 1
    manifest = json.loads(research.RESEARCH_MANIFEST_PATH.read_text())
    assert manifest["mark_price_bars_1m_written"] == 1
    assert manifest["mark_price_bars_5m_written"] == 1
    assert state["flush_result"]["persistence_errors"] == 0


def test_mark_cache_accepts_open_time_and_collect_series_ends_at_last_closed_bar(tmp_path, monkeypatch):
    from event_engine import research_cache_backtest as cache

    candle = cache._normalize_candle({
        "openTime": 1_700_000_000_000, "time": 1_700_000_300_000,
        "open": "1", "high": "2", "low": "0.5", "close": "1.5", "volume": "10",
    }, "mark_price", "5m")
    assert candle["timestamp"] == 1_700_000_000_000

    now_ms = 1_700_000_123_456
    step = cache.INTERVAL_MS["5m"]
    expected_end = (now_ms // step) * step - step
    captured = []

    class Response:
        def raise_for_status(self):
            pass
        def json(self):
            return {"code": 0, "data": []}

    class Session:
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False
        def get(self, url, **_kwargs):
            from urllib.parse import parse_qs, urlparse
            captured.append({key: int(value[0]) for key, value in parse_qs(urlparse(url).query).items() if key in {"startTime", "endTime"}})
            return Response()

    monkeypatch.setattr(cache.time, "time", lambda: now_ms / 1000)
    monkeypatch.setattr(cache.time, "sleep", lambda *_: None)
    monkeypatch.setattr(cache.requests, "Session", Session)
    manifest = cache.collect_series("AAA-USDT", "5m", "mark_price", days=1, output_dir=tmp_path, base_url="https://example.invalid", pause=0)
    assert captured and captured[0]["endTime"] == expected_end
    assert manifest["end_ms"] == expected_end
    assert manifest["expected_grid_rows"] == 289
