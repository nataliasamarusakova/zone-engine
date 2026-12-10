from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import pandas as pd
import pytest


def test_109400_invalid_currency_does_not_trigger_clock_sync(monkeypatch):
    from event_engine import bingx

    class Response:
        def json(self):
            return {"code": 109400, "msg": "Invalid currency"}

    class Session:
        def request(self, **kwargs):
            return Response()

    sync_calls = []
    monkeypatch.setenv("ZONE_ENGINE_TESTS_ISOLATED", "0")
    monkeypatch.setattr(bingx, "get_credentials", lambda: ("key", "secret"))
    monkeypatch.setattr(bingx, "_get_fast_session", lambda: Session())
    monkeypatch.setattr(bingx, "_base_urls", lambda: ["https://example.invalid"])
    monkeypatch.setattr(bingx, "timed_request", lambda *a, **k: Session().request(**k))
    monkeypatch.setattr(bingx, "_update_server_time_offset", lambda *a, **k: sync_calls.append(True) or True)

    result = bingx._request("GET", "/signed-test", {"currency": "USDT"}, signed=True, retryable=False)
    assert result["code"] == 109400
    assert sync_calls == []


def test_109400_timestamp_rejection_triggers_one_clock_sync_retry(monkeypatch):
    from event_engine import bingx

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    responses = iter([
        Response({"code": 109400, "msg": "Timestamp for this request is outside of the recvWindow."}),
        Response({"code": 0, "msg": "success"}),
    ])

    class Session:
        def request(self, **kwargs):
            return next(responses)

    sync_calls = []
    monkeypatch.setenv("ZONE_ENGINE_TESTS_ISOLATED", "0")
    monkeypatch.setattr(bingx, "get_credentials", lambda: ("key", "secret"))
    monkeypatch.setattr(bingx, "_get_fast_session", lambda: Session())
    monkeypatch.setattr(bingx, "_base_urls", lambda: ["https://example.invalid"])
    monkeypatch.setattr(bingx, "timed_request", lambda *a, **k: Session().request(**k))
    monkeypatch.setattr(bingx, "_update_server_time_offset", lambda *a, **k: sync_calls.append(True) or True)

    result = bingx._request("GET", "/signed-test", {}, signed=True, retryable=False)
    assert result["code"] == 0
    assert sync_calls == [True]


def test_server_time_sync_uses_millisecond_server_time_and_request_midpoint(monkeypatch):
    from event_engine import bingx

    class Response:
        def json(self):
            return {"code": 0, "data": {"serverTime": int(time.time() * 1000) + 375}}

    class Session:
        def request(self, **kwargs):
            return Response()

    monkeypatch.setattr(bingx, "_get_fast_session", lambda: Session())
    monkeypatch.setattr(bingx, "_base_urls", lambda: ["https://example.invalid"])
    monkeypatch.setattr(bingx, "timed_request", lambda *a, **k: Session().request(**k))
    old = bingx.SERVER_TIME_OFFSET_MS
    try:
        assert bingx._update_server_time_offset() is True
        assert isinstance(bingx.SERVER_TIME_OFFSET_MS, int)
        assert 250 <= bingx.SERVER_TIME_OFFSET_MS <= 500
    finally:
        bingx.SERVER_TIME_OFFSET_MS = old


def test_set_leverage_defensively_clamps_to_contract_directional_max(monkeypatch):
    from event_engine import bingx

    calls = []
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: direction)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {"maxLongLeverage": 4, "maxShortLeverage": 2})
    monkeypatch.setattr(bingx, "MAX_LEVERAGE", 10)
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: calls.append((a, k)) or {"code": 0})

    assert bingx._set_leverage("AAA-USDT", 10, "LONG") is True
    assert calls[-1][0][2]["leverage"] == "4"
    assert bingx._set_leverage("AAA-USDT", 10, "SHORT") is True
    assert calls[-1][0][2]["leverage"] == "2"


def test_quote_parser_accepts_timestamp_alias_on_selected_quote_row_only():
    from event_engine.bingx import _parse_top_of_book_payload

    payload = {
        "code": 0,
        "timestamp": 9999999999999,  # envelope time is not the quote event time
        "data": {"symbol": "AAA-USDT", "bidPrice": "10", "askPrice": "11", "timestamp": 1234567890123},
    }
    assert _parse_top_of_book_payload(payload, "AAA-USDT", "bookTicker") == (10.0, 11.0, 1234567890123)

    no_row_timestamp = {"code": 0, "timestamp": 9999999999999, "data": {"symbol": "AAA-USDT", "bidPrice": "10", "askPrice": "11"}}
    assert _parse_top_of_book_payload(no_row_timestamp, "AAA-USDT", "bookTicker") == (10.0, 11.0, None)


def test_forward_loader_does_not_open_pruned_deltas_when_live_72h_path_is_complete(tmp_path, monkeypatch):
    import research_forward
    from event_engine import research

    live_path = tmp_path / "data" / "market_bars_5m.jsonl"
    live_path.parent.mkdir(parents=True)
    archive_dir = live_path.parent / "retention_archive" / "run" / "market_bars_5m.jsonl" / "pruned"
    archive_dir.mkdir(parents=True)
    with gzip.open(archive_dir / "market_bars_5m.jsonl.pruned.0001.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"symbol": "TEST-USDT", "provider": "binance", "timestamp": "2026-01-01T00:00:00Z"}) + "\n")

    obs_ts = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = []
    for i in range(864):
        ts = obs_ts + pd.Timedelta(minutes=5 * i)
        rows.append({
            "symbol": "TEST-USDT", "provider": "binance", "timestamp": ts.isoformat(),
            "close_time": (ts + pd.Timedelta(minutes=5)).isoformat(),
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0,
        })
    live_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(research, "MARKET_BARS_5M_PATH", live_path)

    def forbidden_archive_open(*args, **kwargs):
        raise AssertionError("archive must not be opened for complete live 72h coverage")

    monkeypatch.setattr(research_forward.gzip, "open", forbidden_archive_open)
    obs = {
        "symbol": "TEST-USDT", "provider": "binance", "observation_ts": obs_ts.isoformat(),
        "decision_boundary_kind": "CLOSED_5M_EVENT_CLOSE",
    }
    loaded = research_forward._load_bars(symbols={"TEST-USDT"}, observations=[obs])
    assert len(loaded["TEST-USDT|binance"]) == 864


def test_forward_loader_reads_archive_only_for_symbol_missing_live_72h_history(tmp_path, monkeypatch):
    import research_forward
    from event_engine import research

    live_path = tmp_path / "data" / "market_bars_5m.jsonl"
    live_path.parent.mkdir(parents=True)
    archive_dir = live_path.parent / "retention_archive" / "run" / "market_bars_5m.jsonl" / "pruned"
    archive_dir.mkdir(parents=True)
    obs_ts = pd.Timestamp("2026-01-01T00:00:00Z")
    archive_row = {
        "symbol": "TEST-USDT", "provider": "binance", "timestamp": obs_ts.isoformat(),
        "close_time": (obs_ts + pd.Timedelta(minutes=5)).isoformat(),
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0,
    }
    with gzip.open(archive_dir / "market_bars_5m.jsonl.pruned.0001.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(archive_row) + "\n")
    # The live file has the remaining 863 bars but is missing the first required bar.
    rows = []
    for i in range(1, 864):
        ts = obs_ts + pd.Timedelta(minutes=5 * i)
        rows.append({
            "symbol": "TEST-USDT", "provider": "binance", "timestamp": ts.isoformat(),
            "close_time": (ts + pd.Timedelta(minutes=5)).isoformat(),
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0,
        })
    live_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(research, "MARKET_BARS_5M_PATH", live_path)
    obs = {
        "symbol": "TEST-USDT", "provider": "binance", "observation_ts": obs_ts.isoformat(),
        "decision_boundary_kind": "CLOSED_5M_EVENT_CLOSE",
    }
    loaded = research_forward._load_bars(symbols={"TEST-USDT"}, observations=[obs])
    assert len(loaded["TEST-USDT|binance"]) == 864
    assert loaded["TEST-USDT|binance"].iloc[0]["timestamp"] == obs_ts


def test_stage4_workflow_moves_retention_restore_after_engine_and_enables_post_ack_telemetry():
    workflow = Path(".github/workflows/event-engine.yml").read_text(encoding="utf-8")
    assert workflow.index("- name: Run engine") < workflow.index("- name: Restore fingerprint-matched cumulative retention archive")
    assert workflow.index("- name: Verify restored retention archive fingerprint") < workflow.index("- name: Update research outcomes")
    assert 'ENTRY_CONTEXT_TELEMETRY_ENABLED: "true"' in workflow
    assert 'CROSS_VENUE_BASIS_SHADOW_ENABLED: "true"' in workflow
    assert "Cache Python virtual environment" in workflow
    assert "path: .venv" in workflow


def test_mark_price_journals_are_in_retention_bundle_and_clean_start_inventory(tmp_path):
    from event_engine import data_retention, runtime_state_bundle, clean_start

    assert "mark_price_bars_1m.jsonl" in data_retention._SIZE_GUARD_RESTORE_ALLOWLIST
    assert "mark_price_bars_5m.jsonl" in data_retention._SIZE_GUARD_RESTORE_ALLOWLIST
    assert "data/mark_price_bars_1m.jsonl" in runtime_state_bundle.REQUIRED_FILES
    assert "data/mark_price_bars_5m.jsonl" in runtime_state_bundle.REQUIRED_FILES

    clean_start.initialize_empty_runtime(tmp_path / "data")
    assert (tmp_path / "data" / "mark_price_bars_1m.jsonl").is_file()
    assert (tmp_path / "data" / "mark_price_bars_5m.jsonl").is_file()


def test_zone_context_start_before_atr50_returns_mapping_with_null_impulse():
    from event_engine.signals import _zone_context

    df = pd.DataFrame({"close": [100.0] * 60, "atr50": [float("nan")] * 60})
    context = _zone_context({"start": 10, "origin_ts_ms": 123}, 20, df)
    assert isinstance(context, dict)
    assert context["impulse_atr"] is None


def test_two_tp_grid_replay_models_tp1_be_tp2_and_reports_fee_limitations():
    import importlib.util

    module_path = Path("event_engine/research_cache_backtest.py")
    spec = importlib.util.spec_from_file_location("research_cache_backtest", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    entry = {
        "event_id": "E1", "symbol": "TEST-USDT", "direction": "LONG",
        "entry_ts_ms": 1_767_225_600_000, "entry_price": 100.0,
    }
    candles = [
        {"timestamp": entry["entry_ts_ms"], "open": 100.0, "high": 104.0, "low": 99.0, "close": 103.0},
        {"timestamp": entry["entry_ts_ms"] + 60_000, "open": 103.0, "high": 107.0, "low": 101.0, "close": 106.0},
    ]
    result = module.replay_one(
        entry, candles, tp1=3.0, tp2=6.0, frac1=0.5, frac2=0.5,
        stop_pct=10.0, fee_rate=0.0005, slippage_bps=0.0, be_after_tp1=True,
    )
    assert result is not None
    assert result["tp1_hit"] is True
    assert result["exit_reason"] == "TP2"
    assert result["remaining_fraction"] == 0.0
    assert result["fees_pct"] > 0
    assert result["fill_model"] == "trigger_price_plus_adverse_slippage_not_actual_fill"


def test_pre_scan_uses_lightweight_tracker_and_returns_short_lived_open_order_snapshot(monkeypatch):
    import run_once

    received = {}
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [{"symbol": "AAA-USDT", "positionSide": "LONG", "positionAmt": "1", "avgPrice": "100"}])
    monkeypatch.setattr(run_once, "get_all_open_orders", lambda **kwargs: [{"symbol": "AAA-USDT", "type": "STOP_MARKET", "orderId": "SL1"}])

    def fake_update(**kwargs):
        received.update(kwargs)

    monkeypatch.setattr(run_once, "update_active_trades", fake_update)
    snapshot = run_once._update_active_trades_with_snapshot(lightweight=True)
    assert received["capture_metrics"] is False
    assert received["enrich_fill_history"] is False
    assert len(received["position_snapshot"]) == 1
    assert snapshot["orders"][0]["orderId"] == "SL1"
    assert snapshot["captured_at_ms"] > 0


def test_open_protection_uses_verified_account_orders_snapshot_without_symbol_request(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "AAA-USDT")
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: direction)
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: pytest.fail("snapshot path must not issue a symbol openOrders request"))
    snapshot = [
        {"symbol": "AAAUSDT", "positionSide": "LONG", "type": "STOP_MARKET", "orderId": "SL1", "side": "SELL", "stopPrice": "90", "origQty": "1"},
        {"symbol": "AAA-USDT", "positionSide": "LONG", "type": "TAKE_PROFIT_MARKET", "orderId": "TP1", "side": "SELL", "stopPrice": "103", "origQty": "0.5"},
        {"symbol": "BBB-USDT", "positionSide": "LONG", "type": "STOP_MARKET", "orderId": "SL2"},
    ]
    result = bingx.get_open_protection_directional("AAA-USDT", "LONG", orders_snapshot=snapshot)
    assert result["status"] == "ok"
    assert [row["orderId"] for row in result["sl_orders"]] == ["SL1"]
    assert [row["orderId"] for row in result["tp_orders"]] == ["TP1"]


def test_pre_scan_order_status_does_not_fetch_fill_history(monkeypatch):
    from event_engine import tracker

    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {
        "status": "ok", "order_status": "FILLED", "order_id": "TP1",
        "executed_qty": 0.5, "avg_price": 0.0,
    })
    monkeypatch.setattr(tracker, "get_fill_orders", lambda *a, **k: pytest.fail("fillHistory must be deferred in pre-scan"))
    result = tracker._get_order_execution_evidence("AAA-USDT", "TP1", include_fill_history=False)
    assert result["status"] == "ok"
    assert result["execution_evidence_source"] == "ORDER_STATUS_ONLY"
    assert result["fill_history_status"] == "DEFERRED_TO_FINAL_TRACKER"


def test_research_cache_collector_keeps_contract_and_mark_price_sources_separate():
    import importlib.util

    module_path = Path("event_engine/research_cache_backtest.py")
    spec = importlib.util.spec_from_file_location("research_cache_backtest_sources", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    contract = module._normalize_candle([1000, "10", "11", "9", "10.5", "100", 59999], "contract", "1m")
    mark = module._normalize_candle({"time": 1000, "open": 10.1, "high": 10.9, "low": 9.8, "close": 10.4}, "mark_price", "1m")
    assert contract["source"] == "bingx_contract"
    assert mark["source"] == "bingx_mark_price"
    assert contract["timestamp"] == mark["timestamp"]
    assert contract["close"] != mark["close"]


def test_research_cache_contract_normalizes_bingx_dict_candles_and_time_aliases():
    import importlib.util

    module_path = Path("event_engine/research_cache_backtest.py")
    spec = importlib.util.spec_from_file_location("research_cache_backtest_contract_dict", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    expected = {
        "timestamp": 1_700_000_000_000,
        "close_time": 1_700_000_299_999,
        "open": 100.0, "high": 102.0, "low": 99.0,
        "close": 101.5, "volume": 123.0,
        "source": "bingx_contract", "interval": "5m",
    }
    for time_key in ("openTime", "open_time", "time"):
        row = {
            time_key: expected["timestamp"], "close_time": expected["close_time"],
            "open": "100", "high": "102", "low": "99",
            "close": "101.5", "volume": "123",
        }
        assert module._normalize_candle(row, "contract", "5m") == expected

    close_alias = module._normalize_candle({
        "openTime": expected["timestamp"], "closeTime": expected["close_time"],
        "open": 100, "high": 102, "low": 99, "close": 101.5, "volume": 123,
    }, "contract", "5m")
    assert close_alias == expected
