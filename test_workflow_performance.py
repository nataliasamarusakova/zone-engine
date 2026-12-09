from __future__ import annotations

from event_engine import bingx


def test_existing_verified_protection_uses_one_open_orders_snapshot(monkeypatch):
    """Already protected positions should not do a redundant second openOrders call."""
    sl = {"orderId": "SL1", "clientOrderId": bingx.build_sl_client_order_id("EVT_TEST"), "type": "STOP_MARKET", "stopPrice": "90.0", "origQty": "1.0", "side":"SELL", "positionSide":"LONG"}
    tp1 = {"orderId": "TP1", "clientOrderId": bingx.build_tp_client_order_id("tp1", "EVT_TEST"), "type": "TAKE_PROFIT_MARKET", "stopPrice": "103.0", "origQty": "0.5", "side":"SELL", "positionSide":"LONG"}
    tp2 = {"orderId": "TP2", "clientOrderId": bingx.build_tp_client_order_id("tp2", "EVT_TEST"), "type": "TAKE_PROFIT_MARKET", "stopPrice": "106.0", "origQty": "0.5", "side":"SELL", "positionSide":"LONG"}
    calls = []

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    monkeypatch.setattr(bingx, "get_position_mode", lambda **kwargs: "HEDGE")
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {"quantityPrecision": 3, "pricePrecision": 1, "tradeMinQuantity": 0.001})
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *args, **kwargs: (calls.append((args, kwargs)) or {"status": "ok", "sl_orders": [sl], "tp_orders": [tp1, tp2]}))
    monkeypatch.setattr(bingx, "_request", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no order writes expected")))

    result = bingx.ensure_directional_protection(
        "AAA-USDT", "LONG", 100.0, 1.0, 10.0,
        [
            {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.5},
            {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.5},
        ],
        trade_id="EVT_TEST",
    )

    assert result["status"] == "PROTECTED"
    assert len(calls) == 1
    assert result["sl_result"]["order_id"] == "SL1"


def test_deferred_research_bar_prefetch_preserves_symbol_mapping(monkeypatch):
    import run_once

    calls = []

    def fake_binance(symbol, interval, *, limit, retryable):
        calls.append(("binance", symbol, interval, limit, retryable))
        return [{"symbol": symbol, "timestamp": 1}]

    def fake_bingx(symbol, interval, *, limit, retryable):
        calls.append(("bingx", symbol, interval, limit, retryable))
        return [{"symbol": symbol, "timestamp": 2}]

    monkeypatch.setattr(run_once, "fetch_binance_klines", fake_binance)
    monkeypatch.setattr(run_once, "fetch_bingx_klines", fake_bingx)
    payloads = [
        {"symbol": "AAA-USDT", "provider": "binance", "persist_bars_for_forward": True, "bars_5m": []},
        {"symbol": "BBB-USDT", "provider": "bingx", "persist_bars_for_forward": True, "bars_5m": []},
        {"symbol": "CCC-USDT", "provider": "binance", "persist_bars_for_forward": True, "bars_5m": [{"timestamp": 3}]},
        {"symbol": "DDD-USDT", "provider": "binance", "persist_bars_for_forward": False, "bars_5m": []},
        {"symbol": "EEE-USDT", "provider": "binance", "persist_bars_for_forward": False, "bars_5m": [], "diagnostics": {"touch_events": [{"reason": "zone_not_active"}]}},
    ]
    prefetch = run_once._prefetch_missing_research_5m_bars(
        payloads,
        {"AAA-USDT": {"binance_symbol": "AAAUSDT"}},
        limit=24,
        max_workers=2,
    )

    assert prefetch[id(payloads[0])] == [{"symbol": "AAAUSDT", "timestamp": 1}]
    assert prefetch[id(payloads[1])] == [{"symbol": "BBB-USDT", "timestamp": 2}]
    assert prefetch[id(payloads[2])] == [{"symbol": "CCCUSDT", "timestamp": 1}]
    assert id(payloads[3]) not in prefetch  # No observation can persist these bars.
    assert prefetch[id(payloads[4])] == [{"symbol": "EEEUSDT", "timestamp": 1}]
    assert len(calls) == 4
    assert {call[0] for call in calls} == {"binance", "bingx"}
    assert not any("DDD" in call[1] for call in calls)



def test_deferred_prefetch_does_not_skip_seeded_symbol_when_zone_sets_are_empty(monkeypatch):
    import run_once
    monkeypatch.setattr(run_once.research, "_load_cursors", lambda: {})
    monkeypatch.setattr(run_once.research, "market_bar_history_seeded", lambda *args, **kwargs: True)
    calls = []
    monkeypatch.setattr(run_once, "_fetch_missing_research_5m_bars", lambda payload, *args, **kwargs: calls.append(payload["symbol"]) or [{"timestamp": 1}])
    payload = {"symbol": "AAA-USDT", "provider": "binance", "persist_bars_for_forward": True, "bars_5m": [], "demand": [], "supply": []}
    result = run_once._prefetch_missing_research_5m_bars([payload], {}, limit=300, max_workers=1)
    assert calls == ["AAA-USDT"]
    assert result[id(payload)] == [{"timestamp": 1}]

def test_deferred_research_prefetch_uses_bounded_four_worker_pool(monkeypatch):
    import threading
    import time
    import run_once

    active = 0
    max_active = 0
    lock = threading.Lock()

    def fake_fetch(symbol, interval, *, limit, retryable):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.05)
            return [{"symbol": symbol, "timestamp": 1}]
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(run_once, "fetch_binance_klines", fake_fetch)
    payloads = [
        {"symbol": f"S{i}-USDT", "provider": "binance", "persist_bars_for_forward": True, "bars_5m": []}
        for i in range(8)
    ]
    result = run_once._prefetch_missing_research_5m_bars(
        payloads, {}, limit=24, max_workers=8,
    )

    assert len(result) == len(payloads)
    assert max_active == 4
    assert max_active <= 4


def test_deferred_research_uses_extended_prefetch_instead_of_short_trigger_history():
    import run_once

    trigger_history = [{"timestamp": i} for i in range(144)]
    extended_history = [{"timestamp": i} for i in range(300)]
    chosen = run_once._prefer_longer_research_5m_history(trigger_history, extended_history)

    assert len(chosen) == 300
    assert chosen[0] == extended_history[0]
    # A failed/empty extension must not erase the history already available.
    assert run_once._prefer_longer_research_5m_history(trigger_history, []) == trigger_history
    # Equal-sized results do not replace already-loaded rows unnecessarily.
    assert run_once._prefer_longer_research_5m_history(trigger_history, list(trigger_history)) == trigger_history


def test_missing_credentials_block_helper_uses_imported_callable(monkeypatch):
    import run_once

    monkeypatch.setattr(run_once, "credentials_available", lambda: False)
    missing = run_once._blocked_private_execution_result()
    assert missing["status"] == "BLOCKED_MISSING_CREDENTIALS"

    monkeypatch.setattr(run_once, "credentials_available", lambda: True)
    preflight = run_once._blocked_private_execution_result()
    assert preflight["status"] == "BLOCKED_PRIVATE_PREFLIGHT"


def test_five_minute_trigger_age_uses_close_boundary_not_open():
    import pandas as pd
    import run_once

    signal = {
        "trigger_timeframe": "5m",
        "trigger_bar_time": "2026-10-20T10:00:00Z",
        "trigger_bar_close_time": "2026-10-20T10:05:00Z",
    }
    age, error = run_once._five_m_trigger_age_minutes(signal, now_ts="2026-10-20T10:14:00Z")
    assert error is None
    assert age == 9.0

    # Historical signals without close-boundary metadata retain a safe fallback.
    legacy = {"trigger_timeframe": "5m", "trigger_bar_time": "2026-10-20T10:00:00Z"}
    legacy_age, legacy_error = run_once._five_m_trigger_age_minutes(legacy, now_ts="2026-10-20T10:14:00Z")
    assert legacy_error is None
    assert legacy_age == 14.0


def test_zone_lookup_fallback_key_matches_visit_key_without_zone_id():
    import run_once
    from event_engine import research

    zone = {"origin_ts_ms": 1_760_000_000_000, "top": 101.1234567890123, "btm": 99.9876543210987}
    key = run_once._zone_visit_key(zone, "DEMAND")
    mapped = research._zone_lookup([zone], [])[key]
    assert {k: v for k, v in mapped.items() if k != "kind"} == zone
    assert mapped["kind"] == "DEMAND"

    old_zone = {"start": 7, "top": 101.25, "btm": 99.75}
    old_key = run_once._zone_visit_key(old_zone, "SUPPLY")
    mapped_old = research._zone_lookup([], [old_zone])[old_key]
    assert {k: v for k, v in mapped_old.items() if k != "kind"} == old_zone
    assert mapped_old["kind"] == "SUPPLY"


def test_production_workflow_does_not_enable_verbose_request_timing_metrics():
    from pathlib import Path

    workflow = Path(".github/workflows/event-engine.yml").read_text(encoding="utf-8")
    assert 'REQUEST_TIMING_METRICS: "true"' not in workflow
    assert "REQUEST_TIMING_METRICS" not in workflow
    # Optional market enrichments are enabled, but Stage 4 guarantees that
    # their network capture is post-ORDER_ACK and outside the MARKET path.
    assert 'ENTRY_CONTEXT_TELEMETRY_ENABLED: "true"' in workflow
    assert 'CROSS_VENUE_BASIS_SHADOW_ENABLED: "true"' in workflow
    assert 'KLINE_LIMIT_1H: "1000"' in workflow
    assert 'BINGX_CONDITIONAL_ORDER_CAP: "180"' in workflow
