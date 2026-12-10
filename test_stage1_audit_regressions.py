from __future__ import annotations

import pytest


def test_zone_identity_ignores_rolling_atr_bounds():
    from event_engine.signals import _make_zone_id

    base = {"origin_ts_ms": 1_765_000_000_000, "top": 1.2345, "btm": 1.1111}
    shifted = {"origin_ts_ms": 1_765_000_000_000, "top": 1.2399, "btm": 1.1099}
    assert _make_zone_id("COTI-USDT", "DEMAND", base) == _make_zone_id("COTI-USDT", "DEMAND", shifted)
    assert _make_zone_id("COTI-USDT", "DEMAND", base) != _make_zone_id("COTI-USDT", "SUPPLY", base)


def test_run_once_zone_visit_and_event_fallbacks_ignore_bounds():
    import run_once

    zone_a = {"origin_ts_ms": 1_765_000_000_000, "top": 1.2, "btm": 1.1}
    zone_b = {"origin_ts_ms": 1_765_000_000_000, "top": 1.3, "btm": 1.05}
    assert run_once._zone_visit_key(zone_a, "DEMAND") == run_once._zone_visit_key(zone_b, "DEMAND")
    assert run_once._make_5m_event_id("COTI-USDT", "LONG", 1_765_000_300_000, zone_a) == run_once._make_5m_event_id("COTI-USDT", "LONG", 1_765_000_300_000, zone_b)


def test_research_zone_lookup_fallback_ignores_bounds_and_keeps_kind():
    from event_engine.research import _zone_lookup

    demand_a = {"origin_ts_ms": 1_765_000_000_000, "top": 1.2, "btm": 1.1}
    demand_b = {"origin_ts_ms": 1_765_000_000_000, "top": 1.3, "btm": 1.05}
    a = _zone_lookup([demand_a], [])["DEMAND:ORIGIN:1765000000000"]
    b = _zone_lookup([demand_b], [])["DEMAND:ORIGIN:1765000000000"]
    assert a["kind"] == b["kind"] == "DEMAND"


def test_fill_history_paginates_and_stops_on_repeated_page(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "credentials_available", lambda: True)
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "AAA-USDT")
    monkeypatch.setenv("FILL_HISTORY_MAX_PAGES", "5")
    first_page = [
        {"tradeId": "T1", "orderId": "O1", "symbol": "AAA-USDT", "price": "10", "qty": "1", "time": 100},
        {"tradeId": "T2", "orderId": "O1", "symbol": "AAA-USDT", "price": "11", "qty": "1", "time": 101},
    ]
    calls = []

    def fake_request(method, path, params=None, **kwargs):
        calls.append((method, path, dict(params or {})))
        return {"code": 0, "data": {"fill_orders": first_page}}

    monkeypatch.setattr(bingx, "_request", fake_request)
    with pytest.raises(RuntimeError, match="repeated page"):
        bingx.get_fill_orders("AAA-USDT", 100, 200, limit=2)
    assert len(calls) == 2  # page 2 repeats page 1; incomplete accounting is rejected
    assert calls[0][1] == bingx.FILL_HISTORY_PATH
    assert calls[0][2]["symbol"] == "AAA-USDT"
    assert calls[0][2]["pageIndex"] == 1
    assert calls[1][2]["pageIndex"] == 2
    assert "currency" not in calls[0][2]
    assert "lastFillId" not in calls[0][2]


def test_fill_history_chunks_windows_to_seven_days_and_handles_equal_bounds(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "credentials_available", lambda: True)
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "AAA-USDT")
    calls = []

    def fake_request(method, path, params=None, **kwargs):
        calls.append(dict(params or {}))
        return {"code": 0, "data": {"fill_orders": []}}

    monkeypatch.setattr(bingx, "_request", fake_request)
    seven_days = 7 * 24 * 60 * 60 * 1000
    bingx.get_fill_orders("AAA-USDT", 1_000, 1_000 + 2 * seven_days, limit=100)
    assert len(calls) == 3
    assert all(0 <= row["endTs"] - row["startTs"] < seven_days for row in calls)
    calls.clear()
    bingx.get_fill_orders("AAA-USDT", 5_000, 5_000, limit=100)
    assert len(calls) == 1
    assert calls[0]["endTs"] > calls[0]["startTs"]


def test_live_reconciliation_tp_cross_keeps_verified_sl(monkeypatch):
    from event_engine import bingx

    expected_sl_client_id = bingx.build_sl_client_order_id("EVT_LIVE_CROSSED_TP")
    states = iter([
        {"status": "ok", "sl_orders": [], "tp_orders": []},
        {"status": "ok", "sl_orders": [{"orderId": "SL1", "clientOrderId": expected_sl_client_id, "type": "STOP_MARKET", "stopPrice": "90.0", "origQty": "1.0", "side": "SELL", "positionSide": "LONG"}], "tp_orders": []},
        {"status": "ok", "sl_orders": [{"orderId": "SL1", "clientOrderId": expected_sl_client_id, "type": "STOP_MARKET", "stopPrice": "90.0", "origQty": "1.0", "side": "SELL", "positionSide": "LONG"}], "tp_orders": []},
    ])
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *a, **k: next(states))
    monkeypatch.setattr(bingx, "get_contract", lambda *a, **k: {"symbol": "AAA-USDT", "status": 1, "apiStateOpen": "true", "pricePrecision": 4, "quantityPrecision": 2, "tradeMinQuantity": 0.01})
    monkeypatch.setattr(bingx, "contract_exists", lambda *a, **k: True)
    monkeypatch.setattr(bingx, "get_position_mode", lambda *a, **k: "HEDGE")
    # TP1 (103) is already crossed at 104, but TP2 (106) remains placeable.
    monkeypatch.setattr(bingx, "_current_close_price", lambda _symbol: 104.0)
    monkeypatch.setattr(bingx, "_request", lambda method, path, params=None, **kwargs: {
        "code": 0, "data": {"order": {
            "orderId": "SL1" if params.get("type") == "STOP_MARKET" else "TP2",
            "clientOrderId": params.get("clientOrderId"),
            "type": params.get("type"), "stopPrice": params.get("stopPrice"),
            "origQty": params.get("quantity"), "side": params.get("side"),
            "positionSide": params.get("positionSide"),
        }}
    })
    monkeypatch.setattr(bingx, "_verify_open_order", lambda symbol, direction, **kwargs: {
        "status": "verified",
        "order": {
            "orderId": "SL1" if kwargs["order_kind"] == "STOP_MARKET" else "TP2",
            "clientOrderId": kwargs["client_order_id"],
            "type": kwargs["order_kind"], "stopPrice": str(kwargs["expected_price"]),
            "origQty": str(kwargs["expected_qty"]),
            "side": "SELL", "positionSide": "LONG",
        },
    })

    result = bingx.ensure_directional_protection(
        "AAA-USDT", "LONG", 100.0, 1.0, 10.0,
        [{"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.5}, {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.5}],
        trade_id="EVT_LIVE_CROSSED_TP", initial_entry=False,
    )
    assert result["status"] == "SL_ONLY"
    assert result["failure_class"] == "TP_TARGET_CROSSED_BEFORE_PROTECTION"
    assert result["tp_crossed_during_reconciliation"] is True
    assert [(row["leg"], row["status"]) for row in result["tp_orders"]] == [
        ("tp1", "crossed_deferred"), ("tp2", "created"),
    ]


def test_current_close_price_falls_back_to_ticker(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "AAA-USDT")
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 0, "data": {"symbol": "AAA-USDT", "lastPrice": "123.45"}})
    assert bingx._current_close_price("AAA-USDT") == pytest.approx(123.45)


def test_protection_capacity_reserves_exactly_three_orders_for_two_tp_plan(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(bingx, "get_position_mode", lambda **kwargs: "HEDGE")
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    monkeypatch.setattr(bingx, "get_all_open_orders", lambda **kwargs: [{"type": "STOP_MARKET"}] * 178)
    monkeypatch.setenv("BINGX_CONDITIONAL_ORDER_CAP", "180")

    result = bingx.prepare_protection_capacity("AAA-USDT", "LONG")
    assert result["status"] == "blocked_conditional_order_capacity"
    assert result["open_conditional_order_count"] == 178
    assert result["required_new_protection_orders"] == 3
    assert result["projected_conditional_order_count"] == 181


def test_tracker_stop_orders_use_mark_price_working_type(monkeypatch):
    from event_engine import tracker

    monkeypatch.setattr(tracker, "to_bx_symbol", lambda symbol: symbol)
    monkeypatch.setattr(tracker, "get_contract", lambda symbol: {"quantityPrecision": 2, "pricePrecision": 2})
    monkeypatch.setattr(tracker, "position_side_param", lambda direction: "LONG")
    monkeypatch.setattr(tracker, "_validate_sl_order_for_position", lambda *a, **k: True)
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok", "sl_orders": [{"orderId": "OLD", "type": "STOP_MARKET", "stopPrice": "90", "origQty": "1", "side": "SELL", "positionSide": "LONG"}], "tp_orders": [],
    })
    posts = []
    monkeypatch.setattr(tracker, "_request", lambda method, path, params=None, **kwargs: posts.append(dict(params or {})) or {"code": 99, "msg": "rejected"})
    monkeypatch.setattr(tracker, "_current_close_price", lambda _symbol: 98.0)
    notifications = []
    monkeypatch.setattr(tracker, "_send_tracker_notification", lambda *a, **k: notifications.append((a, k)))
    monkeypatch.setattr(tracker, "_emergency_close_after_be_failure", lambda *a, **k: {"status": "close_unverified"})
    out = tracker._move_sl_to_break_even("AAA-USDT", "LONG", 100.0, 1.0, "OLD", "EVT", old_sl_price=90.0)
    assert out["status"] == "error"
    assert posts and posts[0]["workingType"] == "MARK_PRICE"
    assert notifications == []  # market already crossed BE; verified old SL remains in place


def test_income_backfill_cursor_drains_gaps_in_15_minute_windows(tmp_path, monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "INCOME_CURSOR_PATH", tmp_path / "income_cursor.json")
    captured = 1_765_000_000_000
    calls = []

    def fake_request(method, path, params=None, **kwargs):
        calls.append(dict(params or {}))
        return {"code": 0, "data": [{"tranId": f"I{len(calls)}", "incomeType": "FUNDING_FEE", "income": "-0.01", "time": params["endTime"]}]}

    monkeypatch.setattr(bingx, "_request", fake_request)
    first = bingx._fetch_income_backfill(captured, 60, timeout_sec=1.0)
    second = bingx._fetch_income_backfill(captured, 60, timeout_sec=1.0)

    assert first["backfill_pending"] is True
    assert second["start_ms"] == first["next_start_ms"]
    assert calls[0]["endTime"] - calls[0]["startTime"] < bingx.INCOME_BACKFILL_CHUNK_MS
    assert calls[1]["startTime"] == calls[0]["endTime"] + 1
    assert second["next_start_ms"] > first["next_start_ms"]


def test_income_backfill_does_not_advance_cursor_on_api_error(tmp_path, monkeypatch):
    from event_engine import bingx

    cursor_path = tmp_path / "income_cursor.json"
    monkeypatch.setattr(bingx, "INCOME_CURSOR_PATH", cursor_path)
    cursor_path.write_text('{"schema_version":1,"next_start_ms":1764999000000}', encoding="utf-8")
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 109500, "msg": "busy"})

    with pytest.raises(RuntimeError, match="income query failed"):
        bingx._fetch_income_backfill(1_765_000_000_000, 60, timeout_sec=1.0)
    assert bingx._load_income_cursor_ms() == 1_764_999_000_000


def test_legacy_geometry_visit_key_migrates_without_unlocking_zone(monkeypatch):
    import pandas as pd
    import run_once

    monkeypatch.setattr(run_once, "INITIAL_5M_TRIGGER_LOOKBACK_MINUTES", 60.0)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 60.0)
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0, "origin_ts_ms": 1_765_000_000_000}
    legacy_key = "DEMAND:0:110.000000000000:100.000000000000"
    stable_key = run_once._zone_visit_key(zone, "DEMAND")
    now = pd.Timestamp.now(tz="UTC").floor("5min")
    bars = [{"timestamp": int((now - pd.Timedelta(minutes=5)).timestamp() * 1000), "open": 108, "high": 109, "low": 107, "close": 108, "volume": 10}]
    df1h = pd.DataFrame([{"timestamp": now - pd.Timedelta(hours=12-i), "open": 100, "high": 111, "low": 99, "close": 105, "volume": 100, "atr50": 2.0} for i in range(12)])
    prior = {"zones": {legacy_key: {"state": "LOCKED", "visit_id": "OLD_VISIT", "touch_count": 3}}}

    _signals, updated, _text = run_once._process_5m_zone_visits("COTI-USDT", bars, [zone], [], df1h, prior, set(), set())
    assert updated["zones"][stable_key]["state"] == "LOCKED"
    assert updated["zones"][stable_key]["visit_id"] == "OLD_VISIT"
    assert legacy_key not in updated["zones"]
    assert legacy_key in prior["zones"]  # caller's prior snapshot remains unchanged


def test_fill_history_max_pages_guard_refuses_partial_accounting(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "credentials_available", lambda: True)
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "AAA-USDT")
    monkeypatch.setenv("FILL_HISTORY_MAX_PAGES", "1")
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {
        "code": 0,
        "data": {"fill_orders": [{"tradeId": "T1", "orderId": "O1", "time": 100, "price": 1, "qty": 1}]},
    })
    with pytest.raises(RuntimeError, match="pagination safety limit reached"):
        bingx.get_fill_orders("AAA-USDT", 100, 200, limit=1)


def test_research_zone_id_hash_matches_signal_zone_id():
    from event_engine import research, signals

    zone = {"origin_ts_ms": 1_765_000_000_000, "top": 1.2, "btm": 1.1}
    signal_id = signals._make_zone_id("COTI-USDT", "DEMAND", zone)
    research_id = research.stable_id(
        f"ZONE:COTI-USDT:DEMAND:{zone['origin_ts_ms']}", prefix="ZID_"
    )
    assert signal_id == research_id


def test_orphan_entry_recovery_returns_real_attempt_and_position_ids(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import run_once

    monkeypatch.setattr(run_once, "TRADES_PATH", tmp_path / "trades.jsonl")
    monkeypatch.setattr(run_once, "EXECUTION_LEDGER_PATH", tmp_path / "execution_ledger.jsonl")
    now = pd.Timestamp.now(tz="UTC")
    row = {
        "event_id": "EVT_ORPHAN_IDENTITY",
        "attempt_id": "ATTEMPT_REAL_42",
        "position_id": "POSITION_REAL_42",
        "symbol": "AAA-USDT",
        "direction": "LONG",
        "result": {
            "status": "entry_state_unverified",
            "execution_call_start_ts": now.isoformat(),
        },
    }
    (tmp_path / "trades.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    found = run_once._find_recent_unresolved_engine_entry("AAAUSDT", "LONG")
    assert found["attempt_id"] == "ATTEMPT_REAL_42"
    assert found["position_id"] == "POSITION_REAL_42"


def test_tracker_fill_accounting_resolves_entry_order_by_client_id(monkeypatch):
    from event_engine import tracker

    resolved_queries = []
    fill_queries = []

    def fake_get_order(symbol, order_id=None, *, client_order_id=None):
        resolved_queries.append((symbol, order_id, client_order_id))
        return {
            "status": "ok", "order_id": "ENTRY-42", "order_status": "FILLED",
            "executed_qty": 1.0, "avg_price": 100.0, "symbol": "AAA-USDT",
            "side": "BUY", "position_side": "LONG", "order_type": "MARKET",
        }

    def fake_get_fills(symbol, start_ms, end_ms, *, order_id=None, limit=1000):
        fill_queries.append(order_id)
        if order_id is None:
            return []
        return [{
            "order_id": "ENTRY-42", "trade_id": "FILL-42", "symbol": "AAA-USDT",
            "side": "BUY", "position_side": "LONG", "price": 100.0,
            "qty": 1.0, "time_ms": 1_765_000_000_000, "fee": -0.01,
            "realized_pnl": 0.0,
        }]

    monkeypatch.setattr(tracker, "credentials_available", lambda: True)
    monkeypatch.setattr(tracker, "get_order", fake_get_order)
    monkeypatch.setattr(tracker, "get_fill_orders", fake_get_fills)
    result = tracker._collect_trade_fill_accounting({
        "event_id": "EVT_ENTRY_CLIENT_ID", "symbol": "AAA-USDT", "direction": "LONG",
        "entry_ts": 1_765_000_000_000,
        "entry_order": {"client_order_id": "EVT_ENTRY_CLIENT_ID_MKT"},
    }, 1_765_000_060_000)

    assert resolved_queries[0] == ("AAA-USDT", None, "EVT_ENTRY_CLIENT_ID_MKT")
    assert fill_queries == [None, "ENTRY-42"]
    assert result["order_ids"] == ["ENTRY-42"]
    assert result["fills"][0]["role"] == "ENTRY"


def test_legacy_hashed_zone_visit_key_migrates_for_single_candidate(monkeypatch):
    import pandas as pd
    import run_once

    monkeypatch.setattr(run_once, "INITIAL_5M_TRIGGER_LOOKBACK_MINUTES", 60.0)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 60.0)
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0, "origin_ts_ms": 1_765_000_000_000, "zone_id": "ZID_NEW_STABLE"}
    legacy_key = "DEMAND:ZID_OLD_ATR_HASH"
    stable_key = run_once._zone_visit_key(zone, "DEMAND")
    now = pd.Timestamp.now(tz="UTC").floor("5min")
    bars = [{"timestamp": int((now - pd.Timedelta(minutes=5)).timestamp() * 1000), "open": 108, "high": 109, "low": 107, "close": 108, "volume": 10}]
    df1h = pd.DataFrame([{"timestamp": now - pd.Timedelta(hours=12-i), "open": 100, "high": 111, "low": 99, "close": 105, "volume": 100, "atr50": 2.0} for i in range(12)])
    prior = {"zones": {legacy_key: {"state": "LOCKED", "visit_id": "COTI_OLD_LOCK", "touch_count": 4}}}

    _signals, updated, _text = run_once._process_5m_zone_visits("COTI-USDT", bars, [zone], [], df1h, prior, set(), set())
    assert updated["zones"][stable_key]["state"] == "LOCKED"
    assert updated["zones"][stable_key]["visit_id"] == "COTI_OLD_LOCK"
    assert legacy_key not in updated["zones"]


def test_income_backfill_treats_successful_null_data_as_empty_and_advances_cursor(tmp_path, monkeypatch):
    from event_engine import bingx

    cursor_path = tmp_path / "income_cursor.json"
    monkeypatch.setattr(bingx, "INCOME_CURSOR_PATH", cursor_path)
    captured = 1_765_000_000_000
    calls = []

    def fake_request(method, path, params=None, **kwargs):
        calls.append((method, path, dict(params or {})))
        return {"code": 0, "msg": "", "data": None}

    monkeypatch.setattr(bingx, "_request", fake_request)
    result = bingx._fetch_income_backfill(captured, 60, timeout_sec=1.0)

    assert result["status"] == "ok"
    assert result["rows"] == []
    assert result["backfill_pending"] is True
    assert len(calls) == 1
    assert calls[0][1] == bingx.INCOME_PATH
    assert bingx._load_income_cursor_ms() == result["next_start_ms"]
    assert result["next_start_ms"] == result["end_ms"] + 1
