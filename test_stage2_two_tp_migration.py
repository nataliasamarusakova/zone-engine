from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pandas as pd
import pytest


def test_tp_config_environment_overrides_are_shared_by_signal_and_bingx():
    env = os.environ.copy()
    env.update({
        "TP1_PCT": "2.5",
        "TP2_PCT": "5.5",
        "TP1_FRACTION": "0.4",
        "TP2_FRACTION": "0.6",
    })
    code = (
        "from event_engine.tp_config import TP1_PCT,TP2_PCT,TP1_FRACTION,TP2_FRACTION,NEW_ENTRY_TP_CLOSE_FRACTIONS; "
        "from event_engine.signals import TP1_PCT as S1,TP2_PCT as S2,TP1_FRACTION as F1,TP2_FRACTION as F2; "
        "from event_engine.bingx import NEW_ENTRY_TP_CLOSE_FRACTIONS as B; "
        "assert (TP1_PCT,TP2_PCT,TP1_FRACTION,TP2_FRACTION)==(2.5,5.5,0.4,0.6); "
        "assert (S1,S2,F1,F2)==(2.5,5.5,0.4,0.6); "
        "assert B==NEW_ENTRY_TP_CLOSE_FRACTIONS==(0.4,0.6)"
    )
    subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)


def test_tp_config_rejects_non_normalized_fractions():
    env = os.environ.copy()
    env.update({"TP1_FRACTION": "0.4", "TP2_FRACTION": "0.4"})
    result = subprocess.run(
        [sys.executable, "-c", "import event_engine.tp_config"],
        env=env, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "must equal 1.0" in result.stderr


def test_fill_history_data_fill_orders_schema_normalizes_documented_envelope(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    monkeypatch.setattr(bingx, "credentials_available", lambda: True)
    captured = {}

    def fake_request(method, path, params=None, **kwargs):
        captured["path"] = path
        captured["params"] = dict(params or {})
        return {
            "code": 0,
            "msg": "",
            "data": {
                "fill_orders": [{
                    "tradeId": "FILL-1",
                    "orderId": "ORDER-1",
                    "symbol": "AAA-USDT",
                    "side": "SELL",
                    "price": "101.25",
                    "qty": "0.75",
                    "fee": "-0.012",
                    "realizedPnl": "0.91",
                    "time": 1767225500000,
                }]
            },
        }

    monkeypatch.setattr(bingx, "_request", fake_request)
    rows = bingx.get_fill_orders("AAA-USDT", 100, 200)

    assert captured["path"] == "/openApi/swap/v2/trade/fillHistory"
    assert captured["params"]["symbol"] == "AAA-USDT"
    assert captured["params"]["pageIndex"] == 1
    assert captured["params"]["pageSize"] == 1000
    assert "lastFillId" not in captured["params"]
    assert len(rows) == 1
    assert rows[0]["trade_id"] == "FILL-1"
    assert rows[0]["order_id"] == "ORDER-1"
    assert rows[0]["price"] == pytest.approx(101.25)
    assert rows[0]["qty"] == pytest.approx(0.75)
    assert rows[0]["fee"] == pytest.approx(-0.012)
    assert rows[0]["realized_pnl"] == pytest.approx(0.91)
    assert rows[0]["time_ms"] == 1767225500000
    assert rows[0]["quantity_unit"] == "COIN"


def test_new_signal_setup_and_telegram_have_exactly_two_targets():
    from event_engine import signals
    from event_engine.telegram import format_signal
    import run_once

    setup = run_once._build_setup({
        "event_id": "EVT_2TP_SCHEMA",
        "symbol": "AAA-USDT",
        "type": "LONG",
        "entry": 100.0,
        "sl": 90.0,
        "tp1": 100.0 * (1.0 + signals.TP1_PCT / 100.0),
        "tp2": 100.0 * (1.0 + signals.TP2_PCT / 100.0),
        "tp1_rr": signals.TP1_PCT / 10.0,
        "tp2_rr": signals.TP2_PCT / 10.0,
        "risk_pct": 10.0,
        "score": 80.0,
        "target": {
            "tp1_pct": signals.TP1_PCT,
            "tp2_pct": signals.TP2_PCT,
            "tp1_close_fraction": signals.TP1_FRACTION,
            "tp2_close_fraction": signals.TP2_FRACTION,
        },
    })
    assert [level["leg"] for level in setup["tp_levels"]] == ["tp1", "tp2"]
    assert [level["close_fraction"] for level in setup["tp_levels"]] == pytest.approx([0.5, 0.5])
    message = format_signal({
        "type": "LONG", "symbol": "AAA-USDT", "entry": 100.0, "sl": 90.0,
        "tp1": 103.0, "tp2": 106.0, "tp1_rr": 0.3, "tp2_rr": 0.6,
        "risk_pct": 10.0,
        "target": {"tp1_pct": 3.0, "tp2_pct": 6.0, "tp1_close_fraction": 0.5, "tp2_close_fraction": 0.5},
        "confirmation": {},
    })
    assert "TP1:" in message and "TP2:" in message
    assert "TP3" not in message


def test_full_2tp_smoke_build_execute_register_update_and_telegram(monkeypatch, tmp_path):
    import run_once
    from event_engine import tracker
    from event_engine.telegram import format_signal

    now = pd.Timestamp.now(tz="UTC").floor("min")
    trigger_open = now - pd.Timedelta(minutes=5)
    trigger_close = trigger_open + pd.Timedelta(minutes=5)
    df_1h = pd.DataFrame([
        {
            "timestamp": trigger_open - pd.Timedelta(hours=4 - i),
            "open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0,
            "volume": 1000.0, "atr50": 2.0,
        }
        for i in range(4)
    ])
    zone = {"start": 0, "top": 101.0, "btm": 99.0, "poi": 100.0, "zone_id": "SMOKE_ZONE"}
    bar = pd.Series({
        "timestamp": trigger_open, "close_time": trigger_close,
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 20.0,
    })
    prev = pd.Series({
        "timestamp": trigger_open - pd.Timedelta(minutes=5),
        "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 10.0,
    })
    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "zone")
    monkeypatch.setattr(run_once, "REQUIRE_DIRECTIONAL_CANDLE", False)
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "_nearest_opposing_level", lambda *a, **k: None)
    monkeypatch.setattr(run_once, "_causal_1h_frame", lambda frame, boundary: frame.copy())
    monkeypatch.setattr(run_once, "_causal_zone_lists", lambda demand, supply, frame, boundary: (demand, supply))

    signal = run_once._build_5m_zone_signal(
        "SMOKE-USDT", "LONG", zone, bar, prev, df_1h, [zone], [], {"visit_id": "SMOKE_VISIT"},
    )
    signal["event_id"] = "EVT_STAGE2_2TP_SMOKE"
    assert "tp3" not in signal and "tp3_rr" not in signal
    assert signal["target"]["tp1_close_fraction"] == pytest.approx(0.5)
    assert signal["target"]["tp2_close_fraction"] == pytest.approx(0.5)

    # Keep all exchange I/O mocked; the smoke still runs the real execution,
    # state-registration and tracker state-transition code.
    monkeypatch.setattr(run_once, "_live_state_preflight", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(run_once, "has_active_trade_conflict", lambda *a, **k: False)
    monkeypatch.setattr(run_once, "prepare_protection_capacity", lambda *a, **k: {
        "status": "ready", "required_new_protection_orders": 3,
        "open_conditional_order_count": 0, "projected_conditional_order_count": 3,
    })
    quote = {
        "status": "ok", "symbol": "SMOKE-USDT", "bid": signal["entry"], "ask": signal["entry"],
        "spread_pct": 0.0, "quote_source": "TEST", "execution_reference_quality": "TEST",
        "quote_observed_at_ms": int(time.time() * 1000),
        "quote_exchange_time_ms": int(time.time() * 1000),
    }
    monkeypatch.setattr(run_once, "get_execution_quote", lambda *a, **k: dict(quote))
    monkeypatch.setattr(run_once, "get_contract", lambda *a, **k: {"pricePrecision": 6, "quantityPrecision": 4, "multiplier": 1})
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: {
        "status": "opened", "symbol": "SMOKE-USDT", "order_id": "ENTRY_SMOKE",
        "client_order_id": "EVT_STAGE2_2TP_SMOKE", "order_status": "FILLED",
        "qty": 1.0, "executed_qty": 1.0, "execution_quote": dict(quote),
        "order_submit_at_ms": int(now.timestamp() * 1000),
    })
    monkeypatch.setattr(run_once, "wait_for_position_fill_directional", lambda *a, **k: {
        "status": "found", "symbol": "SMOKE-USDT", "avgPrice": signal["entry"], "positionAmt": 1.0,
    })
    monkeypatch.setattr(run_once, "_settle_entry_order_before_protection", lambda *a, **k: {
        "status": "settled", "order_state": {"status": "ok", "order_status": "FILLED", "executed_qty": 1.0},
    })

    def fake_protection(symbol, direction, avg_price, qty, risk_pct, levels, **kwargs):
        assert [x["leg"] for x in levels] == ["tp1", "tp2"]
        assert [x["close_fraction"] for x in levels] == pytest.approx([0.5, 0.5])
        return {
            "status": "PROTECTED",
            "tp_orders": [
                {"leg": "tp1", "order_id": "TP1_SMOKE", "client_order_id": "CID_TP1_SMOKE", "qty": 0.5, "status": "created"},
                {"leg": "tp2", "order_id": "TP2_SMOKE", "client_order_id": "CID_TP2_SMOKE", "qty": 0.5, "status": "created"},
            ],
            "effective_tp_levels": [
                {"leg": "tp1", "qty": 0.5, "close_fraction": 0.5, "pnl_pct": 3.0},
                {"leg": "tp2", "qty": 0.5, "close_fraction": 0.5, "pnl_pct": 6.0},
            ],
            "effective_weighted_rr": 0.45,
            "sl_result": {"status": "created", "order_id": "SL_SMOKE", "stop_price": 90.0},
        }

    monkeypatch.setattr(run_once, "ensure_directional_protection", fake_protection)
    monkeypatch.setattr(run_once, "_append_execution_ledger", lambda *a, **k: None)
    for name in (
        "record_order_event", "record_quote_snapshot", "record_pre_entry_feature_snapshot",
        "record_execution_quality_snapshot", "record_protection_event", "record_exchange_error",
    ):
        monkeypatch.setattr(run_once.telemetry, name, lambda *a, **k: None)

    # Use the real tracker registration and reconciliation persistence paths.
    active_path = tmp_path / "active_trades.json"
    active_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active_path)
    monkeypatch.setattr(tracker, "TRADES_PATH", tmp_path / "trades.jsonl")
    monkeypatch.setattr(tracker, "ACTIONS_PATH", tmp_path / "actions.jsonl")
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    monkeypatch.setattr(tracker, "reconcile_pending_emergency_protection_cleanup", lambda **kwargs: None)
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {
        "status": "found", "symbol": "SMOKE-USDT", "positionSide": "LONG",
        "positionAmt": 1.0, "avgPrice": float(signal["entry"]),
    })
    monkeypatch.setattr(tracker, "get_order", lambda symbol, order_id: {
        "status": "ok", "order_id": str(order_id), "order_status": "NEW",
        "executed_qty": 0.0, "orig_qty": 0.5, "avg_price": 0.0,
    })
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok",
        "sl_orders": [{"orderId": "SL_SMOKE", "type": "STOP_MARKET", "stopPrice": "90", "origQty": "1"}],
        "tp_orders": [
            {"orderId": "TP1_SMOKE", "type": "TAKE_PROFIT_MARKET", "stopPrice": "103", "origQty": "0.5"},
            {"orderId": "TP2_SMOKE", "type": "TAKE_PROFIT_MARKET", "stopPrice": "106", "origQty": "0.5"},
        ],
    })

    ledger_events = []
    monkeypatch.setattr(run_once, "_append_execution_ledger", lambda *a, **k: ledger_events.append((a, k)))
    execution = run_once.execute_new_position(signal)
    assert execution["status"] == "opened_protected"
    assert [x["leg"] for x in execution["protection"]["tp_orders"]] == ["tp1", "tp2"]
    assert not any(key.startswith("tp3") for key in execution.get("execution_snapshot", {}))
    assert not any("tp3" in json.dumps(event, default=str).casefold() for event in ledger_events)

    tracker.update_active_trades(position_snapshot=[{
        "symbol": "SMOKE-USDT", "positionSide": "LONG", "positionAmt": "1.0", "avgPrice": str(signal["entry"]),
    }])
    saved = json.loads(active_path.read_text(encoding="utf-8"))
    trade = saved["EVT_STAGE2_2TP_SMOKE"]
    assert trade["closed"] is False
    assert [x["leg"] for x in trade["tp_orders"]] == ["tp1", "tp2"]
    assert [x["leg"] for x in trade["tp_levels"]] == ["tp1", "tp2"]
    assert [x["close_fraction"] for x in trade["tp_levels"]] == pytest.approx([0.5, 0.5])

    message = format_signal(execution["executed_signal"])
    assert "TP1:" in message and "TP2:" in message
    assert "TP3" not in message


def test_tracker_reads_historical_three_leg_tp_orders_without_rewriting_them(tmp_path, monkeypatch):
    from event_engine import tracker

    active_path = tmp_path / "active_trades.json"
    historical = {
        "EVT_LEGACY_3TP": {
            "event_id": "EVT_LEGACY_3TP",
            "symbol": "LEGACY-USDT",
            "direction": "LONG",
            "entry_price": 100.0,
            "initial_qty": 1.0,
            "remaining_qty": 1.0,
            "entry_ts": 1767225500000,
            "closed": False,
            "tp_orders": [
                {"leg": "tp1", "order_id": "OLD_TP1", "qty": 0.5},
                {"leg": "tp2", "order_id": "OLD_TP2", "qty": 0.25},
                {"leg": "tp3", "order_id": "OLD_TP3", "qty": 0.25},
            ],
            "tp_levels": [
                {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.5},
                {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.25},
                {"leg": "tp3", "pnl_pct": 9.0, "close_fraction": 0.25},
            ],
            "setup": {"risk_pct": 10.0, "tp_levels": [
                {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.5},
                {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.25},
                {"leg": "tp3", "pnl_pct": 9.0, "close_fraction": 0.25},
            ]},
        }
    }
    active_path.write_text(json.dumps(historical), encoding="utf-8")
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active_path)

    loaded = tracker._load_active_trades_required()
    trade = loaded["EVT_LEGACY_3TP"]
    assert [item["leg"] for item in trade["tp_orders"]] == ["tp1", "tp2", "tp3"]
    assert [item["leg"] for item in trade["tp_levels"]] == ["tp1", "tp2", "tp3"]
    assert [item["leg"] for item in trade["setup"]["tp_levels"]] == ["tp1", "tp2", "tp3"]
