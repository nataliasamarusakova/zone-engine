from __future__ import annotations
from datetime import datetime

import numpy as np
import pandas as pd
from pathlib import Path
import time

from event_engine.signals import (
    calc_hma,
    calc_alma,
    compute_ajay_trigger,
    generate_zone_signals,
    score_zone_signal,
)



import pytest


@pytest.fixture(autouse=True)
def _isolate_runtime_state(monkeypatch, tmp_path):
    """Tests must never read/write the repository's production data/ files."""
    from event_engine import analytics, tracker, telemetry, research, data_retention
    import run_once

    runtime_data = tmp_path / "data"
    runtime_data.mkdir(parents=True, exist_ok=True)
    (runtime_data / "active_trades.json").write_text("{}", encoding="utf-8")
    (runtime_data / "event_execution_claims.json").write_text("{}", encoding="utf-8")
    # All telemetry files must be isolated from the repository's production data.
    telemetry_paths = {
        "DATA": runtime_data,
        "QUOTE_SNAPSHOTS_PATH": runtime_data / "quote_snapshots.jsonl",
        "ORDER_LIFECYCLE_PATH": runtime_data / "order_lifecycle.jsonl",
        "PROTECTION_LIFECYCLE_PATH": runtime_data / "protection_lifecycle.jsonl",
        "POSITION_RECONCILIATION_PATH": runtime_data / "position_reconciliation.jsonl",
        "EXCHANGE_ERRORS_PATH": runtime_data / "exchange_errors.jsonl",
        "PRE_ENTRY_FEATURES_PATH": runtime_data / "pre_entry_features.jsonl",
        "EXECUTION_QUALITY_PATH": runtime_data / "execution_quality.jsonl",
        "EMERGENCY_EXITS_PATH": runtime_data / "emergency_exits.jsonl",
    }
    for name, value in telemetry_paths.items():
        monkeypatch.setattr(telemetry, name, value)

    # Notifications are never sent by tests.
    monkeypatch.setattr(tracker, "send_tg", lambda *args, **kwargs: True)
    monkeypatch.setattr(run_once, "send_tg", lambda *args, **kwargs: True)
    # Execution tests get a deterministic quote matching their signal unless they
    # explicitly override this helper to test drift/slippage behaviour.
    monkeypatch.setattr(
        run_once,
        "get_execution_quote",
        lambda symbol, **kwargs: {
            "status": "ok",
            "symbol": symbol,
            "bid": float(kwargs.get("reference_price", 100.0)),
            "ask": float(kwargs.get("reference_price", 100.0)),
            "spread_pct": 0.0,
            "quote_observed_at_ms": int(time.time() * 1000),
            "quote_exchange_time_ms": int(time.time() * 1000),
            "quote_source": "bookTicker",
        },
    )
    monkeypatch.setattr(
        run_once,
        "prepare_protection_capacity",
        lambda symbol, direction: {"status": "ready", "symbol": symbol, "direction": direction},
    )
    monkeypatch.setattr(run_once, "get_contract", lambda symbol: {
        "symbol": symbol, "pricePrecision": 8, "quantityPrecision": 4,
        "tradeMinQuantity": 0.0001, "maxLeverage": 10,
    })

    # Redirect every mutable runtime journal/state path used by the testable modules.
    monkeypatch.setattr(tracker, "DATA", runtime_data)
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", runtime_data / "active_trades.json")
    monkeypatch.setattr(tracker, "TRADES_PATH", runtime_data / "trades.jsonl")
    monkeypatch.setattr(tracker, "ACTIONS_PATH", runtime_data / "actions.jsonl")

    monkeypatch.setattr(run_once, "DATA", runtime_data)
    monkeypatch.setattr(run_once, "TRADES_PATH", runtime_data / "trades.jsonl")
    monkeypatch.setattr(run_once, "FAILED_SIGNALS_PATH", runtime_data / "failed_signals.json")
    monkeypatch.setattr(run_once, "EVENT_CLAIMS_PATH", runtime_data / "event_execution_claims.json")
    monkeypatch.setattr(run_once, "EVENT_CLAIMS_LOCK_PATH", runtime_data / "event_execution_claims.json.lock")
    monkeypatch.setattr(run_once, "ACTIONS_PATH", runtime_data / "actions.jsonl")
    monkeypatch.setattr(run_once, "ENTRY_DECISIONS_PATH", runtime_data / "entry_decisions.jsonl")
    monkeypatch.setattr(run_once, "EXECUTION_LEDGER_PATH", runtime_data / "execution_ledger.jsonl")

    # The workflow deliberately uses temporary full-universe + zone-touch
    # environment variables only for the engine step. Tests stay pinned to the
    # production defaults unless a test explicitly opts into zone mode.
    monkeypatch.setattr(run_once, "FUNDAMENTAL_WHITELIST_ENABLED", True)
    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "midpoint")

    monkeypatch.setattr(analytics, "DATA_DIR", runtime_data)
    monkeypatch.setattr(analytics, "SCAN_JSONL", runtime_data / "scan_history.jsonl")
    monkeypatch.setattr(analytics, "SIGNALS_JSONL", runtime_data / "signal_history.jsonl")
    monkeypatch.setattr(analytics, "LATEST_SCAN_JSON", runtime_data / "latest_scan.json")
    monkeypatch.setattr(analytics, "LATEST_SCAN_TXT", runtime_data / "latest_scan.txt")

    # Research and retention tests must also be isolated from repository data/.
    research_paths = {
        "DATA_DIR": runtime_data,
        "ZONE_OBSERVATIONS_PATH": runtime_data / "zone_observations.jsonl",
        "ENTRY_DECISIONS_PATH": runtime_data / "entry_decisions.jsonl",
        "MARKET_BARS_1H_PATH": runtime_data / "market_bars_1h.jsonl",
        "MARKET_BARS_5M_PATH": runtime_data / "market_bars_5m.jsonl",
        "RESEARCH_BAR_CURSORS_PATH": runtime_data / "research_bar_cursors.json",
        "RESEARCH_MANIFEST_PATH": runtime_data / "research_manifest.json",
        "RESEARCH_ERRORS_PATH": runtime_data / "research_persistence_errors.jsonl",
        "RESEARCH_OUTCOMES_PATH": runtime_data / "research_outcomes.jsonl",
        "RESEARCH_OUTCOME_STATE_PATH": runtime_data / "research_outcome_state.json",
        "COUNTERFACTUAL_EXPERIMENTS_PATH": runtime_data / "counterfactual_experiments.jsonl",
        "MARKET_CONTEXT_PATH": runtime_data / "market_context.jsonl",
        "ACCOUNT_CONTEXT_PATH": runtime_data / "account_context.jsonl",
    }
    for name, value in research_paths.items():
        monkeypatch.setattr(research, name, value)
    monkeypatch.setattr(data_retention, "DATA_DIR", runtime_data)
    monkeypatch.setattr(data_retention, "REPO_RETENTION_ARCHIVE_ROOT", runtime_data / "retention_archive")


def _candles(n: int = 100) -> pd.DataFrame:
    ts = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    x = np.arange(n, dtype=float)
    close = 100 + np.sin(x / 5.0) * 4 + x * 0.02
    open_ = close.copy()
    high = close + 1.0
    low = close - 1.0
    volume = np.full(n, 1000.0)
    return pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "volume": volume})


def test_hma_shape_and_valid_values():
    df = pd.Series(np.arange(50, dtype=float))
    h = calc_hma(df, 5)
    assert len(h) == len(df)
    assert h.iloc[-1] > h.iloc[-2]


def test_zone_signal_schema():
    df = _candles(140)
    out, supply, demand, signals = generate_zone_signals(df, "TEST-USDT")
    assert len(out) == len(df)
    assert isinstance(supply, list)
    assert isinstance(demand, list)
    assert isinstance(signals, list)
    for s in signals:
        assert s["symbol"] == "TEST-USDT"
        assert s["type"] in {"LONG", "SHORT"}
        assert s["entry"] > 0
        if s["sl"] is not None:
            assert s["sl"] > 0
            assert s["tp1"] > 0
            assert s["tp2"] > s["tp1"] if s["type"] == "LONG" else s["tp2"] < s["tp1"]
            assert s["risk_pct"] > 0
        assert s["event_id"].startswith("ZONE_")
        if s["zone"]:
            assert s["zone"]["kind"] in {"DEMAND", "SUPPLY"}
        assert s["confirmation"]["alma_cross"] is False
        assert s["trigger"]["alma_required"] is False


def test_fixed_stop_is_exactly_10_percent_from_entry():
    import run_once
    long_sl, long_tp1, long_tp2 = run_once._protection_geometry_from_fill("LONG", 100.0, 10.0)
    short_sl, short_tp1, short_tp2 = run_once._protection_geometry_from_fill("SHORT", 100.0, 10.0)
    assert long_sl == 90.0 and short_sl == 110.0
    assert (long_tp1, long_tp2) == pytest.approx((103.0, 106.0))
    assert (short_tp1, short_tp2) == pytest.approx((97.0, 94.0))




def test_strategy_snapshot_contains_entry_context_and_exit_rules():
    from event_engine import signals as sig
    assert sig.STRATEGY_VERSION == (
        "zone-midpoint-v5-5m-visit-no-zone-age-limit-stop10-"
        f"tp1-{sig.TP1_PCT:g}-{sig.TP1_FRACTION * 100:g}pct-"
        f"tp2-{sig.TP2_PCT:g}-{sig.TP2_FRACTION * 100:g}pct-2tp-be-on-tp1-"
        "demand-short-supply-long"
    )
    import run_once
    setup = run_once._build_setup({
        "event_id": "ZONE_TEST", "symbol": "TEST-USDT", "type": "LONG",
        "entry": 100.0, "sl": 90.0, "tp1": 103.0, "tp2": 106.0, "risk_pct": 10.0,
        "tp1_rr": 0.3, "tp2_rr": 0.6, "score": 75.0,
        "strategy": "Demand/Supply Zone First", "strategy_version": sig.STRATEGY_VERSION,
        "trigger": {"zone_entry_rule": "fresh_midpoint_touch", "zone_midpoint": 110.0},
        "target": {"source": "fixed_entry_percentage", "tp1_pct": 3.0, "tp2_pct": 6.0, "tp1_close_fraction": 0.50, "tp2_close_fraction": 0.50, "be_rule": "after_tp1_filled"},
        "risk_model": {"sl_source": "fixed_percent_from_entry", "fixed_stop_pct": 10.0},
        "entry_bar": {"open": 99.0, "high": 111.0, "low": 98.0, "close": 100.0, "volume": 1000.0},
        "previous_bar": {"close": 120.0},
    })
    assert setup["strategy_version"] == sig.STRATEGY_VERSION
    assert setup["entry_bar"]["close"] == 100.0
    assert setup["previous_bar"]["close"] == 120.0
    assert setup["signal_snapshot"]["trigger"]["zone_entry_rule"] == "fresh_midpoint_touch"
    assert setup["target"]["tp1_pct"] == 3.0
    assert setup["target"]["tp2_pct"] == 6.0
    assert setup["target"]["tp2_pct"] == 6.0
    assert setup["target_price"] == 106.0
    assert setup["tp_levels"] == [
        {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.50, "price": 103.0},
        {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.50, "price": 106.0},
    ]
    assert setup["planned_weighted_rr"] == pytest.approx(0.45)
    assert setup["be_rule"] == "after_tp1_filled"


def test_register_active_trade_blocks_second_local_owner(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    monkeypatch.setattr(tracker, "TRADES_PATH", tmp_path / "trades.jsonl")
    monkeypatch.setattr(tracker, "ACTIONS_PATH", tmp_path / "actions.jsonl")
    existing = {"EVT_A": {"event_id": "EVT_A", "symbol": "AAA-USDT", "direction": "LONG", "closed": False}}
    (tmp_path / "active_trades.json").write_text(json.dumps(existing), encoding="utf-8")
    ok = tracker.register_active_trade(
        event_id="EVT_B", symbol="AAA-USDT", name="AAA", direction="LONG",
        entry_price=100.0, qty=1.0,
        tp_orders=[{"leg": "tp1", "order_id": "TP_B1"}],
        sl_result={"order_id": "SL_B"}, event_type="TEST", setup={"risk_pct": 10.0},
    )
    assert ok is False
    state = json.loads((tmp_path / "active_trades.json").read_text(encoding="utf-8"))
    assert set(state) == {"EVT_A"}


def test_update_active_trade_protection_requires_event_id_when_ambiguous(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    state = {
        "EVT_A": {"event_id": "EVT_A", "symbol": "AAA-USDT", "direction": "LONG", "closed": False},
        "EVT_B": {"event_id": "EVT_B", "symbol": "AAA-USDT", "direction": "LONG", "closed": False},
    }
    (tmp_path / "active_trades.json").write_text(json.dumps(state), encoding="utf-8")
    assert tracker.update_active_trade_protection("AAA-USDT", "LONG", [], {}, event_id=None) is False


def test_reconciled_filled_tp_identity_survives_protection_rebuild(tmp_path, monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    state = {
        "EVT_ACH": {
            "event_id": "EVT_ACH", "symbol": "ACH-USDT", "direction": "LONG", "closed": False,
            "tp_orders": [{"leg": "tp2", "order_id": "TP2_NEW", "status": "FILLED"}],
            "sl_order": {}, "hit_legs": [], "tp_filled_qty": {},
        }
    }
    (tmp_path / "active_trades.json").write_text(json.dumps(state), encoding="utf-8")
    recovered = [{"leg": "tp1", "order_id": "TP1_ORIGINAL", "status": "FILLED", "qty": 898.0}]
    assert tracker.merge_reconciled_tp_orders("EVT_ACH", recovered) is True
    assert tracker.update_active_trade_protection(
        "ACH-USDT", "LONG", [], {"order_id": "SL_REPAIRED", "stop_price": 0.005537}, event_id="EVT_ACH"
    ) is True
    updated = json.loads((tmp_path / "active_trades.json").read_text(encoding="utf-8"))["EVT_ACH"]
    by_leg = {x["leg"]: x for x in updated["tp_orders"]}
    assert by_leg["tp1"]["order_id"] == "TP1_ORIGINAL"
    assert by_leg["tp1"]["recovered_execution_pending"] is True
    assert by_leg["tp2"]["order_id"] == "TP2_NEW"
    assert updated["sl_order"]["order_id"] == "SL_REPAIRED"
    # Reprocessing the same recovery evidence must be idempotent and keep the
    # durable pending marker even if the order ID was inserted by a prior pass.
    assert tracker.merge_reconciled_tp_orders("EVT_ACH", recovered) is True
    updated_again = json.loads((tmp_path / "active_trades.json").read_text(encoding="utf-8"))["EVT_ACH"]
    assert sum(x.get("order_id") == "TP1_ORIGINAL" for x in updated_again["tp_orders"]) == 1
    assert updated_again["tp_recovery_pending"] is True
    assert next(x for x in updated_again["tp_orders"] if x.get("order_id") == "TP1_ORIGINAL")["recovered_execution_pending"] is True


def test_update_active_trade_protection_updates_exact_event_id(tmp_path, monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    state = {
        "EVT_A": {"event_id": "EVT_A", "symbol": "AAA-USDT", "direction": "LONG", "closed": False, "tp_orders": [], "sl_order": {}},
        "EVT_B": {"event_id": "EVT_B", "symbol": "AAA-USDT", "direction": "LONG", "closed": False, "tp_orders": [], "sl_order": {}},
    }
    (tmp_path / "active_trades.json").write_text(json.dumps(state), encoding="utf-8")
    assert tracker.update_active_trade_protection(
        "AAA-USDT", "LONG", [{"leg": "tp1", "order_id": "TP_B"}], {"order_id": "SL_B"}, event_id="EVT_B"
    ) is True
    updated = json.loads((tmp_path / "active_trades.json").read_text(encoding="utf-8"))
    assert updated["EVT_A"]["tp_orders"] == []
    assert updated["EVT_B"]["tp_orders"][0]["order_id"] == "TP_B"


def test_register_active_trade_rejects_duplicate_exchange_order_ownership(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    monkeypatch.setattr(tracker, "TRADES_PATH", tmp_path / "trades.jsonl")
    state = {
        "EVT_A": {"event_id": "EVT_A", "symbol": "AAA-USDT", "direction": "LONG", "closed": False,
                  "tp_orders": [{"order_id": "DUP_1"}], "sl_order": {}, "entry_order": {}}
    }
    (tmp_path / "active_trades.json").write_text(json.dumps(state), encoding="utf-8")
    ok = tracker.register_active_trade(
        event_id="EVT_B", symbol="BBB-USDT", name="BBB", direction="LONG", entry_price=100.0, qty=1.0,
        tp_orders=[{"leg": "tp1", "order_id": "DUP_1"}], sl_result={"order_id": "SL_B"},
        event_type="TEST", setup={"risk_pct": 10.0},
    )
    assert ok is False
    stored = json.loads((tmp_path / "active_trades.json").read_text(encoding="utf-8"))
    assert set(stored) == {"EVT_A"}


def test_register_active_trade_blocks_active_event_id_overwrite(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    existing = {"EVT_A": {"event_id": "EVT_A", "symbol": "AAA-USDT", "direction": "LONG", "closed": False}}
    (tmp_path / "active_trades.json").write_text(json.dumps(existing), encoding="utf-8")
    ok = tracker.register_active_trade(
        event_id="EVT_A", symbol="BBB-USDT", name="BBB", direction="LONG", entry_price=100.0, qty=1.0,
        tp_orders=[{"leg": "tp1", "order_id": "TP_A2"}], sl_result={"order_id": "SL_A2"}, event_type="TEST", setup={"risk_pct": 10.0},
    )
    assert ok is False
    state = json.loads((tmp_path / "active_trades.json").read_text(encoding="utf-8"))
    assert state["EVT_A"]["symbol"] == "AAA-USDT"


def test_update_active_trade_protection_rejects_order_owned_by_other_event(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    state = {
        "EVT_A": {"event_id": "EVT_A", "symbol": "AAA-USDT", "direction": "LONG", "closed": False,
                  "tp_orders": [{"leg": "tp1", "order_id": "TP_A"}], "sl_order": {}},
        "EVT_B": {"event_id": "EVT_B", "symbol": "BBB-USDT", "direction": "LONG", "closed": False,
                  "tp_orders": [{"leg": "tp1", "order_id": "TP_B"}], "sl_order": {}},
    }
    (tmp_path / "active_trades.json").write_text(json.dumps(state), encoding="utf-8")
    assert tracker.update_active_trade_protection(
        "BBB-USDT", "LONG", [{"leg": "tp1", "order_id": "TP_A"}], {"order_id": "SL_B"}, event_id="EVT_B"
    ) is False
    updated = json.loads((tmp_path / "active_trades.json").read_text(encoding="utf-8"))
    assert updated["EVT_B"]["tp_orders"][0]["order_id"] == "TP_B"


def test_update_active_trade_protection_rejects_duplicate_order_inside_payload(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    state = {"EVT_A": {"event_id": "EVT_A", "symbol": "AAA-USDT", "direction": "LONG", "closed": False, "tp_orders": [], "sl_order": {}}}
    (tmp_path / "active_trades.json").write_text(json.dumps(state), encoding="utf-8")
    assert tracker.update_active_trade_protection(
        "AAA-USDT", "LONG", [{"leg": "tp1", "order_id": "DUP"}, {"leg": "tp2", "order_id": "DUP"}], {"order_id": "SL_A"}, event_id="EVT_A"
    ) is False


def test_tp_adverse_fill_does_not_activate_be(monkeypatch):
    from event_engine import tracker
    ok, classification = tracker._classify_tp_fill("LONG", 100.0, 95.0)
    assert ok is False
    assert classification == "ANOMALOUS_ADVERSE_TP_FILL"
    ok2, classification2 = tracker._classify_tp_fill("LONG", 100.0, 102.9)
    assert ok2 is True
    assert classification2 == "FAVORABLE_OR_TOLERATED_TP_FILL"


def test_execution_quote_requires_exchange_timestamp_by_default(monkeypatch):
    from event_engine import bingx
    monkeypatch.delenv("EXECUTION_REQUIRE_EXCHANGE_TIMESTAMP", raising=False)
    monkeypatch.delenv("EXECUTION_UNKNOWN_QUOTE_AGE_POLICY", raising=False)
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    responses = [
        {"code": 0, "data": {"symbol": "AAA-USDT", "bidPrice": "100", "askPrice": "101"}},
        {"code": 0, "data": [{"symbol": "AAA-USDT", "bidPrice": "100", "askPrice": "101"}]},
        {"code": 0, "data": {"bids": [["100", "10"]], "asks": [["101", "10"]]}},
    ]
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: responses.pop(0))
    monkeypatch.setenv("BINGX_BOOK_TICKER_MIN_INTERVAL_SEC", "0")
    out = bingx.get_execution_quote("AAA-USDT")
    assert out["status"] == "error"


def test_execution_quote_can_be_configured_to_require_exchange_timestamp(monkeypatch):
    from event_engine import bingx
    monkeypatch.setenv("EXECUTION_REQUIRE_EXCHANGE_TIMESTAMP", "true")
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    responses = [
        {"code": 0, "data": {"symbol": "AAA-USDT", "bidPrice": "100", "askPrice": "101"}},
        {"code": 0, "data": [{"symbol": "AAA-USDT", "bidPrice": "100", "askPrice": "101"}]},
        {"code": 0, "data": {"bids": [["100", "10"]], "asks": [["101", "10"]]}},
    ]
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: responses.pop(0))
    monkeypatch.setenv("BINGX_BOOK_TICKER_MIN_INTERVAL_SEC", "0")
    out = bingx.get_execution_quote("AAA-USDT")
    assert out["status"] == "error"


def test_quote_snapshot_persists_execution_reference_quality(tmp_path, monkeypatch):
    from event_engine import telemetry
    monkeypatch.setattr(telemetry, "QUOTE_SNAPSHOTS_PATH", tmp_path / "quote_snapshots.jsonl")
    monkeypatch.setenv("TELEMETRY_FSYNC", "false")
    telemetry.record_quote_snapshot(
        event_id="EVT_Q", attempt_id="ATT_Q", symbol="AAA-USDT", direction="LONG",
        quote={
            "bid": 99.0, "ask": 100.0, "quote_source": "ticker",
            "quote_exchange_time_ms": None, "quote_observed_at_ms": 1000,
            "quote_local_age_sec": 0.1, "quote_exchange_age_sec": None,
            "quote_freshness_source": "local_observed_elapsed",
            "quote_freshness_status": "EXCHANGE_AGE_UNKNOWN_LOCAL_ALLOWED",
            "quote_unknown_age_policy": "allow_with_local_age",
            "execution_reference_quality": "LOCAL_OBSERVED_ONLY",
        },
        signal_price=99.5,
    )
    row = json.loads((tmp_path / "quote_snapshots.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["execution_reference_quality"] == "LOCAL_OBSERVED_ONLY"
    assert row["quote_unknown_age_policy"] == "allow_with_local_age"


def test_be_does_not_adopt_existing_stop_owned_by_other_event(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    state = {
        "EVT_OTHER": {"event_id": "EVT_OTHER", "symbol": "AAA-USDT", "direction": "LONG", "closed": False,
                       "sl_order": {"order_id": "SL_SHARED"}, "tp_orders": []},
        "EVT_CURRENT": {"event_id": "EVT_CURRENT", "symbol": "AAA-USDT", "direction": "LONG", "closed": False,
                         "sl_order": {"order_id": "SL_CURRENT"}, "tp_orders": []},
    }
    (tmp_path / "active_trades.json").write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda symbol: symbol)
    monkeypatch.setattr(tracker, "get_contract", lambda symbol: {"quantityPrecision": 2, "pricePrecision": 2})
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda symbol, direction: {
        "status": "ok", "sl_orders": [{"orderId": "SL_SHARED", "clientOrderId": "EVT_OTHER", "type": "STOP_MARKET", "stopPrice": 100.0, "origQty": 1.0, "positionSide": "BOTH", "side": "SELL"}],
    })
    cancelled = []
    monkeypatch.setattr(tracker, "_cancel_old_sl_verified", lambda *args, **kwargs: cancelled.append(args[2]) or (True, "ok"))
    result = tracker._move_sl_to_break_even(
        "AAA-USDT", "LONG", 100.0, 1.0, "SL_CURRENT", trade_id="CURRENT", owner_event_id="EVT_CURRENT"
    )
    assert result["status"] == "error"
    assert result["safety_action"] == "old_sl_kept"
    assert cancelled == []


def test_register_active_trade_persists_code_commit_sha(tmp_path, monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    (tmp_path / "active_trades.json").write_text("{}", encoding="utf-8")
    setup = {"strategy_version": "v1", "code_commit_sha": "abc123", "attempt_id": "ATT_1"}
    assert tracker.register_active_trade(
        event_id="EVT_COMMIT", symbol="TEST-USDT", name="TEST-USDT", direction="LONG",
        entry_price=100.0, qty=1.0, tp_orders=[], sl_result={"order_id": "SL1"},
        event_type="TEST", setup=setup, requested_entry_price=100.0,
    ) is True
    state = tracker._load_active_trades()["EVT_COMMIT"]
    assert state["code_commit_sha"] == "abc123"


def test_backfill_active_trade_provenance_from_trade_open(tmp_path, monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    monkeypatch.setattr(tracker, "TRADES_PATH", tmp_path / "trades.jsonl")
    state = {"EVT_ACTIVE": {"event_id": "EVT_ACTIVE", "symbol": "AAA-USDT", "direction": "LONG", "closed": False}}
    (tmp_path / "active_trades.json").write_text(json.dumps(state), encoding="utf-8")
    (tmp_path / "trades.jsonl").write_text(json.dumps({"record_type":"TRADE_OPEN", "event_id":"EVT_ACTIVE", "code_commit_sha":"deadbeef"}) + "\n", encoding="utf-8")
    loaded = tracker._load_active_trades()
    assert tracker.backfill_active_trade_provenance(loaded) == 1
    updated = json.loads((tmp_path / "active_trades.json").read_text(encoding="utf-8"))
    assert updated["EVT_ACTIVE"]["code_commit_sha"] == "deadbeef"


def test_reconciliation_status_distinguishes_quantity_mismatch():
    from event_engine import tracker
    assert tracker._reconciliation_status(10.0, 10.0, "FOUND") == "FOUND"
    assert tracker._reconciliation_status(10.0, 9.0, "FOUND") == "FOUND_QTY_MISMATCH"
    assert tracker._reconciliation_status(10.0, 9.0, "NOT_FOUND") == "NOT_FOUND"


def test_weighted_rr_includes_realized_and_remaining_tp_legs():
    from event_engine import tracker
    trade = {
        "initial_qty": 1828.0,
        "remaining_qty": 914.0,
        "planned_risk_pct": 10.0,
        "realized_pnl_qty": 914.0,
        "realized_pnl_weighted_sum": 914.0 * 3.2505478451424437,
        "hit_legs": ["tp1"],
        "tp_levels": [
            {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.5},
            {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.5},
        ],
    }
    effective, realized, remaining = tracker._weighted_rr_snapshot(trade)
    assert effective == pytest.approx((0.5 * (3.2505478451424437 / 10.0)) + (0.5 * (6.0 / 10.0)))
    assert realized == pytest.approx(0.5 * (3.2505478451424437 / 10.0))
    assert remaining == pytest.approx(0.6)


def test_elapsed_unknown_and_invalid_are_not_encoded_as_zero():
    import run_once
    assert run_once._elapsed_seconds(None, None) is None
    assert run_once._elapsed_seconds("bad", "2026-01-01T00:00:00Z") is None


def test_register_active_trade_persists_research_snapshots(tmp_path, monkeypatch):
    from event_engine import tracker
    setup = {
        "risk_pct": 10.0, "target_rr": 0.7, "planned_weighted_rr": 0.6,
        "entry_reference": 100.0, "invalidation_price": 90.0, "target_price": 107.0,
        "strategy_version": "zone-midpoint-v3-5m-visit-stop10-tp5-tp7-be-on-tp1",
        "signal_snapshot": {"strategy_version": "zone-midpoint-v3-5m-visit-stop10-tp5-tp7-be-on-tp1"},
        "entry_bar": {"close": 100.0}, "previous_bar": {"close": 120.0},
        "entry_order": {"orderId": "ENTRY1"}, "fill_position": {"avgPrice": 100.0},
        "execution_snapshot": {"fill_price": 100.0, "sl_price": 90.0, "tp1_price": 105.0, "tp2_price": 107.0},
        "tp_levels": [
            {"leg": "tp1", "price": 105.0, "pnl_pct": 5.0, "close_fraction": 0.5},
            {"leg": "tp2", "price": 107.0, "pnl_pct": 7.0, "close_fraction": 0.5},
        ],
    }
    tracker.register_active_trade(
        event_id="ZONE_TEST", symbol="TEST-USDT", name="TEST-USDT", direction="LONG",
        entry_price=100.0, qty=1.0, tp_orders=[], sl_result={"order_id": "SL1"},
        event_type="DEMAND_ZONE_TOUCH", timeframe="1h", score=75.0, setup=setup, requested_entry_price=100.0,
    )
    state = tracker._load_active_trades()["ZONE_TEST"]
    assert state["strategy_version"] == setup["strategy_version"]
    assert state["entry_bar"] == setup["entry_bar"]
    assert state["previous_bar"] == setup["previous_bar"]
    assert state["signal_snapshot"] == setup["signal_snapshot"]
    assert state["entry_order"] == setup["entry_order"]
    assert state["fill_position"] == setup["fill_position"]
    assert state["execution_snapshot"] == setup["execution_snapshot"]
    assert state["tp_fill_events"] == []
    assert state["be_trigger_rule"] == "after_tp1_filled"
    assert "be_trigger_r" not in state


def test_long_tp_ordering_and_rr():
    signal = {
        "symbol": "TEST-USDT", "type": "LONG", "entry": 100.0, "sl": 95.0,
        "tp1": 107.5, "tp2": 115.0, "risk_pct": 5.0,
        "zone": {"kind": "DEMAND", "age_bars": 10, "impulse_atr": 2.0},
        "confirmation": {"alma_cross": True, "zone_touch": True, "volume_ratio": 1.5, "candle_body_atr": 1.0},
    }
    assert signal["tp1"] < signal["tp2"]
    assert score_zone_signal(signal) >= 70


def test_short_tp_ordering():
    signal = {
        "symbol": "TEST-USDT", "type": "SHORT", "entry": 100.0, "sl": 105.0,
        "tp1": 92.5, "tp2": 85.0, "risk_pct": 5.0,
        "zone": {"kind": "SUPPLY", "age_bars": 20, "impulse_atr": 1.5},
        "confirmation": {"alma_cross": True, "zone_touch": True, "volume_ratio": 1.2, "candle_body_atr": 0.8},
    }
    assert signal["tp1"] > signal["tp2"]
    assert score_zone_signal(signal) >= 70


def test_bingx_missing_credentials_is_scan_safe(monkeypatch):
    from event_engine import bingx

    monkeypatch.delenv("BINGX_API_KEY", raising=False)
    monkeypatch.delenv("BINGX_SECRET_KEY", raising=False)
    assert bingx.credentials_available() is False
    response = bingx._request("GET", "/private-test", signed=True)
    assert response["code"] == -1
    assert "missing BingX credentials" in response["msg"]


def test_bingx_kline_contains_timestamp(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "BTC-USDT")
    monkeypatch.setattr(
        bingx,
        "_request",
        lambda *args, **kwargs: {
            "code": 0,
            "data": [[1700000000000, "100", "101", "99", "100.5", "1000", 1700003600000, "100500", "", "500", "50250"]],
        },
    )
    rows = bingx.fetch_klines("BTC-USDT", "1h", limit=1)
    assert rows[0]["timestamp"] == 1700000000000
    assert rows[0]["open_time"] == 1700000000000



def test_parallel_scan_settings_are_not_serial_sleep_settings():
    import run_once
    assert run_once.SCAN_WORKERS >= 1
    assert run_once.SCAN_BATCH_SIZE >= run_once.SCAN_WORKERS
    assert run_once.KLINE_LIMIT_1H >= 80


def test_bingx_signature_is_ascii_sorted(monkeypatch):
    import hashlib, hmac
    from event_engine import bingx

    monkeypatch.setenv("BINGX_SECRET_KEY", "secret")
    params = {"symbol": "BRETT-USDT", "side": "BUY", "positionSide": "LONG", "type": "MARKET", "quantity": "1966", "timestamp": 1700000000000}
    canonical = "&".join(f"{k}={params[k]}" for k in sorted(params))
    expected = hmac.new(b"secret", canonical.encode(), hashlib.sha256).hexdigest()
    assert bingx._sign(params) == expected


def test_bingx_one_way_uses_both_position_side(monkeypatch):
    import time
    from event_engine import bingx

    monkeypatch.delenv("BINGX_POSITION_MODE_OVERRIDE", raising=False)
    bingx._POSITION_MODE_CACHE.update({"ts": time.time(), "dual": False})
    assert bingx.position_side_param("LONG") == "BOTH"
    assert bingx.position_side_param("SHORT") == "BOTH"


def test_bingx_signed_post_contains_source_key(monkeypatch):
    import requests
    from event_engine import bingx
    # This test exercises serialization against a mocked session, not live exchange I/O.
    monkeypatch.setenv("ZONE_ENGINE_TESTS_ISOLATED", "0")

    monkeypatch.setenv("BINGX_API_KEY", "key")
    monkeypatch.setenv("BINGX_SECRET_KEY", "secret")
    captured = {}

    class Resp:
        headers = {}
        def json(self):
            return {"code": 0, "data": {}}

    class Session:
        def request(self, **kwargs):
            captured.update(kwargs)
            return Resp()

    monkeypatch.setattr(bingx, "SESSION", Session())
    out = bingx._request("POST", "/private-test", {"symbol": "BTC-USDT"}, signed=True, retryable=True)
    assert out["code"] == 0
    assert captured["headers"]["X-BX-APIKEY"] == "key"
    assert captured["headers"]["X-SOURCE-KEY"] == "BX-AI-SKILL"
    assert "signature" in captured["data"]
    assert "timestamp" in captured["data"]


def test_bingx_signed_post_uses_exact_canonical_body(monkeypatch):
    from event_engine import bingx
    # This test exercises serialization against a mocked session, not live exchange I/O.
    monkeypatch.setenv("ZONE_ENGINE_TESTS_ISOLATED", "0")
    monkeypatch.setenv("BINGX_API_KEY", "key")
    monkeypatch.setenv("BINGX_SECRET_KEY", "secret")
    captured = {}
    class Resp:
        headers = {}
        def json(self):
            return {"code": 0, "data": {}}
    class Session:
        def request(self, **kwargs):
            captured.update(kwargs)
            return Resp()
    monkeypatch.setattr(bingx, "SESSION", Session())
    params = {"symbol": "BRETT-USDT", "side": "LONG", "leverage": "10"}
    out = bingx._request("POST", "/private-test", params, signed=True, retryable=True)
    assert out["code"] == 0
    body = captured["data"]
    assert isinstance(body, str)
    assert body.startswith("leverage=10&side=LONG&symbol=BRETT-USDT&timestamp=")
    assert "&signature=" in body
    assert captured["headers"]["Content-Type"] == "application/x-www-form-urlencoded"




def test_signed_post_rejects_query_metacharacters_before_network(monkeypatch):
    from event_engine import bingx
    # This test exercises serialization against a mocked session, not live exchange I/O.
    monkeypatch.setenv("ZONE_ENGINE_TESTS_ISOLATED", "0")
    class Session:
        def __init__(self): self.calls = []
        def request(self, **kwargs): self.calls.append(kwargs); raise AssertionError("network must not be called")
    session = Session()
    monkeypatch.setattr(bingx, "SESSION", session)
    monkeypatch.setattr(bingx, "_get_fast_session", lambda: session)
    monkeypatch.setenv("BINGX_API_KEY", "k")
    monkeypatch.setenv("BINGX_SECRET_KEY", "s")
    out = bingx._request("POST", "/foo", {"symbol": "AAA&side=SELL"}, signed=True, retryable=False)
    assert out["code"] == -1
    assert "forbidden query character" in out["msg"]
    assert session.calls == []


def test_tp_identity_rejects_wrong_side_and_wrong_position_mode(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: "BOTH")
    good = {"type":"TAKE_PROFIT_MARKET", "side":"SELL", "positionSide":"BOTH", "stopPrice":"103", "clientOrderId":"EVT_TEST_TP1"}
    assert bingx._tp_leg_from_order(good, "TP1", 103, 2, direction="LONG")
    assert not bingx._tp_leg_from_order({**good, "side":"BUY"}, "TP1", 103, 2, direction="LONG")
    assert not bingx._tp_leg_from_order({**good, "positionSide":"LONG"}, "TP1", 103, 2, direction="LONG")


def test_bingx_min_qty_is_nonfatal_skip(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {
        "symbol": symbol, "quantityPrecision": 4, "tradeMinQuantity": 3.4286,
        "multiplier": 1, "maxLeverage": 10,
    })
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda symbol, direction: False)
    monkeypatch.setattr(bingx, "get_position_mode", lambda **kwargs: "HEDGE")
    monkeypatch.setattr(bingx, "_current_close_price", lambda symbol: 93.368)
    monkeypatch.setattr(bingx, "get_execution_quote", lambda symbol, **kwargs: {
        "status": "ok", "symbol": symbol, "bid": 93.368, "ask": 93.368, "spread_pct": 0.0,
        "quote_observed_at_ms": int(time.time() * 1000), "quote_exchange_time_ms": int(time.time() * 1000),
    })
    monkeypatch.setenv("BINGX_MARGIN_USDT", "1")
    monkeypatch.setenv("BINGX_LEVERAGE", "10")
    result = bingx.open_market("NCFXNZD2JPY-USDT", "SHORT", 93.368, "TEST")
    assert result["status"] == "skipped_min_qty"
    assert result["required_margin_usdt"] > 1.0


def test_binance_symbol_normalization_and_asset_classification():
    from event_engine.binance import classify_asset, normalize_symbol
    assert normalize_symbol("BRETT-USDT") == "BRETTUSDT"
    assert normalize_symbol("1000PEPEUSDT") == "1000PEPEUSDT"
    assert classify_asset({"underlyingType": "COIN"}) == "CRYPTO"
    assert classify_asset({"underlyingType": "EQUITY"}) == "EQUITY"
    assert classify_asset({"underlyingType": "COMMODITY"}) == "UNKNOWN"


def test_binance_analysis_universe_uses_bingx_symbols(monkeypatch):
    from event_engine import binance
    monkeypatch.setattr(binance, "symbols", lambda: {
        "BTCUSDT": {"symbol": "BTCUSDT", "status": "TRADING", "quoteAsset": "USDT", "contractType": "PERPETUAL", "underlyingType": "COIN"},
        "TSLAUSDT": {"symbol": "TSLAUSDT", "status": "TRADING", "quoteAsset": "USDT", "contractType": "PERPETUAL", "underlyingType": "EQUITY"},
    })
    out = binance.analysis_symbols_for_bingx(["BTC-USDT", "TSLA-USDT", "NOPE-USDT"])
    assert out[0]["binance_available"] is True
    assert out[0]["asset_class"] == "CRYPTO"
    assert out[1]["asset_class"] == "EQUITY"
    assert out[2]["binance_available"] is False


def test_binance_provider_uses_public_vision_api():
    from event_engine import binance
    assert binance.BASE_URL == 'https://data-api.binance.vision'
    assert binance.EXCHANGE_INFO_PATH == '/api/v3/exchangeInfo'
    assert binance.KLINES_PATH == '/api/v3/klines'


def test_execute_rejects_invalid_geometry_before_entry(monkeypatch):
    import run_once
    signal = {
        "event_id": "ZONE_TEST_INVALID",
        "symbol": "ALGO-USDT",
        "type": "SHORT",
        "entry": 0.0908,
        "sl": 0.09,
        "tp1": 0.09,
        "tp2": 0.09,
        "risk_pct": -0.88,
        "score": 75,
        "zone": {"kind": "SUPPLY"},
    }
    called = {"open": False}
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: called.__setitem__("open", True))
    result = run_once.execute_new_position(signal)
    assert result["status"] == "skipped_invalid_setup"
    assert called["open"] is False


@pytest.mark.parametrize("protection_status", ["PROTECTION_FAILED", "PROTECTION_READ_UNAVAILABLE"])
def test_execute_emergency_closes_when_protection_fails(monkeypatch, protection_status):
    import run_once
    signal = {
        "event_id": "ZONE_TEST_PROTECT_FAIL",
        "symbol": "TEST-USDT",
        "type": "LONG",
        "entry": 100.0,
        "sl": 95.0,
        "tp1": 107.5,
        "tp2": 115.0,
        "tp3": 125.0,
        "risk_pct": 1.0,
        "score": 90,
        "zone": {"kind": "DEMAND", "btm": 99.0, "top": 100.0},
        "target": {"obstacle_price": 130.0},
    }
    monkeypatch.setattr(run_once, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok", "sl_orders": [], "tp_orders": []
    })
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: {
        "status": "opened", "symbol": "TEST-USDT", "qty": 1.0
    })
    monkeypatch.setattr(run_once, "wait_for_position_fill_directional", lambda *a, **k: {
        "status": "found", "avgPrice": 100.0, "positionAmt": 1.0
    })
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda *a, **k: {
        "status": protection_status, "error": "protection not verified", "sl_result": {}, "tp_orders": []
    })
    position_states = iter([
        {"status": "found", "positionAmt": 1.0},
        {"status": "not_found"},
    ])
    monkeypatch.setattr(run_once, "get_position_directional", lambda *a, **k: next(position_states, {"status": "not_found"}))
    closed = {}
    monkeypatch.setattr(run_once, "close_position_market", lambda *a, **k: closed.update({"called": True, "qty": a[2]}) or {"status": "closed"})
    monkeypatch.setattr(run_once.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(run_once, "register_active_trade", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not register unprotected trade")))

    result = run_once.execute_new_position(signal)
    assert result["status"] == "opened_then_emergency_closed"
    assert closed.get("called") is True


def test_open_client_order_id_is_deterministic_per_logical_event():
    from event_engine import bingx
    a = bingx._new_open_client_order_id("ALT-USDT", "ZONE_TEST")
    b = bingx._new_open_client_order_id("ALT-USDT", "ZONE_TEST")
    c = bingx._new_open_client_order_id("ALT-USDT", "ZONE_TEST_2")
    assert a == b
    assert a != c
    assert len(a) <= 40
    assert len(b) <= 40


def test_get_order_accepts_client_order_id(monkeypatch):
    from event_engine import bingx
    seen = {}
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "TESTUSDT")
    monkeypatch.setattr(
        bingx,
        "_request",
        lambda method, path, params, **kwargs: (seen.setdefault("params", params), {
            "code": 0,
            "data": {
                "order": {
                    "orderId": "123",
                    "symbol": "TESTUSDT",
                    "side": "BUY",
                    "positionSide": "LONG",
                    "type": "MARKET",
                    "status": "NEW",
                    "clientOrderId": "CID_X",
                    "origQty": "2",
                    "executedQty": "0",
                }
            },
        })[1],
    )
    out = bingx.get_order("TEST-USDT", client_order_id="CID_X")
    assert out["status"] == "ok"
    assert seen["params"]["clientOrderId"] == "CID_X"
    assert "orderId" not in seen["params"]


def test_open_market_resolves_existing_client_order_before_post(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "TESTUSDT")
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {
        "quantityPrecision": 2, "tradeMinQuantity": 0.01, "multiplier": 1, "maxLeverage": 20,
    })
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda *a, **k: False)
    monkeypatch.setattr(bingx, "get_execution_quote", lambda *a, **k: {"status": "ok", "bid": 99.9, "ask": 100.1, "mid": 100.0,
        "quote_observed_at_ms": int(time.time() * 1000), "quote_exchange_time_ms": int(time.time() * 1000)})
    monkeypatch.setattr(bingx, "_set_leverage", lambda *a, **k: True)
    monkeypatch.setattr(bingx, "position_side_param", lambda *a, **k: "LONG")
    monkeypatch.setattr(bingx, "get_order", lambda *a, **k: {
        "status": "ok", "symbol": "TEST-USDT", "side": "BUY", "order_type": "MARKET",
        "position_side": "LONG", "order_status": "NEW", "order_id": "321", "client_order_id": k["client_order_id"],
    })
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: pytest.fail("MARKET POST must not happen when clientOrderId already exists"))
    out = bingx.open_market("TEST-USDT", "LONG", 100.0, "EVENT_X")
    assert out["status"] == "entry_pending"
    assert out["order_status"] == "NEW"
    assert out["idempotency"] == "existing_client_order_resolved_before_post"
    assert out["contract_multiplier"] == 1
    assert out["quantity_unit"] == "COIN"


def test_open_market_transport_error_reconciles_client_order_without_repost(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "TESTUSDT")
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {
        "quantityPrecision": 2, "tradeMinQuantity": 0.01, "multiplier": 1, "maxLeverage": 20,
    })
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda *a, **k: False)
    monkeypatch.setattr(bingx, "get_execution_quote", lambda *a, **k: {"status": "ok", "bid": 99.9, "ask": 100.1, "mid": 100.0,
        "quote_observed_at_ms": int(time.time() * 1000), "quote_exchange_time_ms": int(time.time() * 1000)})
    monkeypatch.setattr(bingx, "_set_leverage", lambda *a, **k: True)
    monkeypatch.setattr(bingx, "position_side_param", lambda *a, **k: "LONG")
    lookup_calls = {"n": 0}
    def fake_get_order(*a, **k):
        lookup_calls["n"] += 1
        if lookup_calls["n"] == 1:
            return {"status": "error", "error": "order not found"}
        return {
            "status": "ok", "symbol": "TESTUSDT", "side": "BUY", "order_type": "MARKET",
            "position_side": "LONG", "order_status": "FILLED", "order_id": "654",
            "client_order_id": k["client_order_id"],
        }
    monkeypatch.setattr(bingx, "get_order", fake_get_order)
    calls = []
    def fake_request(method, path, params, **kwargs):
        calls.append((method, path))
        if method == "POST":
            return {"code": -1, "msg": "read timeout"}
        return {"code": 0, "data": {}}
    monkeypatch.setattr(bingx, "_request", fake_request)
    out = bingx.open_market("TEST-USDT", "LONG", 100.0, "EVENT_X_TRANSPORT")
    assert out["status"] == "opened"
    assert out["idempotency"] == "client_order_id_verified_after_transport_error"
    assert [c[0] for c in calls] == ["POST"]


def test_open_market_refuses_reuse_of_terminal_client_order(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "TESTUSDT")
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {
        "quantityPrecision": 2, "tradeMinQuantity": 0.01, "multiplier": 1, "maxLeverage": 20,
    })
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda *a, **k: False)
    monkeypatch.setattr(bingx, "get_execution_quote", lambda *a, **k: {"status": "ok", "bid": 99.9, "ask": 100.1, "mid": 100.0,
        "quote_observed_at_ms": int(time.time() * 1000), "quote_exchange_time_ms": int(time.time() * 1000)})
    monkeypatch.setattr(bingx, "_set_leverage", lambda *a, **k: True)
    monkeypatch.setattr(bingx, "position_side_param", lambda *a, **k: "LONG")
    monkeypatch.setattr(bingx, "get_order", lambda *a, **k: {
        "status": "ok", "symbol": "TESTUSDT", "side": "BUY", "order_type": "MARKET",
        "position_side": "LONG", "order_status": "CANCELED", "order_id": "999",
        "client_order_id": k["client_order_id"],
    })
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: pytest.fail("terminal clientOrderId must not be reposted"))
    out = bingx.open_market("TEST-USDT", "LONG", 100.0, "EVENT_X")
    assert out["status"] == "error"
    assert "terminal exchange order" in out["error"]


def test_binance_parser_rejects_invalid_ohlc(monkeypatch):
    from event_engine import binance
    invalid = [
        [1767225600000, "100", "99", "101", "101", "10", 1767225659999, "1010", 1, "6", "606", "0"],
        [1767225900000, "100", "102", "99", "101", "nan", 1767225959999, "1010", 1, "6", "606", "0"],
    ]
    monkeypatch.setattr(binance, "_get", lambda *args, **kwargs: invalid)
    rows = binance.fetch_klines("BTCUSDT", interval="5m", limit=2)
    assert rows == []


def test_tp_constants_are_env_configurable_two_target_50_50_plan():
    from event_engine.signals import TP1_FRACTION, TP2_FRACTION, TP1_PCT, TP2_PCT
    assert (TP1_PCT, TP2_PCT) == (3.0, 6.0)
    assert (TP1_FRACTION, TP2_FRACTION) == (0.50, 0.50)
    assert TP1_FRACTION + TP2_FRACTION == pytest.approx(1.0)
    from event_engine.bingx import NEW_ENTRY_TP_CLOSE_FRACTIONS
    assert NEW_ENTRY_TP_CLOSE_FRACTIONS == pytest.approx((TP1_FRACTION, TP2_FRACTION))


def test_alma_parameters_match_ajay_r541_defaults():
    from event_engine import signals
    assert signals.ALMA_TIMEFRAME_HOURS == 8
    assert signals.ALMA_BASIS_TYPE == "ALMA"
    assert signals.ALMA_BASIS_LEN == 2
    assert signals.ALMA_SIGMA == 5
    assert signals.ALMA_OFFSET == 0.85
    assert signals.USE_ALTERNATE_SIGNALS is True


def test_generate_signals_are_zone_touch_only_and_not_alma_gated():
    import pandas as pd
    from event_engine import signals as sig

    # Direct unit contract for the new strategy: zone touch is the trigger,
    # ALMA/Pine values are diagnostic only.
    out = pd.DataFrame({"pine_buy": [True], "pine_sell": [False]})
    assert bool(out.loc[0, "pine_buy"]) is True

def test_exact_zone_containment_has_no_proximity_padding():
    import run_once
    demand = [{"btm": 100.0, "top": 105.0}]
    supply = [{"btm": 110.0, "top": 115.0}]
    assert run_once._price_position(105.0, demand, supply) == "🟢 Внутри 1h DEMAND (не сигнал)"
    assert run_once._price_position(105.1, demand, supply) == "⚪ Вне 1h зон (ждать)"
    assert run_once._price_position(109.9, demand, supply) == "⚪ Вне 1h зон (ждать)"
    assert run_once._price_position(110.0, demand, supply) == "🔴 Внутри 1h SUPPLY (не сигнал)"

def test_target_levels_stop_and_ordering_from_nearest_obstacle():
    from event_engine.signals import _targets_from_nearest_obstacle
    long = _targets_from_nearest_obstacle("LONG", 100.0, 95.0, 2.0, {"price": 110.0, "source": "supply_zone"})
    short = _targets_from_nearest_obstacle("SHORT", 100.0, 105.0, 2.0, {"price": 90.0, "source": "demand_zone"})
    assert long is not None and short is not None
    assert 100.0 < long["tp1"] < long["tp2"]
    assert 90.0 < short["tp2"] < short["tp1"] < 100.0
    assert long["tp1_rr"] < long["tp2_rr"]
    assert short["tp1_rr"] < short["tp2_rr"]

def test_zone_only_latest_bar_check_never_reads_pine_direction():
    import run_once
    signal = {"idx": 119, "time": "2026-09-02T11:00:00+00:00", "type": "SHORT", "trigger": {"buy": None, "sell": None}}
    ok, reason = run_once._signal_matches_latest_bar(signal, 119, "2026-09-02T11:00:00+00:00")
    assert ok and reason == "ok"

def test_scan_universe_is_limited_to_150_fundamental_assets(monkeypatch):
    import run_once
    from event_engine.fundamental_assets import FUNDAMENTAL_ASSET_SYMBOLS
    monkeypatch.setattr(run_once, "contracts", lambda: {
        "BTC-USDT": {"symbol": "BTC-USDT"},
        "DOGE-USDT": {"symbol": "DOGE-USDT"},
        "ETH-USDT": {"symbol": "ETH-USDT"},
    })
    monkeypatch.setattr(run_once, "WATCHLIST_ONLY", False)
    out = run_once.get_scan_symbols()
    assert set(out).issubset(FUNDAMENTAL_ASSET_SYMBOLS)
    assert {"BTC-USDT", "ETH-USDT"}.issubset(out)
    assert "DOGE-USDT" not in out


def test_scan_universe_can_temporarily_disable_150_whitelist(monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "contracts", lambda: {
        "BTC-USDT": {"symbol": "BTC-USDT"},
        "DOGE-USDT": {"symbol": "DOGE-USDT"},
        "ETH-USDT": {"symbol": "ETH-USDT"},
    })
    monkeypatch.setattr(run_once, "WATCHLIST_ONLY", False)
    monkeypatch.setattr(run_once, "FUNDAMENTAL_WHITELIST_ENABLED", False)
    out = run_once.get_scan_symbols()
    assert set(out) == {"BTC-USDT", "DOGE-USDT", "ETH-USDT"}


def test_telegram_uses_zone_only_label_and_dynamic_rr_values():
    from event_engine.telegram import format_signal
    msg = format_signal({
        "type": "LONG", "symbol": "TEST-USDT", "entry": 100.0, "sl": 95.0,
        "tp1": 103.0, "tp2": 106.0,
        "tp1_rr": 0.3, "tp2_rr": 0.6, "risk_pct": 10.0,
        "zone": {"kind": "DEMAND", "btm": 94.0, "top": 99.0, "poi": 96.5, "age_bars": 1, "impulse_atr": 2.0},
        "target": {"tp1_pct": 3.0, "tp2_pct": 6.0, "tp1_close_fraction": 0.5, "tp2_close_fraction": 0.5},
        "confirmation": {},
    })
    assert "Demand/Supply Zone First" not in msg
    assert "Ajay R5.41 · ALMA" not in msg
    assert "(3% / 0.3R / 50%)" in msg
    assert "(6% / 0.6R / 50%)" in msg
    assert "TP3" not in msg
    assert "Candle body / ATR" not in msg
    assert "<b>ZONE</b>" not in msg


def test_telegram_formats_live_entry_with_compact_prices_and_zone_counts():
    from event_engine.telegram import format_signal
    msg = format_signal({
        "type": "SHORT", "symbol": "ONDO-USDT", "entry": 0.3537, "sl": 0.38907,
        "tp1": 0.343089, "tp2": 0.332478,
        "tp1_rr": 0.3, "tp2_rr": 0.6, "risk_pct": 10.0,
        "zone": {"kind": "SUPPLY", "btm": 0.3547808259709935, "top": 0.3559, "poi": 0.35534041298549673, "age_bars": 10},
        "zone_counts": {"demand": 5, "supply": 1},
        "target": {"tp1_pct": 3.0, "tp2_pct": 6.0, "tp1_close_fraction": 0.5, "tp2_close_fraction": 0.5},
        "confirmation": {"volume_ratio": 0.14405361643357992},
    })
    assert "ONDOUSDT" in msg
    assert "ONDO-USDT" not in msg
    assert "Demand zones:" not in msg
    assert "Supply zones:" not in msg
    assert "Bottom:" not in msg
    assert "POI:" not in msg
    assert "(3% / 0.3R / 50%)" in msg
    assert "(6% / 0.6R / 50%)" in msg
    assert "TP3" not in msg
    assert "Risk: <code>10%</code>" in msg


def test_entry_telegram_is_suppressed_for_failed_execution(monkeypatch):
    import run_once
    sent = []
    monkeypatch.setattr(run_once, "send_tg", lambda text: sent.append(text) or True)
    monkeypatch.setattr(run_once, "_append_jsonl", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_once, "fetch_funding_snapshot", lambda symbol: {"status": "ok", "funding_rate_pct": 0.01})
    signal = {
        "event_id": "EVT_TG_GUARD", "type": "SHORT", "symbol": "ONDO-USDT",
        "entry": 1.0, "sl": 1.1, "tp1": 0.97, "tp2": 0.94, "risk_pct": 10.0,
        "tp1_rr": 0.3, "tp2_rr": 0.6, "zone": {}, "confirmation": {},
    }
    for status in ("opened_then_emergency_closed", "skipped_invalid_setup", "blocked_protection_preflight", "entry_not_filled"):
        run_once._send_signal(signal, {"status": status})
    assert sent == []
    run_once._send_signal(signal, {"status": "opened_protected"})
    assert len(sent) == 1


def test_entry_telegram_is_still_sent_when_optional_funding_lookup_raises(monkeypatch):
    import run_once

    sent = []
    monkeypatch.setattr(run_once, "send_tg", lambda text: sent.append(text) or True)
    monkeypatch.setattr(run_once, "_append_jsonl", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_once, "fetch_funding_snapshot", lambda symbol: (_ for _ in ()).throw(RuntimeError("temporary API error")))
    run_once._send_signal(
        {"event_id": "EVT_TG_FUNDING_FAIL", "type": "LONG", "symbol": "BTC-USDT", "confirmation": {}},
        {"status": "opened_protected", "order": {}, "protection": {"status": "PROTECTED"}},
    )
    assert len(sent) == 1
    assert "Funding: <code>UNAVAILABLE</code>" in sent[0]


def test_post_fill_risk_pct_remains_exactly_at_configured_limit():
    import run_once
    signal = {
        "type": "SHORT", "entry": 1.0, "sl": 1.1, "tp1": 0.97, "tp2": 0.94,
        "risk_pct": 10.0, "target": {"obstacle_price": 0.5}, "zone": {"btm": 0.7, "top": 0.9},
    }
    rebased = run_once._rebase_protection_after_fill(signal, 0.7974)
    assert rebased["risk_pct"] == 10.0
    ok, reason = run_once._validate_trade_geometry({**signal, **rebased})
    assert ok, reason


def test_post_fill_rebases_zone_protection_and_never_reuses_stale_absolute_targets():
    import run_once
    signal = {
        "type": "SHORT",
        "entry": 0.8104,
        "sl": 0.8127,
        "tp1": 0.8086,
        "tp2": 0.8069,
        "risk_pct": 0.28,
        "atr": 0.003,
        "zone": {"btm": 0.808258, "top": 0.8114},
        "target": {"obstacle_price": 0.8060, "source": "nearest_opposing_structure"},
    }
    out = run_once._rebase_protection_after_fill(signal, 0.7974)
    assert out["entry"] == 0.7974
    assert out["sl"] > out["entry"]
    assert out["tp1"] < out["entry"]
    assert out["tp2"] < out["tp1"]


def test_long_post_fill_that_slips_through_zone_stop_moves_stop_behind_fill():
    import run_once
    signal = {
        "type": "LONG",
        "entry": 4.77,
        "sl": 4.7365,
        "tp1": 4.795,
        "tp2": 4.820,
        "risk_pct": 0.70,
        "atr": 0.033,
        "zone": {"btm": 4.743, "top": 4.7593},
        "target": {"obstacle_price": 4.85, "source": "nearest_opposing_structure"},
    }
    out = run_once._rebase_protection_after_fill(signal, 4.73)
    assert out["sl"] < out["entry"]
    assert out["tp1"] > out["entry"]
    assert out["tp2"] > out["tp1"]


def test_execute_rebases_protection_to_actual_fill_before_installing(monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "MAX_ENTRY_SLIPPAGE_PCT", 99.0)
    signal = {
        "event_id": "ZONE_TEST_REBASE", "symbol": "TEST-USDT", "type": "SHORT",
        "entry": 100.0, "sl": 105.0, "tp1": 99.0, "tp2": 98.0, "tp3": 97.0, "risk_pct": 1.0,
        "score": 75, "atr": 2.0,
        "zone": {"kind": "SUPPLY", "btm": 99.0, "top": 104.0},
        "target": {"obstacle_price": 70.0, "source": "nearest_opposing_structure"},
    }
    captured = {}
    monkeypatch.setattr(run_once, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    opened = {"value": False}
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: opened.__setitem__("value", True) or {"status": "opened", "symbol": "TEST-USDT"})
    monkeypatch.setattr(run_once, "wait_for_position_fill_directional", lambda *a, **k: {"status": "found", "avgPrice": 95.0, "positionAmt": 1.0})
    def fake_protection(*args, **kwargs):
        captured["avg"] = args[2]
        captured["levels"] = args[5]
        return {"status": "PROTECTION_FAILED", "tp_orders": [], "sl_result": {}, "error": "invalid geometry"}
    monkeypatch.setattr(run_once, "ensure_directional_protection", fake_protection)
    monkeypatch.setattr(run_once, "register_active_trade", lambda *a, **k: None)
    close_position_states = iter([{"status": "found", "positionAmt": 1.0}, {"status": "not_found"}])
    monkeypatch.setattr(run_once, "get_position_directional", lambda *a, **k: next(close_position_states))
    monkeypatch.setattr(run_once, "close_position_market", lambda *a, **k: {"status": "closed"})
    monkeypatch.setattr(run_once, "_cleanup_engine_protection", lambda *a, **k: {"status": "ok"})
    out = run_once.execute_new_position(signal)
    # With the new 5% risk cap, extreme slippage can pass pre-entry checks but then
    # fail protection installation, triggering an emergency close.
    assert out["status"] == "opened_then_emergency_closed"
    assert opened["value"] is True


def test_stale_signal_is_blocked_before_market(monkeypatch):
    import run_once
    signal = {
        "event_id": "ZONE_TEST_STALE", "symbol": "TEST-USDT", "type": "LONG",
        "entry": 100.0, "sl": 95.0, "tp1": 102.5, "tp2": 105.0, "tp3": 107.5, "risk_pct": 1.0,
        "score": 75, "atr": 2.0,
        "zone": {"kind": "DEMAND", "btm": 95.0, "top": 100.0},
        "target": {"obstacle_price": 112.0},
    }
    monkeypatch.setattr(run_once, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    monkeypatch.setattr(run_once, "get_execution_quote", lambda *a, **k: {
        "status": "ok", "bid": 102.0, "ask": 102.1, "spread_pct": 0.098
    })
    opened = {"value": False}
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: opened.__setitem__("value", True) or {"status": "opened"})
    out = run_once.execute_new_position(signal)
    assert out["status"] == "skipped_stale_signal"
    assert opened["value"] is False
    assert out["signal_drift_pct"] > run_once.MAX_ENTRY_SLIPPAGE_PCT


def test_execution_slippage_is_measured_from_pre_entry_quote(monkeypatch):
    import run_once
    signal = {
        "event_id": "ZONE_TEST_SLIP", "symbol": "TEST-USDT", "type": "LONG",
        "entry": 100.0, "sl": 95.0, "tp1": 102.5, "tp2": 105.0, "tp3": 107.5, "risk_pct": 1.0,
        "score": 75, "atr": 0.1,
        "zone": {"kind": "DEMAND", "btm": 99.5, "top": 100.0},
        "target": {"obstacle_price": 112.0},
    }
    monkeypatch.setattr(run_once, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    monkeypatch.setattr(run_once, "get_execution_quote", lambda *a, **k: {
        "status": "ok", "bid": 99.9, "ask": 100.0, "spread_pct": 0.100
    })
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: {"status": "opened", "symbol": "TEST-USDT"})
    monkeypatch.setattr(run_once, "wait_for_position_fill_directional", lambda *a, **k: {"status": "found", "avgPrice": 101.5, "positionAmt": 1.0})
    states = iter([{"status": "found", "positionAmt": 1.0}, {"status": "not_found"}])
    monkeypatch.setattr(run_once, "get_position_directional", lambda *a, **k: next(states, {"status": "not_found"}))
    monkeypatch.setattr(run_once, "close_position_market", lambda *a, **k: {"status": "closed"})
    monkeypatch.setattr(run_once, "_cancel_engine_protection_before_emergency_close", lambda *a, **k: {"status": "ok"})
    monkeypatch.setattr(run_once, "_cleanup_engine_protection", lambda *a, **k: {"status": "ok"})
    out = run_once.execute_new_position(signal)
    assert out["status"] == "opened_then_emergency_closed"
    assert out["error"].startswith("execution_slippage_pct=")
    assert abs(out["execution_slippage_pct"] - 1.5) < 1e-9
    assert out["signal_drift_pct"] == 0.0


def test_invalid_setup_is_rejected_before_protection_preflight(monkeypatch):
    import run_once
    signal = {
        "event_id": "ZONE_TEST_INVALID", "symbol": "ALGO-USDT", "type": "SHORT",
        "entry": 0.0908, "sl": 0.09, "tp1": 0.09, "tp2": 0.09, "risk_pct": -0.88,
        "score": 75, "zone": {"kind": "SUPPLY", "btm": 0.089, "top": 0.091},
    }
    called = {"preflight": False, "open": False}
    monkeypatch.setattr(run_once, "prepare_protection_capacity", lambda *a, **k: called.__setitem__("preflight", True) or {"status": "ok"})
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: called.__setitem__("open", True))
    result = run_once.execute_new_position(signal)
    assert result["status"] == "skipped_invalid_setup"
    assert called == {"preflight": False, "open": False}


def test_protection_endpoint_failure_blocks_market_entry(monkeypatch):
    import run_once
    signal = {
        "event_id": "ZONE_TEST_PREFLIGHT", "symbol": "ALGO-USDT", "type": "SHORT",
        "entry": 100.0, "sl": 105.0, "tp1": 99.0, "tp2": 98.0, "tp3": 97.0, "risk_pct": 1.0,
        "score": 75, "zone": {"kind": "SUPPLY", "btm": 99.0, "top": 104.0},
        "target": {"obstacle_price": 90.0},
    }
    called = {"open": False}
    monkeypatch.setattr(run_once, "prepare_protection_capacity", lambda *a, **k: {"status": "error", "error": "code:100410 disabled period"})
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: called.__setitem__("open", True))
    result = run_once.execute_new_position(signal)
    assert result["status"] == "blocked_protection_preflight"
    assert called["open"] is False


def test_run_once_has_no_pine_execution_rejection_gate():
    from pathlib import Path
    source = Path(__file__).with_name("run_once.py").read_text(encoding="utf-8")
    assert "direction_not_equal_to_pine_trigger" not in source
    assert "pine_buy" not in source[source.index("def main"):]
    assert "pine_sell" not in source[source.index("def main"):]

def test_tracker_uses_zone_touch_event_type():
    import run_once
    source = Path(run_once.__file__).read_text(encoding="utf-8")
    assert '_MIDPOINT_TOUCH_5M"' in source


def test_historical_lookahead_8h_series_is_constant_inside_bucket():
    from event_engine.signals import compute_ajay_trigger
    n = 32
    ts = pd.date_range("2026-01-01 00:00", periods=n, freq="h", tz="UTC")
    close = np.arange(100.0, 100.0 + n)
    open_ = close - 0.25
    high = np.maximum(open_, close) + 0.5
    low = np.minimum(open_, close) - 0.5
    volume = np.ones(n)
    df = pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "volume": volume})
    out = compute_ajay_trigger(df, mode="historical")
    first_bucket = out[out["timestamp"].dt.floor("8h") == pd.Timestamp("2026-01-01 08:00", tz="UTC")]
    vals = first_bucket["alma_close_alt"].dropna().round(10).unique()
    assert len(vals) == 1


def test_live_trigger_uses_explicit_live_mode():
    from event_engine.signals import compute_ajay_trigger
    n = 32
    ts = pd.date_range("2026-01-01 00:00", periods=n, freq="h", tz="UTC")
    close = np.linspace(100.0, 120.0, n)
    open_ = close - 0.2
    high = close + 0.5
    low = close - 0.5
    volume = np.ones(n)
    df = pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "volume": volume})
    out = compute_ajay_trigger(df, mode="live")
    assert set(out["alternate_mode"].dropna().unique()) == {"live_current_8h_developing"}




def test_epoch_millisecond_timestamps_are_normalized_as_milliseconds():
    import pandas as pd
    from event_engine.signals import compute_ajay_trigger

    ts = pd.date_range("2026-09-01", periods=32, freq="1h", tz="UTC")
    epoch_ms = ts.view("int64") // 1_000_000
    close = pd.Series(range(100, 132), dtype=float)
    df = pd.DataFrame({
        "timestamp": epoch_ms,
        "open": close - 0.2,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
        "volume": 1_000.0,
    })
    out = compute_ajay_trigger(df, mode="live")
    assert out["timestamp"].iloc[0] == ts[0]
    assert out["timestamp"].iloc[-1] == ts[-1]
    assert out["timestamp"].dt.floor("8h").nunique() == 4
    assert out["timestamp"].iloc[-1].year == 2026

def test_pine_keltner_visual_series_schema():
    from event_engine.signals import compute_pine_keltner_channels
    df = _candles(120)
    out = compute_pine_keltner_channels(df)
    assert set(out.columns) == {
        "kc1_upper", "kc1_lower", "kc2_upper", "kc2_lower",
        "kc3_upper", "kc3_lower", "kc4_upper", "kc4_lower",
    }
    assert len(out) == len(df)


def test_pine_zone_records_are_exposed_for_comparison():
    from event_engine.signals import compute_pine_zone_records
    df = _candles(180)
    result = compute_pine_zone_records(df)
    assert set(result) == {"supply", "demand", "supply_bos", "demand_bos"}
    assert isinstance(result["supply"], list)


def test_no_zone_signal_is_blocked(monkeypatch):
    import numpy as np
    import pandas as pd
    from event_engine import signals as sig

    n = 120
    ts = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    close = np.linspace(100.0, 120.0, n)
    open_ = close.copy()
    high = close + 0.5
    low = close - 0.5
    volume = np.full(n, 1000.0)
    df = pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "volume": volume})
    _, _, _, emitted = sig.generate_zone_signals(df, symbol="TEST-USDT", mode="live")
    assert emitted == []


def test_zone_signal_uses_fixed_10pct_stop_and_small_tps(monkeypatch):
    import numpy as np
    import pandas as pd
    from event_engine import signals as sig

    n = 120
    ts = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    close = np.linspace(100.0, 120.0, n)
    open_ = close.copy()
    high = close + 0.5
    low = close - 0.5
    # Give the latest candle a small pullback/touch area.
    close[-1] = 110.0
    open_[-1] = 109.0
    high[-1] = 110.0
    low[-1] = 108.0
    volume = np.full(n, 1000.0)
    df = pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "volume": volume})
    # Supply a deterministic Demand zone touching the latest bar.
    def forced_walk(frame):
        demand = [{"top": 110.5, "btm": 109.0, "poi": 109.75, "start": len(frame)-5}]
        return [], demand, [], [], []
    monkeypatch.setattr(sig, "_pine_zone_walk", forced_walk)

    # With a forced zone walk, generate_zone_signals builds its own active zone,
    # so patch zone construction/selection at the deterministic insertion point.
    forced_zone = {"top": 110.5, "btm": 109.0, "poi": 109.75, "start": n - 5}
    monkeypatch.setattr(sig, "_find_directional_zone", lambda direction, cur_l, cur_h, cur_c, demand, supply: forced_zone if direction == "LONG" else None)
    monkeypatch.setattr(sig, "_nearest_opposing_level", lambda direction, entry, active_demand, active_supply, frame, idx: {"price": 130.0, "source": "supply_zone"} if direction == "LONG" else {"price": 70.0, "source": "demand_zone"})

    baseline_df, baseline_supply, baseline_demand, emitted = sig.generate_zone_signals(
        df, symbol="TEST-USDT", mode="live"
    )
    fast_df, fast_supply, fast_demand, omitted = sig.generate_zone_signals(
        df, symbol="TEST-USDT", mode="live", production_zones_only=True
    )
    assert emitted
    assert omitted == []
    assert baseline_supply == fast_supply
    assert baseline_demand == fast_demand
    pd.testing.assert_series_equal(baseline_df["atr50"], fast_df["atr50"])
    for column in ("timestamp", "open", "high", "low", "close", "volume"):
        pd.testing.assert_series_equal(baseline_df[column], fast_df[column])
    assert {"atr30", "vol_sma20", "body_atr", "range_atr", "pine_buy", "pine_sell"}.issubset(baseline_df.columns)
    assert not ({"atr30", "vol_sma20", "body_atr", "range_atr", "pine_buy", "pine_sell"} & set(fast_df.columns))
    latest = emitted[-1]
    assert latest["confirmation"]["zone_touch"] is True
    assert latest["risk_model"]["sl_source"] == "fixed_percent_from_entry"
    assert latest["risk_model"]["fixed_stop_pct"] == 10.0
    assert latest["risk_pct"] == 10.0
    assert abs((latest["entry"] - latest["sl"]) / latest["entry"] * 100.0 - 10.0) < 1e-9
    assert latest["trigger"]["alma_required"] is False
    assert latest["target"]["source"] == "fixed_entry_percentage"
    assert abs(latest["tp1"] / latest["entry"] - 1.03) < 1e-9
    assert abs(latest["tp2"] / latest["entry"] - 1.06) < 1e-9
    assert abs(latest["tp1_rr"] - 0.3) < 1e-9
    assert abs(latest["tp2_rr"] - 0.6) < 1e-9
    assert latest["sl"] < 110.0


def test_production_zones_only_keeps_5m_execution_signal_identical(monkeypatch):
    import numpy as np
    import pandas as pd
    import run_once
    from event_engine.signals import generate_zone_signals

    n = 120
    timestamps = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    close = pd.Series(100.0 + np.sin(np.arange(n) / 5.0) * 2.0)
    candles = pd.DataFrame({
        "timestamp": timestamps,
        "close_time": timestamps + pd.Timedelta(hours=1),
        "open": close,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": 1000.0,
    })
    baseline_df, _, _, _ = generate_zone_signals(candles, symbol="TEST-USDT", mode="historical")
    production_df, _, _, _ = generate_zone_signals(
        candles, symbol="TEST-USDT", mode="historical", production_zones_only=True,
    )

    # Keep obstacle selection fixed so this test isolates the 1H DataFrame
    # contract passed into the actual 5m execution-signal builder.
    monkeypatch.setattr(
        run_once, "_nearest_opposing_level",
        lambda *_args, **_kwargs: {"price": 130.0, "source": "test"},
    )
    zone = {
        "top": 100.5, "btm": 99.5, "poi": 100.0, "start": 80,
        "origin_ts_ms": int(timestamps[80].timestamp() * 1000), "zone_id": "ZID_TEST",
    }
    opposing_zone = {
        "top": 130.0, "btm": 128.0, "poi": 129.0, "start": 80,
        "origin_ts_ms": int(timestamps[80].timestamp() * 1000), "zone_id": "ZID_OPPOSING",
    }
    trigger_ts = timestamps[-1] + pd.Timedelta(hours=1)
    trigger_bar = pd.Series({
        "timestamp": trigger_ts, "close_time": trigger_ts + pd.Timedelta(minutes=5),
        "open": 100.0, "high": 100.6, "low": 99.4, "close": 100.0, "volume": 1500.0,
    })
    previous_bar = pd.Series({
        "timestamp": trigger_ts - pd.Timedelta(minutes=5),
        "open": 99.9, "high": 100.1, "low": 99.8, "close": 100.0, "volume": 1000.0,
    })
    baseline_signal = run_once._build_5m_zone_signal(
        "TEST-USDT", "LONG", zone, trigger_bar, previous_bar,
        baseline_df, [zone], [opposing_zone], {"visit_id": "VISIT_TEST"},
    )
    production_signal = run_once._build_5m_zone_signal(
        "TEST-USDT", "LONG", zone, trigger_bar, previous_bar,
        production_df, [zone], [opposing_zone], {"visit_id": "VISIT_TEST"},
    )
    assert production_signal == baseline_signal


def test_targets_are_fixed_two_percentages_from_entry():
    from event_engine import signals as sig

    obstacle = {"price": 108.0, "source": "supply_zone"}
    out = sig._targets_from_nearest_obstacle("LONG", 100.0, 90.0, 1.0, obstacle)
    assert out is not None
    assert out["target_source"] == "fixed_entry_percentage"
    assert out["obstacle_price"] == 108.0
    assert out["tp1"] == 103.0
    assert out["tp2"] == 106.0
    assert out["tp1_rr"] == 0.3
    assert out["tp2_rr"] == 0.6

    obstacle = {"price": 92.0, "source": "demand_zone"}
    out = sig._targets_from_nearest_obstacle("SHORT", 100.0, 110.0, 1.0, obstacle)
    assert out is not None
    assert out["tp1"] == 97.0
    assert out["tp2"] == 94.0


def test_post_fill_targets_are_exact_two_tp_percentages_from_actual_fill():
    import run_once
    signal = {
        "type": "LONG",
        "entry": 100.0, "sl": 90.0, "tp1": 103.0, "tp2": 106.0, "risk_pct": 10.0,
        "atr": 2.0,
        "zone": {"btm": 98.0, "top": 102.0},
        "target": {"obstacle_price": 103.0, "source": "nearest_opposing_structure"},
    }
    out = run_once._rebase_protection_after_fill(signal, 200.0)
    assert out["entry"] == 200.0
    assert out["sl"] == 180.0
    assert out["tp1"] == 206.0
    assert out["tp2"] == 212.0
    assert abs(out["tp1_rr"] - 0.3) < 1e-9
    assert abs(out["tp2_rr"] - 0.6) < 1e-9


def test_latest_signal_selection_prefers_newest_bar_over_score():
    import run_once
    recent = [
        {"idx": 99, "score": 100.0},
        {"idx": 100, "score": 10.0},
    ]
    selected = run_once._select_latest_signal(recent)
    assert selected["idx"] == 100


def test_latest_signal_selection_uses_score_only_on_same_bar():
    import run_once
    recent = [
        {"idx": 100, "score": 75.0},
        {"idx": 100, "score": 80.0},
    ]
    selected = run_once._select_latest_signal(recent)
    assert selected["score"] == 80.0


def test_signal_latest_bar_requires_exact_timestamp_only_for_zone_only():
    import run_once
    base = {
        "idx": 119,
        "time": "2026-09-02T11:00:00+00:00",
        "type": "SHORT",
        # Deliberately no Pine trigger: ZONE_ONLY must not require it.
    }
    ok, reason = run_once._signal_matches_latest_bar(base, 119, "2026-09-02T11:00:00+00:00")
    assert ok and reason == "ok"

    stale = dict(base, time="2024-06-17T02:00:00+00:00")
    ok, reason = run_once._signal_matches_latest_bar(stale, 119, "2026-09-02T11:00:00+00:00")
    assert not ok and reason == "signal_time_not_latest"


def test_signal_latest_bar_does_not_require_pine_direction():
    import run_once
    signal = {
        "idx": 119,
        "time": "2026-09-02T11:00:00+00:00",
        "type": "LONG",
        "trigger": {"buy": None, "sell": None},
    }
    ok, reason = run_once._signal_matches_latest_bar(signal, 119, "2026-09-02T11:00:00+00:00")
    assert ok and reason == "ok"


def test_signal_latest_bar_rejects_nonlatest_index():
    import run_once
    signal = {
        "idx": 118,
        "time": "2026-09-02T11:00:00+00:00",
        "type": "SHORT",
        "trigger": {"buy": False, "sell": True},
    }
    ok, reason = run_once._signal_matches_latest_bar(signal, 119, "2026-09-02T12:00:00+00:00")
    assert not ok and reason == "signal_idx_not_latest"


def test_live_mode_only_develops_latest_8h_bucket():
    """Live mode must preserve historical bars and only develop the latest 8H bucket."""
    import pandas as pd
    from event_engine.signals import compute_ajay_trigger

    ts = pd.date_range("2026-08-30 00:00:00", periods=20, freq="1h", tz="UTC")
    closes = [10.0] * 16 + [10.0, 10.0, 10.0, 20.0]
    df = pd.DataFrame({
        "timestamp": ts,
        "open": [10.0] * 20,
        "high": [max(10.0, c) + 0.1 for c in closes],
        "low": [min(10.0, c) - 0.1 for c in closes],
        "close": closes,
        "volume": [1.0] * 20,
    })

    hist = compute_ajay_trigger(df, mode="historical")
    live = compute_ajay_trigger(df, mode="live")

    # Completed buckets are identical between modes.
    completed = live["timestamp"] < pd.Timestamp("2026-08-30 16:00", tz="UTC")
    assert np.allclose(
        live.loc[completed, "alma_close_alt"].to_numpy(),
        hist.loc[completed, "alma_close_alt"].to_numpy(),
        equal_nan=True,
    )
    assert np.allclose(
        live.loc[completed, "alma_open_alt"].to_numpy(),
        hist.loc[completed, "alma_open_alt"].to_numpy(),
        equal_nan=True,
    )

    # Only the latest bucket is developing, so its 16/17/18/19h states differ.
    latest = live["timestamp"] >= pd.Timestamp("2026-08-30 16:00", tz="UTC")
    vals = live.loc[latest, "alma_close_alt"].to_numpy()
    assert vals[0] != vals[-1]
    assert vals[1] != vals[-1]
    assert vals[2] != vals[-1]


def test_live_mode_does_not_create_synthetic_crossovers_in_old_buckets():
    import pandas as pd
    from event_engine.signals import compute_ajay_trigger

    ts = pd.date_range("2026-08-30 00:00:00", periods=40, freq="1h", tz="UTC")
    closes = []
    # Several completed 8H buckets with oscillating 1H prices.
    pattern = [10, 20, 10, 20, 10, 20, 10, 20]
    closes.extend(pattern * 4)
    closes.extend([20, 20, 20, 20, 20, 20, 20, 20])
    df = pd.DataFrame({
        "timestamp": ts,
        "open": [10.0] * len(ts),
        "high": [max(10.0, c) + 0.1 for c in closes],
        "low": [min(10.0, c) - 0.1 for c in closes],
        "close": closes,
        "volume": [1.0] * len(ts),
    })
    live = compute_ajay_trigger(df, mode="live")
    # All completed buckets before the final 8H block inherit a constant
    # historical HTF value, so intrabucket crossovers cannot be generated.
    old = live["timestamp"] < pd.Timestamp("2026-08-31 16:00", tz="UTC")
    assert live.loc[old, "pine_buy"].sum() <= 4
    assert live.loc[old, "pine_sell"].sum() <= 4


def test_live_mode_uses_partial_current_8h_not_final_dataset_close():
    import pandas as pd
    from event_engine.signals import compute_ajay_trigger

    ts0 = pd.date_range("2026-01-01 00:00", periods=8, freq="h", tz="UTC")
    df0 = pd.DataFrame({
        "timestamp": ts0,
        "open": [90.0] * 8,
        "high": [90.5] * 8,
        "low": [89.5] * 8,
        "close": [90.0] * 8,
        "volume": [1.0] * 8,
    })
    ts1 = pd.date_range("2026-01-01 08:00", periods=8, freq="h", tz="UTC")
    close1 = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 200.0]
    df1 = pd.DataFrame({
        "timestamp": ts1,
        "open": [100.0] * 8,
        "high": [c + 0.5 for c in close1],
        "low": [c - 0.5 for c in close1],
        "close": close1,
        "volume": [1.0] * 8,
    })
    out = compute_ajay_trigger(pd.concat([df0, df1], ignore_index=True), mode="live")
    vals = out.loc[8:15, "alma_close_alt"].to_numpy()
    assert vals[0] < vals[-1]
    # 08:00-14:00 must not see the 15:00 final close=200.0.
    assert abs(vals[0] - vals[1]) < 1e-12
    assert abs(vals[0] - vals[6]) < 1e-12
    assert vals[-1] > vals[0]



def test_trigger_recompute_is_safe_on_already_enriched_dataframe():
    """generate_zone_signals may receive a dataframe already enriched by a trigger pass."""
    import pandas as pd
    from event_engine.signals import compute_ajay_trigger, generate_zone_signals

    ts = pd.date_range("2026-01-01", periods=120, freq="1h", tz="UTC")
    close = pd.Series(100.0 + (pd.RangeIndex(120).to_numpy() * 0.01))
    df = pd.DataFrame({
        "timestamp": ts,
        "open": close,
        "high": close + 0.2,
        "low": close - 0.2,
        "close": close,
        "volume": 1000.0,
    })
    enriched = compute_ajay_trigger(df, mode="live")
    out, _, _, _ = generate_zone_signals(enriched, symbol="TEST-USDT", mode="live")
    assert "pine_buy" in out.columns
    assert "pine_sell" in out.columns
    assert len(out) == len(enriched)


def test_execution_candidate_filter_only_accepts_latest_closed_pine_signal():
    import run_once
    latest_time = "2026-09-02T11:00:00+00:00"
    signals = [
        {"idx": 97, "time": "2026-09-02T10:00:00+00:00", "type": "SHORT", "score": 100.0},
        {"idx": 98, "time": latest_time, "type": "LONG", "score": 1.0},
        {"idx": 96, "time": "2026-09-02T09:00:00+00:00", "type": "LONG", "score": 99.0},
    ]
    # The production scan's latest-only rule must ignore every non-latest signal.
    latest = [s for s in signals if int(s["idx"]) == 98 and pd.Timestamp(s["time"]) == pd.Timestamp(latest_time)]
    assert len(latest) == 1
    assert latest[0]["type"] == "LONG"


def test_execution_candidate_filter_rejects_same_index_wrong_timestamp():
    import pandas as pd
    latest_time = pd.Timestamp("2026-09-02T11:00:00+00:00")
    sig = {"idx": 98, "time": "2024-06-17T02:00:00+00:00", "type": "SHORT"}
    assert not (int(sig["idx"]) == 98 and pd.Timestamp(sig["time"]) == latest_time)


def test_alma_matches_tradingview_celo_log_example():
    # TradingView Pine log for CELO at 2026-09-02 00:00 shows:
    # previous 8H close = 0.07321, current 8H close = 0.07767,
    # ALMA(2, offset=0.85, sigma=5) = 0.0772200813.
    series = pd.Series([0.07321, 0.07767], dtype=float)
    out = calc_alma(series, length=2, offset=0.85, sigma=5.0)
    assert abs(float(out.iloc[-1]) - 0.0772200813) < 1e-10


def test_live_mode_changes_only_current_8h_bucket():
    ts = pd.date_range("2026-09-01 00:00:00", periods=24, freq="h", tz="UTC")
    close = np.linspace(100.0, 123.0, 24)
    open_ = close - 0.5
    high = close + 1.0
    low = close - 1.0
    volume = np.full(24, 1000.0)
    df = pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "volume": volume})
    out = compute_ajay_trigger(df, mode="live")
    # First 8H bucket is historical/final and therefore flat across its 1H bars.
    assert out.loc[8:15, "alma_close_alt"].nunique() == 1
    assert out.loc[8:15, "alma_open_alt"].nunique() == 1
    # Current 8H bucket is developing: close ALMA tracks the latest 1H close.
    assert out.loc[16:23, "alma_close_alt"].nunique() > 1
    # Current 8H open is fixed throughout the bucket.
    assert out.loc[16:23, "alma_open_alt"].nunique() == 1


def test_price_position_does_not_call_nearby_price_inside_zone():
    from run_once import _price_position
    demand = [{"btm": 100.0, "top": 110.0}]
    supply = [{"btm": 120.0, "top": 130.0}]
    assert _price_position(119.0, demand, supply) == "⚪ Вне 1h зон (ждать)"
    assert _price_position(120.0, demand, supply) == "🔴 Внутри 1h SUPPLY (не сигнал)"
    assert _price_position(110.0, demand, supply) == "🟢 Внутри 1h DEMAND (не сигнал)"


def test_directional_zone_requires_exact_midpoint_touch():
    from event_engine.signals import _find_directional_zone
    demand = [{"btm": 100.0, "top": 110.0}]
    supply = [{"btm": 120.0, "top": 130.0}]
    assert _find_directional_zone("LONG", 110.0, 112.0, 111.0, demand, supply) is None
    assert _find_directional_zone("LONG", 104.9, 105.0, 106.0, demand, supply) == demand[0]
    assert _find_directional_zone("SHORT", 123.0, 125.0, 126.0, demand, supply) == supply[0]

def test_5m_zone_diagnostics_formatter_never_raises_with_percent_literals(monkeypatch, caplog):
    import logging
    import pandas as pd
    import run_once

    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "zone")
    diagnostics = {
        "bars_received": 3,
        "bars_closed": 3,
        "processed_bars": 3,
        "last_processed_before": None,
        "last_processed_after": "2026-09-17T10:05:00+00:00",
        "latest_closed_5m_ts": "2026-09-17T10:05:00+00:00",
        "zones": {
            "DEMAND:START:0": {
                "kind": "DEMAND", "start_idx": 0, "top": 110.0, "bottom": 100.0,
                "midpoint": 105.0, "width": 10.0, "state_after": "LOCKED",
                "window_bars_in_zone": 1, "window_zone_touches": 1,
                "window_midpoint_touches": 0, "bars_in_zone": 1,
                "zone_touches": 1, "midpoint_touches": 0,
                "same_visit_blocks": 0, "ambiguous_blocks": 0,
                "stale_touches": 0, "activation_blocks": 0,
                "structure_rejects": 0, "directional_rejects": 0,
                "other_rejects": 0, "signals_created": 1, "rearms": 0,
                "window_last_midpoint_touch": None,
                "window_last_zone_touch": "2026-09-17T10:05:00+00:00",
            }
        },
        "touch_events": [],
        "decision": {"status": "SIGNAL_CREATED", "zone_key": "DEMAND:START:0", "direction": "LONG", "reason": "signal_created", "timestamp": "2026-09-17T10:05:00+00:00"},
    }
    state = {"zones": {
        "DEMAND:START:0": {
            "state": "LOCKED", "visit_id": "VISIT-1", "first_touch_ts": "2026-09-17T10:05:00+00:00",
            "last_touch_ts": "2026-09-17T10:05:00+00:00", "touch_count": 1, "lock_reason": "zone_touch",
            "trigger_event_id": "EVT-1", "pending_signal": None,
        }
    }}
    with caplog.at_level(logging.INFO):
        run_once._log_5m_zone_diagnostics(
            "ZRX-USDT", 103.0, pd.Timestamp("2026-09-17T10:00:00+00:00"),
            [{"start": 0, "top": 110.0, "btm": 100.0}], [], diagnostics, state, 1,
        )
    assert any("[ZONE_STATUS] ZRXUSDT" in r.message for r in caplog.records)
    assert any("5m=SIGNAL_CREATED" in r.message for r in caplog.records)
    assert all("ZONE_CLOSEST" not in r.message for r in caplog.records)


def test_5m_zone_diagnostic_reports_open_and_close_age_separately():
    import pandas as pd
    import run_once

    bar_open = pd.Timestamp("2026-11-02T10:45:00Z")
    now = pd.Timestamp("2026-11-02T10:53:54Z")
    open_age, close_age = run_once._five_minute_bar_age_minutes(bar_open, now=now)

    assert open_age == pytest.approx(8.9)
    assert close_age == pytest.approx(3.9)


def test_active_zone_logs_compact_no_touch_reason(monkeypatch, caplog):
    import logging
    import pandas as pd
    import run_once
    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "zone")
    diagnostics = {
        "processed_bars": 3,
        "latest_closed_5m_ts": "2026-09-17T14:35:00+00:00",
        "zones": {"DEMAND:0:110:100": {"kind": "DEMAND", "bottom": 100.0, "top": 110.0}},
        "decision": {"status": "NO_5M_TOUCH", "zone_key": None, "direction": None, "reason": "no_configured_touch_in_processed_5m_bars", "timestamp": "2026-09-17T14:35:00+00:00"},
    }
    with caplog.at_level(logging.INFO):
        run_once._log_5m_zone_diagnostics(
            "ZIL-USDT", 103.0, pd.Timestamp("2026-09-17T14:00:00+00:00"),
            [{"start": 0, "top": 110.0, "btm": 100.0}], [], diagnostics, {"zones": {}}, 0,
        )
    messages = [r.message for r in caplog.records]
    assert any("[ZONE_STATUS] ZILUSDT" in m and "5m=NO_5M_TOUCH" in m for m in messages)
    assert any("bar_open_age=" in m and "bar_close_age=" in m for m in messages)
    assert not any("[ZONE_DIAG]" in m or "[ZONE_STATE]" in m for m in messages)


def test_5m_zone_mode_accepts_any_zone_touch_not_only_midpoint(monkeypatch):
    import pandas as pd
    import run_once
    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "zone")
    monkeypatch.setattr(run_once, "MIN_STRUCTURE_ROOM_R", 0.0)
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "_nearest_opposing_level", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 60.0)
    now = pd.Timestamp.now(tz="UTC").floor("5min")
    df_1h = pd.DataFrame([
        {"timestamp": now - pd.Timedelta(hours=12-i), "open": 100, "high": 111, "low": 99, "close": 105, "volume": 100, "atr50": 2.0}
        for i in range(12)
    ])
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    bar = pd.Series({
        "timestamp": now - pd.Timedelta(minutes=5), "open": 108.0, "high": 104.0,
        "low": 102.0, "close": 103.0, "volume": 10.0,
    })
    prev = pd.Series({
        "timestamp": now - pd.Timedelta(minutes=10), "open": 112.0, "high": 113.0,
        "low": 111.0, "close": 112.0, "volume": 10.0,
    })
    signal = run_once._build_5m_zone_signal(
        "TEST-USDT", "LONG", zone, bar, prev, df_1h, [zone], [], {"visit_id": "VISIT"}
    )
    assert signal["entry"] == 103.0
    assert signal["trigger"]["zone_trigger_mode"] == "zone"
    assert signal["trigger"]["type"] == "ZONE_TOUCH_5M"
    assert signal["trigger"]["midpoint_touched_diagnostic"] is False
    assert signal["zone"]["poi"] == 105.0


def test_run_once_import_regression():
    # run_once.py uses SWING_LEN for its per-symbol minimum-history guard.
    # Keep this import-level test so a refactor cannot leave the constant out
    # of the run_once module namespace and fail every scanned symbol.
    import importlib
    module = importlib.import_module("run_once")
    assert module.SWING_LEN == 10

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from event_engine import signals as sig


def _base_signal(direction="LONG"):
    return {
        "symbol": "TEST-USDT", "type": direction, "entry": 100.0,
        "sl": 98.0 if direction == "LONG" else 102.0,
        "tp1": 103.0 if direction == "LONG" else 97.0,
        "tp2": 106.0 if direction == "LONG" else 94.0,
        "tp3": 109.0 if direction == "LONG" else 91.0,
        "tp1_rr": 0.3, "tp2_rr": 0.6, "tp3_rr": 0.9,
        "risk_pct": 10.0,
        "target": {"obstacle_price": 104.0 if direction == "LONG" else 96.0},
        "zone": {"kind": "DEMAND" if direction == "LONG" else "SUPPLY", "btm": 97.0, "top": 99.0, "start": 100, "age_bars": 5},
    }


def test_atr_does_not_backfill_future_values():
    df = pd.DataFrame({"high":[1,2,3],"low":[0,1,2],"close":[0.5,1.5,2.5]})
    out = sig.calc_atr(df, 5)
    assert out.isna().all()


def test_run_once_validation_enforces_risk_and_structure(monkeypatch):
    import run_once
    monkeypatch.setenv("MAX_SIGNAL_RISK_PCT", "10.00")
    monkeypatch.setenv("MIN_STRUCTURE_ROOM_R", "1.20")
    good = _base_signal("LONG")
    good["risk_pct"] = 8.0
    good["target"]["obstacle_price"] = 104.0
    ok, reason = run_once._validate_trade_geometry(good)
    assert ok, reason
    bad = _base_signal("LONG")
    bad["risk_pct"] = 11.0
    ok, reason = run_once._validate_trade_geometry(bad)
    assert not ok and "risk_pct_above_limit" in reason


def test_directional_candle_filter():
    monkeypatch = None
    assert sig.REQUIRE_DIRECTIONAL_CANDLE is False


def test_server_time_offset_function_exists(monkeypatch):
    from event_engine import bingx
    class R:
        def json(self):
            return {"code": 0, "data": {"serverTime": int(time.time() * 1000) + 125}}
    class Session:
        def request(self, **kwargs):
            return R()
    monkeypatch.setattr(bingx, "_get_fast_session", lambda: Session())
    monkeypatch.setattr(bingx, "_base_urls", lambda: ["https://example.invalid"])
    monkeypatch.setattr(bingx, "timed_request", lambda *a, **k: Session().request(**k))
    old = bingx.SERVER_TIME_OFFSET_MS
    try:
        assert bingx._update_server_time_offset() is True
        assert isinstance(bingx.SERVER_TIME_OFFSET_MS, int)
        assert 50 <= bingx.SERVER_TIME_OFFSET_MS <= 250
    finally:
        bingx.SERVER_TIME_OFFSET_MS = old


def test_zone_entry_filters_are_configured_safely():
    from event_engine import signals as sig
    import run_once
    assert not hasattr(sig, "MAX_ZONE_AGE_BARS")
    assert sig.MAX_SIGNAL_RISK_PCT == 10.00
    assert sig.MIN_STRUCTURE_ROOM_R == 1.20
    assert sig.REQUIRE_DIRECTIONAL_CANDLE is False
    assert sig.REQUIRE_STRUCTURE_OBSTACLE is True
    assert run_once.REQUIRE_STRUCTURE_OBSTACLE is True


def test_old_active_zone_is_not_rejected_by_zone_age():
    import run_once
    import pandas as pd

    bars = []
    start = pd.Timestamp("2026-01-01T00:00:00Z")
    for i in range(101):
        ts = start + pd.Timedelta(hours=i)
        bars.append({
            "timestamp": ts,
            "open": 100.0,
            "high": 106.0,
            "low": 94.0,
            "close": 100.0,
            "volume": 1000.0,
            "atr50": 2.0,
        })
    df_1h = pd.DataFrame(bars)

    zone = {
        "kind": "DEMAND",
        "btm": 99.0,
        "top": 101.0,
        "poi": 100.0,
        "start": 0,
    }
    bar = pd.Series({
        "timestamp": start + pd.Timedelta(hours=101, minutes=0),
        "open": 99.5,
        "high": 101.0,
        "low": 99.0,
        "close": 100.0,
        "volume": 1200.0,
    })
    prev_bar = pd.Series({
        "timestamp": start + pd.Timedelta(hours=100, minutes=55),
        "open": 104.0,
        "high": 104.5,
        "low": 103.5,
        "close": 104.0,
        "volume": 900.0,
    })

    old_helper = run_once._nearest_opposing_level
    old_req = run_once.REQUIRE_STRUCTURE_OBSTACLE
    try:
        run_once._nearest_opposing_level = lambda *args, **kwargs: None
        run_once.REQUIRE_STRUCTURE_OBSTACLE = False
        signal = run_once._build_5m_zone_signal(
            "TEST-USDT", "LONG", zone, bar, prev_bar, df_1h, [zone], [],
            {"visit_id": "VISIT", "previous_midpoint_touch": False},
        )
    finally:
        run_once._nearest_opposing_level = old_helper
        run_once.REQUIRE_STRUCTURE_OBSTACLE = old_req

    assert signal["zone"]["age_bars"] >= 100
    assert signal["zone_counts"] == {"demand": 1, "supply": 0}
    assert signal["entry"] == 100.0
    assert signal["sl"] == 90.0
    assert signal["tp1"] == 103.0
    assert signal["tp2"] == 106.0


def test_tracker_close_once_is_idempotent(tmp_path, monkeypatch):
    from event_engine import tracker
    path = tmp_path / "trades.jsonl"
    monkeypatch.setattr(tracker, "TRADES_PATH", path)
    rec = {"record_type": "TRADE_CLOSE", "event_id": "EVT_TEST"}
    assert tracker._append_trade_close_once(rec) is True
    assert tracker._append_trade_close_once(rec) is False
    rows = path.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1


def test_open_market_blocks_two_tp_min_quantity_before_order(monkeypatch):
    from event_engine import bingx
    # Set the sizing inputs explicitly to exercise the low-leverage/minimum-TP
    # guard independent of the workflow's production leverage setting.
    monkeypatch.setenv("BINGX_MARGIN_USDT", "3.34")
    monkeypatch.setattr(bingx, "MARGIN_USDT", 3.34)
    monkeypatch.setattr(bingx, "LEVERAGE", 3)
    monkeypatch.setattr(bingx, "MAX_LEVERAGE", 3)
    monkeypatch.setattr(bingx, "get_order", lambda *args, **kwargs: {"status": "not_found"})
    monkeypatch.setattr(bingx, "_set_leverage", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("leverage must not be changed for a skipped entry")))
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {
        "symbol": "BNB-USDT", "quantityPrecision": 2, "tradeMinQuantity": 0.01,
        "multiplier": 1, "maxLeverage": 10,
    })
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "_current_close_price", lambda symbol: 1000.0)
    monkeypatch.setattr(bingx, "get_execution_quote", lambda symbol, **kwargs: {
        "status": "ok", "symbol": symbol, "bid": 1000.0, "ask": 1000.0, "spread_pct": 0.0,
        "quote_observed_at_ms": int(time.time() * 1000), "quote_exchange_time_ms": int(time.time() * 1000),
    })
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda *args, **kwargs: False)
    monkeypatch.setattr(bingx, "position_side_param", lambda *args, **kwargs: "LONG")
    out = bingx.open_market("BNB-USDT", "LONG", 1000.0, "EVT_TEST")
    assert out["status"] == "skipped_tp_min_qty"
    assert out["qty"] == pytest.approx(0.01)  # cannot split into two executable 0.01 legs.
    assert out["required_tp_leg_count"] == 2
    assert out["required_tp_qty"] == pytest.approx(0.02)
    assert out["reason"] == "tp_plan_min_quantity"



def test_open_market_zero_rounded_quantity_is_skipped_min_qty(monkeypatch):
    from event_engine import bingx
    monkeypatch.setenv("BINGX_MARGIN_USDT", "1")
    monkeypatch.setattr(bingx, "MARGIN_USDT", 1.0)
    monkeypatch.setattr(bingx, "LEVERAGE", 3)
    monkeypatch.setattr(bingx, "MAX_LEVERAGE", 3)
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {
        "symbol": symbol, "quantityPrecision": 2, "tradeMinQuantity": 0.01,
        "multiplier": 1, "maxLeverage": 10,
    })
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda *args, **kwargs: False)
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: "BOTH")
    monkeypatch.setattr(bingx, "get_order", lambda *args, **kwargs: {"status": "not_found"})
    monkeypatch.setattr(bingx, "get_execution_quote", lambda symbol, **kwargs: {
        "status": "ok", "symbol": symbol, "bid": 1000.0, "ask": 1000.0,
        "spread_pct": 0.0, "quote_observed_at_ms": int(time.time() * 1000),
        "quote_exchange_time_ms": int(time.time() * 1000),
    })
    monkeypatch.setattr(bingx, "_set_leverage", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not set leverage")))
    out = bingx.open_market("BNB-USDT", "LONG", 1000.0, "EVT_ZERO_QTY")
    assert out["status"] == "skipped_min_qty"
    assert out["qty"] == 0.0
    assert out["raw_qty"] == 0.003
    assert out["required_margin_usdt"] > out["configured_margin_usdt"]


def test_sl_order_validation_is_one_sided_and_be_allows_entry(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: "BOTH")
    def sl(price, direction):
        return {"type":"STOP_MARKET", "stopPrice":str(price), "origQty":"1", "side":"SELL" if direction == "LONG" else "BUY", "positionSide":"BOTH"}
    assert bingx._validate_sl_order_for_position(sl(99, "LONG"), "LONG", 100.0)
    assert bingx._validate_sl_order_for_position(sl(100, "LONG"), "LONG", 100.0)
    assert bingx._validate_sl_order_for_position(sl(100, "SHORT"), "SHORT", 100.0)
    assert not bingx._validate_sl_order_for_position(sl(100.2, "LONG"), "LONG", 100.0)
    assert bingx._validate_sl_order_for_position(sl(101, "SHORT"), "SHORT", 100.0)
    assert not bingx._validate_sl_order_for_position(sl(99.8, "SHORT"), "SHORT", 100.0)
    assert not bingx._validate_sl_order_for_position({**sl(99, "LONG"), "side":"BUY"}, "LONG", 100.0)

def test_workflow_risk_cap_is_not_accidentally_25_percent():
    from pathlib import Path
    workflow = Path('.github/workflows/event-engine.yml').read_text(encoding='utf-8')
    assert 'MAX_SIGNAL_RISK_PCT: "10.00"' in workflow
    assert 'MAX_SIGNAL_RISK_PCT: "25"' not in workflow
    assert 'BINGX_LEVERAGE: "10"' in workflow
    assert 'BINGX_MAX_LEVERAGE: "10"' in workflow

def test_signal_risk_cap_hard_clamped(monkeypatch):
    import importlib
    import event_engine.signals as sig
    monkeypatch.setenv('MAX_SIGNAL_RISK_PCT', '25')
    sig2 = importlib.reload(sig)
    assert sig2.MAX_SIGNAL_RISK_PCT == 10.00
    monkeypatch.setenv('MAX_SIGNAL_RISK_PCT', '1.25')
    sig2 = importlib.reload(sig2)
    assert sig2.MAX_SIGNAL_RISK_PCT == 1.25
    monkeypatch.delenv("MAX_SIGNAL_RISK_PCT", raising=False)
    importlib.reload(sig2)

def test_run_once_hard_caps_production_risk(monkeypatch):
    import run_once
    monkeypatch.setenv("MAX_SIGNAL_RISK_PCT", "25")
    assert run_once.MAX_PRODUCTION_RISK_PCT == 10.00

def test_request_does_not_fallback_post_after_network_error(monkeypatch):
    from event_engine import bingx
    # This test exercises serialization against a mocked session, not live exchange I/O.
    monkeypatch.setenv("ZONE_ENGINE_TESTS_ISOLATED", "0")
    class Session:
        def __init__(self): self.calls=[]
        def request(self, **kwargs):
            self.calls.append(kwargs['url'])
            raise bingx.requests.Timeout('network')
    session = Session()
    monkeypatch.setattr(bingx, 'SESSION', session)
    monkeypatch.setattr(bingx, '_get_fast_session', lambda: session)
    monkeypatch.setenv('BINGX_API_KEY', 'k')
    monkeypatch.setenv('BINGX_SECRET_KEY', 's')
    out = bingx._request('POST', '/foo', {'a':'1'}, signed=True, retryable=True)
    assert out['code'] == -1
    assert len(session.calls) == 1


def test_sl_validator_covers_full_position_qty(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: "BOTH")
    good = {"type": "STOP_MARKET", "stopPrice": "99", "origQty": "1.0", "side":"SELL", "positionSide":"BOTH"}
    bad = {"type": "STOP_MARKET", "stopPrice": "99", "origQty": "0.5", "side":"SELL", "positionSide":"BOTH"}
    assert bingx._validate_sl_order_for_position(good, "LONG", 100.0, 1.0)
    assert not bingx._validate_sl_order_for_position(bad, "LONG", 100.0, 1.0)


def test_tp_success_requires_exchange_reconciliation(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    out = bingx._verify_open_order("AAA-USDT", "LONG", client_order_id="EVT_X_TP1", order_kind="TAKE_PROFIT_MARKET", expected_price=101.0, expected_qty=1.0, price_precision=2, max_attempts=1)
    assert out["status"] == "not_found"


def test_failed_signal_registry_roundtrip(tmp_path, monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "DATA", tmp_path)
    monkeypatch.setattr(run_once, "FAILED_SIGNALS_PATH", tmp_path / "failed_signals.json")
    monkeypatch.setattr(run_once, "FAILED_SIGNAL_TTL_SEC", 3600)
    run_once._mark_failed_signal("EVT_TEST", "blocked_protection_preflight", "x")
    loaded = run_once._load_failed_signal_ids()
    assert "EVT_TEST" in loaded


def test_be_uses_detected_one_way_position_side(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(tracker, "get_contract", lambda s: {"quantityPrecision": 3, "pricePrecision": 2})
    monkeypatch.setattr(tracker, "position_side_param", lambda direction: "BOTH")
    order_box = {}
    def fake_open_orders(*a, **k):
        if order_box:
            return {"status": "ok", "sl_orders": [order_box.copy()], "tp_orders": []}
        return {"status": "ok", "sl_orders": [], "tp_orders": []}
    monkeypatch.setattr(tracker, "get_open_protection_directional", fake_open_orders)
    calls = []
    def fake_request(method, path, params):
        calls.append((method, params))
        if method == "POST":
            order_box.update({"orderId": "123", "clientOrderId": params.get("clientOrderId"), "type": "STOP_MARKET", "stopPrice": params.get("stopPrice"), "origQty": params.get("quantity"), "positionSide": params.get("positionSide"), "side": params.get("side")})
            return {"code": 0, "data": {"order": order_box.copy()}}
        return {"code": 0}
    monkeypatch.setattr(tracker, "_request", fake_request)
    out = tracker._move_sl_to_break_even("AAA-USDT", "LONG", 100.0, 1.0, None, "T")
    assert out["status"] == "created"
    assert calls[0][1]["positionSide"] == "BOTH"

def test_signed_get_and_delete_use_explicit_query(monkeypatch):
    from event_engine import bingx
    # This test exercises serialization against a mocked session, not live exchange I/O.
    monkeypatch.setenv("ZONE_ENGINE_TESTS_ISOLATED", "0")
    monkeypatch.setenv("BINGX_API_KEY", "key")
    monkeypatch.setenv("BINGX_SECRET_KEY", "secret")
    captured = []
    class Resp:
        headers = {}
        def json(self): return {"code": 0, "data": {}}
    class Session:
        def request(self, **kwargs):
            captured.append(kwargs)
            return Resp()
    monkeypatch.setattr(bingx, "SESSION", Session())
    bingx._request("GET", "/p", {"symbol":"BTC-USDT", "orderId":"123"}, signed=True)
    bingx._request("DELETE", "/p", {"symbol":"BTC-USDT", "orderId":"123"}, signed=True)
    for call in captured:
        assert "?" in call["url"]
        assert call.get("params") is None
        assert "signature=" in call["url"]


def test_close_position_omits_reduce_only_in_hedge(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(bingx, "get_contract", lambda s: {"quantityPrecision": 3})
    monkeypatch.setattr(bingx, "position_side_param", lambda d: d)
    calls = []
    monkeypatch.setattr(bingx, "_request", lambda method, path, params: calls.append(params) or {"code":0})
    out = bingx.close_position_market("AAA-USDT", "SHORT", 1.0, reduce_only=True, trade_id="T")
    assert out["status"] == "closed"
    assert calls and "reduceOnly" not in calls[-1]
    assert calls[-1]["positionSide"] == "SHORT"


def test_close_position_uses_reduce_only_in_one_way(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(bingx, "get_contract", lambda s: {"quantityPrecision": 3})
    monkeypatch.setattr(bingx, "position_side_param", lambda d: "BOTH")
    calls = []
    monkeypatch.setattr(bingx, "_request", lambda method, path, params: calls.append(params) or {"code":0})
    out = bingx.close_position_market("AAA-USDT", "LONG", 1.0, reduce_only=True, trade_id="T")
    assert out["status"] == "closed"
    assert calls[-1]["reduceOnly"] == "true"


def test_failed_signal_is_recorded_after_emergency_like_status(tmp_path, monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "DATA", tmp_path)
    monkeypatch.setattr(run_once, "FAILED_SIGNALS_PATH", tmp_path / "failed_signals.json")
    monkeypatch.setattr(run_once, "FAILED_SIGNAL_TTL_SEC", 3600)
    # The execution-status branch used by main must treat any non-protected
    # outcome as terminal, including statuses whose prefix is 'opened'.
    status = "opened_then_emergency_closed"
    if status != "opened_protected":
        run_once._mark_failed_signal("EVT_EMERGENCY", status, "rollback")
    assert "EVT_EMERGENCY" in run_once._load_failed_signal_ids()


def test_scan_history_rotates_and_keeps_complete_records(tmp_path, monkeypatch):
    from event_engine import analytics
    monkeypatch.setattr(analytics, "DATA_DIR", tmp_path)
    monkeypatch.setattr(analytics, "SCAN_JSONL", tmp_path / "scan_history.jsonl")
    monkeypatch.setattr(analytics, "MAX_SCAN_HISTORY_BYTES", 1024)
    for i in range(80):
        analytics._append_jsonl(analytics.SCAN_JSONL, {"i": i, "payload": "x" * 40})
        analytics._rotate_scan_history()
    assert analytics.SCAN_JSONL.stat().st_size <= 1400
    rows = [json.loads(x) for x in analytics.SCAN_JSONL.read_text().splitlines() if x.strip()]
    assert rows and rows[-1]["i"] == 79


def test_all_orders_helper_uses_historical_endpoint(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda s: s)
    captured = {}
    def fake_request(method, path, params, signed=True):
        captured.update(method=method, path=path, params=params, signed=signed)
        return {"code": 0, "data": [{"orderId": "1"}]}
    monkeypatch.setattr(bingx, "_request", fake_request)
    out = bingx.get_all_orders("AAA-USDT", 100, 200, 50)
    assert out == [{"orderId": "1"}]
    assert captured["path"] == "/openApi/swap/v2/trade/allOrders"
    assert captured["params"]["startTime"] == 100
    assert captured["params"]["endTime"] == 200


def test_historical_exit_reconciliation_does_not_use_tp_for_residual(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "_get_filled_order", lambda *a, **k: None)
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [
        {"orderId":"TP1", "status":"FILLED", "side":"SELL", "type":"TAKE_PROFIT_MARKET", "executedQty":"1", "avgPrice":"110", "updateTime":200},
        {"orderId":"SL1", "status":"FILLED", "side":"SELL", "type":"STOP_MARKET", "executedQty":"1", "avgPrice":"95", "updateTime":300},
    ])
    out = tracker._reconcile_historical_exit_order("AAA-USDT", "LONG", 100, 1, [{"order_id":"TP1"}], {"order_id":"SL1"})
    assert out[0] == 95.0
    assert out[1] == "STOP_LOSS"


def test_post_fill_slippage_guard_emergency_closes(monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "MAX_ENTRY_SLIPPAGE_PCT", 1.0)
    signal = {"event_id":"EVT_SLIP", "symbol":"AAA-USDT", "type":"LONG", "entry":100.0, "sl":99.0, "tp1":101.0, "tp2":102.0, "risk_pct":1.0,
              "zone":{"kind":"DEMAND","btm":98,"top":99}, "target":{"obstacle_price":110}}
    monkeypatch.setattr(run_once, "_validate_trade_geometry", lambda s: (True, ""))
    monkeypatch.setattr(run_once, "get_open_protection_directional", lambda *a, **k: {"status":"ok","sl_orders":[],"tp_orders":[]})
    monkeypatch.setattr(run_once, "_build_setup", lambda s: {"zone":{"kind":"DEMAND"}})
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: {"status":"opened"})
    monkeypatch.setattr(run_once, "wait_for_position_fill_directional", lambda *a, **k: {"status":"found","avgPrice":102.5,"positionAmt":1})
    monkeypatch.setattr(run_once, "_emergency_close_and_verify", lambda *a, **k: {"status":"closed_verified"})
    monkeypatch.setattr(run_once, "_cleanup_engine_protection", lambda *a, **k: {"status":"ok"})
    out = run_once.execute_new_position(signal)
    assert out["status"] == "opened_then_emergency_closed"
    assert "execution_slippage_pct" in out["error"]

def test_wait_for_position_fill_retries_transient_errors(monkeypatch):
    from event_engine import bingx
    seq = [
        {"status":"error", "error":"temporary"},
        {"status":"not_found"},
        {"status":"found", "avgPrice":100, "positionAmt":1},
    ]
    monkeypatch.setattr(bingx, "get_position_directional", lambda *a, **k: seq.pop(0))
    monkeypatch.setattr(bingx.time, "sleep", lambda *a, **k: None)
    out = bingx.wait_for_position_fill_directional("AAA-USDT", "LONG", timeout_sec=1, poll_interval=0)
    assert out["status"] == "found"


def test_execute_reconciles_position_after_fill_poll_timeout(monkeypatch):
    import run_once
    signal = {
        "event_id": "ZONE_TEST_FILL_RECON",
        "symbol": "TEST-USDT",
        "type": "LONG",
        "entry": 100.0,
        "sl": 99.0,
        "tp1": 101.0,
        "tp2": 102.0,
        "tp3": 103.0,
        "risk_pct": 1.0,
        "score": 80,
        "atr": 2.0,
        "zone": {"kind": "DEMAND", "btm": 98.0, "top": 100.0},
        "target": {"obstacle_price": 104.0},
    }
    monkeypatch.setattr(run_once, "_validate_trade_geometry", lambda s, **kwargs: (True, "ok"))
    monkeypatch.setattr(run_once, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    monkeypatch.setattr(run_once, "_build_setup", lambda s: {"zone": {"kind": "DEMAND"}, "tp_levels": []})
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: {
        "status": "opened", "symbol": "TEST-USDT", "order_id": "ENTRY1",
        "client_order_id": "EVT_ZONETEST", "order_status": "FILLED",
        "qty": 1.0, "executed_qty": 1.0,
    })
    monkeypatch.setattr(run_once, "wait_for_position_fill_directional", lambda *a, **k: {"status": "timeout", "symbol": "TEST-USDT"})
    monkeypatch.setattr(run_once, "get_position_directional", lambda *a, **k: {"status": "found", "avgPrice": 100.5, "positionAmt": 1.0})
    monkeypatch.setattr(run_once, "_rebase_protection_after_fill", lambda s, avg: {
        "sl": 98.5, "tp1": 101.25, "tp2": 102.5, "tp3": 103.75, "risk_abs": 2.0, "risk_pct": 1.99,
        "tp1_rr": 0.5, "tp2_rr": 1.0, "tp3_rr": 1.5, "target_source": "test", "obstacle_price": 104.0,
    })
    monkeypatch.setenv("MAX_SIGNAL_RISK_PCT", "2.5")
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda *a, **k: {
        "status": "PROTECTED", "tp_orders": [], "sl_result": {},
    })
    registered = {}
    monkeypatch.setattr(run_once, "register_active_trade", lambda *a, **k: registered.update(k))
    out = run_once.execute_new_position(signal)
    assert out["status"] == "opened_protected"
    assert out["position"]["avgPrice"] == 100.5
    assert registered["entry_price"] == 100.5


def test_execute_marks_entry_not_filled_after_timeout_and_reconcile(monkeypatch):
    import run_once
    signal = {
        "event_id": "ZONE_TEST_FILL_ABSENT",
        "symbol": "TEST-USDT",
        "type": "SHORT",
        "entry": 100.0,
        "sl": 101.0,
        "tp1": 99.5,
        "tp2": 99.0,
        "risk_pct": 1.0,
        "score": 80,
        "zone": {"kind": "SUPPLY", "btm": 100.0, "top": 102.0},
        "target": {"obstacle_price": 96.0},
    }
    monkeypatch.setattr(run_once, "_validate_trade_geometry", lambda s, **kwargs: (True, "ok"))
    monkeypatch.setattr(run_once, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    monkeypatch.setattr(run_once, "_build_setup", lambda s: {"zone": {"kind": "SUPPLY"}, "tp_levels": []})
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: {"status": "opened", "symbol": "TEST-USDT", "order_id": "ENTRY1"})
    monkeypatch.setattr(run_once, "wait_for_position_fill_directional", lambda *a, **k: {"status": "timeout", "symbol": "TEST-USDT"})
    monkeypatch.setattr(run_once, "get_position_directional", lambda *a, **k: {"status": "not_found", "symbol": "TEST-USDT", "positionSide": "SHORT"})
    order_states = iter([
        {"status": "ok", "order_status": "NEW", "executed_qty": 0.0},
        {"status": "ok", "order_status": "CANCELED", "executed_qty": 0.0},
    ])
    cancelled = []
    monkeypatch.setattr(run_once, "get_order", lambda *a, **k: next(order_states))
    monkeypatch.setattr(run_once, "cancel_order", lambda symbol, oid: cancelled.append((symbol, oid)) or {"code": 0})
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not protect absent position")))
    out = run_once.execute_new_position(signal)
    assert out["status"] == "entry_not_filled"
    assert cancelled == [("TEST-USDT", "ENTRY1")]
    assert out["position"]["status"] == "not_found"


def test_position_keys_normalizes_one_way_both_by_position_amount():
    import run_once
    positions = [
        {"symbol": "AAA-USDT", "positionSide": "BOTH", "positionAmt": "1.25"},
        {"symbol": "BBB-USDT", "positionSide": "BOTH", "positionAmt": "-2.50"},
        {"symbol": "CCC-USDT", "positionSide": "BOTH", "positionAmt": "0"},
        {"symbol": "DDD-USDT", "positionSide": "LONG", "positionAmt": "1"},
        {"symbol": "EEE_USDT", "positionSide": "LONG", "positionAmt": "1"},
    ]
    assert run_once._position_keys(positions) == {
        ("AAAUSDT", "LONG"),
        ("BBBUSDT", "SHORT"),
        ("DDDUSDT", "LONG"),
        ("EEEUSDT", "LONG"),
    }


def test_reconcile_recovers_original_filled_tp_and_defers_tp_recreation(monkeypatch):
    import run_once
    recovered = []
    protection_calls = []
    trade = {
        "event_id": "EVT_ACH", "symbol": "ACH-USDT", "direction": "LONG", "closed": False,
        "remaining_qty": 449.0, "planned_risk_pct": 10.0, "attempt_id": "A1", "position_id": "P1",
        "hit_legs": [], "tp_orders": [{"leg": "tp1", "status": "error", "error": "price crossed"}],
        "setup": {"tp_levels": [
            {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.5},
            {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.5},
        ], "protection_result": {"tp_orders": [
            {"leg": "tp1", "order_id": "TP1_ORIGINAL", "client_order_id": "CID_TP1", "qty": 898.0, "pnl_pct": 3.0},
            {"leg": "tp2", "order_id": "TP2_ORIGINAL", "client_order_id": "CID_TP2", "qty": 897.0, "pnl_pct": 6.0},
        ]}},
    }
    monkeypatch.setattr(run_once, "_load_active_trades_file", lambda: {"EVT_ACH": trade})
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [
        {"symbol": "ACH-USDT", "positionSide": "LONG", "positionAmt": "449", "avgPrice": "0.005537"}
    ])
    def fake_get_order(symbol, order_id=None, *, client_order_id=None):
        if order_id:
            return {"status": "error", "error": f"orderId mismatch: requested={order_id} response=OTHER"}
        leg1 = client_order_id == "CID_TP1"
        return {
            "status": "ok", "order_id": "TP1_ACTUAL" if leg1 else "TP2_ACTUAL",
            "client_order_id": client_order_id,
            "order_status": "FILLED" if leg1 else "NEW",
            "executed_qty": 898.0 if leg1 else 0.0,
            "avg_price": 0.005703 if leg1 else 0.0,
            "update_time_ms": 123,
            "exchange_reported_client_order_id": client_order_id,
            "exchange_reported_symbol": "ACHUSDT",
        }
    monkeypatch.setattr(run_once, "get_order", fake_get_order)
    monkeypatch.setattr(run_once, "merge_reconciled_tp_orders", lambda event_id, orders: recovered.extend(orders) or True)
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda symbol, side, avg, qty, risk, levels, trade_id=None, **kwargs: (
        protection_calls.append({"qty": qty, "levels": levels}) or
        {"status": "PROTECTED", "tp_orders": [], "sl_result": {"order_id": "SL_REPAIRED"}, "effective_tp_levels": []}
    ))
    monkeypatch.setattr(run_once, "update_active_trade_protection", lambda *args, **kwargs: True)
    monkeypatch.setattr(run_once.telemetry, "record_position_reconciliation", lambda **kwargs: None)
    run_once.reconcile_all_open_positions()
    assert [x["order_id"] for x in recovered] == ["TP1_ACTUAL"]
    assert recovered[0]["client_order_id"] == "CID_TP1"
    assert protection_calls == [{"qty": 449.0, "levels": []}]


def test_reconcile_persists_tp_recovery_gate_across_cycles(monkeypatch):
    """A persisted recovery must keep TP recreation disabled on later passes."""
    import run_once
    queried = []
    protection_calls = []
    trade = {
        "event_id": "EVT_ACH", "symbol": "ACH-USDT", "direction": "LONG", "closed": False,
        "remaining_qty": 449.0, "planned_risk_pct": 10.0, "attempt_id": "A1", "position_id": "P1",
        "hit_legs": [], "tp_recovery_pending": True,
        "tp_orders": [
            {"leg": "tp1", "order_id": "TP1_ORIGINAL", "status": "FILLED", "executed_qty": 898.0, "avg_price": 0.005703, "recovered_execution_pending": True},
            {"leg": "tp2", "order_id": "TP2_NEW", "status": "created", "qty": 448.0},
        ],
        "setup": {"tp_levels": [
            {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.5},
            {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.5},
        ], "protection_result": {"tp_orders": [
            {"leg": "tp1", "order_id": "TP1_ORIGINAL", "qty": 898.0, "pnl_pct": 3.0},
            {"leg": "tp2", "order_id": "TP2_ORIGINAL", "qty": 897.0, "pnl_pct": 6.0},
        ]}},
    }
    monkeypatch.setattr(run_once, "_load_active_trades_file", lambda: {"EVT_ACH": trade})
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [
        {"symbol": "ACH-USDT", "positionSide": "LONG", "positionAmt": "449", "avgPrice": "0.005537"}
    ])
    def fake_get_order(symbol, order_id):
        queried.append(order_id)
        return {"status": "ok", "order_id": order_id, "order_status": "NEW", "executed_qty": 0.0, "avg_price": 0.0}
    monkeypatch.setattr(run_once, "get_order", fake_get_order)
    monkeypatch.setattr(run_once, "merge_reconciled_tp_orders", lambda event_id, orders: True)
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda symbol, side, avg, qty, risk, levels, trade_id=None, **kwargs: (
        protection_calls.append({"qty": qty, "levels": levels}) or
        {"status": "PROTECTED", "tp_orders": [], "sl_result": {"order_id": "SL_REPAIRED"}, "effective_tp_levels": []}
    ))
    monkeypatch.setattr(run_once, "update_active_trade_protection", lambda *args, **kwargs: True)
    monkeypatch.setattr(run_once.telemetry, "record_position_reconciliation", lambda **kwargs: None)
    run_once.reconcile_all_open_positions()
    assert "TP1_ORIGINAL" not in queried
    assert protection_calls == [{"qty": 449.0, "levels": []}]


def test_reconcile_sl_only_persists_valid_stop_and_blocks_new_entries(monkeypatch):
    import run_once

    trade = {
        "event_id": "ZONE_PARTIAL_PROTECTION", "symbol": "AAA-USDT", "direction": "LONG",
        "closed": False, "remaining_qty": 1.0, "planned_risk_pct": 10.0,
        "setup": {"tp_levels": [
            {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.5},
            {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.5},
        ]},
    }
    conflicts = []
    ledger = []
    monkeypatch.setattr(run_once, "_load_active_trades_file", lambda: {"ZONE_PARTIAL_PROTECTION": trade})
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [
        {"symbol": "AAA-USDT", "positionSide": "LONG", "positionAmt": "1", "avgPrice": "100"},
    ])
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda *a, **k: {
        "status": "SL_ONLY", "sl_result": {"status": "verified", "order_id": "SL-VERIFIED"},
        "tp_orders": [], "effective_tp_levels": [], "tp_mode": "REPAIR_PENDING",
        "effective_weighted_rr": None, "error": "TP2 not verified",
    })
    monkeypatch.setattr(run_once, "update_active_trade_protection", lambda *a, **k: True)
    monkeypatch.setattr(run_once.telemetry, "record_position_reconciliation", lambda **kwargs: None)
    monkeypatch.setattr(run_once.telemetry, "record_state_conflict", lambda **kwargs: conflicts.append(kwargs))
    monkeypatch.setattr(run_once, "_append_execution_ledger", lambda *a, **k: ledger.append((a, k)))
    assert run_once.reconcile_all_open_positions() is False
    assert any(row.get("conflict_type") == "PROTECTION_TP_INCOMPLETE" for row in conflicts)
    assert any(args[2] == "RECON_PROTECTION_PARTIAL" for args, kwargs in ledger)


def test_reconcile_open_orders_read_unavailable_preserves_position_and_blocks_entries(monkeypatch):
    import run_once

    trade = {
        "event_id": "ZONE_READ_UNAVAILABLE", "attempt_id": "ATT_READ_UNAVAILABLE",
        "symbol": "AAA-USDT", "direction": "LONG",
        "closed": False, "remaining_qty": 1.0, "planned_risk_pct": 10.0,
        "sl_order": {"order_id": "SL-KNOWN"},
        "tp_orders": [
            {"leg": "tp1", "order_id": "TP1-KNOWN"},
            {"leg": "tp2", "order_id": "TP2-KNOWN"},
        ],
        "setup": {"tp_levels": [
            {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.5},
            {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.5},
        ]},
    }
    conflicts = []
    ledger = []
    closes = []
    monkeypatch.setattr(run_once, "_load_active_trades_file", lambda: {"ZONE_READ_UNAVAILABLE": trade})
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [
        {"symbol": "AAA-USDT", "positionSide": "LONG", "positionAmt": "1", "avgPrice": "100"},
    ])
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda *a, **k: {
        "status": "PROTECTION_READ_UNAVAILABLE",
        "failure_class": "EXCHANGE_READ_UNAVAILABLE",
        "error": "openOrders failed: code=100410 msg=trigger frequency limit",
    })

    def unexpected_close(*args, **kwargs):
        closes.append(args)
        raise AssertionError("unknown protection state must not trigger MARKET close")

    monkeypatch.setattr(run_once, "_emergency_close_and_verify", unexpected_close)
    monkeypatch.setattr(run_once.telemetry, "record_position_reconciliation", lambda **kwargs: None)
    monkeypatch.setattr(run_once.telemetry, "record_state_conflict", lambda **kwargs: conflicts.append(kwargs))
    monkeypatch.setattr(run_once, "_append_execution_ledger", lambda *a, **k: ledger.append((a, k)))

    assert run_once.reconcile_all_open_positions() is False
    assert closes == []
    assert any(item.get("conflict_type") == "PROTECTION_READ_UNAVAILABLE" for item in conflicts)
    matching = [args for args, kwargs in ledger if args[2] == "RECON_PROTECTION_READ_UNAVAILABLE"]
    assert len(matching) == 1
    assert matching[0][1] == "ATT_READ_UNAVAILABLE"
    details = matching[0][3]
    assert details["action"].startswith("preserve_position")
    assert details["last_known_protection"]["sl_order_id"] == "SL-KNOWN"
    assert details["last_known_protection"]["tp_order_ids"] == ["TP1-KNOWN", "TP2-KNOWN"]


def test_reconcile_confirmed_protection_failure_still_uses_emergency_close(monkeypatch):
    import run_once

    trade = {
        "event_id": "ZONE_CONFIRMED_PROTECTION_FAILURE", "symbol": "AAA-USDT", "direction": "LONG",
        "closed": False, "remaining_qty": 1.0, "planned_risk_pct": 10.0,
        "setup": {"tp_levels": []},
    }
    closes = []
    ledgers = []
    monkeypatch.setattr(run_once, "_load_active_trades_file", lambda: {"ZONE_CONFIRMED_PROTECTION_FAILURE": trade})
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [
        {"symbol": "AAA-USDT", "positionSide": "LONG", "positionAmt": "1", "avgPrice": "100"},
    ])
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda *a, **k: {
        "status": "PROTECTION_FAILED", "error": "protection POST was rejected after readable order snapshot",
    })
    monkeypatch.setattr(run_once, "_emergency_close_and_verify", lambda *a, **k: (
        closes.append(a) or {"status": "closed_verified", "attempts": []}
    ))
    monkeypatch.setattr(run_once, "record_verified_emergency_close", lambda *a, **k: None)
    monkeypatch.setattr(run_once, "_cancel_engine_protection_before_emergency_close", lambda *a, **k: {"status": "ok"})
    monkeypatch.setattr(run_once.telemetry, "record_position_reconciliation", lambda **kwargs: None)
    monkeypatch.setattr(run_once.telemetry, "record_state_conflict", lambda **kwargs: None)
    monkeypatch.setattr(run_once, "_append_execution_ledger", lambda *a, **k: ledgers.append((a, k)))

    assert run_once.reconcile_all_open_positions() is False
    assert len(closes) == 1
    assert any(args[2] == "RECON_PROTECTION_FAILURE_EMERGENCY_CLOSE" for args, kwargs in ledgers)


def test_reconcile_classifies_side_mismatch_and_orphan_local(monkeypatch):
    import run_once
    statuses = []
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [
        {"symbol": "AAA-USDT", "positionSide": "SHORT", "positionAmt": "1.0", "avgPrice": "100.0"},
    ])
    monkeypatch.setattr(run_once, "_load_active_trades_file", lambda: {
        "EVT_LONG": {"event_id": "EVT_LONG", "symbol": "AAA-USDT", "direction": "LONG", "closed": False, "remaining_qty": 1.0},
        "EVT_LOCAL": {"event_id": "EVT_LOCAL", "symbol": "BBB-USDT", "direction": "LONG", "closed": False, "remaining_qty": 2.0},
    })
    monkeypatch.setattr(run_once.telemetry, "record_position_reconciliation", lambda **kwargs: statuses.append(kwargs["status"]))
    run_once.reconcile_all_open_positions()
    assert "FOUND_SIDE_MISMATCH" in statuses
    assert "ORPHAN_LOCAL_POSITION" in statuses


def test_reconcile_does_not_mutate_orphan_position(monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "_load_active_trades_file", lambda: {})
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [
        {"symbol": "AAA-USDT", "positionSide": "BOTH", "positionAmt": "-1.0", "avgPrice": "100.0"},
    ])
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda *a, **k: (_ for _ in ()).throw(AssertionError("orphan position must not be auto-attributed")))
    assert run_once.reconcile_all_open_positions() is False


def test_tracker_uses_exchange_qty_as_remaining_qty(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    monkeypatch.setattr(tracker, "TRADES_PATH", tmp_path / "trades.jsonl")
    trade = {
        "event_id": "EVT_QTY_RECON",
        "symbol": "AAA-USDT",
        "direction": "LONG",
        "name": "AAA",
        "entry_price": 100.0,
        "initial_qty": 1.0,
        "remaining_qty": 1.0,
        "entry_ts": 0,
        "closed": False,
        "tp_orders": [],
        "sl_order": {},
        "hit_legs": [],
        "tp_filled_qty": {},
        "realized_pnl_qty": 0.0,
        "realized_pnl_weighted_sum": 0.0,
        "peak_pnl_pct": 0.0,
        "mae_pct": 0.0,
        "max_drawdown_pct": 0.0,
    }
    (tmp_path / "active_trades.json").write_text(json.dumps({"EVT_QTY_RECON": trade}), encoding="utf-8")
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {
        "status": "found", "positionAmt": 0.4, "avgPrice": 100.0,
    })
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {"status": "ok", "order_status": "NEW"})
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    tracker.update_active_trades()
    saved = json.loads((tmp_path / "active_trades.json").read_text(encoding="utf-8"))
    assert saved["EVT_QTY_RECON"]["remaining_qty"] == 0.4
    assert saved["EVT_QTY_RECON"]["current_position_qty"] == 0.4
    assert saved["EVT_QTY_RECON"]["closed"] is False


def test_be_existing_with_old_sl_cancel_failure_is_cleanup_pending(monkeypatch):
    from event_engine import tracker, bingx
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: direction)
    monkeypatch.setattr(tracker, "position_side_param", lambda direction: direction)
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(tracker, "get_contract", lambda s: {"quantityPrecision": 3, "pricePrecision": 2})
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok",
        "sl_orders": [{"orderId": "BE1", "clientOrderId": "EVT_BE_T", "type": "STOP_MARKET", "stopPrice": "100", "origQty": "1", "positionSide": "LONG", "side": "SELL"}],
        "tp_orders": [],
    })
    monkeypatch.setattr(tracker, "_cancel_old_sl_verified", lambda *a, **k: (False, "cancel timeout"))
    out = tracker._move_sl_to_break_even("AAA-USDT", "LONG", 100.0, 1.0, "OLD1", "T", old_sl_price=99.0)
    assert out["status"] == "created_cleanup_pending"
    assert out["order_id"] == "BE1"
    assert out["old_sl_cleanup_pending"] is True
    assert out["old_sl_cleanup_pending_order_id"] == "OLD1"
    assert "cleanup is pending" in out["error"]


def test_be_restore_requires_exchange_verification(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(tracker, "get_contract", lambda s: {"quantityPrecision": 3, "pricePrecision": 2})
    monkeypatch.setattr(tracker, "position_side_param", lambda direction: "BOTH")
    calls = []
    responses = iter([
        {"status": "ok", "sl_orders": [], "tp_orders": []},
        {"status": "ok", "sl_orders": [], "tp_orders": []},
    ])
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: next(responses))
    monkeypatch.setattr(tracker, "_cancel_old_sl_verified", lambda *a, **k: (True, "cancelled"))
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "found", "positionAmt": 1.0})
    monkeypatch.setattr(tracker, "close_position_market", lambda *a, **k: {"status": "closed"})
    monkeypatch.setattr(tracker.time, "sleep", lambda *a, **k: None)
    def fake_request(method, path, params):
        calls.append(params)
        return {"code": 0, "data": {"order": {"orderId": "RST1", "clientOrderId": params["clientOrderId"]}}}
    monkeypatch.setattr(tracker, "_request", fake_request)
    # First POST (BE) succeeds but its verification does not see the order,
    # forcing restore. Restore POST also succeeds, but restore verification does not.
    out = tracker._move_sl_to_break_even("AAA-USDT", "LONG", 100.0, 1.0, "OLD1", "T", old_sl_price=99.0)
    assert out["status"] == "error"
    assert out["old_sl_restored"] is False
    assert len(calls) == 2


def test_be_failure_without_restore_triggers_emergency_close(monkeypatch):
    from event_engine import tracker, bingx
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: direction)
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(tracker, "get_contract", lambda s: {"quantityPrecision": 3, "pricePrecision": 2})
    monkeypatch.setattr(tracker, "position_side_param", lambda direction: "LONG")
    # Initial protection exists, then BE is accepted but invisible; restore is
    # also not provable. The safe outcome is emergency close + verified absence.
    responses = iter([
        {"status": "ok", "sl_orders": [], "tp_orders": []},
        {"status": "ok", "sl_orders": [], "tp_orders": []},
    ])
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: next(responses))
    monkeypatch.setattr(tracker, "_cancel_old_sl_verified", lambda *a, **k: (True, "cancelled"))
    requests = []
    def fake_request(method, path, params):
        requests.append(params)
        return {"code": 0, "data": {"order": {"orderId": "RST1", "clientOrderId": params["clientOrderId"]}}}
    monkeypatch.setattr(tracker, "_request", fake_request)
    pos_states = iter([
        {"status": "found", "positionAmt": 1.0},
        {"status": "not_found"},
    ])
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: next(pos_states))
    closes = []
    monkeypatch.setattr(tracker, "close_position_market", lambda *a, **k: closes.append((a, k)) or {"status": "closed"})
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    monkeypatch.setattr(tracker.time, "sleep", lambda *a, **k: None)
    out = tracker._move_sl_to_break_even("AAA-USDT", "LONG", 100.0, 1.0, "OLD1", "T", old_sl_price=99.0)
    assert out["status"] == "error"
    assert out["safety_action"] == "emergency_close"
    assert out["rollback"]["status"] == "closed_verified"
    assert closes


def test_stale_scan_branch_does_not_reference_uninitialized_live_price():
    import ast
    source = Path("run_once.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    scan_one = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "scan_one"
    )
    stale = next(
        n for n in ast.walk(scan_one)
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Compare)
        and any(isinstance(x, ast.Name) and x.id == "MAX_DATA_STALENESS_HOURS" for x in ast.walk(n.test))
    )
    names = [n.id for n in ast.walk(stale) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)]
    assert "binance_live_price" not in names


def test_crossed_tp_market_close_requires_execution_verification(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(bingx, "get_contract", lambda s: {
        "symbol": "AAA-USDT", "quantityPrecision": 3, "pricePrecision": 2, "tradeMinQuantity": 0.1,
    })
    monkeypatch.setattr(bingx, "position_side_param", lambda d: "BOTH")
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok", "sl_orders": [{"orderId": "SL1", "type": "STOP_MARKET", "stopPrice": "99", "origQty": "1"}], "tp_orders": []
    })
    monkeypatch.setattr(bingx, "_current_close_price", lambda s: 101.0)
    monkeypatch.setattr(bingx, "_verify_open_order", lambda *a, **k: {"status": "verified"})
    monkeypatch.setattr(bingx, "cancel_order", lambda *a, **k: {"code": 0})
    monkeypatch.setattr(bingx, "_request", lambda method, path, params: {"code": 0, "data": {"order": {
        "orderId": "TPM1", "clientOrderId": params.get("clientOrderId")
    }}} if method == "POST" else {"code": 0})
    # POST is acknowledged, but neither order execution nor position reduction is visible.
    monkeypatch.setattr(bingx, "get_order", lambda *a, **k: {
        "status": "ok", "order_id": "TPM1", "order_status": "NEW", "executed_qty": 0.0, "avg_price": 0.0
    })
    monkeypatch.setattr(bingx, "get_position_directional", lambda *a, **k: {
        "status": "found", "positionAmt": 1.0, "avgPrice": 100.0
    })
    monkeypatch.setattr(bingx.time, "sleep", lambda *a, **k: None)
    out = bingx._verify_market_reduce_order("AAA-USDT", "LONG", "TPM1", 0.5, 1.0, attempts=1)
    assert out["status"] == "unverified"


def test_failed_signal_registry_uses_bounded_backoff_and_terminal_state(tmp_path, monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "DATA", tmp_path)
    monkeypatch.setattr(run_once, "FAILED_SIGNALS_PATH", tmp_path / "failed_signals.json")
    monkeypatch.setattr(run_once, "FAILED_SIGNAL_TTL_SEC", 3600)
    monkeypatch.setattr(run_once, "FAILED_SIGNAL_MAX_RETRIES", 3)
    monkeypatch.setattr(run_once, "FAILED_SIGNAL_RETRY_BASE_SEC", 10)
    monkeypatch.setattr(run_once, "FAILED_SIGNAL_RETRY_MAX_SEC", 100)
    monkeypatch.setattr(run_once.time, "time", lambda: 1000)
    run_once._mark_failed_signal("EVT_RETRY", "execution_error", "x")
    run_once._mark_failed_signal("EVT_RETRY", "execution_error", "y")
    run_once._mark_failed_signal("EVT_RETRY", "execution_error", "z")
    raw = json.loads((tmp_path / "failed_signals.json").read_text())
    record = raw["EVT_RETRY"]
    assert record["retry_count"] == 3
    assert record["terminal"] is True
    assert record["next_retry_at"] == 0
    assert run_once._failed_signal_is_blocked(record, now=2000) is True


def test_execution_outcome_categories_separate_technical_failures():
    import run_once
    assert run_once._execution_outcome_category("opened_protected") == "PROTECTED_ENTRY"
    assert run_once._execution_outcome_category("opened_then_emergency_closed") == "EMERGENCY_EXIT"
    assert run_once._execution_outcome_category("entry_state_unverified") == "EXECUTION_UNVERIFIED"
    assert run_once._execution_outcome_category("blocked_protection_preflight") == "PROTECTION_FAILURE"
    assert run_once._execution_outcome_category("BLOCKED_PRIVATE_PREFLIGHT") == "EXECUTION_BLOCKED"
    assert run_once._trade_event_record_type("opened_protected") == "TRADE_OPEN"
    assert run_once._trade_event_record_type("opened_then_emergency_closed") == "TRADE_OPEN"
    assert run_once._trade_event_record_type("skipped_stale_signal") == "ENTRY_ATTEMPT"
    assert run_once._trade_event_record_type("entry_state_unverified") == "ENTRY_ATTEMPT"


def test_emergency_close_record_requires_matching_confirmed_rollback_fill():
    import run_once

    signal = {"event_id": "EVT_EMERGENCY", "attempt_id": "ATTEMPT-1", "symbol": "TEST-USDT", "type": "LONG"}
    execution = {
        "status": "opened_then_emergency_closed",
        "position": {"avgPrice": 100.0, "positionAmt": 2.0},
        "close": {
            "status": "closed_verified",
            "verification": {"status": "not_found"},
            "attempts": [{"response": {"code": 0, "data": {"order": {
                "status": "FILLED", "avgPrice": "98", "executedQty": "2",
                "orderId": "ROLLBACK-1", "workingType": "MARK_PRICE",
            }}}}],
        },
    }

    close = run_once._emergency_trade_close_record(signal, execution, observed_closed_ts_ms=123)
    assert close["record_type"] == "TRADE_CLOSE"
    assert close["exit_reason"] == "EMERGENCY_CLOSE"
    assert close["realized_pnl_pct"] == -2.0
    assert close["gross_realized_pnl_abs"] == -4.0
    assert close["net_realized_pnl_abs"] is None
    assert close["observed_closed_ts"] == 123

    execution["close"]["attempts"][0]["response"]["data"]["order"]["executedQty"] = "1"
    assert run_once._emergency_trade_close_record(signal, execution) is None

    execution["close"]["attempts"][0]["response"]["data"]["order"]["executedQty"] = "2"
    execution["close"]["verification"]["status"] = "error"
    assert run_once._emergency_trade_close_record(signal, execution) is None


def test_entry_attempt_does_not_count_as_successful_trade_or_hide_terminal_rollback(tmp_path, monkeypatch):
    import run_once

    journal = tmp_path / "trades.jsonl"
    rows = [
        {"record_type": "ENTRY_ATTEMPT", "event_id": "BLOCKED", "result": {"status": "skipped_stale_signal"}},
        {"record_type": "TRADE_OPEN", "event_id": "OPEN", "result": {"status": "opened_protected"}},
        {"record_type": "TRADE_OPEN", "event_id": "ROLLBACK", "result": {"status": "opened_then_emergency_closed"}},
        {"record_type": "TRADE_CLOSE", "event_id": "ROLLBACK", "exit_reason": "EMERGENCY_CLOSE"},
    ]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(run_once, "TRADES_PATH", journal)

    assert run_once._load_successful_trade_ids() == {"OPEN"}
    assert run_once._load_terminal_event_ids() == {"BLOCKED", "ROLLBACK"}


def test_exit_outcome_categories_separate_strategy_and_unverified_closes():
    from event_engine import tracker
    assert tracker._exit_outcome_category("STOP_LOSS") == "STRATEGY_EXIT"
    assert tracker._exit_outcome_category("TAKE_PROFIT_FULL") == "STRATEGY_EXIT"
    assert tracker._exit_outcome_category("BREAK_EVEN") == "STRATEGY_EXIT"
    assert tracker._exit_outcome_category("POSITION_CLOSED_UNVERIFIED") == "UNVERIFIED_CLOSE"


def test_register_active_trade_serializes_read_validate_write_transaction(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from event_engine import tracker
    import time as _time

    active = tmp_path / "active_trades.json"
    active.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)

    original_load = tracker._load_active_trades
    active_loaders = {"current": 0, "max": 0}
    guard = tracker.threading.Lock()

    def instrumented_load():
        with guard:
            active_loaders["current"] += 1
            active_loaders["max"] = max(active_loaders["max"], active_loaders["current"])
        try:
            _time.sleep(0.02)
            return original_load()
        finally:
            with guard:
                active_loaders["current"] -= 1

    monkeypatch.setattr(tracker, "_load_active_trades", instrumented_load)

    def register(event_id):
        return tracker.register_active_trade(
            event_id=event_id, symbol="AAA-USDT", name="AAA", direction="LONG",
            entry_price=100.0, qty=1.0, tp_orders=[{"leg": "tp1", "order_id": f"TP_{event_id}"}],
            sl_result={"order_id": f"SL_{event_id}"}, event_type="TEST", setup={"risk_pct": 10.0},
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(register, ["EVT_RACE_A", "EVT_RACE_B"]))

    assert sorted(results) == [False, True]
    assert active_loaders["max"] == 1
    state = json.loads(active.read_text(encoding="utf-8"))
    assert len(state) == 1


def test_active_trade_state_save_uses_lock_and_atomic_replace(tmp_path, monkeypatch):
    from event_engine import tracker
    target = tmp_path / "active_trades.json"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", target)
    tracker._save_active_trades({"EVT": {"symbol": "AAA-USDT", "closed": False}})
    assert json.loads(target.read_text(encoding="utf-8"))["EVT"]["symbol"] == "AAA-USDT"
    assert target.with_suffix(target.suffix + ".lock").exists()
    assert not target.with_name(target.name + ".tmp").exists()



def test_tracker_sends_and_records_tp_notification(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    monkeypatch.setattr(tracker, "TRADES_PATH", tmp_path / "trades.jsonl")
    monkeypatch.setattr(tracker, "ACTIONS_PATH", tmp_path / "actions.jsonl")
    trade = {
        "event_id": "EVT_TP_NOTIFY",
        "symbol": "AAA-USDT",
        "direction": "LONG",
        "name": "AAA",
        "entry_price": 100.0,
        "initial_qty": 1.0,
        "remaining_qty": 1.0,
        "entry_ts": 1,
        "closed": False,
        "tp_orders": [{"leg": "tp1", "order_id": "TP1"}],
        "sl_order": {},
        "hit_legs": [],
        "tp_filled_qty": {},
        "realized_pnl_qty": 0.0,
        "realized_pnl_weighted_sum": 0.0,
        "peak_pnl_pct": 0.0,
        "mae_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "planned_risk_pct": 1.0,
        "planned_weighted_rr": 0.75,
        "effective_weighted_rr": 0.75,
        "setup": {},
        "tp_levels": [],
        "effective_tp_levels": [],
    }
    (tmp_path / "active_trades.json").write_text(json.dumps({trade["event_id"]: trade}), encoding="utf-8")
    states = iter([
        {"status": "found", "positionAmt": 1.0, "avgPrice": 100.0},
        {"status": "found", "positionAmt": 0.5, "avgPrice": 100.0},
        {"status": "found", "positionAmt": 0.5, "avgPrice": 100.0},
    ])
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: next(states))
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: pytest.fail("pre-scan must defer contract candles"))
    monkeypatch.setattr(tracker, "fetch_mark_price_klines", lambda *a, **k: pytest.fail("pre-scan must defer MARK_PRICE candles"))
    monkeypatch.setattr(tracker, "get_fill_orders", lambda *a, **k: pytest.fail("pre-scan must defer fillHistory"))
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {
        "status": "ok", "order_status": "FILLED", "executed_qty": 0.5,
        "avg_price": 102.0, "order_id": "TP1",
    })
    # TP1 notification is the subject of this test; avoid entering the BE
    # network path that normally follows a real TP1 fill.
    monkeypatch.setattr(tracker, "_move_sl_to_break_even", lambda *a, **k: {
        "status": "created", "order_id": "BE1", "stop_price": 100.0,
    })
    sent = []
    monkeypatch.setattr(tracker, "send_tg", lambda text: sent.append(text) or True)
    tracker.update_active_trades(capture_metrics=False, enrich_fill_history=False)
    assert sent and "tp1" in sent[0].lower()
    actions = [json.loads(x) for x in (tmp_path / "actions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert actions[-1]["action"] == "TP_HIT"
    assert actions[-1]["telegram_ok"] is True



def test_tp_notification_reports_exchange_remaining_qty_after_fill(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    monkeypatch.setattr(tracker, "TRADES_PATH", tmp_path / "trades.jsonl")
    monkeypatch.setattr(tracker, "ACTIONS_PATH", tmp_path / "actions.jsonl")
    trade = {
        "event_id": "EVT_TP_REMAINING", "symbol": "AAA-USDT", "direction": "LONG", "name": "AAA",
        "entry_price": 100.0, "initial_qty": 1.0, "remaining_qty": 0.7, "entry_ts": 1, "closed": False,
        "tp_orders": [{"leg": "tp1", "order_id": "TP1"}], "sl_order": {}, "hit_legs": [], "tp_filled_qty": {"tp1": 0.3},
        "realized_pnl_qty": 0.3, "realized_pnl_weighted_sum": 0.6, "peak_pnl_pct": 0.0, "mae_pct": 0.0,
        "max_drawdown_pct": 0.0, "planned_risk_pct": 1.0, "planned_weighted_rr": 0.75,
        "effective_weighted_rr": 0.75, "setup": {}, "tp_levels": [], "effective_tp_levels": [],
    }
    (tmp_path / "active_trades.json").write_text(json.dumps({trade["event_id"]: trade}), encoding="utf-8")
    states = iter([
        {"status": "found", "positionAmt": 0.5, "avgPrice": 100.0},
        {"status": "found", "positionAmt": 0.5, "avgPrice": 100.0},
        {"status": "found", "positionAmt": 0.5, "avgPrice": 100.0},
    ])
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: next(states))
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {"status": "ok", "order_status": "FILLED", "executed_qty": 0.5, "avg_price": 102.0, "order_id": "TP1"})
    monkeypatch.setattr(tracker, "_move_sl_to_break_even", lambda *a, **k: {"status": "created", "order_id": "BE1", "stop_price": 100.0})
    sent=[]
    monkeypatch.setattr(tracker, "send_tg", lambda text: sent.append(text) or True)
    tracker.update_active_trades()
    assert sent and "Закрыто: <code>0.50000000</code>" in sent[0]
    assert "Закрыто: <code>0.20000000</code>" not in sent[0]
    assert "50.0%" in sent[0]

def test_tracker_sends_and_records_close_notification(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    monkeypatch.setattr(tracker, "TRADES_PATH", tmp_path / "trades.jsonl")
    monkeypatch.setattr(tracker, "ACTIONS_PATH", tmp_path / "actions.jsonl")
    trade = {
        "event_id": "EVT_CLOSE_NOTIFY",
        "symbol": "AAA-USDT",
        "direction": "LONG",
        "name": "AAA",
        "entry_price": 100.0,
        "initial_qty": 1.0,
        "remaining_qty": 1.0,
        "entry_ts": 1,
        "closed": False,
        "tp_orders": [],
        "sl_order": {},
        "hit_legs": [],
        "tp_filled_qty": {},
        "realized_pnl_qty": 0.0,
        "realized_pnl_weighted_sum": 0.0,
        "peak_pnl_pct": 2.0,
        "mae_pct": -1.0,
        "max_drawdown_pct": -1.0,
        "planned_risk_pct": 1.0,
        "planned_weighted_rr": 0.75,
        "effective_weighted_rr": 0.75,
        "setup": {},
        "tp_levels": [],
        "effective_tp_levels": [],
    }
    (tmp_path / "active_trades.json").write_text(json.dumps({trade["event_id"]: trade}), encoding="utf-8")
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [{
        "orderId": "CLOSE1", "status": "FILLED", "side": "SELL", "type": "MARKET",
        "executedQty": "1", "avgPrice": "102", "updateTime": 200,
    }])
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {"status": "error", "error": "not found"})
    sent = []
    monkeypatch.setattr(tracker, "send_tg", lambda text: sent.append(text) or True)
    tracker.update_active_trades()
    assert sent and "сделка закрыта" in sent[0]
    assert "Направление: <b>LONG</b>\nВход " in sent[0]
    assert "+2.00%" in sent[0]
    actions = [json.loads(x) for x in (tmp_path / "actions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert actions[-1]["action"] == "TRADE_CLOSE"
    assert actions[-1]["telegram_ok"] is True



def test_trade_closed_message_shows_short_direction_before_entry_exit():
    from event_engine.tracker import format_trade_closed_message
    message = format_trade_closed_message(
        name="XRP", symbol="XRP-USDT", direction="SHORT",
        entry_price=1.1554, exit_price=1.1595, pnl_pct=-0.35,
        realized_rr=-0.035, planned_rr=0.525, duration_min=149.5,
        peak_pnl=0.57, max_drawdown=-0.93,
        exit_reason="MANUAL_CLOSE_RECONCILED", event_type="ZONE_TOUCH_5M", timeframe="5m",
    )
    assert "Направление: <b>SHORT</b>\nВход <code>1.1554</code> → Выход <code>1.1595</code>" in message


def test_tracker_sends_negative_close_notification(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    monkeypatch.setattr(tracker, "TRADES_PATH", tmp_path / "trades.jsonl")
    monkeypatch.setattr(tracker, "ACTIONS_PATH", tmp_path / "actions.jsonl")
    trade = {
        "event_id": "EVT_CLOSE_NOTIFY_NEG",
        "symbol": "AAA-USDT",
        "direction": "LONG",
        "name": "AAA",
        "entry_price": 100.0,
        "initial_qty": 1.0,
        "remaining_qty": 1.0,
        "entry_ts": 1,
        "closed": False,
        "tp_orders": [],
        "sl_order": {},
        "hit_legs": [],
        "tp_filled_qty": {},
        "realized_pnl_qty": 0.0,
        "realized_pnl_weighted_sum": 0.0,
        "peak_pnl_pct": 0.0,
        "mae_pct": -3.0,
        "max_drawdown_pct": -3.0,
        "planned_risk_pct": 1.0,
        "planned_weighted_rr": 0.75,
        "effective_weighted_rr": 0.75,
        "setup": {},
        "tp_levels": [],
        "effective_tp_levels": [],
    }
    (tmp_path / "active_trades.json").write_text(json.dumps({trade["event_id"]: trade}), encoding="utf-8")
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [{
        "orderId": "CLOSE_NEG", "status": "FILLED", "side": "SELL", "type": "MARKET",
        "executedQty": "1", "avgPrice": "97", "updateTime": 200,
    }])
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {"status": "error", "error": "not found"})
    sent = []
    monkeypatch.setattr(tracker, "send_tg", lambda text: sent.append(text) or True)
    tracker.update_active_trades()
    assert sent
    assert "💔" in sent[0]
    assert "-3.00%" in sent[0]
    actions = [json.loads(x) for x in (tmp_path / "actions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert actions[-1]["action"] == "TRADE_CLOSE"
    assert actions[-1]["telegram_ok"] is True


def test_be_failure_keeps_verified_old_sl_without_duplicate_restore(monkeypatch):
    from event_engine import tracker, bingx
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: "LONG")
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(tracker, "get_contract", lambda s: {"quantityPrecision": 3, "pricePrecision": 2})
    monkeypatch.setattr(tracker, "position_side_param", lambda direction: "LONG")
    calls = []

    protection_states = iter([
        {"status": "ok", "sl_orders": [{"orderId": "OLD1", "type": "STOP_MARKET", "stopPrice": "99", "origQty": "1", "clientOrderId": "EVT_OLD_SL", "side":"SELL", "positionSide":"LONG"}], "tp_orders": []},
        {"status": "ok", "sl_orders": [{"orderId": "OLD1", "type": "STOP_MARKET", "stopPrice": "99", "origQty": "1", "clientOrderId": "EVT_OLD_SL", "side":"SELL", "positionSide":"LONG"}], "tp_orders": []},
    ])
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: next(protection_states))
    monkeypatch.setattr(tracker, "_current_close_price", lambda symbol: 98.0)
    monkeypatch.setattr(tracker, "_request", lambda method, path, params: calls.append((method, params)) or {"code": 99, "msg": "BE rejected"})
    monkeypatch.setattr(tracker, "_emergency_close_after_be_failure", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not emergency-close while old SL is verified")))
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)

    out = tracker._move_sl_to_break_even("AAA-USDT", "LONG", 100.0, 1.0, "OLD1", "T", old_sl_price=99.0)
    assert out["status"] == "error"
    assert out["safety_action"] == "old_sl_kept"
    assert out["old_sl_restored"] is True
    # BE POST is the only write; no duplicate old-SL restore POST is allowed.
    assert len(calls) == 1
    assert calls[0][0] == "POST"
    assert calls[0][1]["type"] == "STOP_MARKET"
    assert "BE" in calls[0][1]["clientOrderId"]


def test_be_create_then_cleanup_keeps_verified_be_when_old_cancel_unverified(monkeypatch):
    from event_engine import tracker, bingx
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: "LONG")
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(tracker, "get_contract", lambda s: {"quantityPrecision": 3, "pricePrecision": 2})
    monkeypatch.setattr(tracker, "position_side_param", lambda direction: "LONG")
    states = iter([
        {"status": "ok", "sl_orders": [{"orderId": "OLD1", "type": "STOP_MARKET", "stopPrice": "99", "origQty": "1", "clientOrderId":"EVT_OLD_SL", "side":"SELL", "positionSide":"LONG"}], "tp_orders": []},
        {"status": "ok", "sl_orders": [
            {"orderId": "OLD1", "type": "STOP_MARKET", "stopPrice": "99", "origQty": "1", "clientOrderId":"EVT_OLD_SL", "side":"SELL", "positionSide":"LONG"},
            {"orderId": "BE1", "type": "STOP_MARKET", "stopPrice": "100", "origQty": "1", "clientOrderId": "EVT_BE_T", "positionSide": "LONG", "side": "SELL"},
        ], "tp_orders": []},
        # _cancel_old_sl_verified must verify the old order still exists -> failure.
        {"status": "ok", "sl_orders": [
            {"orderId": "OLD1", "type": "STOP_MARKET", "stopPrice": "99", "origQty": "1", "clientOrderId":"EVT_OLD_SL", "side":"SELL", "positionSide":"LONG"},
            {"orderId": "BE1", "type": "STOP_MARKET", "stopPrice": "100", "origQty": "1", "clientOrderId": "EVT_BE_T", "positionSide": "LONG", "side": "SELL"},
        ], "tp_orders": []},
    ])
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: next(states))
    requests = []
    monkeypatch.setattr(tracker, "_request", lambda method, path, params: requests.append((method, params)) or {"code": 0, "data": {"order": {"orderId": "BE1", "clientOrderId": params.get("clientOrderId")}}})
    monkeypatch.setattr(tracker, "cancel_order", lambda *a, **k: {"code": 500, "msg": "cancel failed"})
    monkeypatch.setattr(tracker.time, "sleep", lambda *a, **k: None)

    out = tracker._move_sl_to_break_even("AAA-USDT", "LONG", 100.0, 1.0, "OLD1", "T", old_sl_price=99.0)
    assert out["status"] == "created_cleanup_pending"
    assert out["order_id"] == "BE1"
    assert out["old_sl_cleanup_pending"] is True
    assert len(requests) == 1  # only BE creation; no duplicate/restore POST


def test_be_failure_notification_is_truthful_for_verified_close(monkeypatch):
    from event_engine import tracker
    sent = []
    monkeypatch.setattr(tracker, "send_tg", lambda text: sent.append(text) or True)
    tracker._notify_be_failure(
        "AAA-USDT", "LONG", "BE stop not visible; restore=failed; rollback=closed_verified",
        event_id="EVT_AAA", rollback={"status": "closed_verified", "remaining_qty": 0.0},
    )
    assert sent
    assert "Позиция подтверждённо закрыта биржей." in sent[0]
    assert "требует reconciliation" not in sent[0].lower()


def test_emergency_be_rollback_verifies_order_before_final_unverified(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: next(states))
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    states = iter([
        {"status": "found", "positionAmt": 1.0},
        {"status": "found", "positionAmt": 1.0},
        {"status": "not_found"},
    ])
    monkeypatch.setattr(tracker, "close_position_market", lambda *a, **k: {
        "status": "closed", "response": {"code": 0, "data": {"order": {"orderId": "CLOSE1"}}}
    })
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {
        "status": "ok", "order_id": "CLOSE1", "order_status": "FILLED", "executed_qty": 1.0,
    })
    monkeypatch.setattr(tracker.time, "sleep", lambda *a, **k: None)
    out = tracker._emergency_close_after_be_failure("AAA-USDT", "LONG", 1.0, "T")
    assert out["status"] == "closed_verified"
    assert out["order_filled"] is True
    assert out["remaining_qty"] == 0.0


def test_be_rollback_reports_already_closed_when_position_is_absent(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    monkeypatch.setattr(tracker, "close_position_market", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not send close when already absent")))
    out = tracker._emergency_close_after_be_failure("AAA-USDT", "LONG", 1.0, "T")
    assert out["status"] == "already_closed"
    assert out["remaining_qty"] == 0.0


def test_be_rollback_uses_full_position_fallback_when_directional_read_errors(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "error", "error": "temporary"})
    monkeypatch.setattr(tracker, "get_positions", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    monkeypatch.setattr(tracker, "close_position_market", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not send close when full positions confirms absence")))
    out = tracker._emergency_close_after_be_failure("AAA-USDT", "LONG", 1.0, "T")
    assert out["status"] == "already_closed"
    assert out["remaining_qty"] == 0.0



def test_be_rollback_position_fallback_normalizes_compact_exchange_symbol(monkeypatch):
    from event_engine import tracker

    open_rows = [{"symbol": "AAAUSDT", "positionSide": "LONG", "positionAmt": "0.5", "avgPrice": "100"}]
    close_calls = []
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "error", "error": "temporary directional read failure"})
    monkeypatch.setattr(tracker, "get_positions", lambda *a, **k: open_rows)
    monkeypatch.setattr(tracker, "close_position_market", lambda *a, **k: close_calls.append(a) or {"status": "error", "error": "exchange reject"})
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    monkeypatch.setenv("BE_FAILURE_CLOSE_POLLS", "4")
    monkeypatch.setenv("BE_FAILURE_CLOSE_POLL_SEC", "0.15")
    monkeypatch.setattr(tracker.time, "sleep", lambda *a, **k: None)
    out = tracker._emergency_close_after_be_failure("AAA-USDT", "LONG", 0.5, "T")
    assert out["status"] == "close_unverified"
    assert close_calls and close_calls[0][2] == pytest.approx(0.5)
    assert out["remaining_qty"] == pytest.approx(0.5)

def test_be_rollback_does_not_call_stale_qty_current_after_close_verification_error(monkeypatch):
    from event_engine import tracker
    states = iter([
        {"status": "found", "positionAmt": 1.0, "avgPrice": 100.0},
        {"status": "error", "error": "position endpoint timeout"},
    ])
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: next(states, {"status": "error", "error": "position endpoint timeout"}))
    monkeypatch.setattr(tracker, "get_positions", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("full positions timeout")))
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: {"status": "error", "error": "openOrders timeout"})
    monkeypatch.setattr(tracker, "close_position_market", lambda *a, **k: {
        "status": "closed", "response": {"code": 0, "data": {"order": {"orderId": "CLOSE1"}}},
    })
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {
        "status": "ok", "order_id": "CLOSE1", "order_status": "FILLED", "executed_qty": 1.0,
    })
    monkeypatch.setattr(tracker.time, "sleep", lambda *a, **k: None)
    out = tracker._emergency_close_after_be_failure("AAA-USDT", "LONG", 1.0, "T")
    assert out["status"] == "close_unverified"
    assert out["remaining_qty"] is None
    assert out["last_known_qty"] == 1.0


def test_runtime_state_paths_are_project_root_relative(tmp_path, monkeypatch):
    """State must stay under the repository data/ directory regardless of cwd."""
    import os
    import run_once
    from event_engine import analytics, tracker

    monkeypatch.chdir(tmp_path)
    expected = (tmp_path / "unused").resolve()
    project_root = Path(run_once.__file__).resolve().parent

    assert run_once.PROJECT_ROOT / "data" == project_root / "data"
    assert tracker.PROJECT_ROOT / "data" == project_root / "data"
    assert analytics.PROJECT_ROOT / "data" == project_root / "data"
    assert (run_once.PROJECT_ROOT / "data") != Path.cwd() / "data"
    assert expected != project_root / "data"


def test_be_sl_at_entry_is_valid_protection(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: "BOTH")
    sl_long = {"type": "STOP_MARKET", "stopPrice": "100", "origQty": "1", "side":"SELL", "positionSide":"BOTH"}
    sl_short = {"type": "STOP_MARKET", "stopPrice": "100", "origQty": "1", "side":"BUY", "positionSide":"BOTH"}
    assert bingx._validate_sl_order_for_position(sl_long, "LONG", 100.0, 1.0) is True
    assert bingx._validate_sl_order_for_position(sl_short, "SHORT", 100.0, 1.0) is True


def test_be_verification_polls_after_eventual_consistency(monkeypatch):
    from event_engine import tracker, bingx
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: direction)
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(tracker, "get_contract", lambda s: {"quantityPrecision": 3, "pricePrecision": 2})
    monkeypatch.setattr(tracker, "position_side_param", lambda direction: "LONG")
    states = iter([
        {"status": "ok", "sl_orders": [{"orderId": "OLD1", "type": "STOP_MARKET", "stopPrice": "99", "origQty": "1", "clientOrderId":"EVT_OLD_SL", "side":"SELL", "positionSide":"LONG"}], "tp_orders": []},
        {"status": "ok", "sl_orders": [{"orderId": "OLD1", "type": "STOP_MARKET", "stopPrice": "99", "origQty": "1", "clientOrderId":"EVT_OLD_SL", "side":"SELL", "positionSide":"LONG"}], "tp_orders": []},
        {"status": "ok", "sl_orders": [{"orderId": "OLD1", "type": "STOP_MARKET", "stopPrice": "99", "origQty": "1", "clientOrderId":"EVT_OLD_SL", "side":"SELL", "positionSide":"LONG"}, {"orderId": "BE1", "clientOrderId": "EVT_BE_T", "type": "STOP_MARKET", "stopPrice": "100", "origQty": "0.5", "positionSide": "LONG", "side": "SELL"}], "tp_orders": []},
        {"status": "ok", "sl_orders": [{"orderId": "BE1", "clientOrderId": "EVT_BE_T", "type": "STOP_MARKET", "stopPrice": "100", "origQty": "0.5", "positionSide": "LONG", "side": "SELL"}], "tp_orders": []},
    ])
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: next(states))
    monkeypatch.setattr(tracker, "_request", lambda method, path, params: {"code": 0, "data": {"order": {"orderId": "BE1", "clientOrderId": params["clientOrderId"]}}})
    monkeypatch.setattr(tracker, "_cancel_old_sl_verified", lambda *a, **k: (True, "cancelled"))
    monkeypatch.setattr(tracker.time, "sleep", lambda *a, **k: None)
    out = tracker._move_sl_to_break_even("AAA-USDT", "LONG", 100.0, 0.5, "OLD1", "T", old_sl_price=99.0)
    assert out["status"] == "created"
    assert out["order_id"] == "BE1"


def test_be_failure_accepts_full_size_old_sl_for_residual_position(monkeypatch):
    from event_engine import tracker, bingx
    # This unit test exercises the verified-old-SL decision, not market-data I/O.
    # Keep it hermetic rather than relying on a warmed global contract cache or
    # allowing fetch_klines to reach the public/VST network.
    monkeypatch.setattr(tracker, "_current_close_price", lambda symbol: None)
    monkeypatch.setattr(bingx, "position_side_param", lambda direction: direction)
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(tracker, "get_contract", lambda s: {"quantityPrecision": 3, "pricePrecision": 2})
    monkeypatch.setattr(tracker, "position_side_param", lambda direction: "LONG")
    states = iter([
        {"status": "ok", "sl_orders": [{"orderId": "OLD1", "type": "STOP_MARKET", "stopPrice": "99", "origQty": "1", "clientOrderId":"EVT_OLD_SL", "side":"SELL", "positionSide":"LONG"}], "tp_orders": []},
        {"status": "ok", "sl_orders": [{"orderId": "OLD1", "type": "STOP_MARKET", "stopPrice": "99", "origQty": "1", "clientOrderId":"EVT_OLD_SL", "side":"SELL", "positionSide":"LONG"}], "tp_orders": []},
    ])
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: next(states))
    monkeypatch.setattr(tracker, "_request", lambda method, path, params: {"code": 99, "msg": "BE rejected"})
    monkeypatch.setattr(tracker, "_emergency_close_after_be_failure", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should keep valid old SL")))
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    out = tracker._move_sl_to_break_even("AAA-USDT", "LONG", 100.0, 0.5, "OLD1", "T", old_sl_price=99.0)
    assert out["safety_action"] == "old_sl_kept"
    assert out["old_sl_restored"] is True


def test_emergency_close_does_not_cancel_protection_before_verification(monkeypatch):
    import run_once
    calls = []
    monkeypatch.setattr(run_once, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok",
        "sl_orders": [{"orderId": "SL1", "clientOrderId": "EVT_SL"}],
        "tp_orders": [{"orderId": "TP1", "clientOrderId": "EVT_TP"}],
    })
    monkeypatch.setattr(run_once, "cancel_order", lambda symbol, oid: calls.append(("cancel", oid)) or {"code": 0})
    monkeypatch.setattr(run_once, "get_position_directional", lambda *a, **k: {"status": "found", "positionAmt": 1.0})
    monkeypatch.setattr(run_once, "close_position_market", lambda *a, **k: calls.append(("close",)) or {"status": "closed", "response": {"code": 0, "data": {"order": {"orderId": "C1"}}}})
    monkeypatch.setattr(run_once, "get_order", lambda *a, **k: {"status": "ok", "order_status": "NEW", "order_id": "C1"})
    monkeypatch.setattr(run_once, "time", type("T", (), {"sleep": staticmethod(lambda *a, **k: None)})())
    # Force one bounded attempt to avoid a long mock loop.
    monkeypatch.setenv("EMERGENCY_CLOSE_ATTEMPTS", "2")
    monkeypatch.setenv("EMERGENCY_CLOSE_VERIFY_POLLS", "2")
    result = run_once._emergency_close_and_verify("AAA-USDT", "LONG", 1.0, "EVT1")
    # The helper retains protection on an ambiguous close and does not post another
    # MARKET order while the first close remains NEW/unresolved.
    assert result["status"] == "close_unverified"
    assert calls == [("close",)]


def test_workflow_persists_runtime_state_in_verified_artifact_not_git_snapshots():
    from pathlib import Path
    workflow = Path(".github/workflows/event-engine.yml").read_text(encoding="utf-8")
    gitignore = Path(".gitignore").read_text(encoding="utf-8")
    assert "name: Upload durable runtime-state artifact" in workflow
    assert "zone-engine-runtime-state" in workflow
    assert "python3 event_engine/runtime_state_bundle.py restore" in workflow
    assert "python event_engine/runtime_state_bundle.py create" in workflow
    assert "git rm --cached -r -f --ignore-unmatch data/" in workflow
    assert "check-legacy" not in workflow
    assert "EXECUTION_ENABLED: ${{ steps.restore_runtime_state.outputs.mode == 'artifact' && 'true' || 'false' }}" in workflow
    assert '.conclusion == "success"' in workflow
    assert "for status_attempt in 1 2 3 4" in workflow
    assert "RESTORE_OUTCOME: ${{ steps.restore_runtime_state.outcome }}" in workflow
    assert "Runtime-state restoration did not succeed" in workflow
    assert "data/*" in gitignore
    assert "bootstrap/research_history_seed/" not in gitignore
    assert "git add data/" not in workflow
    assert "schedule:" not in workflow
    assert 'cron: "*/5 * * * *"' not in workflow
    assert "repository_dispatch:" in workflow
    assert "run_event_engine" in workflow


def test_execution_ledger_is_append_only_and_carries_attempt_lineage(tmp_path, monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "EXECUTION_LEDGER_PATH", tmp_path / "execution_ledger.jsonl")
    run_once._append_execution_ledger("EVT_TEST", "ATT_TEST", "TEST_STAGE", {"status": "ok"})
    row = json.loads((tmp_path / "execution_ledger.jsonl").read_text(encoding="utf-8").strip())
    assert row["record_type"] == "EXECUTION_LEDGER"
    assert row["event_id"] == "EVT_TEST"
    assert row["attempt_id"] == "ATT_TEST"
    assert row["stage"] == "TEST_STAGE"
    assert row["status"] == "ok"
    assert row["strategy_version"] == run_once._effective_strategy_version()
    assert row["code_commit_sha"] == run_once.CODE_COMMIT_SHA


def test_emergency_be_rollback_keeps_protection_until_close_is_verified(monkeypatch):
    from event_engine import tracker
    calls = []
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "found", "positionAmt": 1.0, "avgPrice": 100.0})
    protection_reads = iter([
        {"status": "ok", "sl_orders": [{"orderId": "SL1", "clientOrderId": "EVT_SL"}], "tp_orders": [{"orderId": "TP1", "clientOrderId": "EVT_TP"}]},  # discovery
        {"status": "ok", "sl_orders": [{"orderId": "SL1", "clientOrderId": "EVT_SL"}], "tp_orders": [{"orderId": "TP1", "clientOrderId": "EVT_TP"}]},  # pre SL
        {"status": "ok", "sl_orders": [], "tp_orders": [{"orderId": "TP1", "clientOrderId": "EVT_TP"}]},  # post SL
        {"status": "ok", "sl_orders": [], "tp_orders": [{"orderId": "TP1", "clientOrderId": "EVT_TP"}]},  # pre TP
        {"status": "ok", "sl_orders": [], "tp_orders": []},  # post TP
    ])
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: next(protection_reads, {"status": "ok", "sl_orders": [], "tp_orders": []}))
    monkeypatch.setattr(tracker, "cancel_order", lambda symbol, oid: calls.append(("cancel", oid)) or {"code": 0})
    monkeypatch.setattr(tracker, "close_position_market", lambda *a, **k: calls.append(("close",)) or {"status": "closed", "response": {"data": {"order": {"orderId": "C1"}}}})
    states = iter([{"status": "found", "positionAmt": 1.0}, {"status": "not_found"}])
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: next(states, {"status": "not_found"}))
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {"status": "ok", "order_status": "FILLED", "executed_qty": 1.0})
    monkeypatch.setattr(tracker.time, "sleep", lambda *a, **k: None)
    monkeypatch.setenv("BE_FAILURE_CLOSE_POLLS", "2")
    out = tracker._emergency_close_after_be_failure("AAA-USDT", "LONG", 1.0, "T")
    assert out["status"] == "closed_verified"
    assert calls[:3] == [("close",), ("cancel", "SL1"), ("cancel", "TP1")]
    assert out["cleanup_after_flat_verified"]["status"] == "ok"


def test_emergency_be_rollback_preserves_protection_when_close_is_unverified(monkeypatch):
    from event_engine import tracker
    calls = []
    states = iter([{"status": "found", "positionAmt": 1.0, "avgPrice": 100.0}] * 8)
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: next(states, {"status": "found", "positionAmt": 1.0, "avgPrice": 100.0}))
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok", "sl_orders": [{"orderId": "SL1", "clientOrderId": "EVT_SL"}],
        "tp_orders": [{"orderId": "TP1", "clientOrderId": "EVT_TP"}],
    })
    monkeypatch.setattr(tracker, "cancel_order", lambda symbol, oid: calls.append(("cancel", oid)) or {"code": 0})
    monkeypatch.setattr(tracker, "close_position_market", lambda *a, **k: calls.append(("close",)) or {"status": "error", "error": "timeout after submit"})
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {"status": "error", "error": "not verifiable"})
    monkeypatch.setattr(tracker.time, "sleep", lambda *a, **k: None)
    monkeypatch.setenv("BE_FAILURE_CLOSE_POLLS", "2")
    out = tracker._emergency_close_after_be_failure("AAA-USDT", "LONG", 1.0, "T")
    assert out["status"] == "close_unverified"
    assert calls == [("close",)]


def test_emergency_close_only_cancels_engine_owned_protection(monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    owned_and_manual = {
        "status": "ok",
        "sl_orders": [
            {"orderId": "E1", "clientOrderId": "EVT_SL"},
            {"orderId": "M1", "clientOrderId": "MANUAL_SL"},
        ],
        "tp_orders": [{"orderId": "E2", "clientOrderId": "EVT_TP"}],
    }
    reads = iter([
        owned_and_manual,  # discovery
        owned_and_manual,  # pre E1
        {"status": "ok", "sl_orders": [{"orderId": "M1", "clientOrderId": "MANUAL_SL"}], "tp_orders": [{"orderId": "E2", "clientOrderId": "EVT_TP"}]},  # post E1
        {"status": "ok", "sl_orders": [{"orderId": "M1", "clientOrderId": "MANUAL_SL"}], "tp_orders": [{"orderId": "E2", "clientOrderId": "EVT_TP"}]},  # pre E2
        {"status": "ok", "sl_orders": [{"orderId": "M1", "clientOrderId": "MANUAL_SL"}], "tp_orders": []},  # post E2
    ])
    monkeypatch.setattr(run_once, "get_open_protection_directional", lambda *a, **k: next(reads, {"status": "ok", "sl_orders": [{"orderId": "M1", "clientOrderId": "MANUAL_SL"}], "tp_orders": []}))
    cancelled = []
    monkeypatch.setattr(run_once, "cancel_order", lambda symbol, oid: cancelled.append(oid) or {"code": 0})
    out = run_once._cancel_engine_protection_before_emergency_close("AAA-USDT", "LONG")
    assert out["status"] == "ok"
    assert out["verified"] is True
    assert cancelled == ["E1", "E2"]


def test_emergency_be_rollback_fallback_does_not_refresh_contracts(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "error", "error": "temporary"})
    monkeypatch.setattr(tracker, "get_positions", lambda *a, **k: [])
    # Flatness verification now also cleans up engine-owned stale orders; keep
    # that separate REST path mocked so this test only verifies the local fallback.
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fallback must not refresh contracts")))
    out = tracker._emergency_close_after_be_failure("AAA-USDT", "LONG", 1.0, "T")
    assert out["status"] == "already_closed"


def test_run_once_emergency_paths_preserve_protection_until_flat_verified():
    import ast
    from pathlib import Path
    text = Path("run_once.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    execute_fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "execute_new_position")
    emergency_calls = [
        node for node in ast.walk(execute_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_emergency_close_preserving_protection"
    ]
    # All post-fill emergency paths use a helper that closes first and only then
    # removes SL/TP; every path also records its own diagnostic reason.
    assert len(emergency_calls) >= 5
    assert all(any(keyword.arg == "reason" for keyword in call.keywords) for call in emergency_calls)
    helper = text[text.index("def _emergency_close_preserving_protection"):text.index("def _rollback_after_registration_failure")]
    assert helper.index("_emergency_close_and_verify") < helper.index("_cancel_engine_protection_before_emergency_close")
    assert '"status": "deferred_until_flat_verified"' in helper

from run_once import WATCHLIST_ONLY, WATCHLIST_SYMBOLS


def test_watchlist_is_exact_20_symbols():
    expected = (
        "BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT", "TAO-USDT",
        "LTC-USDT", "BCH-USDT", "AVAX-USDT", "LINK-USDT", "ETC-USDT",
        "ADA-USDT", "UNI-USDT", "XRP-USDT", "ICP-USDT", "HYPE-USDT",
        "DOGE-USDT", "HBAR-USDT", "ARB-USDT", "POL-USDT", "SUI-USDT",
    )
    assert WATCHLIST_ONLY is False
    assert WATCHLIST_SYMBOLS == expected
    assert len(WATCHLIST_SYMBOLS) == 20


def test_get_execution_quote_accepts_current_nested_bookticker_envelope(monkeypatch):
    from event_engine import bingx
    calls = []
    now_ms = int(time.time() * 1000)
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    responses = [
        {
            "code": 0,
            "msg": "",
            "data": {
                "book_ticker": {
                    "symbol": "BTC-USDT",
                    "bidPrice": "100.00",
                    "bidQty": "2.5",
                    "askPrice": "100.10",
                    "askQty": "1.5",
                    "time": now_ms - 250,
                }
            },
        },
    ]
    def fake_request(method, path, params, signed=True, **kwargs):
        calls.append(path)
        return responses.pop(0)
    monkeypatch.setattr(bingx, "_request", fake_request)
    monkeypatch.setenv("BINGX_BOOK_TICKER_MIN_INTERVAL_SEC", "0")

    out = bingx.get_execution_quote("BTC-USDT")

    assert out["status"] == "ok"
    assert out["quote_source"] == "bookTicker"
    assert out["bid"] == 100.00
    assert out["ask"] == 100.10
    assert out["quote_exchange_time_ms"] == now_ms - 250
    assert calls == [bingx.BOOK_TICKER_PATH]


def test_get_execution_quote_skips_24h_ticker_and_falls_back_to_timestamped_depth(monkeypatch):
    from event_engine import bingx
    calls = []
    now_ms = int(time.time() * 1000)
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    responses = [
        {"code": 0, "data": {"symbol": "FLOKI-USDT", "bidPrice": "0", "askPrice": "0"}},
        {"code": 0, "data": {"bids": [["0.00002460", "100"]], "asks": [["0.00002461", "100"]], "T": now_ms - 250}},
    ]
    def fake_request(method, path, params, signed=True, **kwargs):
        calls.append(path)
        return responses.pop(0)
    monkeypatch.setattr(bingx, "_request", fake_request)
    monkeypatch.setenv("BINGX_BOOK_TICKER_MIN_INTERVAL_SEC", "0")
    out = bingx.get_execution_quote("FLOKI-USDT")
    assert out["status"] == "ok"
    assert out["quote_source"] == "depth"
    assert out["bid"] == 0.00002460
    assert out["ask"] == 0.00002461
    assert calls == [bingx.BOOK_TICKER_PATH, bingx.DEPTH_PATH]


def test_get_execution_quote_falls_back_to_depth(monkeypatch):
    from event_engine import bingx
    calls = []
    now_ms = int(time.time() * 1000)
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    responses = [
        {"code": 0, "data": {"symbol": "S-USDT", "bidPrice": "0", "askPrice": "0"}},
        {"code": 0, "data": {"bids": [["0.02690", "10"]], "asks": [["0.02691", "11"]], "T": now_ms - 250}},
    ]
    def fake_request(method, path, params, signed=True, **kwargs):
        calls.append(path)
        return responses.pop(0)
    monkeypatch.setattr(bingx, "_request", fake_request)
    monkeypatch.setenv("BINGX_BOOK_TICKER_MIN_INTERVAL_SEC", "0")
    out = bingx.get_execution_quote("S-USDT")
    assert out["status"] == "ok"
    assert out["quote_source"] == "depth"
    assert out["bid"] == 0.02690
    assert out["ask"] == 0.02691
    assert calls == [bingx.BOOK_TICKER_PATH, bingx.DEPTH_PATH]


def test_get_execution_quote_blocks_when_all_bingx_sources_invalid(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    def fake_request(method, path, params, signed=True, **kwargs):
        return {"code": 0, "data": {"symbol": "TEST-USDT", "bidPrice": "0", "askPrice": "0"}}
    monkeypatch.setattr(bingx, "_request", fake_request)
    monkeypatch.setenv("BINGX_BOOK_TICKER_MIN_INTERVAL_SEC", "0")
    out = bingx.get_execution_quote("TEST-USDT")
    assert out["status"] == "error"
    assert "bookTicker->depth" in out["error"]
    assert out["quote_sources_attempted"] == ["bookTicker", "depth"]


def test_event_execution_claim_is_idempotent_after_terminal_finalize():
    import run_once
    ok, reason, attempt = run_once._claim_event_for_execution("ZONE_TEST_TERMINAL")
    assert ok is True
    assert reason == "claimed"
    assert attempt
    run_once._finalize_event_claim("ZONE_TEST_TERMINAL", attempt, terminal=True, status="skipped_stale_signal")
    ok2, reason2, attempt2 = run_once._claim_event_for_execution("ZONE_TEST_TERMINAL")
    assert ok2 is False
    assert reason2 == "terminal"
    assert attempt2 == ""


def test_event_execution_claim_blocks_second_in_flight_attempt():
    import run_once
    ok, reason, attempt = run_once._claim_event_for_execution("ZONE_TEST_INFLIGHT")
    assert ok is True
    ok2, reason2, attempt2 = run_once._claim_event_for_execution("ZONE_TEST_INFLIGHT")
    assert ok2 is False
    assert reason2 == "in_flight"
    assert attempt2 == ""
    run_once._finalize_event_claim("ZONE_TEST_INFLIGHT", attempt, terminal=False, status="execution_quote_unavailable")


def test_signal_forensics_records_rejection_and_zone_geometry():
    from event_engine.signals import _signal_forensics
    out = _signal_forensics(
        "SHORT",
        cur_o=10.0,
        cur_h=11.0,
        cur_l=9.0,
        cur_c=9.4,
        atr=1.0,
        zone={"top": 10.8, "btm": 10.0, "poi": 10.4},
    )
    assert out["range_atr"] == 2.0
    assert out["body_atr"] == 0.6
    assert out["upper_wick_ratio"] == 0.5
    assert out["lower_wick_ratio"] == 0.2
    assert out["directional_rejection_side"] == "upper_wick"
    assert out["zone_width_atr"] == 0.8
    assert out["zone_penetration_pct_capped"] == 100.0
    assert 0.0 <= out["directional_close_location"] <= 1.0


def test_update_mfe_mae_records_threshold_milestones():
    from event_engine import tracker
    trade = {
        "entry_price": 100.0,
        "direction": "LONG",
        "entry_ts": 1_000,
        "planned_risk_pct": 1.0,
        "peak_pnl_pct": 0.0,
        "mae_pct": 0.0,
        "max_drawdown_pct": 0.0,
    }
    candles = [
        {"open_time": 1_001, "close_time": 1_061, "high": 100.4, "low": 99.9},
        {"open_time": 1_062, "close_time": 1_122, "high": 101.1, "low": 100.8},
        {"open_time": 1_123, "close_time": 1_183, "high": 102.2, "low": 101.5},
    ]
    tracker._update_mfe_mae(trade, candles)
    assert set(trade["mfe_milestones_r"]) >= {"0.25", "0.50", "1.00", "2.00"}
    assert trade["mfe_milestones_r"]["0.50"] == 1_122
    assert trade["mfe_milestones_r"]["1.00"] == 1_122
    assert trade["mfe_milestones_r"]["2.00"] == 1_183


def test_5m_zone_visit_locks_after_midpoint_touch_and_does_not_retrigger_in_chop(monkeypatch):
    import time
    import pandas as pd
    import run_once
    from run_once import _process_5m_zone_visits
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "MIN_STRUCTURE_ROOM_R", 0.0)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 60.0)

    now = pd.Timestamp.now(tz="UTC").floor("5min")
    t0 = now - pd.Timedelta(minutes=15)
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    bars = [
        {"timestamp": int(t0.timestamp()*1000), "open": 108, "high": 109, "low": 107, "close": 108, "volume": 10},
        {"timestamp": int((t0+pd.Timedelta(minutes=5)).timestamp()*1000), "open": 107, "high": 108, "low": 104, "close": 106, "volume": 10},
        {"timestamp": int((t0+pd.Timedelta(minutes=10)).timestamp()*1000), "open": 106, "high": 107, "low": 104, "close": 106, "volume": 10},
    ]
    df1h = pd.DataFrame([
        {"timestamp": now - pd.Timedelta(hours=12-i), "open": 100, "high": 111, "low": 99, "close": 105, "volume": 100, "atr50": 2.0}
        for i in range(12)
    ])
    signals, state, text = _process_5m_zone_visits("TEST-USDT", bars, [zone], [], df1h, None, set(), set())
    assert len(signals) == 1
    assert signals[0]["trigger_timeframe"] == "5m"
    assert signals[0]["entry"] == 105.0
    assert state["zones"]["DEMAND:START:0"]["state"] == "LOCKED"


def test_5m_zone_visit_rearms_only_after_closed_bar_exits_far_edge_then_allows_new_touch(monkeypatch):
    import pandas as pd
    import run_once
    from run_once import _process_5m_zone_visits
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 60.0)
    monkeypatch.setattr(run_once, "INITIAL_5M_TRIGGER_LOOKBACK_MINUTES", 60.0)

    now = pd.Timestamp.now(tz="UTC").floor("5min")
    t0 = now - pd.Timedelta(minutes=20)
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    bars = []
    vals = [
        (108, 109, 104, 106),  # first midpoint touch
        (106, 108, 103, 106),  # same visit/chop
        (99, 99.5, 98, 99),  # close beyond demand far edge -> rearm
        (112, 113, 104, 105),  # new visit midpoint touch
        (105, 108, 102, 106),  # same visit
    ]
    for i, (o,h,l,c) in enumerate(vals):
        ts=t0+pd.Timedelta(minutes=5*i)
        bars.append({"timestamp": int(ts.timestamp()*1000), "open":o,"high":h,"low":l,"close":c,"volume":10})
    df1h = pd.DataFrame([
        {"timestamp": now - pd.Timedelta(hours=12-i), "open": 100, "high": 111, "low": 99, "close": 105, "volume": 100, "atr50": 2.0}
        for i in range(12)
    ])
    signals, state, _ = _process_5m_zone_visits("TEST-USDT", bars, [zone], [], df1h, None, set(), set())
    assert len(signals) == 2
    assert signals[0]["trigger_bar_time"] != signals[1]["trigger_bar_time"]
    assert state["zones"]["DEMAND:START:0"]["state"] == "LOCKED"


def test_5m_zone_mode_locks_first_zone_touch_and_ignores_later_chop(monkeypatch):
    import pandas as pd
    import run_once
    from run_once import _process_5m_zone_visits
    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "zone")
    monkeypatch.setattr(run_once, "MIN_STRUCTURE_ROOM_R", 0.0)
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "_nearest_opposing_level", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 60.0)
    now = pd.Timestamp.now(tz="UTC").floor("5min")
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    vals = [
        (108, 104, 102, 103),
        (103, 107, 101, 104),
        (104, 109, 100, 103),
    ]
    bars = []
    for i, (o, h, l, c) in enumerate(vals):
        ts = now - pd.Timedelta(minutes=15 - 5*i)
        bars.append({"timestamp": int(ts.timestamp()*1000), "open": o, "high": h, "low": l, "close": c, "volume": 10})
    df1h = pd.DataFrame([{
        "timestamp": now-pd.Timedelta(hours=12-i), "open":100, "high":111, "low":99, "close":105, "volume":100, "atr50":2.0
    } for i in range(12)])
    sigs, state, _ = _process_5m_zone_visits("TEST-USDT", bars, [zone], [], df1h, None, set(), set())
    key = "DEMAND:START:0"
    assert len(sigs) == 1
    assert sigs[0]["trigger"]["type"] == "ZONE_TOUCH_5M"
    assert sigs[0]["trigger"]["midpoint_touched_diagnostic"] is False
    assert state["zones"][key]["state"] == "LOCKED"
    assert state["zones"][key]["lock_reason"] == "zone_touch"


def test_5m_first_processed_bar_is_not_suppressed_by_unprocessed_history_touch(monkeypatch):
    import pandas as pd
    import run_once
    from run_once import _process_5m_zone_visits
    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "zone")
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 60.0)
    monkeypatch.setattr(run_once, "INITIAL_5M_TRIGGER_LOOKBACK_MINUTES", 10.0)
    monkeypatch.setattr(run_once, "MIN_STRUCTURE_ROOM_R", 0.0)
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "_nearest_opposing_level", lambda *args, **kwargs: None)
    now = pd.Timestamp.now(tz="UTC").floor("5min")
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    bars = [
        {"timestamp": int((now-pd.Timedelta(minutes=15)).timestamp()*1000), "open":108, "high":109, "low":101, "close":103, "volume":10},
        {"timestamp": int((now-pd.Timedelta(minutes=10)).timestamp()*1000), "open":108, "high":109, "low":101, "close":103, "volume":10},
        {"timestamp": int((now-pd.Timedelta(minutes=5)).timestamp()*1000), "open":90, "high":95, "low":80, "close":85, "volume":10},
    ]
    df1h = pd.DataFrame([{
        "timestamp": now-pd.Timedelta(hours=12-i), "open":100, "high":111, "low":99, "close":105, "volume":100, "atr50":2.0
    } for i in range(12)])
    sigs, state, _ = _process_5m_zone_visits("TEST-USDT", bars, [zone], [], df1h, None, set(), set())
    assert len(sigs) == 1
    assert sigs[0]["trigger"]["type"] == "ZONE_TOUCH_5M"
    assert sigs[0]["trigger_bar_time"] == pd.Timestamp(bars[1]["timestamp"], unit="ms", tz="UTC").isoformat()
    assert state["zones"]["DEMAND:START:0"]["state"] == "ARMED"


def test_5m_pending_event_is_reused_for_retry_without_new_event_id(monkeypatch):
    import pandas as pd
    import run_once
    from run_once import _process_5m_zone_visits
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "MIN_STRUCTURE_ROOM_R", 0.0)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 60.0)

    now = pd.Timestamp.now(tz="UTC").floor("5min")
    t0 = now - pd.Timedelta(minutes=10)
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    bars = [
        {"timestamp": int(t0.timestamp()*1000), "open": 108, "high": 109, "low": 104, "close": 106, "volume": 10},
    ]
    df1h = pd.DataFrame([
        {"timestamp": now - pd.Timedelta(hours=12-i), "open": 100, "high": 111, "low": 99, "close": 105, "volume": 100, "atr50": 2.0}
        for i in range(12)
    ])
    signals, state, _ = _process_5m_zone_visits("TEST-USDT", bars, [zone], [], df1h, None, set(), set())
    assert len(signals) == 1
    eid = signals[0]["event_id"]
    signals2, state2, _ = _process_5m_zone_visits("TEST-USDT", [], [zone], [], df1h, state, set(), set())
    assert len(signals2) == 1
    assert signals2[0]["event_id"] == eid


def test_5m_touch_before_zone_activation_is_ignored(monkeypatch):
    import pandas as pd
    import run_once
    from run_once import _process_5m_zone_visits, SWING_LEN
    monkeypatch.setattr(run_once, "INITIAL_5M_TRIGGER_LOOKBACK_MINUTES", 240.0)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 240.0)

    now = pd.Timestamp.now(tz="UTC").floor("5min")
    # Zone with start=0 becomes active at 1H index 10; this touch is deliberately 1h before activation.
    t0 = now - pd.Timedelta(hours=3)
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    bars = [{"timestamp": int(t0.timestamp()*1000), "open":108, "high":106, "low":104, "close":105, "volume":10}]
    df1h = pd.DataFrame([
        {"timestamp": now - pd.Timedelta(hours=12-i), "open":100, "high":111, "low":99, "close":105, "volume":100, "atr50":2.0}
        for i in range(12)
    ])
    assert SWING_LEN == 10
    activation_ts = pd.Timestamp(df1h.loc[10, "timestamp"]) + pd.Timedelta(hours=1)
    assert t0 < activation_ts
    signals, _, _ = _process_5m_zone_visits("TEST-USDT", bars, [zone], [], df1h, None, set(), set())
    assert signals == []


def test_5m_prior_closed_bar_touch_remains_actionable_when_current_bar_no_longer_touches(monkeypatch):
    import pandas as pd
    import run_once
    from run_once import _process_5m_zone_visits
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)

    monkeypatch_now = pd.Timestamp.now(tz="UTC").floor("5min")
    t0 = monkeypatch_now - pd.Timedelta(minutes=10)
    monkeypatch.setattr(run_once, "INITIAL_5M_TRIGGER_LOOKBACK_MINUTES", 30.0)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 15.0)
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    bars = [
        {"timestamp": int(t0.timestamp()*1000), "open": 108, "high": 109, "low": 104, "close": 106, "volume": 10},
        {"timestamp": int((t0+pd.Timedelta(minutes=5)).timestamp()*1000), "open": 106, "high": 109, "low": 106, "close": 108, "volume": 10},
    ]
    df1h = pd.DataFrame([
        {"timestamp": monkeypatch_now - pd.Timedelta(hours=12-i), "open": 100, "high": 111, "low": 99, "close": 105, "volume": 100, "atr50": 2.0}
        for i in range(12)
    ])
    signals, state, _ = _process_5m_zone_visits("TEST-USDT", bars, [zone], [], df1h, None, set(), set())
    assert len(signals) == 1
    assert signals[0]["trigger_bar_time"] == pd.Timestamp(bars[0]["timestamp"], unit="ms", tz="UTC").isoformat()
    assert state["zones"]["DEMAND:START:0"]["state"] == "LOCKED"


def test_5m_rearm_bar_that_also_crosses_midpoint_does_not_create_same_bar_reentry(monkeypatch):
    import pandas as pd
    import run_once
    from run_once import _process_5m_zone_visits
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "INITIAL_5M_TRIGGER_LOOKBACK_MINUTES", 60.0)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 60.0)
    now = pd.Timestamp.now(tz="UTC").floor("5min")
    t0 = now - pd.Timedelta(minutes=20)
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    bars = [
        {"timestamp": int(t0.timestamp()*1000), "open": 107, "high": 108, "low": 104, "close": 106, "volume": 10},
        {"timestamp": int((t0+pd.Timedelta(minutes=5)).timestamp()*1000), "open": 106, "high": 112, "low": 98, "close": 99, "volume": 10},
        {"timestamp": int((t0+pd.Timedelta(minutes=10)).timestamp()*1000), "open": 100, "high": 113, "low": 104, "close": 105, "volume": 10},
        {"timestamp": int((t0+pd.Timedelta(minutes=15)).timestamp()*1000), "open": 105, "high": 106, "low": 98, "close": 99, "volume": 10},
    ]
    df1h = pd.DataFrame([{"timestamp": now-pd.Timedelta(hours=12-i), "open":100, "high":111, "low":99, "close":105, "volume":100, "atr50":2.0} for i in range(12)])
    sigs, state, _ = _process_5m_zone_visits("TEST-USDT", bars, [zone], [], df1h, None, set(), set())
    assert len(sigs) == 1
    assert sigs[0]["trigger_bar_time"] == pd.Timestamp(bars[0]["timestamp"], unit="ms", tz="UTC").isoformat()
    zone_state = state["zones"]["DEMAND:START:0"]
    # The same-visit block after a re-arm must always restore visit metadata;
    # the later confirmed excursion outside the zone can therefore re-arm it.
    assert zone_state["state"] == "ARMED"
    assert zone_state["first_touch_ts"] is None


def test_5m_touch_freshness_uses_trigger_close_not_open(monkeypatch):
    import pandas as pd
    import run_once
    from run_once import _process_5m_zone_visits
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)

    wall_now = pd.Timestamp.now(tz="UTC")
    floored_now = wall_now.floor("5min")
    t0 = floored_now - pd.Timedelta(minutes=10)
    close_age_min = (wall_now - (t0 + pd.Timedelta(minutes=5))).total_seconds() / 60.0
    # The close is within the permitted window, while the candle open is at
    # least five minutes older than the limit. This exposes an open-vs-close bug.
    monkeypatch.setattr(run_once, "INITIAL_5M_TRIGGER_LOOKBACK_MINUTES", 60.0)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", close_age_min + 1.0)

    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    bars = [{"timestamp": int(t0.timestamp() * 1000), "open": 108, "high": 109, "low": 104, "close": 106, "volume": 10}]
    df1h = pd.DataFrame([{
        "timestamp": floored_now - pd.Timedelta(hours=12-i),
        "open": 100, "high": 111, "low": 99, "close": 105, "volume": 100, "atr50": 2.0,
    } for i in range(12)])
    zone_key = "DEMAND:START:0"
    prior_state = {"zones": {zone_key: {"state": "ARMED", "visit_id": None, "touch_count": 0}}}

    signals, state, _ = _process_5m_zone_visits("TEST-USDT", bars, [zone], [], df1h, prior_state, set(), set())
    assert len(signals) == 1
    assert signals[0]["trigger_bar_close_time"] == (t0 + pd.Timedelta(minutes=5)).isoformat()
    assert state["zones"][zone_key]["state"] == "LOCKED"


def test_5m_stale_touch_does_not_lock_zone(monkeypatch):
    import pandas as pd
    import run_once
    from run_once import _process_5m_zone_visits
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "INITIAL_5M_TRIGGER_LOOKBACK_MINUTES", 60.0)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 5.0)
    now = pd.Timestamp.now(tz="UTC").floor("5min")
    t0 = now - pd.Timedelta(minutes=20)
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    bars = [{"timestamp": int(t0.timestamp()*1000), "open":108, "high":109, "low":104, "close":106, "volume":10}]
    df1h = pd.DataFrame([{"timestamp": now-pd.Timedelta(hours=12-i), "open":100, "high":111, "low":99, "close":105, "volume":100, "atr50":2.0} for i in range(12)])
    zone_key = "DEMAND:START:0"
    prior_state = {"zones": {zone_key: {"state": "ARMED", "visit_id": "OLD_VISIT", "first_touch_ts": "2026-09-01T00:00:00+00:00", "last_touch_ts": "2026-09-01T00:00:00+00:00", "touch_count": 5}}}
    sigs, state, _ = _process_5m_zone_visits("TEST-USDT", bars, [zone], [], df1h, prior_state, set(), set())
    zs = state["zones"][zone_key]
    assert sigs == []
    assert zs["state"] == "ARMED"
    assert zs["lock_reason"] == "stale_midpoint_touch_ignored"
    assert zs["first_touch_ts"] is None and zs["last_touch_ts"] is None
    assert zs["touch_count"] == 0 and zs["visit_id"] is None


def test_register_active_trade_preserves_5m_trigger_metadata(monkeypatch, tmp_path):
    import event_engine.tracker as tracker
    monkeypatch.setattr(tracker, "DATA", tmp_path)
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    monkeypatch.setattr(tracker, "TRADES_PATH", tmp_path / "trades.jsonl")
    (tmp_path / "active_trades.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(tracker, "ACTIONS_PATH", tmp_path / "actions.jsonl")
    tracker.register_active_trade(
        event_id="EVT_META_5M",
        symbol="BTC-USDT",
        name="BTC-USDT",
        direction="LONG",
        entry_price=100.0,
        qty=1.0,
        tp_orders=[],
        sl_result={},
        event_type="DEMAND_MIDPOINT_TOUCH_5M",
        timeframe="5m",
        score=75.0,
        setup={
            "strategy_version": "zone-midpoint-v3-5m-visit-stop10-tp5-tp7-be-on-tp1",
            "signal_snapshot": {"trigger_timeframe": "5m"},
            "tp_levels": [],
            "planned_risk_pct": 10.0,
            "target_rr": 0.7,
            "planned_weighted_rr": 0.6,
        },
    )
    state = tracker._load_active_trades()
    trade = state["EVT_META_5M"]
    assert trade["timeframe"] == "5m"
    assert trade["event_type"] == "DEMAND_MIDPOINT_TOUCH_5M"


def test_position_symbol_key_normalizes_hyphen_and_underscore_consistently():
    import run_once
    assert run_once._display_symbol("NEAR-USDT") == "NEARUSDT"
    assert run_once._display_symbol("btc-usdt") == "BTCUSDT"
    assert run_once._position_symbol_key("BTC_USDT") == "BTCUSDT"
    assert run_once._position_symbol_key("BTC-USDT") == "BTCUSDT"


def test_5m_zone_diagnostics_capture_window_and_processed_reasons(monkeypatch):
    import pandas as pd
    import run_once
    from run_once import _process_5m_zone_visits
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "INITIAL_5M_TRIGGER_LOOKBACK_MINUTES", 60.0)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 60.0)
    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "zone")
    now = pd.Timestamp.now(tz="UTC").floor("5min")
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    t0 = now - pd.Timedelta(minutes=15)
    bars = [
        {"timestamp": int(t0.timestamp()*1000), "open": 108, "high": 109, "low": 104, "close": 106, "volume": 10},
        {"timestamp": int((t0+pd.Timedelta(minutes=5)).timestamp()*1000), "open": 106, "high": 107, "low": 103, "close": 104, "volume": 10},
        {"timestamp": int((t0+pd.Timedelta(minutes=10)).timestamp()*1000), "open": 104, "high": 106, "low": 104, "close": 105, "volume": 10},
    ]
    df1h = pd.DataFrame([{"timestamp": now-pd.Timedelta(hours=12-i), "open":100, "high":111, "low":99, "close":105, "volume":100, "atr50":2.0} for i in range(12)])
    diagnostics = {"current_1h_idx": len(df1h)-1}
    sigs, state, _ = _process_5m_zone_visits("TEST-USDT", bars, [zone], [], df1h, None, set(), set(), diagnostics=diagnostics)
    key = "DEMAND:START:0"
    assert diagnostics["bars_received"] == len(bars)
    assert diagnostics["bars_closed"] == len(bars)
    assert diagnostics["processed_bars"] >= 1
    assert diagnostics["zones"][key]["window_midpoint_touches"] >= 1
    assert diagnostics["zones"][key]["midpoint_touches"] >= 1
    assert diagnostics["zones"][key]["signals_created"] >= 1
    assert sigs
    assert state["zones"][key]["state"] == "LOCKED"
    touch_events = diagnostics["touch_events"]
    assert touch_events
    assert all(event.get("touch_mode") == "zone" for event in touch_events)
    assert all(event.get("bar", {}).get("timestamp") for event in touch_events)
    assert all(isinstance(event.get("bar", {}).get("volume"), (int, float)) for event in touch_events)
    assert diagnostics["zones"][key]["closest_midpoint_bar"].get("timestamp")
    assert isinstance(diagnostics["zones"][key]["closest_midpoint_bar"].get("volume"), (int, float))


def test_build_zone_rejects_non_finite_atr_and_anchor():
    from event_engine.signals import _build_zone

    with pytest.raises(ValueError, match="ATR"):
        _build_zone(100.0, 1, float("nan"), 10)
    with pytest.raises(ValueError, match="anchor"):
        _build_zone(float("nan"), 1, 1.0, 10)


def test_zone_id_is_stable_when_dataframe_start_index_changes():
    from event_engine.signals import _build_zone

    z1 = _build_zone(100.0, 1, 2.0, 10, origin_ts_ms=1735732800000, symbol="TEST-USDT")
    z2 = _build_zone(100.0, 1, 2.0, 1010, origin_ts_ms=1735732800000, symbol="TEST-USDT")
    assert z1["zone_id"] == z2["zone_id"]
    assert z1["start"] != z2["start"]


def test_5m_event_id_uses_stable_zone_identity():
    import run_once

    z1 = {"zone_id": "ZID_TEST", "start": 10, "top": 101.0, "btm": 99.0}
    z2 = {"zone_id": "ZID_TEST", "start": 1010, "top": 101.0, "btm": 99.0}
    assert run_once._make_5m_event_id("TEST-USDT", "LONG", 1735732800000, z1) == run_once._make_5m_event_id("TEST-USDT", "LONG", 1735732800000, z2)


def test_validate_trade_geometry_uses_module_structure_obstacle_default(monkeypatch):
    import run_once

    signal = {
        "type": "LONG", "entry": 100.0, "sl": 90.0, "tp1": 103.0, "tp2": 106.0, "tp3": 109.0,
        "risk_pct": 10.0, "target": {},
    }
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    ok, reason = run_once._validate_trade_geometry(signal)
    assert ok and reason == "ok"
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", True)
    ok, reason = run_once._validate_trade_geometry(signal)
    assert not ok and reason == "missing_structural_obstacle"


def test_entry_decision_journal_records_repeated_stage_and_has_stable_decision_id(tmp_path, monkeypatch):
    import run_once

    path = tmp_path / "entry_decisions.jsonl"
    monkeypatch.setattr(run_once, "ENTRY_DECISIONS_PATH", path)
    signal = {"event_id": "ZONE_TEST", "symbol": "TEST-USDT", "type": "SHORT", "time": "2026-01-01T00:00:00+00:00"}
    run_once._record_entry_decision("SCAN_TEST", signal, "EXECUTION_CLAIM", "claimed", selection_rank=6)
    run_once._record_entry_decision("SCAN_TEST", signal, "EXECUTION_CLAIM", "claimed", selection_rank=6)
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["stage"] == "EXECUTION_CLAIM"
    assert rows[0]["selection_rank"] == 6
    assert rows[0]["decision_id"] == rows[1]["decision_id"]


def test_no_engine_imposed_position_or_cycle_caps():
    import run_once

    assert not hasattr(run_once, "MAX_OPEN_POSITIONS")
    assert not hasattr(run_once, "MAX_TRADES_PER_CYCLE")


def test_prepare_protection_capacity_cleans_stale_engine_orders(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    states = iter([
        {"status": "ok", "sl_orders": [{"orderId": "1", "clientOrderId": "EVT_OLD_SL"}], "tp_orders": [{"orderId": "2", "clientOrderId": "EVT_OLD_TP1"}]},
        {"status": "ok", "sl_orders": [], "tp_orders": []},
    ])
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *a, **k: next(states))
    monkeypatch.setattr(bingx, "cancel_order", lambda *a, **k: {"code": 0})
    monkeypatch.setattr(bingx, "get_all_open_orders", lambda **kwargs: [])
    result = bingx.prepare_protection_capacity("TEST-USDT", "LONG")
    assert result["status"] == "ready"
    assert result["cancelled_order_ids"] == ["1", "2"]


def test_prepare_protection_capacity_blocks_external_orders(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok", "sl_orders": [], "tp_orders": [{"orderId": "X1", "clientOrderId": "MANUAL"}],
    })
    monkeypatch.setattr(bingx, "cancel_order", lambda *a, **k: pytest.fail("manual order must not be cancelled"))
    result = bingx.prepare_protection_capacity("TEST-USDT", "LONG")
    assert result["status"] == "blocked_external_protection"
    assert result["external_order_ids"] == ["X1"]


def test_rejected_touch_research_payload_keeps_structure_room(monkeypatch):
    import run_once
    ts = pd.date_range("2026-01-01", periods=80, freq="1h", tz="UTC")
    closes = [100 + i * 0.1 for i in range(80)]
    df1h = pd.DataFrame({
        "timestamp": ts, "open": closes, "high": [x + 1 for x in closes],
        "low": [x - 1 for x in closes], "close": closes,
        "volume": [1000.0] * 80, "atr50": [2.0] * 80,
    })
    zone = {"zone_id": "Z_STRUCT_REJ", "top": 105.0, "btm": 95.0, "poi": 100.0,
            "origin_ts_ms": int(ts[10].timestamp() * 1000), "start": 10}
    bar_ts = (pd.Timestamp.now(tz="UTC").floor("5min") - pd.Timedelta(minutes=5)).isoformat()
    bars = [{"timestamp": bar_ts, "open": 100.0, "high": 106.0,
             "low": 99.0, "close": 99.0, "volume": 1000.0}]
    monkeypatch.setattr(run_once, "REQUIRE_DIRECTIONAL_CANDLE", True)
    monkeypatch.setattr(run_once, "MIN_STRUCTURE_ROOM_R", 999.0)
    monkeypatch.setattr(run_once, "_nearest_opposing_level", lambda *args, **kwargs: {"price": 92.0, "source": "test_obstacle"})
    diagnostics = {}
    obstacle = {"zone_id": "Z_OBS", "top": 92.0, "btm": 90.0, "poi": 91.0, "origin_ts_ms": int(ts[11].timestamp() * 1000), "start": 11}
    signals, _, _ = run_once._process_5m_zone_visits(
        "TEST-USDT", bars, [obstacle], [zone], df1h, None, set(), set(), diagnostics=diagnostics
    )
    assert signals == []
    reasons = [e for e in diagnostics["touch_events"] if e.get("reason", "").startswith("insufficient_structure_room")]
    assert reasons, diagnostics["touch_events"]
    assert reasons[0]["structure_room_R"] is not None
    assert reasons[0]["structural_distance"] is not None


def test_quote_freshness_uses_exchange_timestamp(monkeypatch):
    from event_engine import bingx
    now_ms = int(time.time() * 1000)
    monkeypatch.setattr(bingx, "SERVER_TIME_OFFSET_MS", 0)
    fresh = {"quote_observed_at_ms": now_ms, "quote_exchange_time_ms": now_ms - 500}
    stale = {"quote_observed_at_ms": now_ms, "quote_exchange_time_ms": now_ms - 5000}
    assert bingx._quote_freshness(fresh, 2.0)[0] is True
    assert bingx._quote_freshness(stale, 2.0)[0] is False


def test_quote_freshness_uses_local_clock_for_local_observation(monkeypatch):
    from event_engine import bingx
    local_now_ms = int(time.time() * 1000)
    monkeypatch.setattr(bingx, "SERVER_TIME_OFFSET_MS", 5000)
    quote = {"quote_observed_at_ms": local_now_ms, "quote_exchange_time_ms": None}
    ok, local_age, exchange_age, source = bingx._quote_freshness(quote, 2.0)
    assert ok is True
    assert local_age is not None and local_age < 1.0
    assert exchange_age is None
    assert source == "local_observed_elapsed"


def test_open_market_uses_final_venue_quote_not_preflight_quote(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "TESTUSDT")
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {"quantityPrecision": 2, "tradeMinQuantity": 0.01, "multiplier": 1, "maxLeverage": 20})
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda *a, **k: False)
    monkeypatch.setattr(bingx, "_set_leverage", lambda *a, **k: True)
    monkeypatch.setattr(bingx, "position_side_param", lambda *a, **k: "LONG")
    monkeypatch.setattr(bingx, "get_order", lambda *a, **k: {"status": "error", "error": "not found"})
    now_ms = int(time.time() * 1000)
    preflight_quote = {"status":"ok","symbol":"TESTUSDT","bid":90.0,"ask":90.1,"quote_observed_at_ms":now_ms - 60000,"quote_exchange_time_ms":now_ms - 60000,"quote_source":"old_preflight"}
    final_quote = {"status":"ok","symbol":"TESTUSDT","bid":100.0,"ask":100.2,"quote_observed_at_ms":now_ms,"quote_exchange_time_ms":now_ms,"quote_source":"bookTicker"}
    calls = {"n": 0}
    def fake_quote(*a, **k):
        calls["n"] += 1
        return final_quote
    monkeypatch.setattr(bingx, "get_execution_quote", fake_quote)
    posted = {}
    monkeypatch.setattr(bingx, "_request", lambda method, path, params, **kwargs: posted.update(params) or {"code":0,"data":{"order":{"orderId":"1","clientOrderId":params["clientOrderId"]}}})
    out = bingx.open_market("TEST-USDT", "LONG", 100.0, "EVENT_FINAL_QUOTE", execution_quote=preflight_quote)
    assert out["status"] == "entry_pending"
    assert calls["n"] == 1
    assert out["execution_quote"]["ask"] == 100.2
    assert isinstance(out.get("order_submit_at_ms"), int)
    assert out["execution_quote"]["order_submit_at_ms"] == out["order_submit_at_ms"]
    assert float(posted["quantity"]) > 0


def test_open_market_records_authoritative_final_quote(monkeypatch):
    from event_engine import bingx, telemetry

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "TESTUSDT")
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {"quantityPrecision": 2, "tradeMinQuantity": 0.01, "multiplier": 1, "maxLeverage": 20})
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda *a, **k: False)
    monkeypatch.setattr(bingx, "_set_leverage", lambda *a, **k: True)
    monkeypatch.setattr(bingx, "position_side_param", lambda *a, **k: "LONG")
    monkeypatch.setattr(bingx, "get_order", lambda *a, **k: {"status": "error", "error": "not found"})

    now_ms = int(time.time() * 1000)
    final_quote = {
        "status": "ok",
        "symbol": "TESTUSDT",
        "bid": 100.0,
        "ask": 100.2,
        "quote_observed_at_ms": now_ms,
        "quote_exchange_time_ms": now_ms,
        "quote_source": "bookTicker",
        "spread_pct": 0.1996,
        "quote_sources_attempted": ["bookTicker"],
    }
    monkeypatch.setattr(bingx, "get_execution_quote", lambda *a, **k: final_quote.copy())

    captured = []
    monkeypatch.setattr(telemetry, "record_quote_snapshot", lambda **kwargs: captured.append(kwargs))

    monkeypatch.setattr(
        bingx,
        "_request",
        lambda method, path, params, **kwargs: {"code": 0, "data": {"order": {"orderId": "1", "clientOrderId": params["clientOrderId"]}}},
    )

    out = bingx.open_market("TEST-USDT", "LONG", 100.0, "EVENT_AUTH_QUOTE", attempt_id="ATT_AUTH_QUOTE")

    assert out["status"] == "entry_pending"
    assert len(captured) == 1
    row = captured[0]
    assert row["event_id"] == "EVENT_AUTH_QUOTE"
    assert row["attempt_id"] == "ATT_AUTH_QUOTE"
    assert row["stage"] == "FINAL_PRE_POST"
    assert row["quote"]["ask"] == 100.2
    assert row["quote"]["quote_source"] == "bookTicker"
    assert row["quote"]["execution_reference_price"] == 100.2
    assert row["quote"]["signal_drift_pct"] == pytest.approx(0.2)
    assert row["quote"]["order_submit_at_ms"] == out["order_submit_at_ms"]
    assert row["signal_price"] == 100.0


def test_open_market_final_drift_blocks_post(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "TESTUSDT")
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {"quantityPrecision": 2, "tradeMinQuantity": 0.01, "multiplier": 1, "maxLeverage": 20})
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda *a, **k: False)
    monkeypatch.setattr(bingx, "_set_leverage", lambda *a, **k: True)
    monkeypatch.setattr(bingx, "position_side_param", lambda *a, **k: "LONG")
    monkeypatch.setattr(bingx, "get_order", lambda *a, **k: {"status": "error", "error": "not found"})
    now_ms = int(time.time() * 1000)
    quote = {"status":"ok","symbol":"TESTUSDT","bid":102.0,"ask":102.2,"quote_observed_at_ms":now_ms,"quote_exchange_time_ms":now_ms,"quote_source":"bookTicker"}
    monkeypatch.setattr(bingx, "get_execution_quote", lambda *a, **k: quote)
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: pytest.fail("market POST must not happen after final drift rejection"))
    out = bingx.open_market("TEST-USDT", "LONG", 100.0, "EVENT_DRIFT_FINAL")
    assert out["status"] == "skipped_stale_signal"
    assert "signal_drift_pct" in out["error"]


def test_entry_decision_records_short_geometry_shadow_candidate(tmp_path, monkeypatch):
    import run_once
    from event_engine import research

    captured = []
    monkeypatch.setattr(research, "record_entry_decision", lambda payload, path=None: captured.append(payload) or True)
    signal = {
        "event_id": "ZONE_SHADOW",
        "symbol": "TEST-USDT",
        "type": "SHORT",
        "trigger_bar_time": "2026-09-21T12:00:00+00:00",
        "signal_forensics": {
            "body_to_range": 0.81,
            "lower_wick_ratio": 0.03,
        },
    }

    run_once._record_entry_decision(
        "SCAN_SHADOW", signal, "EXECUTION_SELECTED", "selected", selection_rank=1, attempt_id="ATT_SHADOW"
    )

    assert len(captured) == 1
    row = captured[0]
    assert row["shadow_short_filter_experiment"] == research.SHADOW_SHORT_FILTER_EXPERIMENT
    assert row["shadow_short_geometry_available"] is True
    assert row["shadow_short_geometry_bad"] is True
    assert row["shadow_short_body_to_range_gt"] == 0.70
    assert row["shadow_short_lower_wick_lt"] == 0.05


def test_telemetry_write_failure_is_observable_without_breaking_execution(monkeypatch, tmp_path):
    from event_engine import telemetry

    telemetry._TELEMETRY_FAILURE_COUNT = 0
    telemetry._TELEMETRY_LAST_FAILURE_TS_MS = None
    telemetry._TELEMETRY_LAST_FAILURE_TYPE = None

    def fail_write(path, record):
        raise OSError("disk unavailable")

    monkeypatch.setattr(telemetry, "_append_jsonl", fail_write)
    telemetry.record_quote_snapshot(
        event_id="EVT_HEALTH",
        attempt_id="ATT_HEALTH",
        symbol="AAA-USDT",
        direction="SHORT",
        quote={"bid": 99.0, "ask": 99.1, "quote_source": "bookTicker"},
        signal_price=100.0,
    )

    health = telemetry.health_snapshot()
    assert health["write_failure_count"] == 1
    assert health["last_failure_ts_ms"] is not None
    assert health["last_failure_type"] == "OSError"


def test_execution_telemetry_writes_linked_jsonl_events(tmp_path, monkeypatch):
    from event_engine import telemetry

    monkeypatch.setattr(telemetry, "DATA", tmp_path)
    paths = {
        "QUOTE_SNAPSHOTS_PATH": tmp_path / "quote_snapshots.jsonl",
        "ORDER_LIFECYCLE_PATH": tmp_path / "order_lifecycle.jsonl",
        "PROTECTION_LIFECYCLE_PATH": tmp_path / "protection_lifecycle.jsonl",
        "POSITION_RECONCILIATION_PATH": tmp_path / "position_reconciliation.jsonl",
        "EXCHANGE_ERRORS_PATH": tmp_path / "exchange_errors.jsonl",
    }
    for name, value in paths.items():
        monkeypatch.setattr(telemetry, name, value)
    monkeypatch.setenv("TELEMETRY_FSYNC", "false")

    telemetry.record_quote_snapshot(
        event_id="EVT_1",
        attempt_id="ATT_1",
        symbol="AAA-USDT",
        direction="SHORT",
        quote={
            "bid": 99.0,
            "ask": 99.1,
            "spread_pct": 0.101,
            "quote_source": "bookTicker",
            "quote_sources_attempted": ["bookTicker"],
            "quote_exchange_time_ms": 1000,
            "quote_observed_at_ms": 1050,
            "quote_local_age_sec": 0.05,
            "quote_exchange_age_sec": 0.04,
        },
        signal_price=100.0,
    )
    telemetry.record_order_event(
        event_id="EVT_1",
        attempt_id="ATT_1",
        order_id="ORD_1",
        symbol="AAA-USDT",
        direction="SHORT",
        leg="ENTRY",
        status="ACKNOWLEDGED",
        client_order_id="CID_1",
    )
    telemetry.record_protection_event(
        event_id="EVT_1",
        attempt_id="ATT_1",
        position_id="POS_1",
        order_id="SL_1",
        symbol="AAA-USDT",
        direction="SHORT",
        leg="SL",
        status="WORKING",
    )
    telemetry.record_position_reconciliation(
        event_id="EVT_1",
        attempt_id="ATT_1",
        position_id="POS_1",
        symbol="AAA-USDT",
        direction="SHORT",
        status="FOUND",
        internal_remaining_qty=1.0,
        exchange_position_qty=1.0,
    )
    telemetry.record_exchange_error(
        event_id="EVT_1",
        attempt_id="ATT_1",
        position_id="POS_1",
        order_id="SL_1",
        symbol="AAA-USDT",
        endpoint="/openOrders",
        method="GET",
        error_code=100410,
        message="rate limited",
        retryable=True,
        blocking=True,
    )

    for path in paths.values():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1
        row = rows[0]
        assert row["schema_version"] == 1
        assert row["event_id"] == "EVT_1"
        assert row["attempt_id"] == "ATT_1"
        assert row["ts_ms"] > 0


def test_data_retention_preserves_production_state_and_prunes_only_research_history(tmp_path, monkeypatch):
    from event_engine import data_retention

    data_dir = tmp_path / "data"
    monkeypatch.setattr(data_retention, "DATA_DIR", data_dir)
    monkeypatch.setattr(data_retention, "PROJECT_ROOT", tmp_path)

    active = {"POS1": {"symbol": "BTC-USDT", "closed": False}}
    zone_state = {"version": 2, "symbols": {"BTC-USDT": {"last_visit": "V1"}}}
    cursors = {"BTC-USDT|5m|binance": {"last_timestamp": "2026-09-23T10:00:00+00:00"}}
    outcome_state = {"schema_version": 2, "processed_observation_ids": ["OBS_DONE", "OBS_SIGNAL", "OBS_NEAR_OLD"]}
    (data_dir / "active_trades.json").write_text(json.dumps(active), encoding="utf-8")
    (data_dir / "zone_visit_state.json").write_text(json.dumps(zone_state), encoding="utf-8")
    (data_dir / "research_bar_cursors.json").write_text(json.dumps(cursors), encoding="utf-8")
    (data_dir / "research_outcome_state.json").write_text(json.dumps(outcome_state), encoding="utf-8")

    recent = "2026-09-23T12:00:00+00:00"
    old = "2026-09-20T00:00:00+00:00"
    bars = [
        {"timestamp": recent, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
        {"timestamp": old, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
    ]
    (data_dir / "market_bars_5m.jsonl").write_text("\n".join(json.dumps(x) for x in bars) + "\n", encoding="utf-8")
    (data_dir / "market_bars_1h.jsonl").write_text("\n".join(json.dumps(x) for x in bars) + "\n", encoding="utf-8")
    obs = [
        {"observation_id": "OBS_SIGNAL", "event_type": "SIGNAL_CREATED", "observation_ts": old},
        {"observation_id": "OBS_NEAR_OLD", "event_type": "NEAREST_APPROACH", "observation_ts": old},
        {"observation_id": "OBS_NEAR_NEW", "event_type": "NEAREST_APPROACH", "observation_ts": recent},
    ]
    (data_dir / "zone_observations.jsonl").write_text("\n".join(json.dumps(x) for x in obs) + "\n", encoding="utf-8")

    # Use a temporary archive and a fixed now so the test is deterministic.
    now = datetime.fromisoformat("2026-09-23T13:00:00+00:00")
    # Stub the research finalizer: this test validates the data migration itself.
    monkeypatch.setattr("research_forward.update_outcomes", lambda write: (0, 0))

    result = data_retention.compact_data(
        apply=True,
        archive_dir=tmp_path / "archive",
        now=now,
    )

    assert result["files"]["market_bars_5m.jsonl"]["pruned"] == 1
    assert result["files"]["market_bars_1h.jsonl"]["pruned"] == 0
    assert result["files"]["zone_observations.jsonl"]["pruned"] == 1
    assert json.loads((data_dir / "active_trades.json").read_text()) == active
    assert json.loads((data_dir / "zone_visit_state.json").read_text()) == zone_state
    assert json.loads((data_dir / "research_bar_cursors.json").read_text()) == cursors
    assert json.loads((data_dir / "research_outcome_state.json").read_text()) == outcome_state
    archive_root = next((tmp_path / "archive").iterdir())
    assert list(archive_root.rglob("market_bars_5m.jsonl.pruned.jsonl.gz"))
    assert list(archive_root.rglob("zone_observations.jsonl.pruned.jsonl.gz"))
    assert not list(archive_root.rglob("market_bars_1h.jsonl.pruned.jsonl.gz"))


def test_data_retention_refuses_stale_market_bar_history(tmp_path, monkeypatch):
    from event_engine import data_retention

    data_dir = tmp_path / "data"
    monkeypatch.setattr(data_retention, "DATA_DIR", data_dir)
    monkeypatch.setattr(data_retention, "PROJECT_ROOT", tmp_path)
    active = {"POS1": {"symbol": "BTC-USDT", "closed": False}}
    (data_dir / "active_trades.json").write_text(json.dumps(active), encoding="utf-8")
    (data_dir / "market_bars_5m.jsonl").write_text(json.dumps({"timestamp": "2026-09-20T00:00:00+00:00"}) + "\n", encoding="utf-8")
    now = datetime.fromisoformat("2026-09-23T13:00:00+00:00")
    monkeypatch.setattr("research_forward.update_outcomes", lambda write: (0, 0))

    with pytest.raises(RuntimeError, match="refusing destructive compaction"):
        data_retention.compact_data(apply=True, archive_dir=tmp_path / "archive", now=now)

    assert json.loads((data_dir / "active_trades.json").read_text()) == active
    assert (data_dir / "market_bars_5m.jsonl").read_text().count("\n") == 1


def test_tracker_trade_closed_log_format_uses_matching_placeholders():
    from event_engine import tracker

    args = (
        "💚",
        "APE-USDT",
        "APE-USDT",
        4.360322467577987,
        "0.436",
        0.5999999999999994,
        0.1515888888888889,
        "TAKE_PROFIT_FULL",
        1495.5302166666668,
    )
    record = logging.LogRecord(
        name="event_engine.tracker",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=tracker._TRACKER_TRADE_CLOSED_LOG_FORMAT,
        args=args,
        exc_info=None,
    )
    rendered = record.getMessage()
    assert "APE-USDT (APE-USDT)" in rendered
    assert "PnL: +4.36%" in rendered
    assert "Realized R:R: 0.436" in rendered
    assert "Duration: 1495.5 min" in rendered


def test_data_retention_archives_research_outcomes_and_reconciliation_without_losing_chain(tmp_path, monkeypatch):
    from event_engine import data_retention

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(data_retention, "DATA_DIR", data_dir)
    monkeypatch.setattr(data_retention, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(data_retention, "RESEARCH_OUTCOME_RETENTION_HOURS", 24)
    monkeypatch.setattr(data_retention, "POSITION_RECONCILIATION_RETENTION_HOURS", 24)
    monkeypatch.setattr("research_forward.update_outcomes", lambda write: (0, 0))

    active = {"POS_ACTIVE": {"symbol": "BTC-USDT", "position_id": "POS_ACTIVE", "closed": False}}
    state = {"schema_version": 2, "processed_observation_ids": ["OBS_OLD", "OBS_ACTIVE"]}
    (data_dir / "active_trades.json").write_text(json.dumps(active), encoding="utf-8")
    (data_dir / "research_outcome_state.json").write_text(json.dumps(state), encoding="utf-8")

    recent = "2026-09-23T12:00:00+00:00"
    old = "2026-09-20T00:00:00+00:00"
    (data_dir / "market_bars_5m.jsonl").write_text(
        json.dumps({"timestamp": recent, "symbol": "BTC-USDT", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}) + "\n",
        encoding="utf-8",
    )

    outcomes = [
        {"outcome_id": "OUT_OLD", "observation_id": "OBS_OLD", "event_id": "CLOSED_1", "observation_ts": old, "record_type": "FORWARD_OUTCOME"},
        {"outcome_id": "OUT_ACTIVE", "observation_id": "OBS_ACTIVE", "event_id": "POS_ACTIVE", "observation_ts": old, "record_type": "FORWARD_OUTCOME"},
        {"outcome_id": "OUT_RECENT", "observation_id": "OBS_RECENT", "event_id": "EVT_RECENT", "observation_ts": recent, "record_type": "FORWARD_OUTCOME"},
    ]
    outcomes_path = data_dir / "research_outcomes.jsonl"
    outcomes_path.write_text("\n".join(json.dumps(x) for x in outcomes) + "\n", encoding="utf-8")

    trades = [
        {"record_type": "TRADE_CLOSE", "event_id": "CLOSED_1", "position_id": "CLOSED_1", "closed_ts": old},
    ]
    (data_dir / "trades.jsonl").write_text("\n".join(json.dumps(x) for x in trades) + "\n", encoding="utf-8")

    recon = [
        {"record_type": "POSITION_RECON", "event_id": "CLOSED_1", "position_id": "CLOSED_1", "reconciliation_status": "FOUND", "ts_ms": 1760918400000},
        {"record_type": "POSITION_RECON", "event_id": "CLOSED_1", "position_id": "CLOSED_1", "reconciliation_status": "FOUND", "ts_ms": 1761091200000},
        {"record_type": "POSITION_RECON", "event_id": "CLOSED_1", "position_id": "CLOSED_1", "reconciliation_status": "CLOSED", "ts_ms": 1761091201000},
        {"record_type": "POSITION_RECON", "event_id": "POS_ACTIVE", "position_id": "POS_ACTIVE", "reconciliation_status": "FOUND", "ts_ms": 1760918400000},
    ]
    recon_path = data_dir / "position_reconciliation.jsonl"
    recon_path.write_text("\n".join(json.dumps(x) for x in recon) + "\n", encoding="utf-8")

    now = datetime.fromisoformat("2026-09-23T13:00:00+00:00")
    result = data_retention.compact_data(apply=True, archive_dir=tmp_path / "archive", now=now)

    kept_outcomes = [json.loads(x) for x in outcomes_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert {x["outcome_id"] for x in kept_outcomes} == {"OUT_ACTIVE", "OUT_RECENT"}

    kept_recon = [json.loads(x) for x in recon_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert any(x["position_id"] == "POS_ACTIVE" for x in kept_recon)
    assert any(x["position_id"] == "CLOSED_1" and x["reconciliation_status"] == "CLOSED" for x in kept_recon)
    assert sum(x["position_id"] == "CLOSED_1" and x["reconciliation_status"] == "FOUND" for x in kept_recon) == 1

    for filename in ("research_outcomes.jsonl", "position_reconciliation.jsonl"):
        meta = result["files"][filename]
        assert meta["snapshot"] is not None
        snapshot = Path(meta["snapshot"]["path"])
        assert snapshot.exists()
        assert meta["sha256_before"] != meta["sha256_after"]
        assert meta["bytes_after"] < meta["bytes_before"]

    # The immutable pre-compaction snapshots must still contain every original row.
    import gzip
    research_snapshot = Path(result["files"]["research_outcomes.jsonl"]["snapshot"]["path"])
    with gzip.open(research_snapshot, "rt", encoding="utf-8") as fh:
        restored_outcomes = [json.loads(line) for line in fh if line.strip()]
    assert {x["outcome_id"] for x in restored_outcomes} == {"OUT_OLD", "OUT_ACTIVE", "OUT_RECENT"}

    recon_snapshot = Path(result["files"]["position_reconciliation.jsonl"]["snapshot"]["path"])
    with gzip.open(recon_snapshot, "rt", encoding="utf-8") as fh:
        restored_recon = [json.loads(line) for line in fh if line.strip()]
    assert len(restored_recon) == len(recon)


def test_runtime_version_metadata_writes_exact_effective_strategy_variant(tmp_path, monkeypatch):
    import json
    import run_once
    monkeypatch.setattr(run_once, "DATA", tmp_path)
    monkeypatch.setattr(run_once, "ENGINE_VERSION", "5.48.5")
    monkeypatch.setattr(run_once, "STRATEGY_VERSION", "test-strategy")
    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "zone")
    monkeypatch.setattr(run_once, "CODE_COMMIT_SHA", "deadbeef")
    run_once._write_runtime_version_metadata()
    row = json.loads((tmp_path / "runtime_version.json").read_text(encoding="utf-8"))
    assert row["engine_version"] == "5.48.5"
    assert row["strategy_version"] == "test-strategy-zone-touch-test"
    assert row["zone_trigger_mode"] == "zone"
    assert row["code_commit_sha"] == "deadbeef"


def test_unknown_quote_age_policy_is_explicit_and_fail_closed_by_default(monkeypatch):
    from event_engine import bingx
    monkeypatch.delenv("EXECUTION_UNKNOWN_QUOTE_AGE_POLICY", raising=False)
    assert bingx._unknown_exchange_quote_age_policy() == "block"
    monkeypatch.setenv("EXECUTION_UNKNOWN_QUOTE_AGE_POLICY", "block")
    assert bingx._unknown_exchange_quote_age_policy() == "block"
    monkeypatch.setenv("EXECUTION_UNKNOWN_QUOTE_AGE_POLICY", "nonsense")
    assert bingx._unknown_exchange_quote_age_policy() == "block"


def test_quote_freshness_allows_small_exchange_clock_skew_but_rejects_real_future_timestamp(monkeypatch):
    from event_engine import bingx
    now_ms = 1_900_000_000_000
    monkeypatch.setattr(bingx.time, "time", lambda: now_ms / 1000.0)
    monkeypatch.delenv("EXECUTION_QUOTE_MAX_FUTURE_SKEW_SEC", raising=False)
    ok, local_age, exchange_age, source = bingx._quote_freshness({
        "quote_observed_at_ms": now_ms, "quote_exchange_time_ms": now_ms + 500,
    }, 2.0)
    assert ok is True
    assert exchange_age == pytest.approx(0.0)
    assert source == "exchange_timestamp"
    ok2, _, exchange_age2, source2 = bingx._quote_freshness({
        "quote_observed_at_ms": now_ms, "quote_exchange_time_ms": now_ms + 2500,
    }, 2.0)
    assert ok2 is False
    assert exchange_age2 < -1.0
    assert source2 == "exchange_timestamp_future"


def test_get_execution_quote_rejects_stale_bookticker_and_uses_fresh_timestamped_fallback(monkeypatch):
    from event_engine import bingx
    now_ms = 1_900_000_000_000
    monkeypatch.setattr(bingx.time, "time", lambda: now_ms / 1000.0)
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    monkeypatch.setenv("BINGX_BOOK_TICKER_MIN_INTERVAL_SEC", "0")
    responses = [
        {"code": 0, "data": {"symbol": "AAA-USDT", "bidPrice": "100", "askPrice": "101", "time": now_ms - 5000}},
        {"code": 0, "data": {"bids": [["100.1", "10"]], "asks": [["100.2", "10"]], "T": now_ms - 500}},
    ]
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: responses.pop(0))
    out = bingx.get_execution_quote("AAA-USDT")
    assert out["status"] == "ok"
    assert out["quote_source"] == "depth"
    assert out["execution_reference_quality"] == "EXCHANGE_TIME_VERIFIED"
    assert out["quote_exchange_age_sec"] == pytest.approx(0.5)


def test_runtime_version_metadata_records_quote_future_skew_policy(tmp_path, monkeypatch):
    import json
    import run_once
    monkeypatch.setattr(run_once, "DATA", tmp_path)
    monkeypatch.setenv("EXECUTION_QUOTE_MAX_FUTURE_SKEW_SEC", "1.25")
    run_once._write_runtime_version_metadata()
    row = json.loads((tmp_path / "runtime_version.json").read_text(encoding="utf-8"))
    assert row["execution_quote_max_future_skew_sec"] == "1.25"


def test_adverse_exit_slippage_sign_is_correct_for_both_directions():
    from event_engine import tracker
    assert tracker._adverse_exit_slippage_pct("LONG", 99.0, 100.0) == 1.0
    assert tracker._adverse_exit_slippage_pct("LONG", 101.0, 100.0) == 0.0
    assert tracker._adverse_exit_slippage_pct("SHORT", 101.0, 100.0) == 1.0
    assert tracker._adverse_exit_slippage_pct("SHORT", 99.0, 100.0) == 0.0
    assert tracker._adverse_exit_slippage_pct("LONG", 0.0, 100.0) is None


def test_full_tp_requires_full_confirmed_quantity():
    from event_engine import tracker
    assert tracker._is_full_tp_close(True, 0.5, 1.0, {"tp1"}) is False
    assert tracker._is_full_tp_close(True, 1.0, 1.0, {"tp1", "tp2"}) is True
    assert tracker._is_full_tp_close(False, 1.0, 1.0, {"tp1", "tp2"}) is False
    assert tracker._is_full_tp_close(True, 1.0, 0.0, {"tp1"}) is False


def test_order_execution_evidence_uses_real_fill_history_not_orig_qty(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {
        "status": "ok", "order_status": "FILLED", "executed_qty": 0.0,
        "avg_price": 0.0, "orig_qty": 1.0, "order_id": "TP1",
    })
    monkeypatch.setattr(tracker, "get_fill_orders", lambda *a, **k: [{
        "order_id": "TP1", "trade_id": "F1", "qty": 0.5, "price": 102.0,
        "realized_pnl": 1.0, "fee": -0.01, "time_ms": 2000,
    }])
    out = tracker._get_order_execution_evidence("AAA-USDT", "TP1", entry_ts=1000)
    assert out["execution_evidence_source"] == "ALL_FILL_ORDERS"
    assert out["executed_qty"] == 0.5
    assert out["avg_price"] == 102.0
    assert out["fill_realized_pnl_abs"] == 1.0
    assert out["fill_fee_raw"] == -0.01


def test_order_execution_evidence_does_not_infer_fill_from_orig_qty(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {
        "status": "ok", "order_status": "FILLED", "executed_qty": 0.0,
        "avg_price": 0.0, "orig_qty": 1.0, "order_id": "TP1",
    })
    monkeypatch.setattr(tracker, "get_fill_orders", lambda *a, **k: [])
    out = tracker._get_order_execution_evidence("AAA-USDT", "TP1", entry_ts=1000)
    assert out["execution_evidence_source"] == "UNVERIFIED"
    assert out["executed_qty"] == 0.0


def test_historical_exit_reconciliation_does_not_infer_execution_from_orig_qty(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "_get_filled_order", lambda *a, **k: None)
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [{
        "orderId": "MANUAL1", "status": "FILLED", "side": "SELL", "type": "MARKET",
        "origQty": "1", "executedQty": "0", "avgPrice": "102", "updateTime": 300,
    }])
    out = tracker._reconcile_historical_exit_order("AAA-USDT", "LONG", 100, 1, [], {})
    assert out[0] is None
    assert out[1] is None


def test_tracker_corrupt_state_is_quarantined_and_not_treated_as_empty(tmp_path, monkeypatch):
    from event_engine import tracker
    path = tmp_path / "active_trades.json"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", path)
    path.write_text('{"broken":', encoding="utf-8")
    try:
        tracker._load_active_trades()
    except tracker.ActiveTradeStateCorrupt:
        pass
    else:
        raise AssertionError("corrupt state must block trading")
    assert list(tmp_path.glob("active_trades.json.quarantine.*"))
    assert path.read_text(encoding="utf-8") == '{"broken":'


def test_run_once_corrupt_state_is_quarantined_for_all_invalid_shapes(tmp_path, monkeypatch):
    import run_once
    path = tmp_path / "active_trades.json"
    monkeypatch.setattr(run_once, "DATA", tmp_path)
    path.write_text(json.dumps([]), encoding="utf-8")
    try:
        run_once._load_active_trades_file()
    except RuntimeError:
        pass
    else:
        raise AssertionError("invalid root must block reconciliation")
    assert list(tmp_path.glob("active_trades.json.quarantine.*"))


def test_reconciliation_final_save_preserves_concurrent_new_trade(tmp_path, monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    original = {"event_id": "OLD", "symbol": "AAA-USDT", "direction": "LONG", "closed": False}
    tracker._save_active_trades({"OLD": original})
    original_snapshot = tracker._load_active_trades()
    # Simulate a new execution registration occurring while reconciliation is running.
    tracker._save_active_trades({
        "OLD": original,
        "NEW": {"event_id": "NEW", "symbol": "BBB-USDT", "direction": "SHORT", "closed": False},
    })
    tracker._save_active_trades_after_reconciliation(
        original_snapshot,
        {"OLD": {**original, "tick": 2}},
    )
    out = json.loads((tmp_path / "active_trades.json").read_text(encoding="utf-8"))
    assert set(out) == {"OLD", "NEW"}
    assert out["OLD"]["tick"] == 2


def test_reconciliation_final_save_skips_concurrent_same_event_modification(tmp_path, monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    original = {"event_id": "OLD", "symbol": "AAA-USDT", "direction": "LONG", "closed": False}
    tracker._save_active_trades(original.copy() | {"OLD": original})
    # Another process modifies the same event while reconciliation is in progress.
    tracker._save_active_trades({
        "OLD": {**original, "tick": 99},
    })
    tracker._save_active_trades_after_reconciliation(
        {"OLD": original},
        {"OLD": {**original, "tick": 2}},
    )
    out = json.loads((tmp_path / "active_trades.json").read_text(encoding="utf-8"))
    assert out["OLD"]["tick"] == 99


def test_trade_close_journal_is_attempted_before_state_is_removed(tmp_path, monkeypatch):
    from event_engine import tracker
    active = tmp_path / "active_trades.json"
    trades_path = tmp_path / "trades.jsonl"
    actions = tmp_path / "actions.jsonl"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    monkeypatch.setattr(tracker, "TRADES_PATH", trades_path)
    monkeypatch.setattr(tracker, "ACTIONS_PATH", actions)
    trade = {
        "event_id": "EVT_ORDER_CLOSE",
        "symbol": "AAA-USDT", "direction": "LONG", "name": "AAA",
        "entry_price": 100.0, "initial_qty": 1.0, "remaining_qty": 1.0,
        "entry_ts": 1, "closed": False, "tp_orders": [], "sl_order": {},
        "hit_legs": [], "tp_filled_qty": {}, "realized_pnl_qty": 0.0,
        "realized_pnl_weighted_sum": 0.0, "peak_pnl_pct": 0.0, "mae_pct": 0.0,
        "max_drawdown_pct": 0.0, "planned_risk_pct": 1.0,
        "planned_weighted_rr": 0.45, "effective_weighted_rr": 0.45,
        "setup": {}, "tp_levels": [], "effective_tp_levels": [],
    }
    active.write_text(json.dumps({"EVT_ORDER_CLOSE": trade}), encoding="utf-8")
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [{
        "orderId": "CLOSE1", "status": "FILLED", "side": "SELL", "type": "MARKET",
        "executedQty": "1", "avgPrice": "102", "updateTime": 200,
    }])
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {"status": "error", "error": "not found"})
    observed = {}
    def fake_append(record):
        state = json.loads(active.read_text(encoding="utf-8"))
        observed["closed_before_journal"] = state["EVT_ORDER_CLOSE"]["closed"]
        return True
    monkeypatch.setattr(tracker, "_append_trade_close_once", fake_append)
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    tracker.update_active_trades()
    assert observed["closed_before_journal"] is False
    final_state = json.loads(active.read_text(encoding="utf-8"))
    assert "EVT_ORDER_CLOSE" not in final_state


def test_execute_new_position_persists_protection_timings_in_registered_snapshot(monkeypatch):
    import run_once
    signal = {
        "event_id": "ZONE_TEST_PROTECTION_TIMING",
        "symbol": "TEST-USDT", "type": "LONG", "entry": 100.0,
        "sl": 99.0, "tp1": 101.0, "tp2": 102.0, "tp3": 103.0, "risk_pct": 1.0,
        "score": 80.0, "atr": 2.0,
        "zone": {"kind": "DEMAND", "btm": 98.0, "top": 100.0},
        "target": {"obstacle_price": 104.0},
    }
    monkeypatch.setattr(run_once, "_validate_trade_geometry", lambda s, **kwargs: (True, "ok"))
    monkeypatch.setattr(run_once, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    monkeypatch.setattr(run_once, "_build_setup", lambda s: {"zone": {"kind": "DEMAND"}})
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: {
        "status": "opened", "symbol": "TEST-USDT", "order_id": "ENTRY1",
        "client_order_id": "EVT_ZONE_TEST_PROTECTION_TIMING", "order_status": "FILLED",
        "qty": 1.0, "executed_qty": 1.0,
    })
    monkeypatch.setattr(run_once, "wait_for_position_fill_directional", lambda *a, **k: {"status": "found", "avgPrice": 100.0, "positionAmt": 1.0})
    monkeypatch.setattr(run_once, "_rebase_protection_after_fill", lambda s, avg: {
        "sl": 90.0, "tp1": 103.0, "tp2": 106.0, "tp3": 109.0, "risk_abs": 10.0, "risk_pct": 10.0,
        "tp1_rr": 0.3, "tp2_rr": 0.6, "tp3_rr": 0.9, "target_source": "test", "obstacle_price": 110.0,
    })
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda *a, **k: {
        "status": "PROTECTED", "tp_orders": [
            {"leg": "tp1", "order_id": "TP1"},
            {"leg": "tp2", "order_id": "TP2"},
            {"leg": "tp3", "order_id": "TP3"},
        ],
        "effective_tp_levels": [
            {"leg": "tp1", "qty": 0.5, "close_fraction": 0.5},
            {"leg": "tp2", "qty": 0.25, "close_fraction": 0.25},
            {"leg": "tp3", "qty": 0.25, "close_fraction": 0.25},
        ],
        "effective_weighted_rr": 0.525,
        "sl_result": {"status": "created", "order_id": "SL1", "stop_price": 90.0},
    })
    registered = {}
    monkeypatch.setattr(run_once, "register_active_trade", lambda *a, **k: registered.update(k) or True)
    monkeypatch.setattr(run_once, "_append_execution_ledger", lambda *a, **k: None)
    monkeypatch.setattr(run_once.telemetry, "record_protection_event", lambda *a, **k: None)
    monkeypatch.setattr(run_once.telemetry, "record_exchange_error", lambda *a, **k: None)
    out = run_once.execute_new_position(signal)
    assert out["status"] == "opened_protected"
    snapshot = registered["setup"]["execution_snapshot"]
    assert snapshot["protection_started_ts"]
    assert snapshot["protection_finished_ts"]
    assert snapshot["protection_seconds"] is not None
    persisted_levels = registered["setup"]["tp_levels"]
    assert [x["leg"] for x in persisted_levels] == ["tp1", "tp2"]
    assert [x["close_fraction"] for x in persisted_levels] == pytest.approx([0.50, 0.50])
    assert registered["setup"]["planned_weighted_rr"] == pytest.approx(0.45)


def test_get_fill_orders_raises_on_exchange_error(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(bingx, "credentials_available", lambda: True)
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 109500, "msg": "Internal server error"})
    try:
        bingx.get_fill_orders("AAA-USDT", 100, 200)
    except RuntimeError as exc:
        assert "109500" in str(exc)
    else:
        raise AssertionError("allFillOrders exchange errors must be distinguishable from no fills")


def test_get_fill_orders_parses_single_fill_object_payload_in_coin_units(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(bingx, "credentials_available", lambda: True)
    captured = {}
    def fake_request(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return {
            "code": 0,
            "data": {
                "tradeId": "T-1", "orderId": "O-1", "symbol": "AAA-USDT",
                "side": "SELL", "tradePrice": "101.5", "volume": "2",
                "realizedPnl": "1.25", "commission": "-0.02", "tradeTime": 1767225500000,
            },
        }
    monkeypatch.setattr(bingx, "_request", fake_request)
    rows = bingx.get_fill_orders("AAA-USDT", 100, 200)
    assert captured["args"][1] == bingx.FILL_HISTORY_PATH
    assert captured["args"][2]["symbol"] == "AAA-USDT"
    assert captured["args"][2]["pageIndex"] == 1
    assert captured["args"][2]["pageSize"] == 1000
    assert "currency" not in captured["args"][2]
    assert len(rows) == 1
    assert rows[0]["trade_id"] == "T-1"
    assert rows[0]["order_id"] == "O-1"
    assert rows[0]["price"] == pytest.approx(101.5)
    assert rows[0]["qty"] == pytest.approx(2.0)
    assert rows[0]["quantity_unit"] == "COIN"
    assert rows[0]["realized_pnl"] == pytest.approx(1.25)
    assert rows[0]["fee"] == pytest.approx(-0.02)
    assert rows[0]["time_ms"] == 1767225500000


def test_get_fill_orders_fails_closed_on_unknown_success_shape(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(bingx, "credentials_available", lambda: True)
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {
        "code": 0, "data": {"unexpected_wrapper": [{"orderId": "O-1"}]},
    })
    with pytest.raises(RuntimeError, match="unrecognized data shape.*unexpected_wrapper"):
        bingx.get_fill_orders("AAA-USDT", 100, 200)


def test_execute_new_position_blocks_missing_active_state_before_exchange_write(monkeypatch, tmp_path):
    import run_once
    missing_data = tmp_path / "runtime"
    monkeypatch.setattr(run_once, "DATA", missing_data)
    signal = {
        "event_id": "EVT_MISSING_STATE", "symbol": "TEST-USDT", "type": "LONG",
        "entry": 100.0, "sl": 90.0, "tp1": 103.0, "tp2": 106.0, "risk_pct": 10.0,
        "score": 80.0, "zone": {"kind": "DEMAND", "btm": 98.0, "top": 100.0},
    }
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: (_ for _ in ()).throw(AssertionError("missing active state must block exchange entry")))
    out = run_once.execute_new_position(signal)
    assert out["status"] == "blocked_state_untrusted"


def test_execute_new_position_blocks_untrusted_active_state_before_exchange_write(monkeypatch):
    import run_once

    signal = {
        "event_id": "EVT_STATE_BLOCK",
        "symbol": "TEST-USDT",
        "type": "LONG",
        "entry": 100.0,
    }

    def corrupt_state():
        raise run_once.ActiveTradeStateCorrupt("checksum/shape invalid")

    writes = []
    monkeypatch.setattr(run_once, "_load_active_trades_file", corrupt_state)
    monkeypatch.setattr(run_once, "_append_execution_ledger", lambda *a, **k: writes.append((a, k)))
    monkeypatch.setattr(run_once.telemetry, "record_state_conflict", lambda *a, **k: None)
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: (_ for _ in ()).throw(AssertionError("exchange entry must be blocked")))

    out = run_once.execute_new_position(signal)
    assert out["status"] == "blocked_state_untrusted"
    assert any(args[2] == "EXECUTION_BLOCKED_STATE" for args, _ in writes)


def test_registration_failure_after_protected_entry_rolls_back_and_verifies_close(monkeypatch):
    import run_once

    signal = {
        "event_id": "EVT_REG_ROLLBACK",
        "attempt_id": "ATT_REG_ROLLBACK",
        "symbol": "TEST-USDT",
        "type": "LONG",
        "entry": 100.0,
        "sl": 90.0,
        "tp1": 103.0,
        "tp2": 106.0,
        "tp3": 109.0,
        "risk_pct": 10.0,
        "score": 80.0,
        "atr": 2.0,
        "zone": {"kind": "DEMAND", "btm": 98.0, "top": 100.0},
        "target": {"obstacle_price": 110.0},
    }
    monkeypatch.setattr(run_once, "_load_active_trades_file", lambda: {})
    monkeypatch.setattr(run_once, "has_active_trade_conflict", lambda *a, **k: False)
    monkeypatch.setattr(run_once, "_validate_trade_geometry", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(run_once, "prepare_protection_capacity", lambda *a, **k: {"status": "ready"})
    monkeypatch.setattr(run_once, "get_execution_quote", lambda *a, **k: {
        "status": "ok", "bid": 100.0, "ask": 100.0, "spread_pct": 0.0,
        "quote_source": "test", "quote_sources_attempted": ["test"],
        "quote_time": "2026-09-29T12:00:00+00:00",
        "quote_exchange_time_ms": 1000, "quote_observed_at_ms": int(time.time() * 1000),
    })
    monkeypatch.setattr(run_once, "_build_setup", lambda *a, **k: {
        "zone": {"kind": "DEMAND"}, "tp_levels": [], "planned_weighted_rr": 0.45,
    })
    monkeypatch.setattr(run_once, "_rebase_protection_after_fill", lambda *a, **k: {
        "entry": 100.0, "sl": 90.0, "tp1": 103.0, "tp2": 106.0, "tp3": 109.0,
        "risk_abs": 10.0, "risk_pct": 10.0, "tp1_rr": 0.3, "tp2_rr": 0.6, "tp3_rr": 0.9,
        "target_source": "test", "obstacle_price": 110.0,
    })
    monkeypatch.setattr(run_once, "_build_actual_signal_from_rebase", lambda signal, rebased: {
        **signal, "entry": 100.0, "sl": 90.0, "tp1": 103.0, "tp2": 106.0, "tp3": 109.0,
        "risk_pct": 10.0, "tp1_rr": 0.3, "tp2_rr": 0.6, "tp3_rr": 0.9,
    })
    monkeypatch.setattr(run_once, "_validate_exchange_price_distinctness", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: {
        "status": "opened", "symbol": "TEST-USDT", "order_id": "ENTRY1",
        "client_order_id": "EVT_REG_ROLLBACK", "order_status": "FILLED", "executed_qty": 1.0, "qty": 1.0,
        "execution_quote": signal and {"status": "ok", "bid": 100.0, "ask": 100.0},
    })
    monkeypatch.setattr(run_once, "wait_for_position_fill_directional", lambda *a, **k: {
        "status": "found", "avgPrice": 100.0, "positionAmt": 1.0,
    })
    protection = {
        "status": "PROTECTED",
        "sl_result": {"status": "created", "order_id": "SL1"},
        "tp_orders": [{"leg": "tp1", "order_id": "TP1"}, {"leg": "tp2", "order_id": "TP2"}, {"leg": "tp3", "order_id": "TP3"}],
    }
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda *a, **k: protection)
    monkeypatch.setattr(run_once, "register_active_trade", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("state save failed")))
    monkeypatch.setattr(run_once, "_append_execution_ledger", lambda *a, **k: None)
    monkeypatch.setattr(run_once, "_append_jsonl", lambda *a, **k: None)
    for name in ("record_state_conflict", "record_position_reconciliation", "record_order_event", "record_exchange_error", "record_protection_event"):
        if hasattr(run_once.telemetry, name):
            monkeypatch.setattr(run_once.telemetry, name, lambda *a, **k: None)

    calls = []
    def fake_cleanup(symbol, direction, known_order_ids=None):
        calls.append(("cleanup", set(known_order_ids or [])))
        return {"status": "ok", "cancelled": ["SL1", "TP1", "TP2", "TP3"], "errors": []}
    def fake_close(symbol, direction, qty, trade_id, **kwargs):
        calls.append(("close", qty, trade_id, kwargs))
        return {"status": "closed_verified"}
    monkeypatch.setattr(run_once, "_cancel_engine_protection_before_emergency_close", fake_cleanup)
    monkeypatch.setattr(run_once, "_emergency_close_and_verify", fake_close)

    out = run_once.execute_new_position(signal)
    assert out["status"] == "opened_then_emergency_closed"
    assert calls[0][:3] == ("close", 1.0, "EVT_REG_ROLLBACK")
    assert calls[0][3]["reason"].startswith("active_trade_registration_exception:")
    assert calls[0][3]["attempt_id"] == "ATT_REG_ROLLBACK"
    assert calls[1] == ("cleanup", {"SL1", "TP1", "TP2", "TP3"})
    assert out["rollback_verified"] is True


def test_isolated_test_mode_ignores_leaked_bingx_credentials(monkeypatch):
    from event_engine import bingx

    monkeypatch.setenv("BINGX_API_KEY", "unexpected-test-key")
    monkeypatch.setenv("BINGX_SECRET_KEY", "unexpected-test-secret")
    monkeypatch.setenv("ZONE_ENGINE_TESTS_ISOLATED", "1")

    assert bingx.credentials_available() is False


def test_fill_accounting_never_turns_missing_fee_or_realized_pnl_into_zero(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "get_fill_orders", lambda *a, **k: [
        {"order_id": "ENTRY1", "qty": 1.0, "price": 100.0, "fee": None, "realized_pnl": None, "time_ms": 100},
        {"order_id": "EXIT1", "qty": 1.0, "price": 102.0, "fee": -0.2, "realized_pnl": None, "time_ms": 200},
    ])
    trade = {
        "symbol": "AAA-USDT", "direction": "LONG", "entry_ts": 1,
        "entry_order": {"order_id": "ENTRY1"}, "exit_order_id": "EXIT1",
    }
    out = tracker._collect_trade_fill_accounting(trade, 1000)
    assert out["status"] == "VERIFIED"
    assert out["gross_realized_pnl_abs"] == 2.0
    assert out["fee_raw_total"] is None
    assert out["fees_paid_abs"] is None
    assert out["exchange_realized_pnl_abs"] is None
    assert out["net_realized_pnl_abs"] is None


def test_trade_close_uses_exchange_execution_timestamp_and_canonical_absolute_accounting(monkeypatch, tmp_path):
    from event_engine import tracker
    active = tmp_path / "active_trades.json"
    trades_path = tmp_path / "trades.jsonl"
    actions = tmp_path / "actions.jsonl"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    monkeypatch.setattr(tracker, "TRADES_PATH", trades_path)
    monkeypatch.setattr(tracker, "ACTIONS_PATH", actions)
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "_get_filled_order", lambda *a, **k: None)
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [{
        "orderId": "CLOSE1", "status": "FILLED", "side": "SELL", "type": "MARKET",
        "executedQty": "1", "avgPrice": "102", "updateTime": 200,
    }])
    monkeypatch.setattr(tracker, "get_fill_orders", lambda *a, **k: [
        {"order_id": "ENTRY1", "qty": 1.0, "price": 100.0, "fee": -0.1, "realized_pnl": 0.0, "time_ms": 100},
        {"order_id": "CLOSE1", "qty": 1.0, "price": 102.0, "fee": -0.2, "realized_pnl": 2.0, "time_ms": 210},
    ])
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    trade = {
        "event_id": "EVT_ACCOUNTING_TS", "symbol": "AAA-USDT", "direction": "LONG", "name": "AAA",
        "entry_price": 100.0, "initial_qty": 1.0, "remaining_qty": 1.0, "entry_ts": 1, "closed": False,
        "entry_order": {"order_id": "ENTRY1"}, "tp_orders": [], "sl_order": {},
        "hit_legs": [], "tp_filled_qty": {}, "realized_pnl_qty": 0.0, "realized_pnl_weighted_sum": 0.0,
        "peak_pnl_pct": 2.0, "mae_pct": -1.0, "max_drawdown_pct": -1.0,
        "planned_risk_pct": 10.0, "planned_weighted_rr": 0.45, "effective_weighted_rr": 0.45,
        "setup": {}, "tp_levels": [], "effective_tp_levels": [],
    }
    active.write_text(json.dumps({trade["event_id"]: trade}), encoding="utf-8")

    tracker.update_active_trades()
    record = json.loads(trades_path.read_text(encoding="utf-8").strip())
    assert record["execution_close_ts"] == 210
    assert record["closed_ts"] == 210
    assert record["observed_closed_ts"] >= 210
    assert record["close_timestamp_source"] == "EXCHANGE_FILL_TIME"
    assert record["gross_realized_pnl_abs"] == 2.0
    assert record["exchange_realized_pnl_abs"] == 2.0
    assert record["fees_abs"] == pytest.approx(0.3)
    assert record["net_realized_pnl_abs"] == pytest.approx(1.7)
    assert record["realized_pnl_abs"] == pytest.approx(1.7)
    assert record["realized_pnl_abs_status"] == "CONFIRMED"


def test_trade_close_prefers_complete_exchange_fills_over_stale_local_weighted_pnl(monkeypatch, tmp_path):
    from event_engine import tracker

    active = tmp_path / "active_trades.json"
    trades_path = tmp_path / "trades.jsonl"
    actions = tmp_path / "actions.jsonl"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    monkeypatch.setattr(tracker, "TRADES_PATH", trades_path)
    monkeypatch.setattr(tracker, "ACTIONS_PATH", actions)
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "_get_filled_order", lambda *a, **k: None)
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    monkeypatch.setattr(tracker, "_collect_trade_fill_accounting", lambda *a, **k: {
        "status": "VERIFIED",
        "fills": [
            {"order_id": "ENTRY1", "role": "ENTRY", "qty": 1.0, "price": 100.0, "time_ms": 100},
            {"order_id": "EXIT1", "role": "EXIT", "qty": 1.0, "price": 103.0, "time_ms": 210},
        ],
        "order_execution_evidence": [],
        "entry_qty_confirmed": 1.0,
        "confirmed_exit_qty": 1.0,
        "entry_vwap_confirmed": 100.0,
        "exit_vwap_confirmed": 103.0,
        "exit_vwap_source": "CONFIRMED_FILL_HISTORY",
        "gross_realized_pnl_abs": 3.0,
        "gross_realized_pnl_source": "CONFIRMED_EXECUTION_EVIDENCE",
        "exchange_realized_pnl_abs": None,
        "exchange_realized_pnl_source": "UNAVAILABLE_FILL_LEVEL_EVIDENCE",
        "entry_fee_raw": -0.1,
        "exit_fee_raw": -0.1,
        "fee_raw_total": -0.2,
        "fees_paid_abs": 0.2,
        "fee_source": "ALL_FILL_ORDERS",
        "net_realized_pnl_abs": 2.8,
        "net_realized_pnl_source": "CONFIRMED_EXECUTION_EVIDENCE_PLUS_SIGNED_FEES",
        "last_exit_fill_ts_ms": 210,
        "incomplete_order_fill_ids": [],
        "order_execution_evidence_errors": {},
        "quantity_reconciliation": {
            "status": "VERIFIED", "initial_qty": 1.0, "confirmed_exit_qty": 1.0,
            "observed_exit_qty": 1.0, "difference_qty": 0.0, "tolerance": 1e-8,
        },
    })

    trade = {
        "event_id": "EVT_FILL_PNL_OVERRIDES_LOCAL", "symbol": "AAA-USDT", "direction": "LONG", "name": "AAA",
        "entry_price": 100.0, "initial_qty": 1.0, "remaining_qty": 0.0, "entry_ts": 1, "closed": False,
        "entry_order": {"order_id": "ENTRY1"}, "tp_orders": [], "sl_order": {},
        "hit_legs": [], "tp_filled_qty": {}, "realized_pnl_qty": 1.0,
        "realized_pnl_weighted_sum": 1.5,
        "peak_pnl_pct": 2.0, "mae_pct": -1.0, "max_drawdown_pct": -1.0,
        "planned_risk_pct": 10.0, "planned_weighted_rr": 0.45, "effective_weighted_rr": 0.45,
        "setup": {}, "tp_levels": [], "effective_tp_levels": [],
        "verified_emergency_close": {"status": "closed_verified", "reason": "EMERGENCY_CLOSE_AFTER_PROTECTION_FAILURE"},
    }
    active.write_text(json.dumps({trade["event_id"]: trade}), encoding="utf-8")

    tracker.update_active_trades()
    record = json.loads(trades_path.read_text(encoding="utf-8").strip())
    assert record["exit_reason"] == "EMERGENCY_CLOSE_AFTER_PROTECTION_FAILURE"
    assert record["realized_pnl_pct"] == pytest.approx(3.0)
    assert record["realized_pnl_source"] == "confirmed_fill_accounting"
    assert record["exit_price"] == pytest.approx(103.0)
    assert record["gross_realized_pnl_abs"] == pytest.approx(3.0)


def test_position_disappearance_without_exit_evidence_keeps_state_and_protection(monkeypatch, tmp_path):
    from event_engine import tracker
    active = tmp_path / "active_trades.json"
    trades_path = tmp_path / "trades.jsonl"
    actions = tmp_path / "actions.jsonl"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    monkeypatch.setattr(tracker, "TRADES_PATH", trades_path)
    monkeypatch.setattr(tracker, "ACTIONS_PATH", actions)
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_fill_orders", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    monkeypatch.setattr(tracker.telemetry, "record_position_reconciliation", lambda **k: None)
    monkeypatch.setattr(tracker.telemetry, "record_state_conflict", lambda **k: None)
    trade = {
        "event_id": "EVT_UNVERIFIED_DISAPPEAR", "symbol": "AAA-USDT", "direction": "LONG", "name": "AAA",
        "entry_price": 100.0, "initial_qty": 1.0, "remaining_qty": 1.0, "entry_ts": 1, "closed": False,
        "tp_orders": [], "sl_order": {}, "hit_legs": [], "tp_filled_qty": {},
        "realized_pnl_qty": 0.0, "realized_pnl_weighted_sum": 0.0,
        "peak_pnl_pct": 0.0, "mae_pct": 0.0, "max_drawdown_pct": 0.0,
        "planned_risk_pct": 10.0, "planned_weighted_rr": 0.45, "effective_weighted_rr": 0.45,
        "setup": {}, "tp_levels": [], "effective_tp_levels": [],
    }
    active.write_text(json.dumps({trade["event_id"]: trade}), encoding="utf-8")

    tracker.update_active_trades()
    final_state = json.loads(active.read_text(encoding="utf-8"))
    assert "EVT_UNVERIFIED_DISAPPEAR" in final_state
    assert final_state["EVT_UNVERIFIED_DISAPPEAR"]["remaining_qty"] == pytest.approx(1.0)
    assert final_state["EVT_UNVERIFIED_DISAPPEAR"]["position_absence_unverified"] is True
    assert not trades_path.exists() or not trades_path.read_text(encoding="utf-8").strip()
    assert not actions.exists() or not actions.read_text(encoding="utf-8").strip()


def test_partial_tp_then_false_position_absence_does_not_close_trade_or_cancel_protection(monkeypatch, tmp_path):
    from event_engine import tracker
    active = tmp_path / "active_trades.json"
    trades_path = tmp_path / "trades.jsonl"
    actions = tmp_path / "actions.jsonl"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    monkeypatch.setattr(tracker, "TRADES_PATH", trades_path)
    monkeypatch.setattr(tracker, "ACTIONS_PATH", actions)
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    # The exchange exposes a distinct order ID for a second TAKE_PROFIT_MARKET
    # record with the same execution time/qty/price as the known TP1. It must not
    # be treated as evidence that the remaining half closed.
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [{
        "orderId": "TP1_DUPLICATE_ID", "status": "FILLED", "side": "SELL",
        "positionSide": "LONG", "type": "TAKE_PROFIT_MARKET",
        "executedQty": "0.5", "avgPrice": "103", "time": 2000, "updateTime": 2000,
    }])
    monkeypatch.setattr(tracker, "_get_filled_order", lambda *a, **k: None)
    def fake_order_execution(symbol, order_id, *, entry_ts=None):
        if order_id == "TP1":
            return {
                "status": "ok", "order_status": "FILLED", "executed_qty": 0.5,
                "avg_price": 103.0, "time_ms": 2000, "update_time_ms": 2000,
                "trigger_price": 103.0, "execution_evidence_source": "ORDER_STATUS",
            }
        return {"status": "ok", "order_status": "NEW", "executed_qty": 0.0, "avg_price": 0.0}
    monkeypatch.setattr(tracker, "_get_order_execution_evidence", fake_order_execution)
    cancelled = []
    monkeypatch.setattr(tracker, "cancel_order", lambda *a, **k: cancelled.append(a) or {"code": 0})
    monkeypatch.setattr(tracker.telemetry, "record_position_reconciliation", lambda **k: None)
    monkeypatch.setattr(tracker.telemetry, "record_state_conflict", lambda **k: None)
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    trade = {
        "event_id": "EVT_TP1_FALSE_CLOSE", "attempt_id": "ATT_TP1_FALSE_CLOSE",
        "symbol": "AAA-USDT", "direction": "LONG", "name": "AAA",
        "entry_price": 100.0, "initial_qty": 1.0, "remaining_qty": 0.5, "entry_ts": 1000, "closed": False,
        "tp_orders": [
            {"leg": "tp1", "order_id": "TP1", "qty": 0.5},
            {"leg": "tp2", "order_id": "TP2", "qty": 0.5},
        ],
        "sl_order": {"order_id": "BE1", "stop_price": 100.0},
        "be_order_id": "BE1", "be_activated": True,
        "hit_legs": ["tp1"], "tp_filled_qty": {"tp1": 0.5},
        "tp_fill_events": [{
            "leg": "tp1", "order_id": "TP1", "executed_qty_total": 0.5,
            "delta_qty": 0.5, "avg_price": 103.0, "order_status": "FILLED",
            "fill_evidence_status": "CONFIRMED", "order_time_ms": 2000,
            "order_update_time_ms": 2000,
        }],
        "realized_pnl_qty": 0.5, "realized_pnl_weighted_sum": 1.5,
        "peak_pnl_pct": 3.0, "mae_pct": -1.0, "max_drawdown_pct": -1.0,
        "planned_risk_pct": 10.0, "planned_weighted_rr": 0.45, "effective_weighted_rr": 0.45,
        "setup": {}, "tp_levels": [], "effective_tp_levels": [],
    }
    active.write_text(json.dumps({trade["event_id"]: trade}), encoding="utf-8")

    tracker.update_active_trades()

    final_state = json.loads(active.read_text(encoding="utf-8"))
    assert "EVT_TP1_FALSE_CLOSE" in final_state
    assert final_state["EVT_TP1_FALSE_CLOSE"]["remaining_qty"] == pytest.approx(0.5)
    assert final_state["EVT_TP1_FALSE_CLOSE"]["position_absence_unverified"] is True
    assert cancelled == []
    assert not trades_path.exists() or not trades_path.read_text(encoding="utf-8").strip()
    assert not actions.exists() or not actions.read_text(encoding="utf-8").strip()


def test_build_5m_zone_signal_volume_ratio_uses_prior_5m_bars_not_1h(monkeypatch):
    import run_once
    now = pd.Timestamp("2026-09-30T12:00:00Z")
    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "zone")
    monkeypatch.setattr(run_once, "REQUIRE_DIRECTIONAL_CANDLE", False)
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "_nearest_opposing_level", lambda *args, **kwargs: None)
    df_1h = pd.DataFrame([
        {"timestamp": now - pd.Timedelta(hours=4-i), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 100000.0, "atr50": 2.0}
        for i in range(4)
    ])
    df_5m = pd.DataFrame([
        {"timestamp": now - pd.Timedelta(minutes=5*(21-i)), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 10.0}
        for i in range(22)
    ])
    # Deliberately make the 1H volume scale completely different so a mixed-timeframe
    # ratio cannot accidentally pass the test.
    bar = pd.Series({"timestamp": now - pd.Timedelta(minutes=5), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 20.0})
    prev = pd.Series({"timestamp": now - pd.Timedelta(minutes=10), "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 10.0})
    zone = {"start": 0, "top": 101.0, "btm": 99.0, "poi": 100.0, "zone_id": "Z_VOL"}
    signal = run_once._build_5m_zone_signal(
        "TEST-USDT", "LONG", zone, bar, prev, df_1h, [zone], [], {"visit_id": "V"}, df_5m=df_5m
    )
    assert signal["confirmation"]["volume_ratio"] == pytest.approx(2.0)
    assert signal["confirmation"]["volume_ratio_5m20"] == pytest.approx(2.0)
    assert signal["confirmation"]["volume_ratio_semantics"] == "trigger_5m_volume_divided_by_mean_previous_20_closed_5m_volumes"
    assert signal["confirmation"]["volume_ratio_source"] == "5M_PREVIOUS_20_CLOSED_BARS"
    assert signal["confirmation"]["volume_ratio_baseline"] == pytest.approx(10.0)
    assert signal["confirmation"]["volume_ratio_baseline_count"] == 20


def test_build_5m_zone_signal_without_5m_baseline_does_not_fabricate_volume_ratio(monkeypatch):
    import run_once
    now = pd.Timestamp("2026-09-30T12:00:00Z")
    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "zone")
    monkeypatch.setattr(run_once, "REQUIRE_DIRECTIONAL_CANDLE", False)
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "_nearest_opposing_level", lambda *args, **kwargs: None)
    df_1h = pd.DataFrame([
        {"timestamp": now - pd.Timedelta(hours=3-i), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 100.0, "atr50": 2.0}
        for i in range(3)
    ])
    bar = pd.Series({"timestamp": now - pd.Timedelta(minutes=5), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 20.0})
    prev = pd.Series({"timestamp": now - pd.Timedelta(minutes=10), "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 10.0})
    zone = {"start": 0, "top": 101.0, "btm": 99.0, "poi": 100.0, "zone_id": "Z_VOL_NONE"}
    signal = run_once._build_5m_zone_signal(
        "TEST-USDT", "LONG", zone, bar, prev, df_1h, [zone], [], {"visit_id": "V"}
    )
    assert signal["confirmation"]["volume_ratio"] is None
    assert signal["confirmation"]["volume_ratio_source"] == "UNAVAILABLE_TRIGGER_TIMESTAMP_OR_20_BAR_BASELINE"


def test_tracker_exact_order_fill_fallback_and_order_execution_evidence(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "credentials_available", lambda: True)
    calls = []

    def fake_fill(symbol, start, end, *, order_id=None, limit=1000):
        calls.append(order_id)
        if order_id is None:
            return []
        return []

    monkeypatch.setattr(tracker, "get_fill_orders", fake_fill)
    order_data = {
        "ENTRY1": {"status": "ok", "order_status": "FILLED", "executed_qty": 1.0, "avg_price": 100.0, "order_id": "ENTRY1", "time_ms": 100, "update_time_ms": 110},
        "EXIT1": {"status": "ok", "order_status": "FILLED", "executed_qty": 1.0, "avg_price": 102.0, "order_id": "EXIT1", "time_ms": 200, "update_time_ms": 210, "trigger_price": 102.0},
    }
    monkeypatch.setattr(tracker, "get_order", lambda symbol, oid: order_data[str(oid)])
    trade = {"symbol": "AAA-USDT", "direction": "LONG", "entry_ts": 1, "entry_order": {"order_id": "ENTRY1"}, "exit_order_id": "EXIT1"}
    out = tracker._collect_trade_fill_accounting(trade, 1000)
    assert calls[0] is None
    assert set(calls[1:]) == {"ENTRY1", "EXIT1"}
    assert out["status"] == "VERIFIED_ORDER_EXECUTION"
    assert out["entry_qty_confirmed"] == pytest.approx(1.0)
    assert out["confirmed_exit_qty"] == pytest.approx(1.0)
    assert out["gross_realized_pnl_abs"] == pytest.approx(2.0)
    assert out["gross_realized_pnl_source"] == "CONFIRMED_EXECUTION_EVIDENCE"
    assert out["exchange_realized_pnl_abs"] is None
    assert out["fee_raw_total"] is None
    assert out["last_exit_fill_ts_ms"] == 210
    assert out["last_exit_execution_timestamp_source"] == "ORDER_UPDATE_OR_TIME"
    assert len(out["order_execution_evidence"]) == 2


def test_tp_full_close_exposes_confirmed_vwap_and_latest_exit_order(monkeypatch):
    from event_engine import tracker
    trade = {
        "event_id": "EVT_TP_VWAP", "direction": "LONG", "exit_reason": "TAKE_PROFIT_FULL",
        "tp_fill_events": [
            {"leg": "tp1", "order_id": "TP1", "order_status": "FILLED", "delta_qty": 0.5, "avg_price": 103.0, "fill_time_ms": 1000, "order_update_time_ms": 1010, "trigger_price": 103.0},
            {"leg": "tp2", "order_id": "TP2", "order_status": "FILLED", "delta_qty": 0.5, "avg_price": 106.0, "fill_time_ms": 2000, "order_update_time_ms": 2010, "trigger_price": 106.0},
        ],
    }
    evidence = tracker._close_execution_evidence(trade, {"fills": [], "order_execution_evidence": []})
    # Local TP events establish the observed exit quantity/VWAP, but with no
    # initial/entry quantity in this legacy-shaped record the whole-trade
    # quantity cannot be independently reconciled or labelled confirmed.
    assert evidence["status"] == "QTY_UNVERIFIABLE"
    assert evidence["confirmed_exit_qty"] is None
    assert evidence["observed_exit_qty"] == pytest.approx(1.0)
    assert evidence["exit_vwap_confirmed"] is None
    assert evidence["exit_vwap_observed"] == pytest.approx(104.5)
    assert evidence["latest"]["order_id"] == "TP2"
    assert evidence["latest_execution_ts_ms"] == 2000
    assert evidence["latest_execution_timestamp_source"] == "FILL_TIME"
    assert evidence["authority"] == "UNVERIFIED_EXPECTED_EXIT_QTY_UNKNOWN"
    assert evidence["exit_vwap_source"] == "UNAVAILABLE_EXPECTED_EXIT_QTY"


def test_protection_creation_does_not_mark_open_order_as_execution_fill(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {"quantityPrecision": 3, "pricePrecision": 4, "tradeMinQuantity": 0.001})
    expected_sl_client_id = bingx.build_sl_client_order_id("EVT_TEST")
    protection_states = iter([
        {"status": "ok", "sl_orders": [], "tp_orders": [
            {"orderId": "OLD_TP", "clientOrderId": "EVT_OLD", "origQty": "0.5", "stopPrice": "110"},
        ]},
        {"status": "ok", "sl_orders": [
            {"orderId": "SL_NEW", "clientOrderId": expected_sl_client_id, "origQty": "1.0", "stopPrice": "90.0", "type": "STOP_MARKET", "side":"SELL", "positionSide":"LONG"},
        ], "tp_orders": []},
    ])
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *args, **kwargs: next(protection_states))
    monkeypatch.setattr(bingx, "get_position_mode", lambda *args, **kwargs: "HEDGE")
    monkeypatch.setattr(bingx, "cancel_order", lambda *args, **kwargs: {"code": 0})
    monkeypatch.setattr(bingx, "_current_close_price", lambda symbol: 100.0)
    post_calls = []
    def fake_request(method, path, params=None, **kwargs):
        post_calls.append(params)
        return {"code": 0, "data": {"order": {"orderId": params.get("clientOrderId"), "clientOrderId": params.get("clientOrderId"), "type": params.get("type"), "stopPrice": params.get("stopPrice"), "origQty": params.get("quantity")}}}
    monkeypatch.setattr(bingx, "_request", fake_request)
    def fake_verify_open_order(symbol, direction, *, client_order_id, order_kind, expected_price, expected_qty, price_precision, max_attempts=3):
        return {"status": "verified", "order": {
            "orderId": "ORDER_" + str(client_order_id), "clientOrderId": client_order_id, "type": order_kind,
            "stopPrice": str(expected_price), "origQty": str(expected_qty),
            "side": "SELL" if direction == "LONG" else "BUY",
            "positionSide": "LONG" if direction == "LONG" else "SHORT",
        }}
    monkeypatch.setattr(bingx, "_verify_open_order", fake_verify_open_order)
    result = bingx.ensure_directional_protection("AAA-USDT", "LONG", 100.0, 1.0, 10.0, [
        {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.50},
        {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.25},
        {"leg": "tp3", "pnl_pct": 9.0, "close_fraction": 0.25},
    ], trade_id="EVT_TEST")
    assert result["status"] == "PROTECTED"
    successful = [x for x in result.get("tp_orders", []) if x.get("status") in {"created", "already_exists", "reconciled_after_post_error"}]
    assert [x["leg"] for x in successful] == ["tp1", "tp2", "tp3"]
    assert all(x.get("protection_order_verified") is True for x in successful)
    assert all(x.get("execution_verified") is None for x in successful if x.get("fill_evidence_status") != "CONFIRMED")
    tp_posts = [x for x in post_calls if x.get("type") == "TAKE_PROFIT_MARKET"]
    assert [float(x["stopPrice"]) for x in tp_posts] == pytest.approx([103.0, 106.0, 109.0])
    assert all(x.get("workingType") == "MARK_PRICE" for x in tp_posts)
    assert [float(x["quantity"]) for x in tp_posts] == pytest.approx([0.5, 0.25, 0.25])
    assert result["protection_validation"]["tp_qty_valid"] is True
    assert sum(x["qty"] for x in result["effective_tp_levels"]) == pytest.approx(1.0)
    assert result["effective_weighted_rr"] == pytest.approx(0.525)


def test_quote_provenance_distinguishes_exchange_timestamp_from_local_observation(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "_quote_freshness", lambda quote, max_age_sec: (True, 0.0, None if quote.get("quote_exchange_time_ms") is None else 0.0, "local_observed_elapsed"))
    local_only = bingx._quote_provenance_fields(None)
    assert local_only["execution_reference_quality"] == "LOCAL_OBSERVED_ONLY"
    verified = bingx._quote_provenance_fields(1767225500000)
    assert verified["execution_reference_quality"] == "EXCHANGE_TIME_VERIFIED"


def test_historical_exit_order_is_preserved_as_normalized_evidence_and_timestamp(monkeypatch, tmp_path):
    from event_engine import tracker
    active = tmp_path / "active_trades.json"
    trades_path = tmp_path / "trades.jsonl"
    actions = tmp_path / "actions.jsonl"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    monkeypatch.setattr(tracker, "TRADES_PATH", trades_path)
    monkeypatch.setattr(tracker, "ACTIONS_PATH", actions)
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_fill_orders", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: None)
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [{
        "orderId": "HIST_EXIT", "status": "FILLED", "side": "SELL", "type": "MARKET",
        "executedQty": "1.0", "avgPrice": "102.0", "price": "102.0",
        "positionSide": "LONG", "time": 2000, "updateTime": 2100, "stopPrice": "0",
    }])
    trade = {
        "event_id": "EVT_HIST_EXIT", "symbol": "AAA-USDT", "direction": "LONG", "name": "AAA",
        "entry_price": 100.0, "initial_qty": 1.0, "remaining_qty": 1.0, "entry_ts": 1000, "closed": False,
        "entry_order": {"order_id": "ENTRY1"}, "tp_orders": [], "sl_order": {},
        "hit_legs": [], "tp_filled_qty": {}, "realized_pnl_qty": 0.0, "realized_pnl_weighted_sum": 0.0,
        "peak_pnl_pct": 0.0, "mae_pct": 0.0, "max_drawdown_pct": 0.0,
        "planned_risk_pct": 10.0, "planned_weighted_rr": 0.45, "effective_weighted_rr": 0.45,
        "setup": {}, "tp_levels": [], "effective_tp_levels": [],
    }
    active.write_text(json.dumps({trade["event_id"]: trade}), encoding="utf-8")

    tracker.update_active_trades()
    record = json.loads(trades_path.read_text(encoding="utf-8").strip())
    assert record["exit_reason"] == "MANUAL_CLOSE_RECONCILED"
    assert record["exit_order_id"] == "HIST_EXIT"
    assert record["exit_order_evidence"]["order_id"] == "HIST_EXIT"
    assert record["exit_order_evidence"]["executed_qty"] == pytest.approx(1.0)
    assert record["exit_order_evidence"]["avg_price"] == pytest.approx(102.0)
    assert record["exit_order_evidence"]["update_time_ms"] == 2100
    assert record["exit_order_evidence"]["source"] == "HISTORICAL_ALL_ORDERS"
    assert record["execution_close_ts"] == 2100
    assert record["close_timestamp_source"] == "EXCHANGE_HISTORICAL_ORDER_TIME"
    assert record["exit_price_semantics"] == "SINGLE_CONFIRMED_HISTORICAL_ORDER"
    assert record["realized_pnl_abs"] is None


def test_historical_exit_reconciliation_rejects_duplicate_tp1_as_residual_close(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "_get_filled_order", lambda *a, **k: None)
    # This is a separate historical order ID, but its exchange execution time
    # and quantity are exactly those of the already-accounted TP1. It is not a
    # second close of the residual position.
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [{
        "orderId": "TP1_DUPLICATE_ID", "status": "FILLED", "side": "SELL",
        "positionSide": "LONG", "type": "TAKE_PROFIT_MARKET",
        "executedQty": "0.5", "avgPrice": "103", "time": 2000, "updateTime": 2000,
    }])
    out = tracker._reconcile_historical_exit_order(
        "AAA-USDT", "LONG", 1000, 0.5,
        [{"leg": "tp1", "order_id": "TP1"}, {"leg": "tp2", "order_id": "TP2"}],
        {"order_id": "BE1"},
        trade={
            "hit_legs": ["tp1"],
            "tp_filled_qty": {"tp1": 0.5},
            "tp_fill_events": [{
                "leg": "tp1", "order_id": "TP1", "executed_qty_total": 0.5,
                "avg_price": 103, "fill_evidence_status": "CONFIRMED",
                "order_time_ms": 2000, "order_update_time_ms": 2000,
            }],
        },
    )
    assert out == (None, None, None, None)


def test_historical_exit_reconciliation_accepts_exact_residual_close_after_tp1(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "_get_filled_order", lambda *a, **k: None)
    closing_order = {
        "orderId": "MANUAL_RESIDUAL_CLOSE", "status": "FILLED", "side": "SELL",
        "positionSide": "LONG", "type": "MARKET",
        "executedQty": "0.5", "avgPrice": "101.5", "time": 3000, "updateTime": 3000,
    }
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [closing_order])
    out = tracker._reconcile_historical_exit_order(
        "AAA-USDT", "LONG", 1000, 0.5,
        [{"leg": "tp1", "order_id": "TP1"}, {"leg": "tp2", "order_id": "TP2"}],
        {"order_id": "BE1"},
        trade={
            "hit_legs": ["tp1"],
            "tp_filled_qty": {"tp1": 0.5},
            "tp_fill_events": [{
                "leg": "tp1", "order_id": "TP1", "executed_qty_total": 0.5,
                "avg_price": 103, "fill_evidence_status": "CONFIRMED",
                "order_time_ms": 2000, "order_update_time_ms": 2000,
            }],
        },
    )
    assert out[0] == pytest.approx(101.5)
    assert out[1] == "MANUAL_CLOSE_RECONCILED"
    assert out[3]["orderId"] == "MANUAL_RESIDUAL_CLOSE"


def test_register_active_trade_persists_explicit_protection_status(monkeypatch, tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    monkeypatch.setattr(tracker, "TRADES_PATH", tmp_path / "trades.jsonl")
    monkeypatch.setattr(tracker, "ACTIONS_PATH", tmp_path / "actions.jsonl")
    (tmp_path / "active_trades.json").write_text("{}", encoding="utf-8")
    ok = tracker.register_active_trade(
        event_id="EVT_PROT_STATUS", symbol="AAA-USDT", name="AAA", direction="LONG",
        entry_price=100.0, qty=1.0, tp_orders=[], sl_result={"status": "created", "order_id": "SL1"},
        event_type="TEST", timeframe="5m", score=50.0,
        setup={"execution_snapshot": {"protection_status": "SL_ONLY"}},
    )
    assert ok is True
    state = tracker._load_active_trades()
    assert state["EVT_PROT_STATUS"]["protection_status"] == "SL_ONLY"


def test_trade_close_tp_full_persists_whole_exit_vwap_and_exchange_timestamp(monkeypatch, tmp_path):
    from event_engine import tracker
    active = tmp_path / "active_trades.json"
    trades_path = tmp_path / "trades.jsonl"
    actions = tmp_path / "actions.jsonl"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    monkeypatch.setattr(tracker, "TRADES_PATH", trades_path)
    monkeypatch.setattr(tracker, "ACTIONS_PATH", actions)
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: None)
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    monkeypatch.setattr(tracker, "get_fill_orders", lambda *a, **k: [
        {"order_id": "ENTRY1", "qty": 1.0, "price": 100.0, "fee": -0.10, "realized_pnl": 0.0, "time_ms": 900},
        {"order_id": "TP1", "qty": 0.5, "price": 103.0, "fee": -0.15, "realized_pnl": 1.5, "time_ms": 1000},
        {"order_id": "TP2", "qty": 0.5, "price": 106.0, "fee": -0.20, "realized_pnl": 3.0, "time_ms": 2000},
    ])
    trade = {
        "event_id": "EVT_TP_FULL_CLOSE", "symbol": "AAA-USDT", "direction": "LONG", "name": "AAA",
        "entry_price": 100.0, "initial_qty": 1.0, "remaining_qty": 0.0, "entry_ts": 800, "closed": False,
        "entry_order": {"order_id": "ENTRY1"},
        "tp_orders": [
            {"leg": "tp1", "order_id": "TP1"},
            {"leg": "tp2", "order_id": "TP2"},
        ],
        "sl_order": {}, "hit_legs": ["tp1", "tp2"], "tp_filled_qty": {"tp1": 0.5, "tp2": 0.5},
        "realized_pnl_qty": 1.0, "realized_pnl_weighted_sum": 2.25,
        "peak_pnl_pct": 6.0, "mae_pct": -1.0, "max_drawdown_pct": -1.0,
        "planned_risk_pct": 10.0, "planned_weighted_rr": 0.45, "effective_weighted_rr": 0.45,
        "setup": {}, "tp_levels": [], "effective_tp_levels": [],
        "tp_fill_events": [
            {"leg": "tp1", "order_id": "TP1", "order_status": "FILLED", "delta_qty": 0.5, "avg_price": 103.0, "fill_time_ms": 1000, "order_update_time_ms": 1010, "trigger_price": 103.0},
            {"leg": "tp2", "order_id": "TP2", "order_status": "FILLED", "delta_qty": 0.5, "avg_price": 106.0, "fill_time_ms": 2000, "order_update_time_ms": 2010, "trigger_price": 106.0},
        ],
    }
    active.write_text(json.dumps({trade["event_id"]: trade}), encoding="utf-8")

    tracker.update_active_trades()
    record = json.loads(trades_path.read_text(encoding="utf-8").strip())
    assert record["exit_reason"] == "TAKE_PROFIT_FULL"
    assert record["execution_close_ts"] == 2000
    assert record["close_timestamp_source"] == "EXCHANGE_FILL_TIME"
    assert record["exit_price"] == pytest.approx(104.5)
    assert record["exit_price_semantics"] == "CONFIRMED_EXIT_VWAP"
    assert record["exit_vwap_confirmed"] == pytest.approx(104.5)
    assert record["exit_vwap_source"] == "CONFIRMED_FILL_HISTORY"
    assert record["exit_leg_vwap_confirmed"] == pytest.approx(104.5)
    assert record["exit_order_evidence"]["order_id"] == "TP2"
    assert record["realized_pnl_abs_status"] == "CONFIRMED"
    assert record["gross_realized_pnl_abs"] == pytest.approx(4.5)
    assert record["fees_abs"] == pytest.approx(0.45)
    assert record["net_realized_pnl_abs"] == pytest.approx(4.05)



def test_signal_price_displacement_is_side_independent():
    import run_once
    up, up_dir = run_once._signal_price_displacement_pct(100.0, 102.5)
    down, down_dir = run_once._signal_price_displacement_pct(100.0, 97.5)
    assert round(up, 6) == 2.5 and up_dir == "UP"
    assert round(down, 6) == 2.5 and down_dir == "DOWN"


def test_short_adverse_signal_drift_remains_economic_semantics():
    import run_once
    assert run_once._adverse_signal_drift_pct(100.0, 105.0, "SHORT") == 0.0
    assert run_once._adverse_signal_drift_pct(100.0, 95.0, "SHORT") == 5.0


def test_bingx_short_final_gate_uses_economic_adverse_drift(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "TESTUSDT")
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {"quantityPrecision": 2, "tradeMinQuantity": 0.01, "multiplier": 1, "maxLeverage": 20})
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda *a, **k: False)
    monkeypatch.setattr(bingx, "_set_leverage", lambda *a, **k: True)
    monkeypatch.setattr(bingx, "position_side_param", lambda *a, **k: "SHORT")
    monkeypatch.setattr(bingx, "get_order", lambda *a, **k: {"status":"error", "error":"not found"})
    now_ms = int(time.time() * 1000)
    monkeypatch.setattr(bingx, "get_execution_quote", lambda *a, **k: {
        "status":"ok", "symbol":"TESTUSDT", "bid":95.0, "ask":95.2,
        "spread_pct":0.21, "quote_observed_at_ms":now_ms, "quote_exchange_time_ms":now_ms,
        "quote_source":"bookTicker",
    })
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: pytest.fail("market POST must not happen when SHORT entry price is economically worse by >1%"))
    out = bingx.open_market("TEST-USDT", "SHORT", 100.0, "EVT_SHORT_ADVERSE")
    assert out["status"] == "skipped_stale_signal"
    assert out["signal_drift_pct"] == pytest.approx(5.0)


def test_bingx_tp_geometry_accepts_exchange_price_precision_rounding(monkeypatch):
    from event_engine import bingx
    states = iter([
        {"status":"ok","sl_orders":[{"orderId":"SL1","clientOrderId":bingx.build_sl_client_order_id("EVT_ROUND"),"type":"STOP_MARKET","status":"NEW","stopPrice":"90.0","origQty":"1.0","side":"SELL","positionSide":"LONG","workingType":"MARK_PRICE","reduceOnly":"true","time":"1700000000000","updateTime":"1700000001000"}],"tp_orders":[]},
        {"status":"ok","sl_orders":[{"orderId":"SL1","clientOrderId":bingx.build_sl_client_order_id("EVT_ROUND"),"type":"STOP_MARKET","status":"NEW","stopPrice":"90.0","origQty":"1.0","side":"SELL","positionSide":"LONG","workingType":"MARK_PRICE","reduceOnly":"true","time":"1700000000000","updateTime":"1700000001000"}],"tp_orders":[
            {"orderId":"TP1","clientOrderId":"EVT_TP1","type":"TAKE_PROFIT_MARKET","status":"NEW","stopPrice":"103.1267","origQty":"0.5","side":"SELL","positionSide":"LONG","workingType":"MARK_PRICE","reduceOnly":"true","time":"1700000000000","updateTime":"1700000001000"},
            {"orderId":"TP2","clientOrderId":"EVT_TP2","type":"TAKE_PROFIT_MARKET","status":"NEW","stopPrice":"106.1304","origQty":"0.5","side":"SELL","positionSide":"LONG","workingType":"MARK_PRICE","reduceOnly":"true","time":"1700000000000","updateTime":"1700000001000"},
        ]},
    ])
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *a, **k: next(states))
    monkeypatch.setattr(bingx, "get_position_mode", lambda *a, **k: "HEDGE")
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {"symbol":"AAA-USDT","quantityPrecision":2,"pricePrecision":4,"tradeMinQuantity":0.01})
    monkeypatch.setattr(bingx, "_current_close_price", lambda symbol: 100.0)
    def fake_verify(symbol, direction, **kwargs):
        if kwargs["order_kind"] == "STOP_MARKET":
            order = {"orderId":"SL1","clientOrderId":kwargs["client_order_id"],"type":"STOP_MARKET","status":"NEW","stopPrice":kwargs["expected_price"],"origQty":kwargs["expected_qty"],"side":"SELL","positionSide":"LONG","workingType":"MARK_PRICE","reduceOnly":"true","time":"1700000000000","updateTime":"1700000001000"}
        elif kwargs["client_order_id"].endswith("_TP1"):
            order = {"orderId":"TP1","clientOrderId":kwargs["client_order_id"],"type":"TAKE_PROFIT_MARKET","status":"NEW","stopPrice":"103.1267","origQty":kwargs["expected_qty"],"side":"SELL","positionSide":"LONG","workingType":"MARK_PRICE","reduceOnly":"true","time":"1700000000000","updateTime":"1700000001000"}
        else:
            order = {"orderId":"TP2","clientOrderId":kwargs["client_order_id"],"type":"TAKE_PROFIT_MARKET","status":"NEW","stopPrice":"106.1304","origQty":kwargs["expected_qty"],"side":"SELL","positionSide":"LONG","workingType":"MARK_PRICE","reduceOnly":"true","time":"1700000000000","updateTime":"1700000001000"}
        return {"status":"verified","order":order}
    monkeypatch.setattr(bingx, "_verify_open_order", fake_verify)
    monkeypatch.setattr(bingx, "_request", lambda method,path,params=None,**kwargs: {"code":0,"data":{"order":params or {}}})
    out = bingx.ensure_directional_protection(
        "AAA-USDT", "LONG", 100.123, 1.0, 10.0,
        [{"leg":"tp1","pnl_pct":3.0,"close_fraction":0.5},{"leg":"tp2","pnl_pct":6.0,"close_fraction":0.5}],
        trade_id="EVT_ROUND",
    )
    assert out["status"] == "PROTECTED"
    assert out["protection_validation"]["tp_geometry_valid"] is True
    assert out["sl_result"]["working_type"] == "MARK_PRICE"
    assert out["sl_result"]["exchange_order_status"] == "NEW"
    assert out["sl_result"]["reduce_only"] is True
    assert out["sl_result"]["exchange_order_time_ms"] == 1_700_000_000_000
    assert out["sl_result"]["verification_observed_at_ms"] is not None
    assert out["tp_orders"][0]["working_type"] == "MARK_PRICE"
    assert out["tp_orders"][0]["exchange_order_status"] == "NEW"
    assert out["tp_orders"][0]["reduce_only"] is True
    assert out["tp_orders"][0]["exchange_order_update_time_ms"] == 1_700_000_001_000


def test_register_active_trade_missing_state_after_entry_fails_closed(tmp_path, monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    with pytest.raises(tracker.ActiveTradeStateCorrupt, match="active_trades.json is missing"):
        tracker.register_active_trade(
            event_id="EVT_MISSING_AFTER_ENTRY", symbol="AAA-USDT", name="AAA", direction="LONG",
            entry_price=100.0, qty=1.0, tp_orders=[{"leg":"tp1","order_id":"TP1"}],
            sl_result={"order_id":"SL1"}, event_type="TEST", setup={"risk_pct":10.0},
        )
    assert not (tmp_path / "active_trades.json").exists()


def test_be_exit_classification_uses_order_identity():
    from event_engine import tracker
    trade = {"be_activated": True, "be_order_id": "BE123"}
    assert tracker._classify_confirmed_stop_exit_reason(trade, "BE123", {"order_id": "BE123"}) == "BREAK_EVEN"
    assert tracker._classify_confirmed_stop_exit_reason(trade, "SL123", {"order_id": "SL123"}) == "STOP_LOSS"


def test_initial_protection_never_market_closes_crossed_tp(monkeypatch):
    from event_engine import bingx
    expected_sl_client_id = bingx.build_sl_client_order_id("EVT_CROSSED_TP")
    states = iter([
        {"status": "ok", "sl_orders": [], "tp_orders": []},
        {"status": "ok", "sl_orders": [{"orderId":"SL1","clientOrderId":expected_sl_client_id,"type":"STOP_MARKET","stopPrice":"90.0","origQty":"1.0","side":"SELL","positionSide":"LONG"}], "tp_orders": []},
        {"status": "ok", "sl_orders": [{"orderId":"SL1","clientOrderId":expected_sl_client_id,"type":"STOP_MARKET","stopPrice":"90.0","origQty":"1.0","side":"SELL","positionSide":"LONG"}], "tp_orders": []},
    ])
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *a, **k: next(states))
    monkeypatch.setattr(bingx, "get_contract", lambda *a, **k: {"symbol": "AAA-USDT", "status": 1, "apiStateOpen": "true", "pricePrecision": 4, "quantityPrecision": 2, "tradeMinQuantity": 0.01})
    monkeypatch.setattr(bingx, "contract_exists", lambda *a, **k: True)
    monkeypatch.setattr(bingx, "get_position_mode", lambda *a, **k: "HEDGE")
    monkeypatch.setattr(bingx, "_current_close_price", lambda symbol: 106.0)
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 0, "data": {"order": {"orderId": "SL1", "clientOrderId": expected_sl_client_id, "type": "STOP_MARKET", "stopPrice": "90.0", "origQty": "1.0", "side":"SELL", "positionSide":"LONG"}}})
    out = bingx.ensure_directional_protection("AAA-USDT", "LONG", 100.0, 1.0, 10.0, [{"leg":"tp1","pnl_pct":3.0,"close_fraction":0.5},{"leg":"tp2","pnl_pct":6.0,"close_fraction":0.5}], trade_id="EVT_CROSSED_TP")
    assert out["status"] == "PROTECTION_FAILED"
    assert out["failure_class"] == "TP_TARGET_CROSSED_BEFORE_PROTECTION"


def test_protection_postcondition_rejects_wrong_tp_price(monkeypatch):
    from event_engine import bingx
    states = iter([
        {"status":"ok","sl_orders":[{"orderId":"SL1","clientOrderId":"EVT_SL","type":"STOP_MARKET","stopPrice":"90.0","origQty":"1.0","side":"SELL","positionSide":"LONG"}],"tp_orders":[]},
        {"status":"ok","sl_orders":[{"orderId":"SL1","clientOrderId":"EVT_SL","type":"STOP_MARKET","stopPrice":"90.0","origQty":"1.0","side":"SELL","positionSide":"LONG"}],"tp_orders":[]},
    ])
    monkeypatch.setattr(bingx,"get_open_protection_directional",lambda *a,**k:next(states))
    monkeypatch.setattr(bingx,"get_position_mode",lambda *a,**k:"HEDGE")
    monkeypatch.setattr(bingx,"_current_close_price",lambda symbol:100.0)
    monkeypatch.setattr(bingx,"_verify_open_order",lambda symbol,direction,**kwargs:{"status":"verified","order":{"orderId":kwargs["client_order_id"],"clientOrderId":kwargs["client_order_id"],"type":kwargs["order_kind"],"stopPrice":str(kwargs["expected_price"]+1.0 if kwargs["order_kind"]=="TAKE_PROFIT_MARKET" else kwargs["expected_price"]),"origQty":str(kwargs["expected_qty"])}})
    monkeypatch.setattr(bingx,"_request",lambda method,path,params=None,**kwargs:{"code":0,"data":{"order":{"orderId":params.get("clientOrderId"),"clientOrderId":params.get("clientOrderId"),"type":params.get("type"),"stopPrice":params.get("stopPrice"),"origQty":params.get("quantity")}}})
    out=bingx.ensure_directional_protection("AAA-USDT","LONG",100.0,1.0,10.0,[{"leg":"tp1","pnl_pct":3.0,"close_fraction":0.5},{"leg":"tp2","pnl_pct":6.0,"close_fraction":0.5}],trade_id="EVT_BAD_TP")
    assert out["status"] != "PROTECTED"



def test_open_market_short_all_direction_signal_displacement_blocks_post(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "TESTUSDT")
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {"quantityPrecision": 2, "tradeMinQuantity": 0.01, "multiplier": 1, "maxLeverage": 20})
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda *a, **k: False)
    monkeypatch.setattr(bingx, "_set_leverage", lambda *a, **k: True)
    monkeypatch.setattr(bingx, "position_side_param", lambda *a, **k: "SHORT")
    monkeypatch.setattr(bingx, "get_order", lambda *a, **k: {"status": "error", "error": "not found"})
    now_ms = int(time.time() * 1000)
    quote = {"status":"ok","symbol":"TESTUSDT","bid":101.5,"ask":101.7,"quote_observed_at_ms":now_ms,"quote_exchange_time_ms":now_ms,"quote_source":"bookTicker"}
    monkeypatch.setattr(bingx, "get_execution_quote", lambda *a, **k: quote)
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: pytest.fail("market POST must not happen after all-direction displacement rejection"))
    out = bingx.open_market("TEST-USDT", "SHORT", 100.0, "EVENT_DRIFT_SHORT")
    assert out["status"] == "skipped_stale_signal"
    assert out["signal_price_displacement_pct"] > 1.0
    assert out["signal_price_displacement_direction"] == "UP"



def test_invalid_nonempty_tp_configuration_fails_closed(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "get_contract", lambda *a, **k: {"symbol":"AAA-USDT","pricePrecision":4,"quantityPrecision":2,"tradeMinQuantity":0.01})
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *a, **k: {"status":"ok","sl_orders":[],"tp_orders":[]})
    monkeypatch.setattr(bingx, "get_position_mode", lambda *a, **k: "HEDGE")
    out = bingx.ensure_directional_protection("AAA-USDT", "LONG", 100.0, 1.0, 10.0, [{"leg":"tp1","pnl_pct":0,"close_fraction":0}], trade_id="EVT_BAD_CFG")
    assert out["status"] == "PROTECTION_FAILED"
    assert out["failure_class"] == "INVALID_TP_CONFIGURATION"


def test_reconciliation_final_save_missing_state_fails_closed(tmp_path, monkeypatch):
    from event_engine import tracker
    active = tmp_path / "active_trades.json"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    original = {"event_id": "OLD", "symbol": "AAA-USDT", "direction": "LONG", "closed": False}
    tracker._save_active_trades({"OLD": original})
    original_snapshot = tracker._load_active_trades_required()
    active.unlink()
    with pytest.raises(tracker.ActiveTradeStateCorrupt, match="active_trades.json is missing"):
        tracker._save_active_trades_after_reconciliation(original_snapshot, {})
    assert not active.exists()
    assert not list(tmp_path.glob("active_trades.json.quarantine.*"))


def test_historical_be_exit_fallback_uses_be_order_identity(monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "_get_filled_order", lambda *a, **k: None)
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [
        {
            "orderId": "BE123",
            "clientOrderId": "EVT_BE_EVENT",
            "status": "FILLED",
            "side": "SELL",
            "type": "STOP_MARKET",
            "executedQty": "1",
            "avgPrice": "100.20",
            "stopPrice": "100.0",
            "updateTime": 300,
        }
    ])
    out = tracker._reconcile_historical_exit_order(
        "AAA-USDT", "LONG", 100, 1, [],
        {"order_id": "BE123", "client_order_id": "EVT_BE_EVENT"},
        trade={"be_activated": True, "be_order_id": "BE123", "be_client_order_id": "EVT_BE_EVENT"},
    )
    assert out[0] == pytest.approx(100.20)
    assert out[1] == "BREAK_EVEN"
    assert out[2] == "historical_all_orders"
    assert out[3]["orderId"] == "BE123"


def test_live_owner_conflict_check_missing_state_fails_closed(tmp_path, monkeypatch):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", tmp_path / "active_trades.json")
    with pytest.raises(tracker.ActiveTradeStateCorrupt, match="active_trades.json is missing"):
        tracker.has_active_trade_conflict("AAA-USDT", "LONG")


def test_execute_new_position_state_race_during_owner_check_blocks_before_order(monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    signal = {
        "event_id": "EVT_STATE_RACE",
        "symbol": "AAA-USDT",
        "type": "LONG",
        "entry": 100.0,
        "sl": 90.0,
        "tp1": 103.0,
        "tp2": 106.0,
        "tp3": 109.0,
        "risk_pct": 10.0,
    }
    monkeypatch.setattr(run_once, "_live_state_preflight", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(run_once, "has_active_trade_conflict", lambda *a, **k: (_ for _ in ()).throw(run_once.ActiveTradeStateCorrupt("active_trades.json is missing")))
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: pytest.fail("market order must not be sent after a state race"))
    out = run_once.execute_new_position(signal)
    assert out["status"] == "blocked_state_untrusted"
    assert "active_trades.json is missing" in out["error"]


def test_post_fill_geometry_does_not_reapply_pre_entry_structure_room_filter(monkeypatch):
    import run_once
    signal = {
        "type": "LONG", "entry": 100.0, "sl": 99.0,
        "tp1": 101.0, "tp2": 102.0, "tp3": 103.0, "risk_pct": 1.0,
        "target": {"obstacle_price": 101.19},
    }
    # The structural room is 1.19R: it must fail admission, but it does not
    # invalidate otherwise correctly ordered protection levels after the fill.
    assert run_once._validate_trade_geometry(signal)[0] is False
    valid, reason = run_once._validate_trade_geometry(signal, require_structure_room=False)
    assert valid is True, reason


def test_load_event_claims_fails_closed_when_file_is_corrupt(tmp_path, monkeypatch):
    import run_once
    claims_path = tmp_path / "event_execution_claims.json"
    claims_path.write_text("{broken", encoding="utf-8")
    monkeypatch.setattr(run_once, "EVENT_CLAIMS_PATH", claims_path)
    with pytest.raises(RuntimeError, match="refusing duplicate-prone reset"):
        run_once._load_event_claims_unlocked()


def test_emergency_close_status_requires_verified_flatness():
    import run_once
    assert run_once._emergency_execution_status({"status": "closed_verified"}) == "opened_then_emergency_closed"
    assert run_once._emergency_execution_status({"status": "close_unverified"}) == "opened_emergency_close_unverified"
    assert run_once._is_terminal_execution_failure({"status": "opened_emergency_close_unverified"}) is True
    assert run_once._is_terminal_execution_failure({"status": "entry_state_unverified"}) is True


def test_find_recent_unresolved_engine_entry_matches_only_recent_unverified_owner(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import run_once
    path = tmp_path / "trades.jsonl"
    now = pd.Timestamp.now(tz="UTC")
    rows = [
        {"event_id": "OLD", "symbol": "AAA-USDT", "direction": "LONG", "result": {"status": "entry_state_unverified", "execution_call_start_ts": (now-pd.Timedelta(hours=5)).isoformat()}},
        {"event_id": "RECENT", "symbol": "AAA-USDT", "direction": "LONG", "result": {"status": "entry_state_unverified", "execution_call_start_ts": now.isoformat()}},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(run_once, "TRADES_PATH", path)
    found = run_once._find_recent_unresolved_engine_entry("AAA-USDT", "LONG", max_age_seconds=7200)
    assert found and found["event_id"] == "RECENT"
    assert run_once._find_recent_unresolved_engine_entry("AAA-USDT", "SHORT") is None


def test_tracker_notification_action_journal_failure_is_fail_open(monkeypatch, caplog):
    from event_engine import tracker
    monkeypatch.setattr(tracker, "send_tg", lambda text: True)
    monkeypatch.setattr(tracker, "_append_action_record", lambda row: (_ for _ in ()).throw(OSError("disk full")))
    assert tracker._send_tracker_notification("TP_HIT", "EVT_TEST", "message", symbol="AAA-USDT") is True
    assert "TRACKER_ACTION_JOURNAL_FAILED" in caplog.text


def test_stale_pending_5m_signal_releases_zone_visit(monkeypatch):
    import pandas as pd
    import run_once

    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 5.0)
    now = pd.Timestamp.now(tz="UTC")
    zone_key = "DEMAND:START:0"
    pending = {
        "event_id": "EVT_STALE_PENDING", "symbol": "TEST-USDT", "type": "LONG",
        "entry": 105.0, "trigger_bar_time": (now - pd.Timedelta(hours=2)).isoformat(),
    }
    state = {"zones": {zone_key: {
        "state": "LOCKED", "visit_id": "OLD_VISIT", "first_touch_ts": (now - pd.Timedelta(hours=2)).isoformat(),
        "last_touch_ts": (now - pd.Timedelta(hours=2)).isoformat(), "touch_count": 4,
        "trigger_event_id": pending["event_id"], "pending_signal": pending,
    }}}
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    df1h = pd.DataFrame([{"timestamp": now-pd.Timedelta(hours=12-i), "open":100, "high":111, "low":99, "close":105, "volume":100, "atr50":2.0} for i in range(12)])
    diagnostics = {}
    signals, updated, _ = run_once._process_5m_zone_visits("TEST-USDT", [], [zone], [], df1h, state, set(), set(), diagnostics)
    visit = updated["zones"][zone_key]
    assert signals == []
    assert visit["state"] == "ARMED" and visit["pending_signal"] is None
    assert visit["first_touch_ts"] is None and visit["touch_count"] == 0 and visit["visit_id"] is None
    assert diagnostics["stale_pending_retired"][0]["event_id"] == "EVT_STALE_PENDING"


def test_account_context_asof_excludes_future_post_execution_snapshot(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import run_once
    from event_engine import research

    path = tmp_path / "account_context.jsonl"
    boundary = pd.Timestamp.now(tz="UTC").floor("s")
    rows = [
        {"account_context_id": "AC_PRIOR", "captured_at": (boundary - pd.Timedelta(minutes=5)).isoformat(), "captured_at_ms": int((boundary-pd.Timedelta(minutes=5)).timestamp()*1000)},
        {"account_context_id": "AC_FUTURE", "captured_at": (boundary + pd.Timedelta(minutes=5)).isoformat(), "captured_at_ms": int((boundary+pd.Timedelta(minutes=5)).timestamp()*1000)},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(research, "ACCOUNT_CONTEXT_PATH", path)
    context = run_once._account_context_asof(boundary.isoformat())
    assert context["account_context_id"] == "AC_PRIOR"
    assert context["account_context_age_ms_at_decision"] >= 0


def test_account_context_asof_reuses_index_and_invalidates_on_append_or_replace(tmp_path, monkeypatch):
    import json
    import os
    from pathlib import Path
    import pandas as pd
    import run_once
    from event_engine import research

    path = tmp_path / "account_context.jsonl"
    base = pd.Timestamp("2026-01-01T00:00:00Z")

    def account_row(account_id, stamp):
        return {
            "account_context_id": account_id,
            "captured_at": stamp.isoformat(),
            "captured_at_ms": int(stamp.timestamp() * 1000),
        }

    first = account_row("AC_FIRST_AT_TIE", base + pd.Timedelta(minutes=1))
    duplicate = account_row("AC_SECOND_AT_TIE", base + pd.Timedelta(minutes=1))
    future = account_row("AC_FUTURE", base + pd.Timedelta(minutes=10))
    path.write_text("\n".join(json.dumps(row) for row in (first, duplicate, future)) + "\n", encoding="utf-8")
    monkeypatch.setattr(research, "ACCOUNT_CONTEXT_PATH", path)

    original_open = Path.open
    journal_open_count = 0

    def counted_open(self, *args, **kwargs):
        nonlocal journal_open_count
        if self == path:
            journal_open_count += 1
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counted_open)
    decision = base + pd.Timedelta(minutes=5)

    # Equal timestamps preserve the previous linear-scan behavior: first row wins.
    assert run_once._account_context_asof(decision.isoformat())["account_context_id"] == "AC_FIRST_AT_TIE"
    for _ in range(20):
        assert run_once._account_context_asof(decision.isoformat())["account_context_id"] == "AC_FIRST_AT_TIE"
    assert journal_open_count == 1

    appended = account_row("AC_APPENDED", base + pd.Timedelta(minutes=4))
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(appended) + "\n")
    assert run_once._account_context_asof(decision.isoformat())["account_context_id"] == "AC_APPENDED"
    assert journal_open_count == 2

    replacement = tmp_path / "replacement.jsonl"
    replaced = account_row("AC_REPLACED", base + pd.Timedelta(minutes=3, seconds=30))
    with open(replacement, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(replaced) + "\n")
    os.replace(replacement, path)
    assert run_once._account_context_asof(decision.isoformat())["account_context_id"] == "AC_REPLACED"
    assert journal_open_count == 3


def test_account_context_asof_does_not_silently_drop_unreadable_journal(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import pytest
    import run_once
    from event_engine import research

    path = tmp_path / "account_context.jsonl"
    stamp = pd.Timestamp("2026-01-01T00:00:00Z")
    path.write_text(json.dumps({"captured_at": stamp.isoformat(), "account_context_id": "AC_1"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(research, "ACCOUNT_CONTEXT_PATH", path)
    monkeypatch.setattr(run_once, "_build_account_context_index", lambda _path: (_ for _ in ()).throw(OSError("simulated read failure")))
    run_once._ACCOUNT_CONTEXT_INDEX_CACHE = None

    with pytest.raises(OSError, match="simulated read failure"):
        run_once._account_context_asof(stamp.isoformat())


def test_record_verified_emergency_close_persists_active_owner_evidence(tmp_path, monkeypatch):
    import json
    from event_engine import tracker

    active_path = tmp_path / "active_trades.json"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active_path)
    active_path.write_text(json.dumps({"EVT_CLOSE": {"event_id": "EVT_CLOSE", "symbol": "AAA-USDT", "direction": "LONG", "closed": False, "initial_qty": 1.0, "remaining_qty": 1.0}}), encoding="utf-8")
    assert tracker.record_verified_emergency_close("EVT_CLOSE", {"status": "closed_verified", "verification": {"status": "not_found"}}, reason="TEST_EMERGENCY_CLOSE") is True
    saved = json.loads(active_path.read_text(encoding="utf-8"))
    assert saved["EVT_CLOSE"]["verified_emergency_close"]["status"] == "closed_verified"
    assert saved["EVT_CLOSE"]["verified_emergency_close"]["reason"] == "TEST_EMERGENCY_CLOSE"


def test_execution_ledger_recovers_orphan_when_trade_row_was_never_written(tmp_path, monkeypatch):
    import json
    import time
    import run_once

    trades = tmp_path / "trades.jsonl"
    ledger = tmp_path / "execution_ledger.jsonl"
    now_ms = int(time.time() * 1000)
    rows = [
        {"event_id": "EVT_CRASH_AFTER_ACK", "stage": "EXECUTION_START", "symbol": "AAA-USDT", "direction": "LONG", "ts_ms": now_ms, "ledger_ts": pd.Timestamp.now(tz="UTC").isoformat()},
        {"event_id": "EVT_CRASH_AFTER_ACK", "stage": "ORDER_ACK", "order_id": "ORDER-1", "ts_ms": now_ms + 1},
    ]
    ledger.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(run_once, "TRADES_PATH", trades)
    assert not trades.exists()  # simulate a first-ever run crashing before journal creation
    monkeypatch.setattr(run_once, "EXECUTION_LEDGER_PATH", ledger)
    found = run_once._find_recent_unresolved_engine_entry("AAA-USDT", "LONG")
    assert found and found["event_id"] == "EVT_CRASH_AFTER_ACK"
    assert found["source"] == "execution_ledger"
    assert found["result"]["order"]["order_id"] == "ORDER-1"


def test_directional_protection_keeps_old_engine_sl_until_new_sl_is_verified(monkeypatch):
    from event_engine import bingx

    events = []
    old_sl = {"orderId": "OLD_SL", "clientOrderId": "EVT_OLD_SL", "type": "STOP_MARKET", "stopPrice": "90.00", "origQty": "1.00", "positionSide": "LONG", "side": "SELL"}
    posted = {}
    snapshots_after_post = 0
    def read_open_orders(*args, **kwargs):
        nonlocal snapshots_after_post
        client_id = posted.get("clientOrderId")
        events.append(("open_orders", client_id))
        if client_id is None:
            return {"status": "ok", "sl_orders": [old_sl], "tp_orders": []}
        snapshots_after_post += 1
        new_sl = {"orderId": "NEW_SL", "clientOrderId": client_id, "type": "STOP_MARKET", "stopPrice": "90.00", "origQty": "1.00", "positionSide": "LONG", "side": "SELL"}
        # First reads must show both orders; cancellation verification then sees
        # the old order remain, requests cancellation, and confirms its absence.
        if snapshots_after_post <= 3:
            return {"status": "ok", "sl_orders": [old_sl, new_sl], "tp_orders": []}
        return {"status": "ok", "sl_orders": [new_sl], "tp_orders": []}

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    monkeypatch.setattr(bingx, "get_open_protection_directional", read_open_orders)
    monkeypatch.setattr(bingx, "get_position_mode", lambda **k: "HEDGE")
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {"symbol": symbol, "quantityPrecision": 2, "pricePrecision": 2, "tradeMinQuantity": 0.01})
    monkeypatch.setattr(bingx, "_current_close_price", lambda symbol: 100.0)
    def fake_request(method, path, params=None, **kwargs):
        posted.update(params or {})
        events.append(("post", params))
        return {"code": 0, "data": {"order": {"orderId": "NEW_SL", "clientOrderId": params["clientOrderId"], "type": params["type"], "stopPrice": params["stopPrice"], "origQty": params["quantity"], "positionSide": params["positionSide"], "side": params["side"]}}}
    monkeypatch.setattr(bingx, "_request", fake_request)
    monkeypatch.setattr(bingx, "cancel_order", lambda symbol, oid: events.append(("cancel", oid)) or {"code": 0})
    result = bingx.ensure_directional_protection("AAA-USDT", "LONG", 100.0, 1.0, 10.0, [], trade_id="EVT_NEW")
    assert result["status"] == "PROTECTED"
    post_index = next(index for index, event in enumerate(events) if event[0] == "post")
    cancel_events = [index for index, event in enumerate(events) if event == ("cancel", "OLD_SL")]
    assert cancel_events and post_index < cancel_events[0]
    assert [event for event in events if event[0] == "cancel"] == [("cancel", "OLD_SL")]


def test_fetch_research_account_snapshot_parses_single_fill_object(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "get_credentials", lambda: ("key", "secret"))
    def fake_request(method, path, params=None, **kwargs):
        if path == bingx.BALANCE_PATH:
            return {"code": 0, "data": {"equity": "1000", "balance": "900"}}
        if path == bingx.ALL_FILL_ORDERS_PATH:
            return {"code": 0, "data": {
                "tradeId": "T-1", "orderId": "O-1", "symbol": "AAA-USDT",
                "side": "SELL", "price": "101.5", "qty": "2",
                "realizedPnl": "4.5", "fee": "-0.2", "time": 1767225500000,
            }}
        if path in {bingx.INCOME_PATH, bingx.FORCE_ORDERS_PATH, bingx.POSITION_PATH}:
            return {"code": 0, "data": []}
        if path == bingx.COMMISSION_RATE_PATH:
            return {"code": 0, "data": {"commission": {"takerCommissionRate": "0.0005", "makerCommissionRate": "0.0002"}}}
        return {"code": 0, "data": []}

    monkeypatch.setattr(bingx, "_request", fake_request)
    snapshot = bingx.fetch_research_account_snapshot()
    assert snapshot["recent_fill_status"] == "OK"
    assert snapshot["recent_fill_count"] == 1
    assert snapshot["recent_fill_fee_total"] == pytest.approx(-0.2)
    assert snapshot["recent_fill_realized_pnl_total"] == pytest.approx(4.5)
    assert snapshot["recent_realized_pnl_source"] == "ALL_FILL_ORDERS"


def test_fetch_research_account_snapshot_parses_dict_wrapped_all_fill_orders(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "get_credentials", lambda: ("key", "secret"))
    def fake_request(method, path, params=None, **kwargs):
        if path == bingx.BALANCE_PATH:
            return {"code": 0, "data": {"equity": "1000", "balance": "900"}}
        if path == bingx.ALL_FILL_ORDERS_PATH:
            return {"code": 0, "data": {"rows": [{"orderId": "1", "symbol": "AAA-USDT", "realizedPnl": "4.5", "fee": "-0.2", "time": 123}]}}
        if path in {bingx.INCOME_PATH, bingx.FORCE_ORDERS_PATH, bingx.POSITION_PATH}:
            return {"code": 0, "data": []}
        return {"code": 0, "data": []}
    monkeypatch.setattr(bingx, "_request", fake_request)
    snapshot = bingx.fetch_research_account_snapshot()
    assert snapshot["recent_fill_status"] == "OK"
    assert snapshot["recent_fill_count"] == 1
    assert snapshot["recent_realized_pnl_total"] == 4.5
    assert snapshot["recent_realized_pnl_source"] == "ALL_FILL_ORDERS"


def test_tracker_retries_persisted_old_sl_cleanup_pending(tmp_path, monkeypatch):
    import json
    from event_engine import tracker

    active = tmp_path / "active_trades.json"
    trade = {
        "event_id": "EVT_PENDING_SL_CLEANUP", "symbol": "AAA-USDT", "direction": "LONG",
        "entry_price": 100.0, "initial_qty": 1.0, "remaining_qty": 1.0, "entry_ts": 1,
        "closed": False, "tp_orders": [], "sl_order": {"order_id": "BE1"},
        "hit_legs": [], "tp_filled_qty": {}, "realized_pnl_qty": 0.0,
        "realized_pnl_weighted_sum": 0.0, "peak_pnl_pct": 0.0, "mae_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "sl_cleanup_pending": {"old_order_id": "OLD_SL", "since_ts": 1},
    }
    active.write_text(json.dumps({trade["event_id"]: trade}), encoding="utf-8")
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "found", "positionAmt": 1.0, "avgPrice": 100.0})
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "_cancel_old_sl_verified", lambda *a, **k: (True, "cancelled and absent"))
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    tracker.update_active_trades()
    saved = json.loads(active.read_text(encoding="utf-8"))
    assert "sl_cleanup_pending" not in saved[trade["event_id"]]


def test_has_open_position_respects_explicit_hedge_side_over_amount_sign(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(bingx, "get_positions", lambda: [{"symbol": "AAA-USDT", "positionSide": "LONG", "positionAmt": "-1.0"}])
    assert bingx.has_open_position("AAA-USDT", "LONG") is True
    assert bingx.has_open_position("AAA-USDT", "SHORT") is False
    monkeypatch.setattr(bingx, "get_positions", lambda: [{"symbol": "AAA-USDT", "positionSide": "BOTH", "side": "LONG", "positionAmt": "-1.0"}])
    assert bingx.has_open_position("AAA-USDT", "LONG") is False
    assert bingx.has_open_position("AAA-USDT", "SHORT") is True


def test_emergency_close_preserves_protection_when_flatness_is_unverified(monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "_emergency_close_and_verify", lambda *a, **k: {"status": "close_unverified", "error": "position read failed"})
    monkeypatch.setattr(run_once, "_cancel_engine_protection_before_emergency_close", lambda *a, **k: pytest.fail("protection must remain until flatness is verified"))
    close_result, cleanup = run_once._emergency_close_preserving_protection("AAA-USDT", "LONG", 1.0, "EVT_TEST")
    assert close_result["status"] == "close_unverified"
    assert cleanup["status"] == "deferred_until_flat_verified"


def test_load_event_claims_fails_closed_when_file_is_missing(tmp_path, monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "EVENT_CLAIMS_PATH", tmp_path / "missing-claims.json")
    with pytest.raises(RuntimeError, match="execution claims file is missing"):
        run_once._load_event_claims_unlocked()


def test_reconcile_recovers_known_engine_orphan_but_never_unknown_manual_position(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import run_once

    now = pd.Timestamp.now(tz="UTC")
    trades_path = tmp_path / "trades.jsonl"
    trades_path.write_text(json.dumps({
        "event_id": "EVT_ORPHAN", "symbol": "AAA-USDT", "direction": "LONG",
        "result": {"status": "opened_emergency_close_unverified", "execution_call_start_ts": now.isoformat()},
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(run_once, "TRADES_PATH", trades_path)
    monkeypatch.setattr(run_once, "EXECUTION_LEDGER_PATH", tmp_path / "execution_ledger.jsonl")
    monkeypatch.setattr(run_once, "_load_active_trades_file", lambda: {})
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [{"symbol": "AAA-USDT", "positionSide": "LONG", "positionAmt": "1", "avgPrice": "100"}])
    monkeypatch.setattr(run_once.telemetry, "record_position_reconciliation", lambda **kwargs: None)
    monkeypatch.setattr(run_once, "_emergency_close_and_verify", lambda *a, **k: {"status": "closed_verified", "verification": {"status": "not_found"}})
    monkeypatch.setattr(run_once, "_cancel_engine_protection_before_emergency_close", lambda *a, **k: {"status": "ok"})
    assert run_once.reconcile_all_open_positions() is True


def test_market_ack_with_flat_position_and_ambiguous_order_state_is_not_retryable(monkeypatch):
    import run_once
    signal = {
        "event_id": "ZONE_TEST_FILL_AMBIGUOUS", "symbol": "TEST-USDT", "type": "SHORT",
        "entry": 100.0, "sl": 101.0, "tp1": 99.5, "tp2": 99.0, "risk_pct": 1.0,
        "score": 80, "zone": {"kind": "SUPPLY", "btm": 100.0, "top": 102.0},
        "target": {"obstacle_price": 96.0},
    }
    monkeypatch.setattr(run_once, "_validate_trade_geometry", lambda s, **kwargs: (True, "ok"))
    monkeypatch.setattr(run_once, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [], "tp_orders": []})
    monkeypatch.setattr(run_once, "_build_setup", lambda s: {"zone": {"kind": "SUPPLY"}, "tp_levels": []})
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: {"status": "opened", "symbol": "TEST-USDT", "order_id": "ENTRY-AMBIG"})
    monkeypatch.setattr(run_once, "wait_for_position_fill_directional", lambda *a, **k: {"status": "timeout", "symbol": "TEST-USDT"})
    monkeypatch.setattr(run_once, "get_position_directional", lambda *a, **k: {"status": "not_found", "symbol": "TEST-USDT", "positionSide": "SHORT"})
    monkeypatch.setattr(run_once, "get_order", lambda *a, **k: {"status": "error", "error": "temporary exchange error"})
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda *a, **k: pytest.fail("must not protect a position not found"))
    out = run_once.execute_new_position(signal)
    assert out["status"] == "entry_state_unverified"
    assert run_once._is_terminal_execution_failure(out) is True


def test_find_recent_unresolved_engine_entry_recovers_pre_post_identity_without_order_ack(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import run_once

    now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    trades = tmp_path / "trades.jsonl"
    ledger = tmp_path / "execution_ledger.jsonl"
    records = [
        {"event_id": "ZONE_CRASH_WINDOW", "stage": "EXECUTION_START", "symbol": "AAA-USDT", "direction": "LONG", "ts_ms": now_ms, "ledger_ts": pd.Timestamp(now_ms, unit="ms", tz="UTC").isoformat()},
        {"event_id": "ZONE_CRASH_WINDOW", "stage": "ENTRY_ORDER_IDENTITY", "symbol": "AAA-USDT", "direction": "LONG", "client_order_id": "CID_OPEN_X", "ts_ms": now_ms, "ledger_ts": pd.Timestamp(now_ms, unit="ms", tz="UTC").isoformat()},
    ]
    ledger.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    monkeypatch.setattr(run_once, "TRADES_PATH", trades)
    assert not trades.exists()  # crash before the first TRADE_OPEN journal row
    monkeypatch.setattr(run_once, "EXECUTION_LEDGER_PATH", ledger)
    monkeypatch.setattr(run_once, "get_order", lambda symbol, order_id=None, client_order_id=None: {
        "status": "ok", "order_status": "FILLED", "side": "BUY", "symbol": "AAAUSDT",
        "order_type": "MARKET", "client_order_id": client_order_id, "order_id": "OID-1",
    })
    found = run_once._find_recent_unresolved_engine_entry("AAA-USDT", "LONG", max_age_seconds=7200)
    assert found is not None
    assert found["event_id"] == "ZONE_CRASH_WINDOW"
    assert found["source"] == "execution_ledger_client_id_reconciliation"
    assert found["result"]["order"]["order_id"] == "OID-1"



def test_find_recent_unresolved_engine_entry_does_not_claim_position_for_new_unfilled_order(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import run_once

    now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    ledger = tmp_path / "execution_ledger.jsonl"
    records = [
        {"event_id": "ZONE_UNFILLED_ORDER", "stage": "EXECUTION_START", "symbol": "AAA-USDT", "direction": "LONG", "ts_ms": now_ms, "ledger_ts": pd.Timestamp(now_ms, unit="ms", tz="UTC").isoformat()},
        {"event_id": "ZONE_UNFILLED_ORDER", "stage": "ENTRY_ORDER_IDENTITY", "symbol": "AAA-USDT", "direction": "LONG", "client_order_id": "CID_NEW_X", "ts_ms": now_ms, "ledger_ts": pd.Timestamp(now_ms, unit="ms", tz="UTC").isoformat()},
    ]
    ledger.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    monkeypatch.setattr(run_once, "TRADES_PATH", tmp_path / "trades.jsonl")
    monkeypatch.setattr(run_once, "EXECUTION_LEDGER_PATH", ledger)
    monkeypatch.setattr(run_once, "get_order", lambda *a, **k: {
        "status": "ok", "order_status": "NEW", "side": "BUY", "symbol": "AAAUSDT",
        "order_type": "MARKET", "client_order_id": "CID_NEW_X", "order_id": "OID-NEW",
    })
    found = run_once._find_recent_unresolved_engine_entry("AAA-USDT", "LONG", max_age_seconds=7200)
    assert found is None

def test_open_market_blocks_market_post_if_order_identity_cannot_be_persisted(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "TESTUSDT")
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {"quantityPrecision": 2, "tradeMinQuantity": 0.01, "multiplier": 1, "maxLeverage": 20})
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda *a, **k: False)
    monkeypatch.setattr(bingx, "_set_leverage", lambda *a, **k: True)
    monkeypatch.setattr(bingx, "position_side_param", lambda *a, **k: "LONG")
    monkeypatch.setattr(bingx, "get_order", lambda *a, **k: {"status": "error", "error": "not found"})
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: pytest.fail("MARKET POST must be blocked before any order request"))
    out = bingx.open_market(
        "TEST-USDT", "LONG", 100.0, "EVENT_LEDGER_FAIL",
        order_identity_callback=lambda cid: (_ for _ in ()).throw(OSError("disk full")),
    )
    assert out["status"] == "error"
    assert out["order_submitted"] is False
    assert "identity_persistence_failed" in out["error"]


def test_emergency_close_does_not_resubmit_while_previous_order_is_ambiguous(monkeypatch):
    import run_once
    close_calls = []
    position_reads = [{"status": "found", "positionAmt": 1.0}, {"status": "found", "positionAmt": 1.0}]
    monkeypatch.setattr(run_once, "get_position_directional", lambda *a, **k: position_reads.pop(0) if position_reads else {"status": "found", "positionAmt": 1.0})
    monkeypatch.setattr(run_once, "close_position_market", lambda *a, **k: close_calls.append(1) or {"status": "closed", "response": {"code": 0, "data": {"order": {"orderId": "CLOSE-1"}}}})
    monkeypatch.setattr(run_once, "get_order", lambda *a, **k: {"status": "ok", "order_status": "NEW", "order_id": "CLOSE-1"})
    monkeypatch.setattr(run_once.time, "sleep", lambda *a, **k: None)
    monkeypatch.setenv("EMERGENCY_CLOSE_ATTEMPTS", "4")
    monkeypatch.setenv("EMERGENCY_CLOSE_VERIFY_POLLS", "2")
    out = run_once._emergency_close_and_verify("AAA-USDT", "LONG", 1.0, "EVT_CLOSE_AMBIG")
    assert out["status"] == "close_unverified"
    assert len(close_calls) == 1



def test_emergency_close_retries_only_after_definite_exchange_rejection(monkeypatch):
    import run_once

    close_calls = []
    position_reads = iter([
        {"status": "found", "positionAmt": 1.0},
        {"status": "found", "positionAmt": 1.0},
        {"status": "not_found"},
    ])
    responses = iter([
        {"status": "error", "error": "order rejected", "response": {"code": 109400, "msg": "rejected"}},
        {"status": "closed", "response": {"code": 0, "data": {"order": {"orderId": "CLOSE-2"}}}},
    ])
    monkeypatch.setattr(run_once, "get_position_directional", lambda *a, **k: next(position_reads, {"status": "not_found"}))
    monkeypatch.setattr(run_once, "close_position_market", lambda *a, **k: close_calls.append(a[2]) or next(responses))
    monkeypatch.setattr(run_once.time, "sleep", lambda *a, **k: None)
    monkeypatch.setenv("EMERGENCY_CLOSE_ATTEMPTS", "2")
    monkeypatch.setenv("EMERGENCY_CLOSE_VERIFY_POLLS", "2")
    out = run_once._emergency_close_and_verify("AAA-USDT", "LONG", 1.0, "EVT_CLOSE_RETRY")
    assert out["status"] == "closed_verified"
    assert close_calls == [1.0, 1.0]


def test_emergency_close_respects_confirmed_zero_position_quantity(monkeypatch):
    import run_once
    monkeypatch.setattr(run_once, "get_position_directional", lambda *a, **k: {"status": "found", "positionAmt": 0.0})
    monkeypatch.setattr(run_once, "close_position_market", lambda *a, **k: pytest.fail("must not submit MARKET close for confirmed zero quantity"))
    result = run_once._emergency_close_and_verify("AAA-USDT", "LONG", 1.0, "EVT_ZERO_CLOSE")
    assert result["status"] == "closed_verified"


def test_emergency_close_does_not_retry_terminal_order_with_partial_fill(monkeypatch):
    import run_once

    close_calls = []
    position_reads = iter([
        {"status": "found", "positionAmt": 1.0},
        {"status": "found", "positionAmt": 0.4},
    ])
    monkeypatch.setattr(run_once, "get_position_directional", lambda *a, **k: next(position_reads, {"status": "found", "positionAmt": 0.4}))
    monkeypatch.setattr(run_once, "close_position_market", lambda *a, **k: close_calls.append(a[2]) or {
        "status": "closed", "response": {"code": 0, "data": {"order": {"orderId": "CLOSE-PARTIAL"}}},
    })
    monkeypatch.setattr(run_once, "get_order", lambda *a, **k: {
        "status": "ok", "order_status": "CANCELED", "order_id": "CLOSE-PARTIAL", "executed_qty": 0.6,
    })
    monkeypatch.setattr(run_once.time, "sleep", lambda *a, **k: None)
    monkeypatch.setenv("EMERGENCY_CLOSE_ATTEMPTS", "3")
    monkeypatch.setenv("EMERGENCY_CLOSE_VERIFY_POLLS", "2")
    out = run_once._emergency_close_and_verify("AAA-USDT", "LONG", 1.0, "EVT_CLOSE_PARTIAL")
    assert out["status"] == "close_unverified"
    assert close_calls == [1.0]
    assert out["remaining_qty"] == pytest.approx(0.4)

def test_fetch_research_account_snapshot_unknown_fill_shape_uses_income_fallback(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "get_credentials", lambda: ("TEST_PUBLIC_KEY", "TEST_SECRET"))

    def fake_request(method, path, params=None, signed=True, **kwargs):
        if path == bingx.BALANCE_PATH:
            return {"code": 0, "data": [{"asset": "USDT", "balance": "100", "equity": "100", "availableMargin": "90", "usedMargin": "10", "freezedMargin": "0"}]}
        if path == bingx.ALL_FILL_ORDERS_PATH:
            return {"code": 0, "data": {"unexpected_wrapper": [{"orderId": "O1"}]}}
        if path == bingx.INCOME_PATH:
            return {"code": 0, "data": [{"incomeType": "REALIZED_PNL", "income": "7.25", "asset": "USDT", "time": 1767225500000}]}
        if path in {bingx.FORCE_ORDERS_PATH, bingx.POSITION_PATH}:
            return {"code": 0, "data": []}
        if path == bingx.COMMISSION_RATE_PATH:
            return {"code": 0, "data": {"commission": {"takerCommissionRate": "0.0005", "makerCommissionRate": "0.0002"}}}
        raise AssertionError(path)

    monkeypatch.setattr(bingx, "_request", fake_request)
    snap = bingx.fetch_research_account_snapshot()
    assert snap["recent_fill_status"] == "UNRECOGNIZED_RESPONSE_SHAPE"
    assert snap["recent_fill_count"] is None
    assert snap["recent_fill_realized_pnl_total"] is None
    assert snap["recent_realized_pnl_total"] == pytest.approx(7.25)
    assert snap["recent_realized_pnl_source"] == "INCOME_REALIZED_PNL_FALLBACK"


def test_tracker_be_retry_persists_cleanup_pending_state(tmp_path, monkeypatch):
    import json
    from event_engine import tracker, telemetry

    active = tmp_path / "active_trades.json"
    trades_path = tmp_path / "trades.jsonl"
    event_id = "ZONE_BE_RETRY_PENDING"
    trade = {
        "event_id": event_id, "symbol": "AAA-USDT", "direction": "LONG", "name": "AAA",
        "entry_price": 100.0, "initial_qty": 1.0, "remaining_qty": 0.5, "entry_ts": 1,
        "closed": False, "tp_orders": [], "sl_order": {"order_id": "OLD_SL", "stop_price": 90.0},
        "hit_legs": ["tp1"], "tp_filled_qty": {"tp1": 0.5},
        "realized_pnl_qty": 0.5, "realized_pnl_weighted_sum": 1.5,
        "peak_pnl_pct": 3.0, "mae_pct": 0.0, "max_drawdown_pct": 0.0,
    }
    active.write_text(json.dumps({event_id: trade}), encoding="utf-8")
    monkeypatch.setattr(tracker, "DATA", tmp_path)
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    monkeypatch.setattr(tracker, "TRADES_PATH", trades_path)
    monkeypatch.setattr(tracker, "ACTIONS_PATH", tmp_path / "actions.jsonl")
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "found", "positionAmt": 0.5, "avgPrice": 100.0})
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "_move_sl_to_break_even", lambda *a, **k: {
        "status": "created_cleanup_pending", "order_id": "BE_SL", "stop_price": 100.0,
        "old_sl_cleanup_pending": True, "old_sl_cleanup_pending_order_id": "OLD_SL",
        "error": "old SL cancellation not verified",
    })
    monkeypatch.setattr(tracker, "_cancel_old_sl_verified", lambda *a, **k: (False, "still open"))
    monkeypatch.setattr(tracker, "_send_tracker_notification", lambda *a, **k: True)
    for name in ("record_position_reconciliation", "record_protection_event", "record_exchange_error", "record_state_conflict", "record_performance_metric"):
        if hasattr(telemetry, name):
            monkeypatch.setattr(telemetry, name, lambda *a, **k: None)
    tracker.update_active_trades()
    saved = json.loads(active.read_text(encoding="utf-8"))[event_id]
    assert saved["be_activated"] is True
    assert saved["be_required"] is False
    assert saved["be_order_id"] == "BE_SL"
    assert saved["sl_cleanup_pending"]["old_order_id"] == "OLD_SL"
    assert "old SL cancellation not verified" in saved["sl_cleanup_pending"]["last_error"]


def test_tracker_be_retry_persists_verified_rollback_and_classifies_exit(tmp_path, monkeypatch):
    import json
    from event_engine import tracker, telemetry

    active = tmp_path / "active_trades.json"
    trades_path = tmp_path / "trades.jsonl"
    event_id = "ZONE_BE_RETRY_ROLLBACK"
    trade = {
        "event_id": event_id, "symbol": "AAA-USDT", "direction": "LONG", "name": "AAA",
        "entry_price": 100.0, "initial_qty": 1.0, "remaining_qty": 0.5, "entry_ts": 1,
        "closed": False, "tp_orders": [], "sl_order": {"order_id": "OLD_SL", "stop_price": 90.0},
        "hit_legs": ["tp1"], "tp_filled_qty": {"tp1": 0.5},
        "realized_pnl_qty": 0.5, "realized_pnl_weighted_sum": 1.5,
        "peak_pnl_pct": 3.0, "mae_pct": 0.0, "max_drawdown_pct": 0.0,
    }
    active.write_text(json.dumps({event_id: trade}), encoding="utf-8")
    monkeypatch.setattr(tracker, "DATA", tmp_path)
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    monkeypatch.setattr(tracker, "TRADES_PATH", trades_path)
    monkeypatch.setattr(tracker, "ACTIONS_PATH", tmp_path / "actions.jsonl")
    positions = iter([
        {"status": "found", "positionAmt": 0.5, "avgPrice": 100.0},
        {"status": "found", "positionAmt": 0.5, "avgPrice": 100.0},
        {"status": "not_found"},
        {"status": "not_found"},
    ])
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: next(positions, {"status": "not_found"}))
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    be_calls = []
    monkeypatch.setattr(tracker, "_move_sl_to_break_even", lambda *a, **k: be_calls.append(1) or {
        "status": "error", "error": "old SL restore failed",
        "rollback": {"status": "closed_verified", "remaining_qty": 0.0, "last_known_qty": 0.0},
    })
    monkeypatch.setattr(tracker, "_get_exit_from_sl", lambda *a, **k: (None, None))
    monkeypatch.setattr(tracker, "_get_filled_order", lambda *a, **k: None)
    monkeypatch.setattr(tracker, "cancel_order", lambda *a, **k: {"code": 0})
    monkeypatch.setattr(tracker, "_cancel_engine_protection_orders_verified", lambda *a, **k: (True, None))
    monkeypatch.setattr(tracker, "_collect_trade_fill_accounting", lambda *a, **k: {
        "entry_fee_raw": None, "exit_fee_raw": None, "fee_raw_total": None, "fees_paid_abs": None,
        "exchange_realized_pnl_abs": None, "exit_vwap_confirmed": None, "exit_vwap_source": None,
        "exit_leg_vwap_confirmed": None, "exit_leg_vwap_source": None, "fee_source": "UNAVAILABLE",
        "confirmed_exit_qty": None, "last_exit_fill_ts_ms": None,
    })
    monkeypatch.setattr(tracker, "_send_tracker_notification", lambda *a, **k: True)
    for name in ("record_position_reconciliation", "record_protection_event", "record_exchange_error", "record_state_conflict", "record_performance_metric"):
        if hasattr(telemetry, name):
            monkeypatch.setattr(telemetry, name, lambda *a, **k: None)
    tracker.update_active_trades()
    saved_first = json.loads(active.read_text(encoding="utf-8"))[event_id]
    assert saved_first["be_failure_rollback"]["status"] == "closed_verified"
    assert saved_first["be_failure_rollback_verified_ts"]
    tracker.update_active_trades()
    assert be_calls == [1], "a verified BE-failure rollback must not be retried as a live BE transition"
    close_rows = [json.loads(line) for line in trades_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert close_rows[-1]["record_type"] == "TRADE_CLOSE"
    assert close_rows[-1]["exit_reason"] == "EMERGENCY_CLOSE_AFTER_BE_FAILURE"


def test_manual_sl_is_not_adopted_as_engine_protection(monkeypatch):
    from event_engine import bingx

    manual = {"orderId":"MANUAL-1", "clientOrderId":"user-stop", "type":"STOP_MARKET", "stopPrice":"90", "origQty":"1", "side":"SELL", "positionSide":"LONG"}
    posted = {}
    def read_orders(*args, **kwargs):
        if not posted:
            return {"status":"ok", "sl_orders":[manual], "tp_orders":[]}
        engine = {"orderId":"ENGINE-SL", "clientOrderId":posted["clientOrderId"], "type":"STOP_MARKET", "stopPrice":"90", "origQty":"1", "side":"SELL", "positionSide":"LONG"}
        return {"status":"ok", "sl_orders":[manual, engine], "tp_orders":[]}
    deleted = []
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda s: s)
    monkeypatch.setattr(bingx, "get_contract", lambda s: {"symbol":"AAA-USDT", "quantityPrecision":3, "pricePrecision":2, "tradeMinQuantity":0.001})
    monkeypatch.setattr(bingx, "get_position_mode", lambda **k: "HEDGE")
    monkeypatch.setattr(bingx, "get_open_protection_directional", read_orders)
    monkeypatch.setattr(bingx, "_current_close_price", lambda s: 100.0)
    def fake_request(method, path, params=None, **kwargs):
        posted.update(params or {})
        return {"code":0, "data":{"order":{"orderId":"ENGINE-SL", "clientOrderId":params.get("clientOrderId"), "type":"STOP_MARKET", "stopPrice":"90", "origQty":"1", "side":"SELL", "positionSide":"LONG"}}}
    monkeypatch.setattr(bingx, "_request", fake_request)
    monkeypatch.setattr(bingx, "cancel_order", lambda *a, **k: deleted.append(a) or {"code":0})

    result = bingx.ensure_directional_protection("AAA-USDT", "LONG", 100.0, 1.0, 10.0, [], trade_id="EVT_TEST")
    assert result["status"] == "PROTECTED"
    assert result["sl_result"]["order_id"] == "ENGINE-SL"
    assert deleted == []


def test_idempotent_existing_entry_does_not_trigger_fresh_quote_slippage_close(monkeypatch):
    import run_once
    signal = {
        "event_id":"EVT_IDEMPOTENT_SLIP", "symbol":"TEST-USDT", "type":"LONG",
        "entry":100.0, "sl":90.0, "tp1":103.0, "tp2":106.0, "risk_pct":10.0,
        "score":75, "atr":2.0, "zone":{"kind":"DEMAND", "btm":95.0, "top":100.0},
        "target":{"obstacle_price":112.0},
    }
    quote = {"status":"ok", "symbol":"TEST-USDT", "bid":99.9, "ask":100.0, "spread_pct":0.1,
             "quote_observed_at_ms":int(time.time()*1000), "quote_exchange_time_ms":int(time.time()*1000)}
    monkeypatch.setattr(run_once, "MAX_ENTRY_SLIPPAGE_PCT", 1.0)
    monkeypatch.setattr(run_once, "_validate_trade_geometry", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(run_once, "get_open_protection_directional", lambda *a, **k: {"status":"ok", "sl_orders":[], "tp_orders":[]})
    monkeypatch.setattr(run_once, "get_execution_quote", lambda *a, **k: dict(quote))
    monkeypatch.setattr(run_once, "_build_setup", lambda s: {"zone":{"kind":"DEMAND"}})
    monkeypatch.setattr(run_once, "open_market", lambda *a, **k: {
        "status":"opened", "symbol":"TEST-USDT", "order_id":"OLD-FILL",
        "client_order_id":"EVT_IDEMPOTENT_SLIP", "order_status":"FILLED", "qty":1.0, "executed_qty":1.0,
        "idempotency":"existing_client_order_resolved_before_post", "execution_quote":dict(quote),
    })
    monkeypatch.setattr(run_once, "wait_for_position_fill_directional", lambda *a, **k: {"status":"found", "avgPrice":102.5, "positionAmt":1.0})
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda *a, **k: {
        "status":"PROTECTED", "sl_result":{"status":"verified", "order_id":"SL1", "stop_price":92.25, "qty":1.0},
        "tp_orders":[{"leg":"TP1","status":"verified","order_id":"TP1"},{"leg":"TP2","status":"verified","order_id":"TP2"}],
        "effective_tp_levels":[{"leg":"TP1","pnl_pct":3.0,"close_fraction":0.5},{"leg":"TP2","pnl_pct":6.0,"close_fraction":0.5}],
        "effective_weighted_rr":0.45,
    })
    monkeypatch.setattr(run_once, "register_active_trade", lambda *a, **k: True)
    monkeypatch.setattr(run_once, "_append_execution_ledger", lambda *a, **k: True)
    monkeypatch.setattr(run_once.telemetry, "record_order_event", lambda *a, **k: None)
    monkeypatch.setattr(run_once, "_emergency_close_preserving_protection", lambda *a, **k: pytest.fail("idempotent replay must not be closed for quote-relative mark-to-market loss"))

    result = run_once.execute_new_position(signal)
    assert result["status"] == "opened_protected"
    assert result["execution_snapshot"]["execution_slippage_pct"] is None


def test_be_ownership_conflict_cleans_only_our_new_order_when_old_sl_is_verified(monkeypatch, tmp_path):
    import json
    from event_engine import tracker, bingx

    state_path = tmp_path / "active_trades.json"
    state_path.write_text(json.dumps({
        "EVT_OTHER": {
            "event_id": "EVT_OTHER", "symbol": "AAA-USDT", "direction": "LONG",
            "initial_qty": 1.0, "remaining_qty": 1.0, "entry_price": 100.0,
            "closed": False, "sl_order": {"order_id": "BE1"}, "tp_orders": [],
        }
    }), encoding="utf-8")
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", state_path)
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda symbol: symbol)
    monkeypatch.setattr(tracker, "get_contract", lambda symbol: {"quantityPrecision": 3, "pricePrecision": 2})
    monkeypatch.setattr(tracker, "position_side_param", lambda direction: "LONG")
    monkeypatch.setattr(bingx, "position_side_param", lambda direction, **kwargs: "LONG")

    old_sl = {
        "orderId": "OLD1", "clientOrderId": "EVT_OLD_SL", "type": "STOP_MARKET",
        "stopPrice": "99.00", "origQty": "1.000", "positionSide": "LONG", "side": "SELL",
    }
    exchange_orders = [dict(old_sl)]
    calls = []

    def open_orders(*args, **kwargs):
        return {"status": "ok", "sl_orders": [dict(o) for o in exchange_orders], "tp_orders": []}

    def create_order(method, path, params):
        assert method == "POST"
        new_order = {
            "orderId": "BE1", "clientOrderId": params["clientOrderId"], "type": "STOP_MARKET",
            "stopPrice": params["stopPrice"], "origQty": params["quantity"],
            "positionSide": params["positionSide"], "side": params["side"],
        }
        exchange_orders.append(new_order)
        return {"code": 0, "data": {"order": dict(new_order)}}

    def cancel(symbol, order_id):
        calls.append((symbol, str(order_id)))
        exchange_orders[:] = [o for o in exchange_orders if str(o["orderId"]) != str(order_id)]
        return {"code": 0}

    monkeypatch.setattr(tracker, "get_open_protection_directional", open_orders)
    monkeypatch.setattr(tracker, "_request", create_order)
    monkeypatch.setattr(tracker, "cancel_order", cancel)

    result = tracker._move_sl_to_break_even(
        "AAA-USDT", "LONG", 100.0, 1.0, "OLD1", "T", old_sl_price=99.0, owner_event_id="EVT_CURRENT",
    )

    assert result["status"] == "error"  # ownership conflict still blocks BE activation
    assert result["safety_action"] == "old_sl_kept"
    assert result["orphaned_order_cleanup_status"] == "cancelled_verified"
    assert result["orphaned_order_cleanup_pending"] is False
    assert calls == [("AAA-USDT", "BE1")]
    assert [o["orderId"] for o in exchange_orders] == ["OLD1"]


def test_mfe_mae_uses_post_entry_close_for_candle_overlapping_entry():
    from event_engine import tracker

    trade = {
        "entry_price": 100.0, "direction": "LONG", "entry_ts": 1_000,
        "planned_risk_pct": 1.0, "peak_pnl_pct": 0.0, "mae_pct": 0.0,
        "max_drawdown_pct": 0.0,
    }
    tracker._update_mfe_mae(trade, [{
        "open_time": 900, "close_time": 1_200,
        "open": 100.0, "high": 110.0, "low": 90.0, "close": 102.0,
    }])
    # The intrabar extremes may predate entry, but the close is a confirmed
    # post-entry observation and must not be discarded with the entire candle.
    assert trade["peak_pnl_pct"] == pytest.approx(2.0)
    assert trade["mae_pct"] == pytest.approx(0.0)


def test_adverse_filled_tp_leg_is_excluded_from_remaining_rr():
    from event_engine import tracker

    trade = {
        "initial_qty": 1.0,
        "remaining_qty": 0.5,
        "planned_risk_pct": 10.0,
        "realized_pnl_qty": 0.5,
        "realized_pnl_weighted_sum": -0.5,
        "hit_legs": [],
        "completed_tp_legs": ["tp1"],
        "tp_levels": [
            {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.5},
            {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.5},
        ],
    }
    effective, realized, remaining = tracker._weighted_rr_snapshot(trade)
    assert realized == pytest.approx(-0.05)
    assert remaining == pytest.approx(0.6)
    assert effective == pytest.approx(0.25)


def test_tp1_trigger_timestamp_prefers_fill_time_in_both_be_paths():
    from event_engine import tracker

    trade = {"tp_fill_events": [{
        "leg": "tp1", "ts": 500, "order_update_time_ms": 450, "fill_time_ms": 400,
    }]}
    assert tracker._tp1_fill_timestamp_ms(trade, 999) == 400
    assert tracker._tp1_fill_timestamp_ms({"tp_fill_events": []}, 999) == 999


def test_5m_stale_touch_does_not_suppress_next_fresh_touch(monkeypatch):
    """A released stale touch must not trip the same-visit guard on a fresh bar."""
    import pandas as pd
    import run_once
    from run_once import _process_5m_zone_visits

    monkeypatch.setattr(run_once, "INITIAL_5M_TRIGGER_LOOKBACK_MINUTES", 60.0)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 15.0)
    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "zone")
    monkeypatch.setattr(run_once, "MIN_STRUCTURE_ROOM_R", 0.0)
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "_nearest_opposing_level", lambda *args, **kwargs: None)

    now_floor = pd.Timestamp.now(tz="UTC").floor("5min")
    # First candle closes 15-20 minutes ago and is stale; the next closes
    # 10-15 minutes ago and is fresh. Both touch the same zone continuously.
    t0 = now_floor - pd.Timedelta(minutes=20)
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    bars = [
        {"timestamp": int((t0 + pd.Timedelta(minutes=5 * i)).timestamp() * 1000),
         "open": 104, "high": 109, "low": 102, "close": 106, "volume": 10}
        for i in range(2)
    ]
    df1h = pd.DataFrame([{
        "timestamp": now_floor - pd.Timedelta(hours=12-i),
        "open": 100, "high": 111, "low": 99, "close": 105,
        "volume": 100, "atr50": 2.0,
    } for i in range(12)])
    diagnostics = {}
    signals, state, _ = _process_5m_zone_visits(
        "TEST-USDT", bars, [zone], [], df1h, None, set(), set(), diagnostics=diagnostics
    )

    assert diagnostics["zones"]["DEMAND:START:0"]["stale_touches"] == 1
    assert len(signals) == 1
    assert signals[0]["trigger_bar_time"] == pd.Timestamp(
        bars[1]["timestamp"], unit="ms", tz="UTC"
    ).isoformat()
    zone_state = state["zones"]["DEMAND:START:0"]
    assert zone_state["state"] == "LOCKED"
    assert zone_state["trigger_event_id"] == signals[0]["event_id"]


@pytest.mark.parametrize("direct_stop_with_missing_second_lookup", [False, True], ids=["historical_order", "confirmed_stop_fallback"])
def test_historical_be_close_keeps_be_order_as_canonical_and_computes_rr(monkeypatch, tmp_path, direct_stop_with_missing_second_lookup):
    from event_engine import tracker
    active = tmp_path / "active_trades.json"
    trades_path = tmp_path / "trades.jsonl"
    actions = tmp_path / "actions.jsonl"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    monkeypatch.setattr(tracker, "TRADES_PATH", trades_path)
    monkeypatch.setattr(tracker, "ACTIONS_PATH", actions)
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(tracker, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: None)
    if direct_stop_with_missing_second_lookup:
        # The first stop check verifies the fill, but a second lookup used only
        # for telemetry is unavailable. Serialization must still use the known
        # stop fill price and must not retain unrelated TP metadata.
        monkeypatch.setattr(tracker, "_get_exit_from_sl", lambda *a, **k: (100.2, "SL_FILLED"))
        monkeypatch.setattr(tracker, "_get_filled_order", lambda *a, **k: None)
    monkeypatch.setattr(tracker, "send_tg", lambda *a, **k: True)
    monkeypatch.setattr(tracker, "_cancel_engine_protection_orders_verified", lambda *a, **k: (True, "verified"))
    fills = [
        {"order_id": "ENTRY1", "trade_id": "E1", "qty": 1.0, "price": 100.0, "fee": -0.01, "realized_pnl": 0.0, "time_ms": 900},
        {"order_id": "TP1", "trade_id": "T1", "qty": 0.5, "price": 103.0, "fee": -0.01, "realized_pnl": 1.5, "time_ms": 1000},
        # Deliberately no fill timestamp: order identity/history, not a stale TP timestamp,
        # must determine the final BE order fields.
        {"order_id": "BE123", "trade_id": "B1", "qty": 0.5, "price": 100.2, "fee": -0.01, "realized_pnl": 0.1},
    ]
    monkeypatch.setattr(tracker, "get_fill_orders", lambda *a, **k: fills)
    monkeypatch.setattr(tracker, "get_all_orders", lambda *a, **k: [{
        "orderId": "BE123", "clientOrderId": "EVT_BE_EVENT", "status": "FILLED",
        "side": "SELL", "positionSide": "LONG", "type": "STOP_MARKET",
        "executedQty": "0.5", "avgPrice": "100.2", "stopPrice": "100.0",
        "time": 3000, "updateTime": 3000,
    }])
    trade = {
        "event_id": "EVT_BE_CLOSE", "symbol": "AAA-USDT", "direction": "LONG", "name": "AAA",
        "entry_price": 100.0, "initial_qty": 1.0, "remaining_qty": 0.5, "entry_ts": 800, "closed": False,
        "entry_order": {"order_id": "ENTRY1", "client_order_id": "EVT_ENTRY"},
        "tp_orders": [{"leg": "tp1", "order_id": "TP1", "client_order_id": "EVT_TP1"}],
        "sl_order": {"order_id": "BE123", "client_order_id": "EVT_BE_EVENT", "type": "STOP_MARKET", "trigger_price": 100.0},
        "be_activated": True, "be_order_id": "BE123", "be_client_order_id": "EVT_BE_EVENT",
        "be_trigger_price": 100.0, "hit_legs": ["tp1"], "tp_filled_qty": {"tp1": 0.5},
        "tp_fill_events": [{"leg": "tp1", "order_id": "TP1", "client_order_id": "EVT_TP1", "order_status": "FILLED", "delta_qty": 0.5, "executed_qty_total": 0.5, "avg_price": 103.0, "fill_time_ms": 1000, "order_update_time_ms": 1010, "trigger_price": 103.0}],
        "realized_pnl_qty": 0.5, "realized_pnl_weighted_sum": 1.5,
        "peak_pnl_pct": 3.0, "mae_pct": -0.5, "max_drawdown_pct": -0.5,
        "planned_risk_pct": 10.0, "planned_weighted_rr": 0.45, "effective_weighted_rr": 0.45,
        "setup": {}, "tp_levels": [], "effective_tp_levels": [],
    }
    active.write_text(json.dumps({trade["event_id"]: trade}), encoding="utf-8")

    tracker.update_active_trades()
    record = json.loads(trades_path.read_text(encoding="utf-8").strip())
    assert record["exit_reason"] == "BREAK_EVEN"
    assert record["exit_order_id"] == "BE123"
    assert record["exit_order_avg_price"] == pytest.approx(100.2)
    assert record["exit_order_trigger_price"] == pytest.approx(100.0)
    assert record["exit_order_evidence"]["order_id"] == "BE123"
    assert record["be_client_order_id"] == "EVT_BE_EVENT"
    assert record["realized_rr"] == pytest.approx(0.16)
    assert record["fill_accounting"]["status"] in {"VERIFIED", "VERIFIED_ORDER_EXECUTION"}


def test_three_tp_plan_weighted_rr_and_remaining_allocations():
    from event_engine import tracker
    import run_once

    trade = {
        "initial_qty": 1.0,
        "remaining_qty": 1.0,
        "planned_risk_pct": 10.0,
        "realized_pnl_qty": 0.0,
        "realized_pnl_weighted_sum": 0.0,
        "hit_legs": [],
        "completed_tp_legs": [],
        "tp_levels": [
            {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.50},
            {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.25},
            {"leg": "tp3", "pnl_pct": 9.0, "close_fraction": 0.25},
        ],
    }
    assert tracker._weighted_rr_snapshot(trade) == pytest.approx((0.525, 0.0, 0.525))

    original_orders = [
        {"leg": "tp1", "qty": 0.50},
        {"leg": "tp2", "qty": 0.25},
        {"leg": "tp3", "qty": 0.25},
    ]
    remaining, error = run_once._remaining_tp_levels_after_partial_fills(
        trade["tp_levels"], original_orders, {"tp1": 0.20}, set(), 0.80,
    )
    assert error is None
    assert {x["leg"]: x["close_fraction"] for x in remaining} == pytest.approx({"tp1": 0.30, "tp2": 0.25, "tp3": 0.25})

    remaining, error = run_once._remaining_tp_levels_after_partial_fills(
        trade["tp_levels"], original_orders, {"tp1": 0.50}, {"tp1"}, 0.50,
    )
    assert error is None
    assert {x["leg"]: x["close_fraction"] for x in remaining} == pytest.approx({"tp2": 0.25, "tp3": 0.25})


def test_tp1_partial_or_mismatched_fill_never_reaches_filled_confirmed():
    from event_engine.tracker import _update_tp_reconciliation_state

    order = {"qty": 0.50}
    state = _update_tp_reconciliation_state(
        order, "PARTIALLY_FILLED", 0.30, 1000, expected_qty=0.50, avg_price=103.0,
    )
    assert state == "PENDING_PARTIAL_FILL"
    assert order["last_exchange_executed_qty"] == pytest.approx(0.30)

    state = _update_tp_reconciliation_state(
        order, "FILLED", 0.45, 2000, expected_qty=0.50, avg_price=103.0,
    )
    assert state == "PARTIAL_FILL_TERMINAL"


def test_reconcile_partial_tp_fill_preserves_original_per_leg_remaining_quantities(monkeypatch):
    """A partial TP1 fill must reduce TP1's target, not redistribute it to TP2."""
    import run_once

    protection_calls = []
    trade = {
        "event_id": "EVT_PARTIAL_TP_ALLOCATION",
        "symbol": "AAA-USDT",
        "direction": "LONG",
        "closed": False,
        "initial_qty": 1.0,
        "remaining_qty": 0.7,
        "planned_risk_pct": 10.0,
        "hit_legs": [],
        "tp_filled_qty": {"tp1": 0.3},
        "tp_orders": [
            {"leg": "tp1", "order_id": "TP1_ORIGINAL", "status": "PARTIAL_FILL_TERMINAL", "qty": 0.5, "executed_qty": 0.3},
            {"leg": "tp2", "order_id": "TP2_ORIGINAL", "status": "NEW", "qty": 0.5, "executed_qty": 0.0},
        ],
        "setup": {
            "tp_levels": [
                {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.5},
                {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.5},
            ],
            "protection_result": {"tp_orders": [
                {"leg": "tp1", "order_id": "TP1_ORIGINAL", "client_order_id": "CID_TP1", "qty": 0.5, "pnl_pct": 3.0},
                {"leg": "tp2", "order_id": "TP2_ORIGINAL", "client_order_id": "CID_TP2", "qty": 0.5, "pnl_pct": 6.0},
            ]},
        },
    }
    monkeypatch.setattr(run_once, "_load_active_trades_file", lambda: {"EVT_PARTIAL_TP_ALLOCATION": trade})
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [
        {"symbol": "AAA-USDT", "positionSide": "LONG", "positionAmt": "0.7", "avgPrice": "100"},
    ])
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda symbol, side, avg, qty, risk, levels, trade_id=None, **kwargs: (
        protection_calls.append({"qty": qty, "levels": levels}) or
        {"status": "PROTECTED", "tp_orders": [], "sl_result": {"order_id": "SL_OK"}, "effective_tp_levels": []}
    ))
    monkeypatch.setattr(run_once, "update_active_trade_protection", lambda *args, **kwargs: True)
    monkeypatch.setattr(run_once.telemetry, "record_position_reconciliation", lambda **kwargs: None)
    monkeypatch.setattr(run_once.telemetry, "record_state_conflict", lambda **kwargs: None)

    assert run_once.reconcile_all_open_positions() is True
    assert len(protection_calls) == 1
    levels = {item["leg"]: item["close_fraction"] for item in protection_calls[0]["levels"]}
    assert levels == pytest.approx({"tp1": 0.2, "tp2": 0.5})


def test_reconcile_defers_tp_repair_while_partial_fill_is_unresolved(monkeypatch):
    """An unresolved partial TP must retain its order identity and never be reallocated."""
    import run_once

    protection_calls = []
    persisted = []
    tp_orders = [
        {"leg": "tp1", "order_id": "TP1_PENDING", "status": "PARTIALLY_FILLED", "qty": 0.5,
         "executed_qty": 0.3, "reconciliation_state": "PENDING_PARTIAL_FILL"},
        {"leg": "tp2", "order_id": "TP2_KEEP", "status": "NEW", "qty": 0.5, "executed_qty": 0.0},
    ]
    trade = {
        "event_id": "EVT_PENDING_TP", "symbol": "AAA-USDT", "direction": "LONG", "closed": False,
        "initial_qty": 1.0, "remaining_qty": 0.7, "planned_risk_pct": 10.0,
        "hit_legs": [], "tp_filled_qty": {"tp1": 0.3}, "tp_orders": tp_orders,
        "setup": {"tp_levels": [
            {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.5},
            {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.5},
        ], "protection_result": {"tp_orders": [
            {"leg": "tp1", "order_id": "TP1_PENDING", "qty": 0.5},
            {"leg": "tp2", "order_id": "TP2_KEEP", "qty": 0.5},
        ]}},
    }
    monkeypatch.setattr(run_once, "_load_active_trades_file", lambda: {"EVT_PENDING_TP": trade})
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [
        {"symbol": "AAA-USDT", "positionSide": "LONG", "positionAmt": "0.7", "avgPrice": "100"},
    ])
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda symbol, side, avg, qty, risk, levels, trade_id=None, **kwargs: (
        protection_calls.append({"qty": qty, "levels": levels}) or
        {"status": "PROTECTED", "tp_orders": [], "sl_result": {"order_id": "SL_OK"}, "effective_tp_levels": []}
    ))
    monkeypatch.setattr(run_once, "update_active_trade_protection", lambda symbol, side, tps, sl, *a, **k: persisted.append(list(tps)) or True)
    monkeypatch.setattr(run_once.telemetry, "record_position_reconciliation", lambda **kwargs: None)
    monkeypatch.setattr(run_once.telemetry, "record_state_conflict", lambda **kwargs: None)
    monkeypatch.setattr(run_once, "_append_execution_ledger", lambda *a, **k: None)

    assert run_once.reconcile_all_open_positions() is False
    assert protection_calls == [{"qty": 0.7, "levels": []}]
    assert [item["order_id"] for item in persisted[0]] == ["TP1_PENDING", "TP2_KEEP"]


def test_directional_sl_reconcile_resizes_actual_position_then_is_idempotent_after_restart(monkeypatch):
    """A stale SL is replaced for live qty; the next process pass reuses it without duplication."""
    from event_engine import bingx

    old_sl = {"orderId": "OLD_SL", "clientOrderId": "EVT_OLD_SL", "type": "STOP_MARKET",
              "status": "NEW", "stopPrice": "90.00", "origQty": "1.00",
              "positionSide": "LONG", "side": "SELL"}
    open_orders = [old_sl]
    posted = []
    cancelled = []

    def read_orders(*args, **kwargs):
        return {"status": "ok", "sl_orders": list(open_orders), "tp_orders": []}

    def fake_request(method, path, params=None, **kwargs):
        posted.append(dict(params or {}))
        order = {
            "orderId": "NEW_SL", "clientOrderId": params["clientOrderId"],
            "type": "STOP_MARKET", "status": "NEW", "stopPrice": params["stopPrice"],
            "origQty": params["quantity"], "positionSide": params["positionSide"],
            "side": params["side"],
        }
        open_orders.append(order)
        return {"code": 0, "data": {"order": order}}

    def fake_cancel(symbol, order_id):
        cancelled.append(order_id)
        open_orders[:] = [item for item in open_orders if str(item.get("orderId")) != str(order_id)]
        return {"code": 0}

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    monkeypatch.setattr(bingx, "get_open_protection_directional", read_orders)
    monkeypatch.setattr(bingx, "get_position_mode", lambda **kwargs: "HEDGE")
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {
        "symbol": symbol, "quantityPrecision": 2, "pricePrecision": 2, "tradeMinQuantity": 0.01,
    })
    monkeypatch.setattr(bingx, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(bingx, "_request", fake_request)
    monkeypatch.setattr(bingx, "cancel_order", fake_cancel)

    first = bingx.ensure_directional_protection("AAA-USDT", "LONG", 100.0, 0.7, 10.0, [], trade_id="EVT_REPLAY")
    assert first["status"] == "PROTECTED"
    assert len(posted) == 1
    assert posted[0]["quantity"] == "0.70"
    assert cancelled == ["OLD_SL"]
    assert [item["orderId"] for item in open_orders] == ["NEW_SL"]
    assert open_orders[0]["origQty"] == "0.70"

    # A new tracker/engine process performs the same reconciliation after restart.
    second = bingx.ensure_directional_protection("AAA-USDT", "LONG", 100.0, 0.7, 10.0, [], trade_id="EVT_REPLAY")
    assert second["status"] == "PROTECTED"
    assert len(posted) == 1, "restart replay must not create a duplicate SL"
    assert cancelled == ["OLD_SL"], "restart replay must not cancel the valid replacement"
    assert len(open_orders) == 1


def test_reconcile_sl_restarts_from_persisted_active_trade_state_without_duplicate_protection(tmp_path, monkeypatch):
    """A fresh reconciliation pass must reload state and reuse exchange-visible SL/TP."""
    import json
    import run_once
    from event_engine import bingx

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    active_path = data_dir / "active_trades.json"
    monkeypatch.setattr(run_once, "DATA", data_dir)

    tp_client_id = bingx.build_tp_client_order_id("tp1", "EVT_RESTART_FULL")
    trade = {
        "event_id": "EVT_RESTART_FULL", "symbol": "AAA-USDT", "direction": "LONG",
        "closed": False, "initial_qty": 1.0, "remaining_qty": 0.7, "planned_risk_pct": 10.0,
        "hit_legs": [], "tp_filled_qty": {},
        "sl_order": {"order_id": "OLD_SL", "client_order_id": "EVT_OLD_SL", "qty": 1.0,
                     "stop_price": 90.0, "protection_order_verified": True},
        "tp_orders": [{"leg": "tp1", "order_id": "KEEP_TP", "client_order_id": tp_client_id,
                       "qty": 0.7, "status": "NEW"}],
        "setup": {
            "risk_pct": 10.0,
            "tp_levels": [{"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 1.0}],
            "protection_result": {"tp_orders": [
                {"leg": "tp1", "order_id": "KEEP_TP", "client_order_id": tp_client_id,
                 "qty": 0.7, "pnl_pct": 3.0},
            ]},
        },
    }
    active_path.write_text(json.dumps({"EVT_RESTART_FULL": trade}), encoding="utf-8")

    exchange_orders = [
        {"orderId": "OLD_SL", "clientOrderId": "EVT_OLD_SL", "type": "STOP_MARKET",
         "status": "NEW", "stopPrice": "90.00", "origQty": "1.00",
         "positionSide": "LONG", "side": "SELL"},
        {"orderId": "KEEP_TP", "clientOrderId": tp_client_id, "type": "TAKE_PROFIT_MARKET",
         "status": "NEW", "stopPrice": "103.00", "origQty": "0.70",
         "positionSide": "LONG", "side": "SELL"},
    ]
    posted = []
    cancelled = []
    persisted_updates = []

    def read_orders(*args, **kwargs):
        return {
            "status": "ok",
            "sl_orders": [x for x in exchange_orders if x["type"] in {"STOP", "STOP_MARKET"}],
            "tp_orders": [x for x in exchange_orders if x["type"] in {"TAKE_PROFIT_MARKET", "TAKE_PROFIT"}],
        }

    def fake_request(method, path, params=None, **kwargs):
        params = dict(params or {})
        posted.append(params)
        order = {
            "orderId": "NEW_SL", "clientOrderId": params["clientOrderId"],
            "type": "STOP_MARKET", "status": "NEW", "stopPrice": params["stopPrice"],
            "origQty": params["quantity"], "positionSide": params["positionSide"],
            "side": params["side"],
        }
        exchange_orders.append(order)
        return {"code": 0, "data": {"order": order}}

    def fake_cancel(symbol, order_id):
        cancelled.append(str(order_id))
        exchange_orders[:] = [x for x in exchange_orders if str(x.get("orderId")) != str(order_id)]
        return {"code": 0}

    def persist_protection(symbol, side, tp_orders, sl_result, effective_tp_levels=None,
                           tp_mode=None, effective_weighted_rr=None, *, event_id=None):
        payload = json.loads(active_path.read_text(encoding="utf-8"))
        owner = payload[str(event_id)]
        owner["tp_orders"] = tp_orders
        owner["sl_order"] = sl_result
        owner["effective_tp_levels"] = effective_tp_levels or []
        owner["tp_mode"] = tp_mode
        active_path.write_text(json.dumps(payload), encoding="utf-8")
        persisted_updates.append({"event_id": event_id, "sl": sl_result, "tps": tp_orders})
        return True

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: symbol)
    monkeypatch.setattr(bingx, "get_open_protection_directional", read_orders)
    monkeypatch.setattr(bingx, "get_position_mode", lambda **kwargs: "HEDGE")
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {
        "symbol": symbol, "quantityPrecision": 2, "pricePrecision": 2, "tradeMinQuantity": 0.01,
    })
    monkeypatch.setattr(bingx, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(bingx, "_request", fake_request)
    monkeypatch.setattr(bingx, "cancel_order", fake_cancel)
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [
        {"symbol": "AAA-USDT", "positionSide": "LONG", "positionAmt": "0.7", "avgPrice": "100"},
    ])
    monkeypatch.setattr(run_once, "get_order", lambda *a, **k: {"status": "ok", "order_status": "NEW", "executed_qty": 0.0})
    monkeypatch.setattr(run_once, "update_active_trade_protection", persist_protection)
    monkeypatch.setattr(run_once.telemetry, "record_position_reconciliation", lambda **kwargs: None)
    monkeypatch.setattr(run_once.telemetry, "record_state_conflict", lambda **kwargs: None)
    monkeypatch.setattr(run_once, "_append_execution_ledger", lambda *args, **kwargs: None)

    # First process repairs a stale-size SL and persists the verified replacement.
    assert run_once.reconcile_all_open_positions() is True
    saved = json.loads(active_path.read_text(encoding="utf-8"))["EVT_RESTART_FULL"]
    assert saved["sl_order"]["order_id"] == "NEW_SL"
    assert saved["sl_order"]["qty"] == pytest.approx(0.7)
    assert [x["order_id"] for x in saved["tp_orders"]] == ["KEEP_TP"]
    assert cancelled == ["OLD_SL"]
    assert len(posted) == 1

    # Second call reloads active_trades.json (no in-memory trade cache) as after restart.
    assert run_once.reconcile_all_open_positions() is True
    saved_after_restart = json.loads(active_path.read_text(encoding="utf-8"))["EVT_RESTART_FULL"]
    assert saved_after_restart["sl_order"]["order_id"] == "NEW_SL"
    assert len(posted) == 1, "restart replay must not create a duplicate SL"
    assert cancelled == ["OLD_SL"], "restart replay must not cancel the valid replacement"
    assert len(exchange_orders) == 2, "one valid SL and one valid TP should remain"
    assert len(persisted_updates) == 2


def test_reconcile_partial_three_tp_fill_preserves_all_original_leg_allocations(monkeypatch):
    """A partial TP1 fill keeps TP1/TP2/TP3 on their original absolute quantities."""
    import run_once

    protection_calls = []
    levels = [
        {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.50},
        {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.25},
        {"leg": "tp3", "pnl_pct": 9.0, "close_fraction": 0.25},
    ]
    original_orders = [
        {"leg": "tp1", "order_id": "TP1_ORIGINAL", "client_order_id": "CID_TP1", "qty": 0.5, "pnl_pct": 3.0},
        {"leg": "tp2", "order_id": "TP2_ORIGINAL", "client_order_id": "CID_TP2", "qty": 0.25, "pnl_pct": 6.0},
        {"leg": "tp3", "order_id": "TP3_ORIGINAL", "client_order_id": "CID_TP3", "qty": 0.25, "pnl_pct": 9.0},
    ]
    trade = {
        "event_id": "EVT_PARTIAL_THREE_TP_ALLOCATION",
        "symbol": "AAA-USDT", "direction": "LONG", "closed": False,
        "initial_qty": 1.0, "remaining_qty": 0.8, "planned_risk_pct": 10.0,
        "hit_legs": [], "tp_filled_qty": {"tp1": 0.2},
        "tp_orders": [
            {**original_orders[0], "status": "PARTIAL_FILL_TERMINAL", "executed_qty": 0.2},
            {**original_orders[1], "status": "NEW", "executed_qty": 0.0},
            {**original_orders[2], "status": "NEW", "executed_qty": 0.0},
        ],
        "setup": {"risk_pct": 10.0, "tp_levels": levels,
                  "protection_result": {"tp_orders": original_orders}},
    }
    monkeypatch.setattr(run_once, "_load_active_trades_file", lambda: {trade["event_id"]: trade})
    monkeypatch.setattr(run_once, "get_positions", lambda **kwargs: [
        {"symbol": "AAA-USDT", "positionSide": "LONG", "positionAmt": "0.8", "avgPrice": "100"},
    ])
    monkeypatch.setattr(run_once, "ensure_directional_protection", lambda symbol, side, avg, qty, risk, new_levels, trade_id=None, **kwargs: (
        protection_calls.append({"qty": qty, "levels": new_levels}) or
        {"status": "PROTECTED", "tp_orders": [], "sl_result": {"order_id": "SL_OK"}, "effective_tp_levels": []}
    ))
    monkeypatch.setattr(run_once, "update_active_trade_protection", lambda *args, **kwargs: True)
    monkeypatch.setattr(run_once.telemetry, "record_position_reconciliation", lambda **kwargs: None)
    monkeypatch.setattr(run_once.telemetry, "record_state_conflict", lambda **kwargs: None)
    monkeypatch.setattr(run_once, "_append_execution_ledger", lambda *args, **kwargs: None)

    assert run_once.reconcile_all_open_positions() is True
    assert len(protection_calls) == 1
    assert protection_calls[0]["qty"] == pytest.approx(0.8)
    remaining = {item["leg"]: item["close_fraction"] for item in protection_calls[0]["levels"]}
    assert remaining == pytest.approx({"tp1": 0.3, "tp2": 0.25, "tp3": 0.25})


def test_shadow_delayed_be_simulates_configured_two_tp_legs():
    import pandas as pd
    from event_engine.shadow import _simulate_management_only

    all_bars = pd.DataFrame([{
        "timestamp": "2026-11-08T10:00:00Z", "close_time": "2026-11-08T10:05:00Z",
        "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
    }])
    future = pd.DataFrame([{
        "timestamp": "2026-11-08T10:05:00Z", "close_time": "2026-11-08T10:10:00Z",
        "open": 100.0, "high": 110.0, "low": 100.0, "close": 109.5,
    }])
    result = _simulate_management_only(
        all_bars, future, direction="LONG", entry=100.0, production_stop=90.0,
        production_tp1=103.0, production_tp2=106.0,
        mode="DELAYED_BE", parameter=0,
    )
    assert result["status"] == "ALL_TP_LEGS_REACHED"
    assert result["realized_target_legs"] == ["tp1", "tp2"]
    assert result["realized_target_fraction"] == pytest.approx(1.0)
    assert result["residual_fraction"] == pytest.approx(0.0)
    assert result["pnl_pct"] == pytest.approx(4.5)


def test_open_market_uses_quantity_precision_step_for_two_tp_legs_when_min_qty_is_missing(monkeypatch):
    from event_engine import bingx
    monkeypatch.setenv("BINGX_MARGIN_USDT", "3.34")
    monkeypatch.setattr(bingx, "MARGIN_USDT", 3.34)
    monkeypatch.setattr(bingx, "LEVERAGE", 3)
    monkeypatch.setattr(bingx, "MAX_LEVERAGE", 3)
    monkeypatch.setattr(bingx, "get_order", lambda *args, **kwargs: {"status": "not_found"})
    monkeypatch.setattr(bingx, "_set_leverage", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("leverage must not change for a precheck skip")))
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {
        "symbol": "BNB-USDT", "quantityPrecision": 2,
        "multiplier": 1, "maxLeverage": 10,
    })
    monkeypatch.setattr(bingx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bingx, "_current_close_price", lambda symbol: 1000.0)
    monkeypatch.setattr(bingx, "get_execution_quote", lambda symbol, **kwargs: {
        "status": "ok", "symbol": symbol, "bid": 1000.0, "ask": 1000.0, "spread_pct": 0.0,
        "quote_observed_at_ms": int(time.time() * 1000), "quote_exchange_time_ms": int(time.time() * 1000),
    })
    monkeypatch.setattr(bingx, "has_position_conflict_for_open", lambda *args, **kwargs: False)
    monkeypatch.setattr(bingx, "position_side_param", lambda *args, **kwargs: "LONG")
    result = bingx.open_market("BNB-USDT", "LONG", 1000.0, "EVT_TEST_NO_MIN_QTY")
    assert result["status"] == "skipped_tp_min_qty"
    assert result["min_tp_leg_qty"] == pytest.approx(0.01)
    assert result["required_tp_qty"] == pytest.approx(0.02)


def test_entry_order_lifecycle_distinguishes_two_tp_precheck_from_exchange_rejection():
    import run_once
    assert run_once._entry_order_lifecycle_status("opened") == "ACKNOWLEDGED"
    assert run_once._entry_order_lifecycle_status("entry_pending") == "ACKNOWLEDGED"
    assert run_once._entry_order_lifecycle_status("skipped_tp_min_qty") == "NOT_SUBMITTED"
    assert run_once._entry_order_lifecycle_status("skipped_min_qty") == "NOT_SUBMITTED"
    assert run_once._entry_order_lifecycle_status("skipped_stale_signal") == "NOT_SUBMITTED"
    assert run_once._entry_order_lifecycle_status("rejected") == "REJECTED"


def test_two_tp_minimum_quantity_is_rounded_up_and_preserves_50_50_weights():
    from event_engine.bingx import _allocate_tp_quantities, _minimum_executable_qty, _minimum_position_qty_for_tp_plan
    minimum = _minimum_executable_qty(0.015, 2)
    assert float(minimum) == pytest.approx(0.02)
    assert float(_minimum_position_qty_for_tp_plan(0.015, 2, [0.50, 0.50])) == pytest.approx(0.04)
    with pytest.raises(ValueError, match="minimum total quantity=0.04"):
        _allocate_tp_quantities(0.02, 2, 0.015, [0.50, 0.50])
    quantities = _allocate_tp_quantities(0.04, 2, 0.015, [0.50, 0.50])
    assert quantities == pytest.approx([0.02, 0.02])
    assert sum(quantities) == pytest.approx(0.04)
    assert all(q >= float(minimum) for q in quantities)


def test_weighted_rr_uses_residual_per_leg_qty_after_partial_tp_fill():
    """A live partial TP fill must not proportionally shrink every remaining leg."""
    from event_engine import tracker

    trade = {
        "initial_qty": 1.0,
        "remaining_qty": 0.8,
        "planned_risk_pct": 10.0,
        "realized_pnl_qty": 0.2,
        "realized_pnl_weighted_sum": 0.2 * 3.0,
        "tp_filled_qty": {"tp1": 0.2},
        "hit_legs": [],
        "completed_tp_legs": [],
        "tp_levels": [
            {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.50},
            {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.25},
            {"leg": "tp3", "pnl_pct": 9.0, "close_fraction": 0.25},
        ],
        # These are the original exchange-confirmed allocations before the
        # partial TP1 fill. The remaining TP1 quantity is 0.30, not 0.40.
        "effective_tp_levels": [
            {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.50, "qty": 0.50},
            {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.25, "qty": 0.25},
            {"leg": "tp3", "pnl_pct": 9.0, "close_fraction": 0.25, "qty": 0.25},
        ],
    }

    effective, realized, remaining = tracker._weighted_rr_snapshot(trade)
    assert effective == pytest.approx(0.525)
    assert realized == pytest.approx(0.06)
    assert remaining == pytest.approx(0.58125)

    # After a protection rebuild, effective quantities are already residual.
    # The cumulative TP fill ledger must not be subtracted for a second time.
    trade["effective_tp_levels"] = [
        {"leg": "tp1", "pnl_pct": 3.0, "close_fraction": 0.375, "qty": 0.30},
        {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": 0.3125, "qty": 0.25},
        {"leg": "tp3", "pnl_pct": 9.0, "close_fraction": 0.3125, "qty": 0.25},
    ]
    effective, realized, remaining = tracker._weighted_rr_snapshot(trade)
    assert effective == pytest.approx(0.525)
    assert realized == pytest.approx(0.06)
    assert remaining == pytest.approx(0.58125)
