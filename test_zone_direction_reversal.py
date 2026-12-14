import pandas as pd
import pytest

import run_once


@pytest.mark.parametrize(
    ("zone_kind", "direction", "bar_open", "bar_close", "expected_sl", "expected_tp1", "expected_tp2"),
    [
        ("DEMAND", "SHORT", 106.0, 104.0, 115.5, 101.85, 98.7),
        ("SUPPLY", "LONG", 104.0, 106.0, 94.5, 108.15, 111.3),
    ],
)
def test_zone_touch_opens_reversed_direction_without_self_overlap_block(
    monkeypatch, zone_kind, direction, bar_open, bar_close,
    expected_sl, expected_tp1, expected_tp2,
):
    now = pd.Timestamp.now(tz="UTC").floor("5min")
    trigger_ts = now - pd.Timedelta(minutes=10)
    zone = {"start": 0, "top": 110.0, "btm": 100.0, "poi": 105.0}
    demand = [zone] if zone_kind == "DEMAND" else []
    supply = [zone] if zone_kind == "SUPPLY" else []
    bars = [{
        "timestamp": int(trigger_ts.timestamp() * 1000),
        "open": bar_open,
        "high": 107.0,
        "low": 103.0,
        "close": bar_close,
        "volume": 10.0,
    }]
    df_1h = pd.DataFrame([
        {
            "timestamp": now - pd.Timedelta(hours=12 - i),
            "open": 100.0,
            "high": 111.0,
            "low": 99.0,
            "close": 105.0,
            "volume": 100.0,
            "atr50": 2.0,
        }
        for i in range(12)
    ])

    monkeypatch.setattr(run_once, "ZONE_TRIGGER_MODE", "midpoint")
    monkeypatch.setattr(run_once, "INITIAL_5M_TRIGGER_LOOKBACK_MINUTES", 60.0)
    monkeypatch.setattr(run_once, "MAX_5M_TRIGGER_AGE_MINUTES", 60.0)
    monkeypatch.setattr(run_once, "REQUIRE_DIRECTIONAL_CANDLE", False)
    monkeypatch.setattr(run_once, "REQUIRE_STRUCTURE_OBSTACLE", False)
    monkeypatch.setattr(run_once, "MIN_STRUCTURE_ROOM_R", 0.0)
    monkeypatch.setattr(run_once, "_nearest_opposing_level", lambda *a, **k: None)

    signals, _state, _text = run_once._process_5m_zone_visits(
        "TEST-USDT", bars, demand, supply, df_1h, None, set(), set()
    )

    assert len(signals) == 1
    signal = signals[0]
    assert signal["type"] == direction
    assert signal["zone"]["kind"] == zone_kind
    assert signal["sl"] == pytest.approx(expected_sl)
    assert signal["tp1"] == pytest.approx(expected_tp1)
    assert signal["tp2"] == pytest.approx(expected_tp2)
