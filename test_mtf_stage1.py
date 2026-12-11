import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from event_engine import mtf_stage1 as mtf


def test_normalize_binance_and_bingx_candles():
    b = mtf.normalize_binance_kline([300000, "1", "2", "0.5", "1.5", "10", 599999])
    assert b["open_time"] == 300000 and b["close_time"] == 599999 and b["close"] == 1.5
    x = mtf.normalize_bingx_kline({"openTime": 300000, "closeTime": 599999, "open": "1", "high": "2", "low": ".5", "close": "1.5", "volume": "10"}, "bingx_mark_price", 300000)
    assert x["open_time"] == 300000 and x["close_time"] == 599999 and x["volume"] == 10


def test_sqlite_page_checkpoint_is_atomic_and_readable(tmp_path):
    db = tmp_path / "cache.sqlite"
    con = mtf.db_connect(db)
    row = {"open_time": 0, "close_time": 299999, "open": 1., "high": 2., "low": .5, "close": 1.5, "volume": 10., "raw": []}
    mtf.save_page(con, "series", 300000, 0, 0, [row], "binance_spot", "BTC-USDT", "5m")
    assert mtf.get_checkpoint(con, "series", -1) == 300000
    frame = mtf.read_bars(con, "binance_spot", "BTC-USDT", "5m")
    assert len(frame) == 1 and frame.iloc[0].close == 1.5
    con.close()


def test_aggregate_complete_3h_and_4h_rejects_partial_groups():
    times = pd.date_range("2026-01-01T00:00:00Z", periods=8, freq="1h")
    frame = pd.DataFrame({"timestamp": times, "close_time": times + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1),
                          "open": range(1, 9), "high": range(2, 10), "low": range(1, 9),
                          "close": range(2, 10), "volume": [1.] * 8})
    assert len(mtf.aggregate_complete(frame, 3)) == 2
    four = mtf.aggregate_complete(frame, 4)
    assert len(four) == 2 and four.iloc[0].volume == 4
    broken = frame.drop(index=2)
    assert len(mtf.aggregate_complete(broken, 3)) == 1


def test_funding_cost_uses_position_remaining_at_settlement():
    funding = [
        {"time": 200, "rate": .001, "mark": 100.},
        {"time": 300, "rate": .001, "mark": 100.},
    ]
    # First settlement occurs before TP1 (100% notional); second after TP1 (50%).
    cost = mtf.funding_cost_pct(funding, 100, 300, "LONG", 100., 250)
    assert abs(cost - .15) < 1e-12


def test_bootstrap_is_day_clustered_and_reproducible():
    rows = [
        {"entry_ms": 1767225600000, "net_pct": 1.0},
        {"entry_ms": 1767229200000, "net_pct": -1.0},
        {"entry_ms": 1767312000000, "net_pct": 2.0},
    ]
    a = mtf.bootstrap_ci(rows, reps=200, seed=7)
    b = mtf.bootstrap_ci(rows, reps=200, seed=7)
    assert a == b and a["days"] == 2 and a["bootstrap_unit"] == "UTC_DAY_CLUSTER"


def test_shadow_mixed_iso_and_epoch_ms_close_times_do_not_admit_future_bars():
    from event_engine.shadow import _closed_5m, _atr14_5m

    times = pd.date_range("2026-12-01T00:00:00Z", periods=20, freq="5min")
    frame = pd.DataFrame({
        "timestamp": [x.isoformat() for x in times],
        "close_time": [
            (x + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1)).isoformat()
            if i < 10 else int((x + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1)).timestamp() * 1000)
            for i, x in enumerate(times)
        ],
        "open": [100.0 + i for i in range(20)],
        "high": [101.0 + i for i in range(20)],
        "low": [99.0 + i for i in range(20)],
        "close": [100.5 + i for i in range(20)],
        "volume": [10.0] * 20,
    })
    entry_ts = times[14]
    closed = _closed_5m(frame, entry_ts)
    assert len(closed) == 15
    assert closed.timestamp.iloc[-1] == entry_ts
    assert _atr14_5m(closed) is not None


def test_bingx_bookticker_parser_accepts_snake_case_payload():
    from event_engine.bingx import _parse_top_of_book_payload
    payload = {"code": 0, "data": {"symbol": "SHELL-USDT", "bid_price": "0.99",
               "ask_price": "1.01", "bid_qty": "12", "ask_qty": "13", "time": 1234567890000}}
    assert _parse_top_of_book_payload(payload, "SHELL-USDT", "bookTicker") == (0.99, 1.01, 1234567890000)


def test_zone_signal_snapshot_prefers_updated_visit_fields():
    from run_once import _signal_zone_state_snapshot
    previous = {"previous_zone_touch": True, "previous_midpoint_touch": False,
                "visit_id": "stale", "first_touch_ts": None}
    updated = {"visit_id": "fresh", "first_touch_ts": "2026-12-11T00:00:00+00:00", "touch_count": 1}
    snapshot = _signal_zone_state_snapshot(previous, updated)
    assert snapshot["previous_zone_touch"] is True
    assert snapshot["visit_id"] == "fresh"
    assert snapshot["first_touch_ts"] == updated["first_touch_ts"]


def test_collect_one_checkpoints_each_bingx_kline_page(tmp_path):
    class Response:
        status_code = 200
        headers = {}
        def __init__(self, payload): self.payload = payload
        def raise_for_status(self): pass
        def json(self): return self.payload

    class Session:
        def __init__(self): self.calls = 0
        def get(self, url, params, timeout):
            self.calls += 1
            return Response({"code": 0, "data": [
                [0, "1", "2", "0.5", "1.5", "10", 299999],
                [300000, "1.5", "2", "1", "1.7", "11", 599999],
            ]})

    db = tmp_path / "bingx.sqlite"
    con = mtf.db_connect(db)
    report = mtf.collect_one(con, Session(), source="bingx_contract", symbol="BTC-USDT",
        timeframe="5m", start_ms=0, end_ms=300000, timeout=1,
        bingx_pause=0, binance_pause=0)
    assert report["rows"] == 2 and report["grid_complete"] is True
    assert report["pages_this_run"] == 1
    con.close()


def test_collect_one_paginates_historical_funding_and_persists_cursor(tmp_path):
    class Response:
        status_code = 200
        headers = {}
        def __init__(self, payload): self.payload = payload
        def raise_for_status(self): pass
        def json(self): return self.payload

    class Session:
        def __init__(self): self.calls = 0
        def get(self, url, params, timeout):
            self.calls += 1
            if self.calls == 1:
                return Response({"code": 0, "data": [
                    {"fundingTime": 100, "fundingRate": "0.001", "markPrice": "100"},
                    {"fundingTime": 200, "fundingRate": "-0.001", "markPrice": "101"},
                ]})
            return Response({"code": 0, "data": []})

    db = tmp_path / "funding.sqlite"
    con = mtf.db_connect(db)
    session = Session()
    report = mtf.collect_one(con, session, source="bingx_funding", symbol="BTC-USDT",
        timeframe=None, start_ms=100, end_ms=300, timeout=1,
        bingx_pause=0, binance_pause=0)
    assert report["rows"] == 2 and report["pages_this_run"] == 2
    assert session.calls == 2
    assert con.execute("SELECT COUNT(*) FROM funding WHERE symbol='BTC-USDT'").fetchone()[0] == 2
    con.close()


def test_stage1_uses_account_maker_fee_for_limit_entry_and_taker_fee_for_exit():
    entry = {"symbol": "BTC-USDT", "direction": "LONG", "entry_ms": 300000,
             "entry_price": 100.0, "entry_ts": "2026-01-01T00:05:00+00:00"}
    times = pd.to_datetime([300000, 600000], unit="ms", utc=True)
    bars = pd.DataFrame({"timestamp": times, "close_time": times + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1),
                         "open": [100.0, 100.0], "high": [100.1, 100.1],
                         "low": [99.9, 99.9], "close": [100.0, 100.0], "volume": [1.0, 1.0]})
    common = dict(stop_price=90.0, tp1_price=110.0, tp2_price=120.0,
                  maker_fee_rate=0.0002, taker_fee_rate=0.0005,
                  slippage_bps=0.0, time_exit_hours=0.0001)
    market = mtf.simulate_trade(entry, bars, bars, [], **common, fill_kind="market")
    limit = mtf.simulate_trade(entry, bars, bars, [], **common, fill_kind="midpoint_limit")
    assert market["entry_fee_pct"] == 0.05
    assert limit["entry_fee_pct"] == 0.02
    assert market["exit_fee_pct"] == 0.05
    assert limit["exit_fee_pct"] == 0.05


def test_stage1_checkpoint_resumes_rolling_window_but_rewinds_for_wider_history(tmp_path):
    con = mtf.db_connect(tmp_path / "resume.sqlite")
    mtf.save_page(con, "bingx_contract|BTC-USDT|5m", 900, 100, 899, [],
                  "bingx_contract", "BTC-USDT", "5m", window_start_ms=100)
    # Next UTC day: the same-duration window starts later, so only new pages are fetched.
    assert mtf.get_checkpoint(con, "bingx_contract|BTC-USDT|5m", 200,
                              requested_start_ms=200) == 900
    # User expands from 90 to 180 days: rewind to the newly requested earlier start.
    assert mtf.get_checkpoint(con, "bingx_contract|BTC-USDT|5m", 50,
                              requested_start_ms=50) == 50
    con.close()


def test_stage1_limit_entry_does_not_apply_market_entry_slippage():
    entry = {"symbol": "BTC-USDT", "direction": "LONG", "entry_ms": 300000,
             "entry_price": 100.0, "entry_ts": "2026-01-01T00:05:00+00:00"}
    times = pd.to_datetime([300000, 600000], unit="ms", utc=True)
    bars = pd.DataFrame({"timestamp": times, "close_time": times + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1),
                         "open": [100.0, 100.0], "high": [100.1, 100.1],
                         "low": [99.9, 99.9], "close": [100.0, 100.0], "volume": [1.0, 1.0]})
    common = dict(stop_price=90.0, tp1_price=110.0, tp2_price=120.0,
                  maker_fee_rate=0.0002, taker_fee_rate=0.0005,
                  slippage_bps=10.0, time_exit_hours=0.0001)
    market = mtf.simulate_trade(entry, bars, bars, [], **common, fill_kind="market")
    limit = mtf.simulate_trade(entry, bars, bars, [], **common, fill_kind="midpoint_limit")
    assert market["entry_fill"] == 100.1
    assert limit["entry_fill"] == 100.0
    assert market["entry_slippage_bps"] == 10.0
    assert limit["entry_slippage_bps"] == 0.0


def test_bookticker_rejection_diagnostics_capture_symbol_values_and_reason():
    from event_engine.bingx import _book_ticker_reject_diagnostics
    payload = {"code": 0, "data": {"symbol": "SHELL-USDT", "bid_price": "1.02",
               "ask_price": "1.01", "bid_qty": "12", "ask_qty": "13", "time": 1234567890000}}
    diag = _book_ticker_reject_diagnostics(payload, "SHELL-USDT")
    assert diag["symbol"] == "SHELL-USDT"
    assert diag["bid"] == "1.02" and diag["ask"] == "1.01"
    assert diag["time"] == 1234567890000
    assert diag["reason"] == "crossed_book_ask_below_bid"


def test_funding_rate_sign_matches_bingx_long_short_transfer():
    positive = [{"time": 200, "rate": 0.001, "mark": 100.0}]
    negative = [{"time": 200, "rate": -0.001, "mark": 100.0}]
    assert mtf.funding_cost_pct(positive, 100, 300, "LONG", 100.0, None) == 0.1
    assert mtf.funding_cost_pct(positive, 100, 300, "SHORT", 100.0, None) == -0.1
    assert mtf.funding_cost_pct(negative, 100, 300, "LONG", 100.0, None) == -0.1
    assert mtf.funding_cost_pct(negative, 100, 300, "SHORT", 100.0, None) == 0.1


def test_limit_entry_same_candle_stop_is_immediate_stop():
    entry = {"symbol": "BTC-USDT", "direction": "LONG", "entry_bar_ms": 0,
             "entry_ms": 300000, "entry_price": 100.0,
             "entry_ts": "2026-01-01T00:05:00+00:00"}
    times = pd.to_datetime([0, 300000], unit="ms", utc=True)
    bars = pd.DataFrame({
        "timestamp": times,
        "close_time": times + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1),
        "open": [100.0, 100.0], "high": [101.0, 101.0],
        "low": [89.0, 99.0], "close": [95.0, 100.0], "volume": [1.0, 1.0],
    })
    trade = mtf.simulate_trade(entry, bars, bars, [], stop_price=90.0,
        tp1_price=110.0, tp2_price=120.0, maker_fee_rate=0.0002,
        taker_fee_rate=0.0005, slippage_bps=0.0, time_exit_hours=None,
        fill_kind="midpoint_limit")
    assert trade["exit_reason"] == "STOP"
    assert trade["exit_ms"] == 300000
    assert trade["gross_pct"] == pytest.approx(-10.0)


def test_build_entries_enforces_zone_activation_timestamp(monkeypatch):
    activation = pd.Timestamp("2026-01-01T00:05:00Z")
    available = int(pd.Timestamp("2026-01-01T00:00:00Z").timestamp() * 1000)
    activation_ms = int(activation.timestamp() * 1000)
    zone = {"zone_id": "zone-1", "start": 10, "top": 101.0, "btm": 99.0,
            "activation_ts_ms": activation_ms}
    monkeypatch.setattr(mtf, "zone_snapshots", lambda frame: ([available], [{"supply": [], "demand": [zone]}]))
    times = pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T00:05:00Z"], utc=True)
    spot = pd.DataFrame({"timestamp": times, "close_time": times + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1),
        "open": [100.0, 100.0], "high": [101.5, 101.5], "low": [99.5, 99.5],
        "close": [100.0, 100.0], "volume": [1.0, 1.0]})
    contract = spot.copy()
    entries = mtf.build_entries("BTC-USDT", 1, spot, spot, contract, spot, entry_mode="near_edge_limit")
    assert len(entries) == 1
    assert entries[0]["entry_bar_ms"] == activation_ms
    assert entries[0]["entry_ms"] == activation_ms + 300000


def test_zone_snapshots_are_prefix_causal_and_record_pivot_confirmation_activation():
    from event_engine.signals import SWING_LEN
    times = pd.date_range("2026-01-01T00:00:00Z", periods=260, freq="1h")
    close = [100.0 + ((i % 23) - 11) * 0.25 + i * 0.01 for i in range(len(times))]
    frame = pd.DataFrame({"timestamp": times,
        "close_time": times + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1),
        "open": close, "high": [x + 1.0 + (i % 4) * 0.1 for i, x in enumerate(close)],
        "low": [x - 1.0 - (i % 3) * 0.1 for i, x in enumerate(close)],
        "close": close, "volume": [1.0] * len(times)})
    full_avail, full_snaps = mtf.zone_snapshots(frame)
    for cut in (180, 220, 250):
        prefix_avail, prefix_snaps = mtf.zone_snapshots(frame.iloc[:cut + 1])
        full_idx = cut - 2 * SWING_LEN
        assert full_avail[full_idx] == prefix_avail[-1]
        full_state = full_snaps[full_idx]
        prefix_state = prefix_snaps[-1]
        for side in ("supply", "demand"):
            full_zones = [(z["start"], z["top"], z["btm"], z["activation_ts_ms"]) for z in full_state[side]]
            prefix_zones = [(z["start"], z["top"], z["btm"], z["activation_ts_ms"]) for z in prefix_state[side]]
            assert full_zones == prefix_zones
            for zone in prefix_state[side]:
                assert zone["activation_ts_ms"] == int(frame.loc[int(zone["start"]) + SWING_LEN, "close_time"].timestamp() * 1000)
