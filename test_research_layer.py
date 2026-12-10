from __future__ import annotations

import json
from pathlib import Path

import pytest

import pandas as pd

from event_engine import research
from research_forward import calculate_forward_outcome, _build_bar_indexes


def _df_1h() -> pd.DataFrame:
    ts = pd.date_range("2026-01-01", periods=60, freq="1h", tz="UTC")
    close = [100 + i * 0.5 for i in range(len(ts))]
    return pd.DataFrame({
        "timestamp": ts,
        "open": close,
        "high": [x + 1 for x in close],
        "low": [x - 1 for x in close],
        "close": close,
        "volume": [1000.0] * len(ts),
    })


def test_sanitize_nonfinite_values():
    payload = {"a": float("nan"), "b": float("inf"), "c": [1.0, float("-inf")]}
    assert research.sanitize(payload) == {"a": None, "b": None, "c": [1.0, None]}


def test_zone_observation_id_is_stable():
    a = research.observation_id("SIGNAL_CREATED", "BTC-USDT", "LONG", "ZID_1", "2026-01-01T00:05:00+00:00", visit_id="VISIT1")
    b = research.observation_id("SIGNAL_CREATED", "BTC-USDT", "LONG", "ZID_1", "2026-01-01T00:05:00+00:00", visit_id="VISIT1")
    assert a == b


def test_build_features_shadow_filters_do_not_depend_on_runtime_gate(monkeypatch):
    monkeypatch.setenv("REQUIRE_DIRECTIONAL_CANDLE", "false")
    zone = {"zone_id": "ZID_X", "top": 105.0, "btm": 95.0, "poi": 100.0, "origin_ts_ms": 1767225600000, "age_bars": 10}
    bar = {"timestamp": "2026-01-02T00:00:00+00:00", "open": 101.0, "high": 105.0, "low": 99.0, "close": 104.0, "volume": 2000.0}
    f = research.build_research_features(symbol="TEST-USDT", direction="LONG", zone=zone, bar=bar, df_1h=_df_1h(), touch_count_before_trigger=0, structure_room_r=1.5)
    assert f["shadow_directional_candle_ok"] is not None
    assert f["shadow_penetration_le_20pct"] in {True, False}
    assert f["shadow_structure_ge_1_5R"] is True
    assert f["shadow_age_le_24h"] in {True, False}


def test_touch_observation_anchors_entry_bar_timestamp_and_prevents_volume_lookahead():
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=30, freq="5min")
    volumes = [100.0] * 25 + [100000.0] * 5
    df5 = pd.DataFrame({
        "timestamp": ts,
        "open": [100.0] * len(ts),
        "high": [101.0] * len(ts),
        "low": [99.0] * len(ts),
        "close": [100.0] * len(ts),
        "volume": volumes,
    })
    event_ts = ts[24].isoformat()
    event = {
        "timestamp": event_ts,
        "reason": "directional_candle_required",
        "entry_ref": 100.0,
        "touch_mode": "zone",
        "bar": {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 200.0},
    }
    zone = {"zone_id": "Z_TOUCH", "top": 101.0, "btm": 99.0, "poi": 100.0, "origin_ts_ms": int(ts[0].timestamp() * 1000), "start": 10}
    out = research.build_observation_from_touch_event(
        event=event, symbol="TEST-USDT", zone=zone, direction="LONG", df_1h=_df_1h(), df_5m=df5,
        zone_visit_id="V1", scan_id="S1", decision_ts=event_ts, strategy_version="v1",
        code_commit_sha="abc", provider="binance", source="binance_spot",
    )
    assert out["entry_bar"]["timestamp"] == event_ts
    assert out["trigger"]["touch_mode"] == "zone"
    # The observation boundary is the closed event bar (+5m), so an artificial
    # zone start that lies after the available causal 1H prefix cannot acquire
    # a future-derived age.
    assert out["zone"]["age_bars"] == 0
    assert out["features"]["volume_ratio_5m20"] == pytest.approx(2.0)


def test_record_entry_decision_uses_requested_path(tmp_path: Path):
    path = tmp_path / "entry_decisions.jsonl"
    row = {"scan_id": "S1", "event_id": "E1", "stage": "EXECUTION_CLAIM", "reason": "claimed", "symbol": "TEST-USDT", "direction": "SHORT"}
    assert research.record_entry_decision(row, path=path) is True
    stored = json.loads(path.read_text(encoding="utf-8").strip())
    assert stored["decision_id"].startswith("DEC_")
    assert stored["schema_version"] == research.RESEARCH_SCHEMA_VERSION


def test_persist_market_bars_bootstrap_and_cursor(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(research, "DATA_DIR", tmp_path)
    monkeypatch.setattr(research, "MARKET_BARS_1H_PATH", tmp_path / "market_bars_1h.jsonl")
    monkeypatch.setattr(research, "MARKET_BARS_5M_PATH", tmp_path / "market_bars_5m.jsonl")
    monkeypatch.setattr(research, "RESEARCH_BAR_CURSORS_PATH", tmp_path / "research_bar_cursors.json")
    monkeypatch.setattr(research, "RESEARCH_MANIFEST_PATH", tmp_path / "research_manifest.json")
    monkeypatch.setattr(research, "RESEARCH_ERRORS_PATH", tmp_path / "research_persistence_errors.jsonl")
    rows = []
    for i in range(5):
        rows.append({"timestamp": f"2026-01-01T0{i}:00:00+00:00", "open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 10})
    n1 = research.persist_market_bars("TEST-USDT", "1h", rows, provider="binance", source="binance_spot", scan_id="S1")
    n2 = research.persist_market_bars("TEST-USDT", "1h", rows, provider="binance", source="binance_spot", scan_id="S2")
    assert n1 == 5
    assert n2 == 0
    assert len((tmp_path / "market_bars_1h.jsonl").read_text().splitlines()) == 5


def test_forward_outcome_uses_only_bars_after_observation():
    ts = pd.date_range("2026-01-01 00:00", periods=6, freq="5min", tz="UTC")
    closes = [100.0, 99.0, 98.0, 97.0, 96.0, 95.0]
    bars = pd.DataFrame({"timestamp": ts, "open": closes, "high": [x + 0.5 for x in closes], "low": [x - 0.5 for x in closes], "close": closes, "volume": [1.0] * 6})
    obs = {"observation_id": "OBS_X", "event_id": "E_X", "scan_id": "S_X", "event_type": "TOUCH_REJECTED", "symbol": "TEST-USDT", "direction": "SHORT", "observation_ts": ts[1].isoformat(), "reference_price": 99.0}
    outcome = calculate_forward_outcome(obs, bars)
    assert outcome is not None
    assert outcome["forward_return_5m_pct"] == pytest.approx(0.0)
    assert outcome["time_to_plus_3pct_min"] == pytest.approx(20.0, abs=1e-6)
    assert outcome["time_to_minus_3pct_min"] is None




def test_record_scan_symbol_uses_signal_pre_execution_context_when_market_context_deferred(tmp_path: Path, monkeypatch):
    for name in [
        "ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH",
        "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH",
    ]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    df = _df_1h()
    ts = "2026-01-03T00:05:00Z"
    zone = {"zone_id": "Z_CTX", "top": 105.0, "btm": 95.0, "poi": 100.0, "origin_ts_ms": int(df["timestamp"].iloc[0].timestamp() * 1000), "age_bars": 10}
    bar = {"timestamp": ts, "open": 101.0, "high": 105.0, "low": 99.0, "close": 104.0, "volume": 2000.0}
    signal = {
        "event_id": "E_CTX", "symbol": "TEST-USDT", "type": "LONG", "trigger_bar_time": ts,
        "decision_boundary_ts": "2026-01-03T00:10:00Z", "entry": 104.0, "sl": 93.6, "tp1": 107.12, "tp2": 110.24,
        "zone": zone, "zone_visit": {"visit_id": "V_CTX", "touch_count_before_trigger": 0}, "entry_bar": bar,
        "target": {"obstacle_price": 120.0}, "trigger": {"zone_trigger_mode": "zone"},
        "pre_execution_market_context": {"context_id": "MC_CTX", "persisted": True, "status": "ok", "capture_phase": "PRE_EXECUTION"},
    }
    out = research.record_scan_symbol(
        scan_id="S_CTX", symbol="TEST-USDT", strategy_version="v1", code_commit_sha="abc",
        provider="binance", source="binance_spot", bars_1h=df.to_dict("records"), bars_5m=[bar], df_1h=df,
        demand=[zone], supply=[], diagnostics={"touch_events": [], "rearm_events": [], "zones": {}},
        symbol_state={}, signals=[signal], decision_ts="2026-01-03T00:10:00Z",
        market_context=None, account_context=None,
    )
    assert out["observations"] == 1
    obs_rows = [json.loads(x) for x in (tmp_path / "zone_observations.jsonl").read_text().splitlines() if x.strip()]
    assert obs_rows[0]["market_context_id"] == "MC_CTX"
    assert obs_rows[0]["market_context_persisted"] is True
    assert obs_rows[0]["market_context_status"] == "PERSISTED"

def test_record_scan_symbol_writes_signal_and_rejected_observations(tmp_path: Path, monkeypatch):
    for name in [
        "ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH",
        "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH",
    ]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    df = _df_1h()
    zone = {"zone_id": "ZID_X", "top": 105.0, "btm": 95.0, "poi": 100.0, "origin_ts_ms": int(df["timestamp"].iloc[0].timestamp() * 1000), "age_bars": 10}
    bar = {"timestamp": "2026-01-02T00:00:00+00:00", "open": 101.0, "high": 105.0, "low": 99.0, "close": 104.0, "volume": 2000.0}
    signal = {
        "event_id": "ZONE_EVT", "symbol": "TEST-USDT", "type": "LONG", "trigger_bar_time": bar["timestamp"],
        "entry": 104.0, "sl": 93.6, "tp1": 107.12, "tp2": 110.24, "tp1_rr": 0.3, "tp2_rr": 0.6, "score": 70.0,
        "zone": zone, "zone_visit": {"visit_id": "VISIT_X", "touch_count_before_trigger": 0},
        "entry_bar": bar, "previous_bar": {}, "target": {"obstacle_price": 120.0}, "trigger": {"zone_trigger_mode": "zone"},
    }
    diagnostics = {
        "touch_events": [{"timestamp": bar["timestamp"], "zone_key": "DEMAND:ZID_X", "direction": "LONG", "midpoint": 100.0, "reason": "directional_candle_required", "visit_id": "VISIT_X", "bar": bar}],
        "rearm_events": [],
        "zones": {"DEMAND:ZID_X": {"direction": "LONG", "midpoint": 100.0, "closest_midpoint_bar": {**bar, "distance_pct": 0.5}}},
    }
    state = {"zones": {"DEMAND:ZID_X": {"visit_id": "VISIT_X"}}}
    result = research.record_scan_symbol(
        scan_id="SCAN_X", symbol="TEST-USDT", strategy_version="v1", code_commit_sha="abc",
        provider="binance", source="binance_spot", bars_1h=_df_1h().to_dict("records"), bars_5m=[bar],
        df_1h=df, demand=[zone], supply=[], diagnostics=diagnostics, symbol_state=state, signals=[signal],
    )
    assert result["observations"] >= 2
    rows = [json.loads(line) for line in (tmp_path / "zone_observations.jsonl").read_text().splitlines()]
    assert {r["event_type"] for r in rows} >= {"SIGNAL_CREATED", "TOUCH_REJECTED", "NEAREST_APPROACH"}
    assert all("features" in r for r in rows)


def test_cursor_updates_preserve_keys_for_multiple_symbols(tmp_path: Path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    for name in ["MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH", "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH"]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    def write(symbol: str):
        return research.persist_market_bars(symbol, "1h", [{"timestamp": "2026-01-01T00:00:00+00:00", "open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 10}], provider="binance", source="binance_spot", scan_id=symbol)
    with ThreadPoolExecutor(max_workers=4) as ex:
        counts = list(ex.map(write, ["A-USDT", "B-USDT", "C-USDT", "D-USDT"]))
    assert counts == [1, 1, 1, 1]
    cursors = json.loads((tmp_path / "research_bar_cursors.json").read_text())
    assert len(cursors) == 4


def test_persist_market_bars_normalizes_epoch_milliseconds_and_rejects_open_bar(tmp_path: Path, monkeypatch):
    for name in ["MARKET_BARS_1H_PATH", "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH"]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    now = pd.Timestamp.now(tz="UTC")
    closed_ms = int((now - pd.Timedelta(hours=2)).timestamp() * 1000)
    open_ms = int((now - pd.Timedelta(minutes=10)).timestamp() * 1000)
    rows = [
        {"timestamp": closed_ms, "open": 100, "high": 102, "low": 99, "close": 101, "volume": 10},
        {"timestamp": open_ms, "open": 100, "high": 102, "low": 99, "close": 101, "volume": 10},
    ]
    n = research.persist_market_bars("TEST-USDT", "1h", rows, provider="binance", source="binance_spot", scan_id="S1")
    assert n == 1
    stored = json.loads((tmp_path / "market_bars_1h.jsonl").read_text().strip())
    assert stored["timestamp"].startswith("2026-")
    assert stored["close_time"] > stored["timestamp"]


def test_shadow_volume_ratio_uses_prior_5m_bars_only():
    ts = pd.date_range("2026-01-01 00:00", periods=21, freq="5min", tz="UTC")
    vols = [100.0] * 20 + [200.0]
    df5 = pd.DataFrame({"timestamp": ts, "volume": vols, "open": [1]*21, "high": [2]*21, "low": [0.5]*21, "close": [1.5]*21})
    zone = {"zone_id": "Z", "top": 2.0, "btm": 1.0, "poi": 1.5, "origin_ts_ms": int(ts[0].timestamp()*1000)}
    bar = {"timestamp": ts[-1].isoformat(), "open": 1.5, "high": 1.6, "low": 1.4, "close": 1.55, "volume": 200.0}
    f = research.build_research_features(symbol="TEST-USDT", direction="LONG", zone=zone, bar=bar, df_5m=df5)
    assert f["volume_ratio_5m20"] == pytest.approx(2.0)


def test_1h_features_are_anchored_to_decision_time():
    ts = pd.date_range("2026-01-01 00:00", periods=220, freq="1h", tz="UTC")
    close = [100.0 + i for i in range(220)]
    df = pd.DataFrame({"timestamp": ts, "open": close, "high": [x+1 for x in close], "low": [x-1 for x in close], "close": close, "volume": [1000.0]*220})
    zone = {"zone_id": "Z", "top": 250.0, "btm": 240.0, "poi": 245.0, "origin_ts_ms": int(ts[0].timestamp()*1000)}
    bar = {"timestamp": ts[-1].isoformat(), "decision_ts": ts[210].isoformat(), "open": 200, "high": 201, "low": 199, "close": 200, "volume": 100}
    before = research.build_research_features(symbol="TEST-USDT", direction="LONG", zone=zone, bar=bar, df_1h=df)
    df2 = df.copy(); df2.loc[211:, "close"] = 100000.0
    after = research.build_research_features(symbol="TEST-USDT", direction="LONG", zone=zone, bar=bar, df_1h=df2)
    assert before["return_1h_pct"] == after["return_1h_pct"]
    assert before["ema200_distance_pct"] == after["ema200_distance_pct"]


def test_forward_uses_closed_bars_for_mfe_mae():
    from research_forward import calculate_forward_outcome
    obs_ts = pd.Timestamp("2026-01-01T00:05:01Z")
    rows = []
    for i in range(4):
        ts = pd.Timestamp("2026-01-01T00:05:00Z") + pd.Timedelta(minutes=5*i)
        rows.append({"timestamp": ts, "close_time": ts + pd.Timedelta(minutes=5), "open": 100, "high": 101 if i == 0 else 105 if i == 2 else 100, "low": 99, "close": 100, "volume": 1})
    bars = pd.DataFrame(rows)
    obs = {"observation_id":"O1","event_id":"E1","scan_id":"S1","event_type":"TOUCH_REJECTED","symbol":"TEST-USDT","direction":"LONG","observation_ts":obs_ts.isoformat(),"reference_price":100}
    out = calculate_forward_outcome(obs, bars)
    assert out is not None
    assert out["forward_mfe_15m_pct"] == pytest.approx(5.0)


def test_update_outcomes_is_idempotent_against_existing_outcome_and_duplicate_observation(tmp_path: Path, monkeypatch):
    import research_forward
    monkeypatch.setattr(research_forward.research, "ZONE_OBSERVATIONS_PATH", tmp_path / "zone_observations.jsonl")
    monkeypatch.setattr(research_forward.research, "MARKET_BARS_5M_PATH", tmp_path / "market_bars_5m.jsonl")
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOMES_PATH", tmp_path / "research_outcomes.jsonl")
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOME_STATE_PATH", tmp_path / "research_outcome_state.json")
    monkeypatch.setattr(research_forward.research, "RESEARCH_MANIFEST_PATH", tmp_path / "research_manifest.json")
    obs = {
        "observation_id": "OBS_IDEMPOTENT", "event_id": "E1", "scan_id": "S1",
        "event_type": "SIGNAL_CREATED", "symbol": "TEST-USDT", "provider": "binance",
        "direction": "LONG", "observation_ts": "2026-01-01T00:00:00Z", "reference_price": 100.0,
    }
    (tmp_path / "zone_observations.jsonl").write_text(json.dumps(obs) + "\n" + json.dumps(obs) + "\n", encoding="utf-8")
    bars = []
    base = pd.Timestamp("2026-01-01T00:05:00Z")
    for i in range(865):
        ts = base + pd.Timedelta(minutes=5 * i)
        bars.append({"symbol": "TEST-USDT", "provider": "binance", "timestamp": ts.isoformat(), "close_time": (ts + pd.Timedelta(minutes=5)).isoformat(), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0})
    (tmp_path / "market_bars_5m.jsonl").write_text("\n".join(json.dumps(x) for x in bars) + "\n", encoding="utf-8")
    n1, total1 = research_forward.update_outcomes(write=True)
    n2, total2 = research_forward.update_outcomes(write=True)
    assert n1 == 1 and total1 == 1
    assert n2 == 0 and total2 == 1
    stored = json.loads((tmp_path / "research_outcomes.jsonl").read_text().splitlines()[0])
    assert stored["forward_path_complete_72h"] is True
    assert stored["forward_return_2880m_pct"] is not None
    assert stored["forward_return_4320m_pct"] is not None
    assert len((tmp_path / "research_outcomes.jsonl").read_text().splitlines()) == 1



def test_forward_72h_completion_gate_and_horizons():
    import research_forward
    obs_ts = pd.Timestamp("2026-01-01T00:00:00Z")
    observation = {"observation_id": "OBS_72H", "symbol": "TEST-USDT", "direction": "LONG", "event_type": "SIGNAL_CREATED", "observation_ts": obs_ts.isoformat(), "reference_price": 100.0}
    times = pd.date_range(obs_ts + pd.Timedelta(minutes=5), periods=865, freq="5min")
    bars = pd.DataFrame({"timestamp": times, "close_time": times + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1.0})
    index = research_forward._BarIndex(bars)
    partial_index = research_forward._BarIndex(bars.iloc[:289])
    assert research_forward._calculate_forward_outcome_indexed(observation, partial_index, require_complete_72h=True) is None
    final = research_forward._calculate_forward_outcome_indexed(observation, index, require_complete_72h=True)
    assert final is not None
    assert final["forward_path_complete_24h"] is True
    assert final["forward_path_complete_72h"] is True
    assert final["forward_return_2880m_pct"] is not None
    assert final["forward_return_4320m_pct"] is not None


def test_expected_path_grid_handles_binance_59_999_close_boundary():
    import research_forward
    target = pd.Timestamp("2026-01-01T00:59:59.999Z")
    first, last, count = research_forward._expected_path_grid(int(pd.Timestamp("2026-01-01T00:05:00Z").value), int(target.value), None)
    assert pd.Timestamp(last, unit="ns", tz="UTC") == pd.Timestamp("2026-01-01T00:55:00Z")
    assert count == 10

def test_forward_excludes_partial_bar_opened_before_observation():
    obs_ts = pd.Timestamp("2026-01-01T00:04:00Z")
    rows = [
        {"timestamp": pd.Timestamp("2026-01-01T00:00:00Z"), "close_time": pd.Timestamp("2026-01-01T00:05:00Z"), "open": 100, "high": 999, "low": 1, "close": 100, "volume": 1},
        {"timestamp": pd.Timestamp("2026-01-01T00:05:00Z"), "close_time": pd.Timestamp("2026-01-01T00:10:00Z"), "open": 100, "high": 101, "low": 99, "close": 100, "volume": 1},
    ]
    bars = pd.DataFrame(rows)
    obs = {"observation_id":"O_LEAK", "symbol":"TEST-USDT", "direction":"LONG", "event_type":"SIGNAL_CREATED", "observation_ts":obs_ts.isoformat(), "reference_price":100.0}
    out = calculate_forward_outcome(obs, bars)
    assert out is not None
    assert out["forward_mfe_15m_pct"] is None  # incomplete 15m horizon, but 999 must never be used
    assert out["bars_available_after_observation"] == 1


def test_observation_id_canonicalizes_epoch_and_iso_timestamp():
    iso = research.observation_id("SIGNAL_CREATED", "TEST-USDT", "LONG", "Z", "2026-01-01T00:05:00Z", visit_id="V")
    epoch = research.observation_id("SIGNAL_CREATED", "TEST-USDT", "LONG", "Z", int(pd.Timestamp("2026-01-01T00:05:00Z").timestamp() * 1000), visit_id="V")
    assert iso == epoch


def test_persist_market_bars_normalizes_epoch_ms_5m(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(research, "MARKET_BARS_5M_PATH", tmp_path / "market_bars_5m.jsonl")
    monkeypatch.setattr(research, "RESEARCH_BAR_CURSORS_PATH", tmp_path / "research_bar_cursors.json")
    monkeypatch.setattr(research, "RESEARCH_MANIFEST_PATH", tmp_path / "research_manifest.json")
    monkeypatch.setattr(research, "RESEARCH_ERRORS_PATH", tmp_path / "research_persistence_errors.jsonl")
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    raw5 = []
    for i in range(25):
        ts = base + pd.Timedelta(minutes=5*i)
        raw5.append({"timestamp": int(ts.timestamp()*1000), "open": 100, "high": 101, "low": 99, "close": 100.5, "volume": 10, "close_time": int((ts + pd.Timedelta(minutes=5)).timestamp()*1000)})
    result = research.persist_market_bars(raw5[0]["symbol"] if "symbol" in raw5[0] else "TEST-USDT", "5m", raw5, provider="binance", source="binance_spot", scan_id="S_EPOCH", code_commit_sha="abc")
    assert result == 24
    rows = [json.loads(x) for x in (tmp_path / "market_bars_5m.jsonl").read_text().splitlines()]
    assert rows
    assert rows[0]["timestamp"].startswith("2026-")
    assert all(not str(r["timestamp"]).startswith("1970-") for r in rows)


def test_forward_loader_separates_multiple_providers(tmp_path: Path, monkeypatch):
    import research_forward
    # This focused unit test must not ingest the immutable production recovery
    # seed bundled under the repository root; that seed has hundreds of
    # thousands of bars and would turn this tiny fixture into an integration test.
    monkeypatch.setattr(research_forward, "PROJECT_ROOT", tmp_path / "empty_repo")
    monkeypatch.setattr(research_forward.research, "MARKET_BARS_5M_PATH", tmp_path / "market_bars_5m.jsonl")
    ts0 = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = []
    for provider, delta in (("binance", 1.0), ("bingx", -1.0)):
        for i in range(3):
            ts = ts0 + pd.Timedelta(minutes=5 * i)
            close = 100.0 + delta * i
            rows.append({"symbol": "TEST-USDT", "provider": provider, "timestamp": ts.isoformat(), "close_time": (ts + pd.Timedelta(minutes=5)).isoformat(), "open": 100.0, "high": max(100.0, close), "low": min(100.0, close), "close": close, "volume": 1.0})
    (tmp_path / "market_bars_5m.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = research_forward._load_bars()
    assert "TEST-USDT|binance" in loaded
    assert "TEST-USDT|bingx" in loaded
    assert loaded["TEST-USDT|binance"]["close"].iloc[-1] == pytest.approx(102.0)
    assert loaded["TEST-USDT|bingx"]["close"].iloc[-1] == pytest.approx(98.0)


def test_forward_outcome_marks_incomplete_5m_path_as_censored():
    obs_ts = pd.Timestamp("2026-01-01T00:00:01Z")
    rows = []
    # Deliberately omit the 00:10 close, creating a 10-minute gap.
    for ts in [pd.Timestamp("2026-01-01T00:05:00Z"), pd.Timestamp("2026-01-01T00:15:00Z"), pd.Timestamp("2026-01-01T00:20:00Z")]:
        rows.append({"timestamp": ts, "close_time": ts, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0})
    bars = pd.DataFrame(rows)
    obs = {"observation_id": "O_GAP", "symbol": "TEST-USDT", "direction": "LONG", "event_type": "SIGNAL_CREATED", "observation_ts": obs_ts.isoformat(), "reference_price": 100.0}
    out = calculate_forward_outcome(obs, bars)
    assert out is not None
    assert out["forward_gap_count_15m"] == 1
    assert out["censored_path_15m"] is True
    assert out["forward_mfe_15m_pct"] is None
    assert out["forward_mae_15m_pct"] is None
    assert out["forward_path_complete_24h"] is False


def test_forward_outcome_does_not_mark_empty_24h_window_complete_when_later_bars_exist():
    import research_forward

    obs_ts = pd.Timestamp("2026-01-01T00:00:00Z")
    later_times = pd.date_range("2026-01-02T01:00:00Z", periods=2, freq="5min")
    bars = pd.DataFrame({
        "timestamp": later_times,
        "close_time": later_times + pd.Timedelta(minutes=5),
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
    })
    observation = {
        "observation_id": "O_EMPTY_24H", "event_id": "E_EMPTY_24H",
        "symbol": "TEST-USDT", "direction": "LONG", "event_type": "SIGNAL_CREATED",
        "observation_ts": obs_ts.isoformat(), "reference_price": 100.0,
    }

    outcome = research_forward.calculate_forward_outcome(observation, bars)
    assert outcome is not None
    assert outcome["forward_return_1440m_pct"] is None
    assert outcome["forward_gap_count_24h"] > 0
    assert outcome["forward_path_complete_24h"] is False
    assert research_forward._calculate_forward_outcome_indexed(
        observation, research_forward._BarIndex(bars), require_complete_24h=True,
    ) is None


def test_batch_forward_maturity_gate_skips_counterfactual_only_for_incomplete_paths(monkeypatch):
    import research_forward

    calls = []
    monkeypatch.setattr(
        research_forward.shadow,
        "calculate_counterfactual_outcomes",
        lambda observation, bars, **kwargs: calls.append(observation["observation_id"]) or {"status": "ok"},
    )
    observation = {
        "observation_id": "O_MATURITY", "symbol": "TEST-USDT", "direction": "LONG",
        "event_type": "SIGNAL_CREATED", "observation_ts": "2026-01-01T00:00:00Z",
        "reference_price": 100.0,
    }
    short_times = pd.date_range("2026-01-01T00:05:00Z", periods=3, freq="5min")
    short_bars = pd.DataFrame({
        "timestamp": short_times, "close_time": short_times + pd.Timedelta(minutes=5),
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
    })
    index = research_forward._BarIndex(short_bars)

    # The public function keeps returning its partial/censored research result.
    partial = research_forward._calculate_forward_outcome_indexed(observation, index)
    assert partial is not None
    assert partial["forward_path_complete_24h"] is False
    assert calls == ["O_MATURITY"]

    # The production batch caller discards this row as pending, so it skips the
    # expensive counterfactual calculation without changing persisted outcomes.
    assert research_forward._calculate_forward_outcome_indexed(
        observation, index, require_complete_24h=True,
    ) is None
    assert calls == ["O_MATURITY"]

    full_times = pd.date_range("2026-01-01T00:05:00Z", periods=289, freq="5min")
    full_bars = pd.DataFrame({
        "timestamp": full_times, "close_time": full_times + pd.Timedelta(minutes=5),
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
    })
    full_index = research_forward._BarIndex(full_bars)
    ordinary = research_forward._calculate_forward_outcome_indexed(observation, full_index)
    strict = research_forward._calculate_forward_outcome_indexed(
        observation, full_index, require_complete_24h=True,
    )
    assert ordinary == strict


def test_touch_event_structural_distance_is_converted_to_R(monkeypatch):
    zone = {"zone_id": "ZID_STRUCT", "top": 105.0, "btm": 95.0, "poi": 100.0, "origin_ts_ms": 1767225600000}
    event = {
        "timestamp": "2026-01-02T00:00:00Z", "reason": "directional_candle_required",
        "entry_ref": 100.0, "structural_distance": 15.0,
        "bar": {"timestamp": "2026-01-02T00:00:00Z", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000.0},
        "previous_bar": {},
    }
    out = research.build_observation_from_touch_event(
        event=event, symbol="TEST-USDT", zone=zone, direction="LONG", df_1h=_df_1h(),
        zone_visit_id="V1", scan_id="S1", decision_ts="2026-01-02T00:05:00Z",
        strategy_version="v1", code_commit_sha="abc", provider="binance", source="binance_spot",
    )
    assert out["features"]["shadow_structure_ge_1_5R"] is True
    assert out["features"]["structure_room_R"] == pytest.approx(1.5)


def test_forward_return_5m_uses_next_completed_close_for_non_aligned_observation():
    obs_ts = pd.Timestamp("2026-01-01T00:05:01Z")
    rows = []
    for ts, close in [
        (pd.Timestamp("2026-01-01T00:05:00Z"), 99.0),
        (pd.Timestamp("2026-01-01T00:10:00Z"), 97.0),
    ]:
        rows.append({"timestamp": ts, "close_time": ts + pd.Timedelta(minutes=5), "open": 99.0, "high": 100.0, "low": 96.0, "close": close, "volume": 1.0})
    out = calculate_forward_outcome(
        {"observation_id": "O_RET", "symbol": "TEST-USDT", "direction": "LONG", "event_type": "SIGNAL_CREATED", "observation_ts": obs_ts.isoformat(), "reference_price": 99.0},
        pd.DataFrame(rows),
    )
    assert out is not None
    assert out["forward_return_5m_pct"] == pytest.approx((99.0 / 99.0 - 1.0) * 100.0)
    assert out["forward_return_5m_sample_ts"].startswith("2026-01-01T00:10:00")


def test_threshold_order_same_bar_is_ambiguous():
    obs_ts = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = []
    for i in range(5):
        ts = obs_ts + pd.Timedelta(minutes=5 * (i + 1))
        rows.append({"timestamp": ts, "close_time": ts + pd.Timedelta(minutes=5), "open": 100.0, "high": 105.5 if i == 0 else 100.0, "low": 89.5 if i == 0 else 100.0, "close": 100.0, "volume": 1.0})
    out = calculate_forward_outcome(
        {"observation_id": "O_SAME", "symbol": "TEST-USDT", "direction": "LONG", "event_type": "SIGNAL_CREATED", "observation_ts": obs_ts.isoformat(), "reference_price": 100.0},
        pd.DataFrame(rows),
    )
    assert out is not None
    # +5% and -10% happen within the same candle; 5m bars cannot order them.
    assert out["plus_5_before_minus_10"] is None
    assert out["minus_10_before_plus_5"] is None
    assert out["threshold_order_ambiguous_same_bar"] is True


def test_analytics_writes_nonfinite_as_json_null(tmp_path: Path, monkeypatch):
    from event_engine import analytics
    monkeypatch.setattr(analytics, "DATA_DIR", tmp_path)
    path = tmp_path / "test.jsonl"
    analytics._append_jsonl(path, {"nan": float("nan"), "inf": float("inf")})
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row == {"nan": None, "inf": None}


def test_market_context_parser_collects_microstructure_without_private_credentials(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    responses = {
        "premiumIndex": {"code": 0, "data": {"symbol": "TEST-USDT", "markPrice": "101", "indexPrice": "100", "lastFundingRate": "0.001", "nextFundingTime": 1767225600000, "time": 1767225500000}},
        "openInterest": {"code": 0, "data": {"symbol": "TEST-USDT", "openInterest": "12345", "time": 1767225500000}},
        "depth": {"code": 0, "data": {"bids": [["100", "5"], ["99.9", "4"]], "asks": [["101", "3"], ["101.1", "2"]], "T": 1767225500000}},
        "trades": {"code": 0, "data": [
            {"id": 1, "price": "100.5", "qty": "2", "quoteQty": "201", "time": 1767225499000, "buyerMaker": False},
            {"id": 2, "price": "100.4", "qty": "1", "quoteQty": "100.4", "time": 1767225498000, "buyerMaker": True},
        ]},
    }
    monkeypatch.setattr(bingx, "_research_public_get", lambda endpoint_key, path, params, timeout_sec=3.0: responses[endpoint_key])
    snap = bingx.fetch_research_market_context("TEST-USDT", depth_limit=20, trades_limit=100)
    assert snap["status"] == "ok"
    assert snap["funding_rate"] == pytest.approx(0.001)
    assert snap["open_interest"] == pytest.approx(12345.0)
    assert snap["order_book"]["best_bid"] == pytest.approx(100.0)
    assert snap["order_book"]["best_ask"] == pytest.approx(101.0)
    assert snap["order_book"]["book_imbalance_5"] is not None
    assert snap["recent_trades"]["aggressor_delta_quote"] == pytest.approx(100.6)
    assert snap["recent_trades"]["buy_aggressor_ratio"] == pytest.approx(201.0 / 301.4)


def test_market_context_and_extra_kline_flow_fields_are_persisted(tmp_path: Path, monkeypatch):
    names = [
        "ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH",
        "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH", "MARKET_CONTEXT_PATH",
    ]
    for name in names:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    df = _df_1h()
    ts = pd.Timestamp("2026-01-02T00:00:00Z")
    bar = {
        "timestamp": ts, "open": 101.0, "high": 105.0, "low": 99.0, "close": 104.0, "volume": 2000.0,
        "quote_volume": 210000.0, "taker_buy_base": 1200.0, "taker_buy_quote": 126000.0,
        "taker_flow_valid": True, "bar_delta_usdt": 42000.0, "trade_count": 123,
    }
    zone = {"zone_id": "ZID_CTX", "top": 105.0, "btm": 95.0, "poi": 100.0, "origin_ts_ms": int(df["timestamp"].iloc[0].timestamp()*1000), "age_bars": 10}
    signal = {"event_id": "E_CTX", "symbol": "TEST-USDT", "type": "LONG", "trigger_bar_time": ts.isoformat(), "entry": 104.0, "sl": 93.6, "tp1": 107.12, "tp2": 110.24, "tp1_rr": 0.3, "tp2_rr": 0.6, "score": 80.0, "zone": zone, "zone_visit": {"visit_id": "V_CTX", "touch_count_before_trigger": 0}, "entry_bar": {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k,v in bar.items() if k in {"timestamp","open","high","low","close","volume"}}, "previous_bar": {}, "target": {"obstacle_price": 120.0}, "trigger": {"zone_trigger_mode": "zone"}}
    result = research.record_scan_symbol(
        scan_id="SCAN_CTX", symbol="TEST-USDT", strategy_version="v1", code_commit_sha="abc", provider="binance", source="binance_spot",
        bars_1h=df.to_dict("records"), bars_5m=[bar], df_1h=df, demand=[zone], supply=[], diagnostics={"touch_events": [], "rearm_events": [], "zones": {}},
        symbol_state={}, signals=[signal], decision_ts="2026-01-02T00:10:00Z",
        market_context={"context_id": "MC_CTX", "funding_rate": 0.001, "open_interest": 12345.0, "order_book": {"best_bid":100.0,"best_ask":101.0,"spread_pct":1.0,"book_imbalance_5":0.2}, "recent_trades": {"valid_trade_count":2,"aggressor_delta_quote":100.0}},
    )
    assert result["market_context"] == 1
    context_rows = [json.loads(x) for x in (tmp_path / "market_context.jsonl").read_text().splitlines()]
    assert context_rows[0]["context_id"] == "MC_CTX"
    market_rows = [json.loads(x) for x in (tmp_path / "market_bars_5m.jsonl").read_text().splitlines()]
    assert market_rows[0]["bar_delta_usdt"] == pytest.approx(42000.0)
    assert market_rows[0]["taker_buy_quote"] == pytest.approx(126000.0)
    obs_rows = [json.loads(x) for x in (tmp_path / "zone_observations.jsonl").read_text().splitlines()]
    sig_row = next(x for x in obs_rows if x["event_type"] == "SIGNAL_CREATED")
    assert sig_row["market_context_id"] == "MC_CTX"
    assert sig_row["features"]["funding_rate"] == pytest.approx(0.001)
    assert sig_row["features"]["book_imbalance_5"] == pytest.approx(0.2)


def test_shadow_context_features_include_session_sweep_fvg_vwap_and_btc():
    ts = pd.date_range("2026-01-01 13:00", periods=30, freq="5min", tz="UTC")
    rows = []
    for i, t in enumerate(ts):
        base = 100.0
        high = base + 1.0
        low = base - 1.0
        close = 100.0
        if i == 28:
            high = 106.0; low = 99.0; close = 103.0
        if i == 29:
            high = 103.0; low = 101.5; close = 102.8
        rows.append({"timestamp": t, "close_time": t + pd.Timedelta(minutes=5), "open": 100.0, "high": high, "low": low, "close": close, "volume": 100.0 + i, "bar_delta_usdt": 10.0})
    x5 = pd.DataFrame(rows)
    btc = x5.assign(close=x5["close"] * 1.01)
    zone = {"zone_id":"Z", "top":104.0, "btm":96.0, "poi":100.0, "origin_ts_ms":int(ts[0].timestamp()*1000), "age_bars":29, "start":0}
    bar = rows[-1]
    features = research.build_research_features(symbol="TEST-USDT", direction="SHORT", zone=zone, bar=bar, df_5m=x5, df_1h=_df_1h(), decision_ts=(ts[-1] + pd.Timedelta(minutes=5)).isoformat(), market_context={}, btc_df_5m=btc, btc_df_1h=_df_1h())
    assert features["session_utc"] == "LONDON_NY_OVERLAP"
    assert features["session_vwap_approx"] is not None
    assert features["session_cvd_proxy_quote"] is not None
    assert features["5m_atr14"] is not None
    assert "liquidity_sweep_bearish_20" in features
    assert "fvg_bullish_5m" in features
    assert features["btc_return_1h_pct"] is not None or features["btc_return_5m_pct"] is not None


def test_recent_trade_boolean_parser_handles_string_flags(monkeypatch):
    from event_engine import bingx
    assert bingx._research_trade_metrics([
        {"price": "100", "qty": "1", "quoteQty": "100", "time": 1000, "buyerMaker": "false"},
        {"price": "100", "qty": "1", "quoteQty": "100", "time": 2000, "buyerMaker": "true"},
    ])[
        "aggressor_delta_quote"
    ] == pytest.approx(0.0)


def test_recent_trade_missing_buyer_maker_is_unknown_not_buy():
    from event_engine import bingx

    metrics = bingx._research_trade_metrics([
        {"price": "100", "qty": "1", "quoteQty": "100", "time": 1000},
        {"price": "101", "qty": "1", "quoteQty": "101", "time": 2000, "buyerMaker": "true"},
    ])
    assert metrics["aggressor_validity"] == "partial"
    assert metrics["buyer_maker_field_coverage"] == pytest.approx(0.5)
    assert metrics["buy_aggressor_ratio"] == pytest.approx(0.0)


def test_binance_kline_parser_preserves_taker_flow(monkeypatch):
    from event_engine import binance
    row = [
        1767225600000, "100", "102", "99", "101", "10",
        1767225659999, "1010", 25, "6", "606", "0",
    ]
    monkeypatch.setattr(binance, "_get", lambda *args, **kwargs: [row])
    rows = binance.fetch_klines("BTCUSDT", interval="5m", limit=1)
    assert rows[0]["taker_buy_base"] == pytest.approx(6.0)
    assert rows[0]["taker_buy_quote"] == pytest.approx(606.0)
    assert rows[0]["bar_delta_usdt"] == pytest.approx(202.0)
    assert rows[0]["taker_flow_valid"] is True


def test_invalid_origin_timestamp_does_not_create_huge_zone_age():
    ts = pd.date_range("2026-01-01 00:00", periods=40, freq="5min", tz="UTC")
    df5 = pd.DataFrame({"timestamp": ts, "close_time": ts + pd.Timedelta(minutes=5), "open": [100.0] * 40, "high": [101.0] * 40, "low": [99.0] * 40, "close": [100.0] * 40, "volume": [100.0] * 40})
    zone = {"zone_id": "Z", "top": 101.0, "btm": 99.0, "poi": 100.0, "origin_ts_ms": -1, "start": 0}
    f = research.build_research_features(symbol="TEST-USDT", direction="LONG", zone=zone, bar={"timestamp": ts[-1].isoformat(), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 100.0}, df_5m=df5, decision_ts=(ts[-1] + pd.Timedelta(minutes=5)).isoformat())
    assert f.get("zone_age_hours") is None


def test_approach_features_use_only_bars_before_trigger():
    ts = pd.date_range("2026-01-01 00:00", periods=40, freq="5min", tz="UTC")
    closes = [100 + i * 0.1 for i in range(40)]
    rows = []
    for i, t in enumerate(ts):
        rows.append({"timestamp": t, "close_time": t + pd.Timedelta(minutes=5), "open": closes[i], "high": closes[i] + 0.5, "low": closes[i] - 0.5, "close": closes[i], "volume": 100.0})
    df5 = pd.DataFrame(rows)
    zone = {"zone_id": "Z", "top": 105.0, "btm": 95.0, "poi": 100.0, "origin_ts_ms": int(ts[0].timestamp() * 1000), "age_bars": 39, "start": 0}
    trigger = rows[-1].copy()
    trigger["close"] = 103.9
    altered = df5.copy()
    altered.loc[altered.index[-1], "close"] = 9999.0
    f1 = research.build_research_features(symbol="TEST-USDT", direction="LONG", zone=zone, bar=trigger, df_5m=df5, decision_ts=(ts[-1] + pd.Timedelta(minutes=5)).isoformat())
    f2 = research.build_research_features(symbol="TEST-USDT", direction="LONG", zone=zone, bar=trigger, df_5m=altered, decision_ts=(ts[-1] + pd.Timedelta(minutes=5)).isoformat())
    assert f1["approach_return_15m_pct"] == pytest.approx(f2["approach_return_15m_pct"])
    assert f1["approach_directional_streak"] == f2["approach_directional_streak"]


def test_4h_features_use_complete_four_hour_buckets_only():
    ts = pd.date_range("2026-01-01", periods=14, freq="1h", tz="UTC")
    close = [100 + i for i in range(len(ts))]
    df = pd.DataFrame({"timestamp": ts, "open": close, "high": [x + 1 for x in close], "low": [x - 1 for x in close], "close": close, "volume": [1.0] * len(ts), "close_time": ts + pd.Timedelta(hours=1)})
    f = research.build_research_features(
        symbol="TEST-USDT", direction="LONG",
        zone={"zone_id":"Z", "top":110, "btm":90, "poi":100, "origin_ts_ms":int(ts[0].timestamp()*1000), "start":0},
        bar={"timestamp": ts[-1].isoformat(), "open": 113, "high":114, "low":112, "close":113, "volume":1},
        df_1h=df, decision_ts="2026-01-01T13:01:00Z",
    )
    # 12:00-13:00 is inside an incomplete 12:00-16:00 4H bucket and must not become a 4H candle.
    assert f["htf4h_return_4h_pct"] is not None


def test_market_context_tracks_latency_and_endpoint_status(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    responses = {
        "premiumIndex": {"code": 0, "data": {"symbol": "TEST-USDT", "markPrice": "101", "indexPrice": "100", "lastFundingRate": "0.001", "nextFundingTime": 1767225600000, "time": 1767225500000}},
        "openInterest": {"code": 0, "data": {"symbol": "TEST-USDT", "openInterest": "12345", "time": 1767225500000}},
        "depth": {"code": 0, "data": {"bids": [["100", "5"]], "asks": [["101", "3"]], "T": 1767225500000}},
        "trades": {"code": 0, "data": [{"price": "100.5", "qty": "2", "quoteQty": "201", "time": 1767225499000, "buyerMaker": "false"}]},
    }
    monkeypatch.setattr(bingx, "_research_public_get", lambda endpoint_key, path, params, timeout_sec=3.0: responses[endpoint_key])
    snap = bingx.fetch_research_market_context("TEST-USDT")
    assert set(snap["endpoint_status"]) == {"premiumIndex", "openInterest", "depth", "trades"}
    assert all(v >= 0 for v in snap["endpoint_latency_ms"].values())
    assert snap["collection_latency_ms"] >= 0
    assert snap["mark_index_basis_pct"] == pytest.approx(1.0)


def test_market_context_depth_adds_quote_imbalance_and_microprice(monkeypatch):
    from event_engine import bingx
    data = {"bids": [[100, 5], [99, 1]], "asks": [[101, 2], [102, 1]], "T": 123}
    out = bingx._research_depth_metrics(data, mid_price=100.5)
    assert out["book_quote_imbalance_5"] is not None
    assert out["microprice"] is not None
    assert out["bid_quote_5"] > 0 and out["ask_quote_5"] > 0


def test_build_features_has_extended_returns_and_approach_features():
    ts = pd.date_range("2026-01-01", periods=310, freq="5min", tz="UTC")
    close = [100.0 + i * 0.05 for i in range(len(ts))]
    df5 = pd.DataFrame({"timestamp": ts, "close_time": ts + pd.Timedelta(minutes=5), "open": close, "high": [x+1 for x in close], "low": [x-1 for x in close], "close": close, "volume": [100.0+i for i in range(len(ts))]})
    zone = {"zone_id":"Z", "top":115, "btm":95, "poi":105, "origin_ts_ms":int(ts[0].timestamp()*1000), "start":0}
    f = research.build_research_features(symbol="TEST-USDT", direction="LONG", zone=zone, bar={"timestamp":ts[-1].isoformat(), "open":115, "high":116, "low":114, "close":115, "volume":400}, df_5m=df5, decision_ts=(ts[-1]+pd.Timedelta(minutes=5)).isoformat())
    assert f["5m_return_3h_pct"] is not None
    assert f["5m_return_12h_pct"] is not None
    assert f["approach_return_15m_pct"] is not None
    assert f["approach_directional_streak"] > 0
    assert f["market_regime"] in {"TREND_UP", "TREND_DOWN", "RANGE_NEAR_EMAS", "TRANSITION", None}


def test_market_context_persistence_failure_is_explicit(tmp_path: Path, monkeypatch):
    names = ["ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH", "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH", "MARKET_CONTEXT_PATH"]
    for name in names:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    monkeypatch.setattr(research, "record_market_context", lambda row: False)
    df = _df_1h()
    zone = {"zone_id":"Z", "top":105.0, "btm":95.0, "poi":100.0, "origin_ts_ms":int(df["timestamp"].iloc[0].timestamp()*1000), "age_bars":1}
    out = research.record_scan_symbol(
        scan_id="S_FAILCTX", symbol="TEST-USDT", strategy_version="v1", code_commit_sha="abc", provider="binance", source="binance_spot",
        bars_1h=df.to_dict("records"), bars_5m=[], df_1h=df, demand=[zone], supply=[], diagnostics={"touch_events": [], "rearm_events": [], "zones": {}},
        symbol_state={}, signals=[], decision_ts="2026-01-02T00:00:00Z", market_context={"context_id":"MC_FAIL"},
    )
    assert out["market_context"] == 0


def test_fetch_research_account_snapshot_collects_read_only_fields_without_logging_secrets(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "get_credentials", lambda: ("TEST_PUBLIC_KEY", "TEST_SECRET_SENTINEL"))
    calls = []

    def fake_request(method, path, params=None, signed=True, **kwargs):
        calls.append((method, path, params, signed))
        if path == bingx.BALANCE_PATH:
            return {
                "code": 0,
                "data": [{
                    "asset": "USDT",
                    "balance": "123.4",
                    "equity": "120.1",
                    "unrealizedProfit": "-1.2",
                    "realisedProfit": "4.5",
                    "availableMargin": "110.0",
                    "usedMargin": "10.1",
                    "freezedMargin": "0.5",
                }],
            }
        if path == bingx.ALL_FILL_ORDERS_PATH:
            return {"code": 0, "data": [{"tradeId": "T1", "orderId": "O1", "symbol": "BTC-USDT", "side": "SELL", "positionSide": "SHORT", "price": "100", "qty": "0.1", "realizedPnl": "1.5", "fee": "-0.02", "time": 1767225500000}]}
        if path == bingx.INCOME_PATH:
            return {"code": 0, "data": [
                {"symbol": "BTC-USDT", "incomeType": "FUNDING_FEE", "income": "-0.03", "asset": "USDT", "info": "Funding Fee", "time": 1767225501000, "tranId": "I1", "tradeId": "T1"},
                {"symbol": "BTC-USDT", "incomeType": "TRADING_FEE", "income": "-0.02", "asset": "USDT", "info": "Trading Fee", "time": 1767225502000, "tranId": "I2", "tradeId": "T1"},
            ]}
        if path == bingx.FORCE_ORDERS_PATH:
            return {"code": 0, "data": [{"symbol": "BTC-USDT", "side": "BUY", "positionSide": "SHORT", "autoCloseType": "LIQUIDATION", "orderId": "O_FORCE", "time": 1767225505000, "price": "95", "origQty": "0.1", "avgPrice": "95"}]}
        if path == bingx.POSITION_PATH:
            return {"code": 0, "data": []}
        if path == bingx.COMMISSION_RATE_PATH:
            return {"code": 0, "data": {"commission": {"takerCommissionRate": "0.0005", "makerCommissionRate": "0.0002"}}}
        raise AssertionError(path)

    monkeypatch.setattr(bingx, "_request", fake_request)
    snap = bingx.fetch_research_account_snapshot()
    assert snap["status"] == "ok"
    assert snap["asset"] == "USDT"
    assert snap["equity"] == pytest.approx(120.1)
    assert snap["available_margin"] == pytest.approx(110.0)
    assert snap["open_positions_count"] == 0
    assert snap["recent_fill_count"] == 1
    assert snap["recent_fill_fee_total"] == pytest.approx(-0.02)
    assert snap["recent_fill_realized_pnl_total"] == pytest.approx(1.5)
    assert snap["recent_income_count"] == 2
    assert snap["recent_income_totals"]["FUNDING_FEE"] == pytest.approx(-0.03)
    assert snap["recent_income_totals"]["TRADING_FEE"] == pytest.approx(-0.02)
    assert snap["recent_liquidation_count"] == 1
    assert snap["recent_adl_count"] == 0
    assert snap["taker_commission_rate"] == pytest.approx(0.0005)
    assert snap["maker_commission_rate"] == pytest.approx(0.0002)
    assert all(call[3] is True for call in calls)
    all_fill_call = next(call for call in calls if call[1] == bingx.ALL_FILL_ORDERS_PATH)
    force_call = next(call for call in calls if call[1] == bingx.FORCE_ORDERS_PATH)
    assert "currency" not in all_fill_call[2]
    assert "currency" not in force_call[2]
    income_call = next(call for call in calls if call[1] == bingx.INCOME_PATH)
    assert income_call[2]["endTime"] - income_call[2]["startTime"] < bingx.INCOME_BACKFILL_CHUNK_MS
    rendered = json.dumps(snap, ensure_ascii=False)
    assert "TEST_SECRET_SENTINEL" not in rendered


def test_fetch_research_account_snapshot_falls_back_to_realized_pnl_income(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "get_credentials", lambda: ("TEST_PUBLIC_KEY", "TEST_SECRET"))
    monkeypatch.setattr(bingx.time, "sleep", lambda *_args, **_kwargs: None)

    def fake_request(method, path, params=None, signed=True, **kwargs):
        if path == bingx.BALANCE_PATH:
            return {"code": 0, "data": [{"asset": "USDT", "balance": "100", "equity": "100", "realisedProfit": "0", "availableMargin": "90", "usedMargin": "10", "freezedMargin": "0"}]}
        if path == bingx.ALL_FILL_ORDERS_PATH:
            return {"code": 109500, "msg": "fills unavailable"}
        if path == bingx.INCOME_PATH:
            return {"code": 0, "data": [
                {"symbol": "PUMP-USDT", "incomeType": "REALIZED_PNL", "income": "3.25", "asset": "USDT", "time": 1767225502000, "tranId": "I1", "tradeId": "T1"},
                {"symbol": "PUMP-USDT", "incomeType": "TRADING_FEE", "income": "-0.02", "asset": "USDT", "time": 1767225503000, "tranId": "I2", "tradeId": "T1"},
            ]}
        if path == bingx.FORCE_ORDERS_PATH:
            return {"code": 0, "data": []}
        if path == bingx.POSITION_PATH:
            return {"code": 0, "data": []}
        if path == bingx.COMMISSION_RATE_PATH:
            return {"code": 0, "data": {"commission": {"takerCommissionRate": "0.0005", "makerCommissionRate": "0.0002"}}}
        raise AssertionError(path)

    monkeypatch.setattr(bingx, "_request", fake_request)
    snap = bingx.fetch_research_account_snapshot()
    assert snap["recent_fill_source"] == "INCOME_FALLBACK"
    assert snap["recent_realized_pnl_source"] == "INCOME_REALIZED_PNL_FALLBACK"
    assert snap["recent_realized_pnl_total"] == pytest.approx(3.25)
    assert snap["recent_income_totals"]["REALIZED_PNL"] == pytest.approx(3.25)
    assert any("fills:code=109500" in e for e in snap["errors"])
    assert "fills unavailable" in snap["recent_fill_error"]
    assert any("fills unavailable" in e for e in snap["errors"])


def test_record_scan_symbol_persists_account_context_once_and_links_observation(tmp_path: Path, monkeypatch):
    for name in [
        "ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH",
        "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH",
        "ACCOUNT_CONTEXT_PATH",
    ]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    df = _df_1h()
    ts = pd.Timestamp("2026-01-03T00:05:00Z")
    bar = {"timestamp": ts, "open": 101.0, "high": 105.0, "low": 99.0, "close": 104.0, "volume": 2000.0}
    zone = {"zone_id": "Z_AC", "top": 105.0, "btm": 95.0, "poi": 100.0, "origin_ts_ms": int(df["timestamp"].iloc[0].timestamp() * 1000), "age_bars": 10}
    signal = {
        "event_id": "E_AC", "symbol": "TEST-USDT", "type": "LONG", "trigger_bar_time": ts.isoformat(),
        "decision_boundary_ts": "2026-01-03T00:10:00Z",
        "entry": 104.0, "sl": 93.6, "tp1": 107.12, "tp2": 110.24, "tp1_rr": 0.3, "tp2_rr": 0.6, "score": 80.0,
        "zone": zone, "zone_visit": {"visit_id": "V_AC", "touch_count_before_trigger": 0}, "entry_bar": bar,
        "previous_bar": {}, "target": {"obstacle_price": 120.0}, "trigger": {"zone_trigger_mode": "zone"},
    }
    account = {"account_context_id": "AC_TEST", "captured_at": "2026-01-03T00:05:00Z", "captured_at_ms": int(ts.timestamp() * 1000), "equity": 120.0, "available_margin": 100.0}
    diagnostics = {"touch_events": [], "rearm_events": [], "zones": {}}

    out = research.record_scan_symbol(
        scan_id="SCAN_AC", symbol="TEST-USDT", strategy_version="v1", code_commit_sha="abc",
        provider="binance", source="binance_spot", bars_1h=df.to_dict("records"), bars_5m=[bar], df_1h=df,
        demand=[zone], supply=[], diagnostics=diagnostics, symbol_state={}, signals=[signal],
        decision_ts="2026-01-03T00:15:45Z", account_context=account,
    )
    assert out["observations"] == 1
    account_rows = [json.loads(x) for x in (tmp_path / "account_context.jsonl").read_text().splitlines()]
    assert len(account_rows) == 1
    assert account_rows[0]["account_context_id"] == "AC_TEST"
    assert account_rows[0]["scan_id"] == "SCAN_AC"
    obs_rows = [json.loads(x) for x in (tmp_path / "zone_observations.jsonl").read_text().splitlines()]
    assert obs_rows[0]["account_context_id"] == "AC_TEST"
    assert obs_rows[0]["account_context_persisted"] is True
    assert obs_rows[0]["decision_boundary_ts"] == "2026-01-03T00:10:00Z"
    assert obs_rows[0]["account_context_age_ms_at_decision"] == pytest.approx(300_000.0)

    # A scan symbol call receiving an already-persisted context must not append it again.
    account_persisted = dict(account, persisted=True)
    research.record_scan_symbol(
        scan_id="SCAN_AC", symbol="TEST2-USDT", strategy_version="v1", code_commit_sha="abc",
        provider="binance", source="binance_spot", bars_1h=df.to_dict("records"), bars_5m=[], df_1h=df,
        demand=[], supply=[], diagnostics=diagnostics, symbol_state={}, signals=[],
        decision_ts="2026-01-03T00:10:00Z", account_context=account_persisted,
    )
    account_rows2 = (tmp_path / "account_context.jsonl").read_text().splitlines()
    assert len(account_rows2) == 1


def test_record_scan_symbol_marks_account_context_persistence_failure(tmp_path: Path, monkeypatch):
    for name in [
        "ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH",
        "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH",
        "ACCOUNT_CONTEXT_PATH",
    ]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    monkeypatch.setattr(research, "record_account_context", lambda row: False)
    df = _df_1h()
    zone = {"zone_id": "Z_FAILAC", "top": 105.0, "btm": 95.0, "poi": 100.0, "origin_ts_ms": int(df["timestamp"].iloc[0].timestamp() * 1000), "age_bars": 1}
    signal = {
        "event_id": "E_FAILAC", "symbol": "TEST-USDT", "type": "LONG", "trigger_bar_time": "2026-01-03T00:00:00Z",
        "entry": 104.0, "sl": 93.6, "tp1": 107.12, "tp2": 110.24, "zone": zone,
        "zone_visit": {"visit_id": "V_FAILAC", "touch_count_before_trigger": 0},
        "entry_bar": {"timestamp": "2026-01-03T00:00:00Z", "open": 101, "high": 105, "low": 99, "close": 104, "volume": 2000},
    }
    out = research.record_scan_symbol(
        scan_id="SCAN_FAILAC", symbol="TEST-USDT", strategy_version="v1", code_commit_sha="abc",
        provider="binance", source="binance_spot", bars_1h=df.to_dict("records"), bars_5m=[], df_1h=df,
        demand=[zone], supply=[], diagnostics={"touch_events": [], "rearm_events": [], "zones": {}},
        symbol_state={}, signals=[signal], decision_ts="2026-01-03T00:00:00Z",
        account_context={"account_context_id": "AC_FAIL", "captured_at_ms": 1, "equity": 100.0},
    )
    assert out["observations"] == 1
    rows = [json.loads(x) for x in (tmp_path / "zone_observations.jsonl").read_text().splitlines()]
    assert rows[0]["account_context_id"] == "AC_FAIL"
    assert rows[0]["account_context_persisted"] is False


def test_observation_from_signal_accepts_account_context_and_propagates_id():
    df = _df_1h()
    ts = "2026-01-02T00:00:00Z"
    zone = {"zone_id": "Z_OBS_AC", "top": 105.0, "btm": 95.0, "poi": 100.0, "origin_ts_ms": int(df["timestamp"].iloc[0].timestamp() * 1000), "age_bars": 10}
    signal = {
        "event_id": "E_OBS_AC", "symbol": "TEST-USDT", "type": "LONG", "trigger_bar_time": ts,
        "entry": 104.0, "sl": 93.6, "tp1": 107.12, "tp2": 110.24,
        "zone": zone, "zone_visit": {"visit_id": "V_OBS_AC", "touch_count_before_trigger": 0},
        "entry_bar": {"timestamp": ts, "open": 101, "high": 105, "low": 99, "close": 104, "volume": 2000},
    }
    out = research._observation_from_signal(
        signal, scan_id="S_OBS_AC", strategy_version="v1", code_commit_sha="abc", df_1h=df,
        decision_ts="2026-01-02T00:01:00Z", account_context={"account_context_id": "AC_OBS"},
    )
    assert out["account_context_id"] == "AC_OBS"
    assert out["features"]["account_context_id"] == "AC_OBS"


def test_fetch_research_account_snapshot_preserves_open_position_risk_context(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "get_credentials", lambda: ("TEST_PUBLIC_KEY", "TEST_SECRET_SENTINEL"))

    def fake_request(method, path, params=None, signed=True, **kwargs):
        if path == bingx.BALANCE_PATH:
            return {"code": 0, "data": [{"asset": "USDT", "balance": "100", "equity": "99", "unrealizedProfit": "-1", "realizedProfit": "2", "availableMargin": "90", "usedMargin": "10", "freezedMargin": "0"}]}
        if path == bingx.ALL_FILL_ORDERS_PATH:
            return {"code": 0, "data": []}
        if path == bingx.FORCE_ORDERS_PATH:
            return {"code": 0, "data": []}
        if path == bingx.POSITION_PATH:
            return {"code": 0, "data": [{"symbol": "BTC-USDT", "positionSide": "SHORT", "positionAmt": "0.25", "avgPrice": "100", "markPrice": "98", "liquidationPrice": "150", "leverage": "10", "unrealizedProfit": "0.5", "initialMargin": "2.45"}, {"symbol": "ETH-USDT", "positionSide": "LONG", "positionAmt": "0", "avgPrice": "0", "markPrice": "1", "liquidationPrice": "0", "leverage": "10", "unrealizedProfit": "0", "initialMargin": "0"}]}
        if path == bingx.COMMISSION_RATE_PATH:
            return {"code": 0, "data": {"commission": {"takerCommissionRate": "0.0005", "makerCommissionRate": "0.0002"}}}
        raise AssertionError(path)

    monkeypatch.setattr(bingx, "_request", fake_request)
    snap = bingx.fetch_research_account_snapshot()
    assert snap["open_positions_count"] == 1
    assert snap["short_positions_count"] == 1
    assert snap["long_positions_count"] == 0
    assert snap["open_positions_notional_usdt"] == pytest.approx(24.5)
    pos = snap["positions"][0]
    assert pos["liquidation_price"] == pytest.approx(150.0)
    assert pos["notional_usdt"] == pytest.approx(24.5)


def test_no_research_boundary_does_not_persist_irrelevant_market_bars(tmp_path: Path, monkeypatch):
    for name in [
        "ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH",
        "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH",
    ]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    df = _df_1h()
    ts = pd.Timestamp("2026-01-04T00:05:00Z")
    bar = {"timestamp": ts, "open": 101.0, "high": 102.0, "low": 100.0, "close": 101.5, "volume": 100.0}
    out = research.record_scan_symbol(
        scan_id="SCAN_NO_BOUNDARY", symbol="TEST-USDT", strategy_version="v1", code_commit_sha="abc",
        provider="binance", source="binance_spot", bars_1h=df.to_dict("records"), bars_5m=[bar], df_1h=df,
        demand=[], supply=[], diagnostics={"touch_events": [], "rearm_events": [], "zones": {}},
        symbol_state={}, signals=[], decision_ts=ts.isoformat(),
        market_context=None,
    )
    assert out["observations"] == 0
    assert out["bars_1h"] == 0
    assert out["bars_5m"] == 0


def test_recent_trade_metrics_reports_buyer_maker_field_coverage():
    from event_engine import bingx
    out = bingx._research_trade_metrics([
        {"price": "100", "qty": "1", "quoteQty": "100", "time": 1000, "buyerMaker": False},
        {"price": "101", "qty": "1", "quoteQty": "101", "time": 2000, "buyerMaker": True},
        {"price": "102", "qty": "1", "quoteQty": "102", "time": 3000},
    ])
    assert out["buyer_maker_field_present_count"] == 2
    assert out["buyer_maker_field_missing_count"] == 1
    assert out["buyer_maker_field_coverage"] == pytest.approx(2 / 3)


def test_research_context_provenance_preserves_analysis_and_context_sources(tmp_path: Path, monkeypatch):
    for name in ["ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH", "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH", "MARKET_CONTEXT_PATH"]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    df = _df_1h()
    zone = {"zone_id": "Z_PROV", "top": 105.0, "btm": 95.0, "poi": 100.0, "origin_ts_ms": int(df["timestamp"].iloc[0].timestamp() * 1000), "start": 0}
    bar = {"timestamp": "2026-01-02T00:00:00Z", "open": 101.0, "high": 104.0, "low": 99.0, "close": 103.0, "volume": 100.0}
    signal = {
        "event_id": "E_PROV", "symbol": "TEST-USDT", "type": "LONG", "trigger_bar_time": bar["timestamp"], "entry": 103.0,
        "sl": 92.7, "tp1": 106.09, "tp2": 109.18, "tp1_rr": 0.3, "tp2_rr": 0.6, "score": 60.0,
        "zone": zone, "zone_visit": {"visit_id": "V_PROV", "touch_count_before_trigger": 0}, "entry_bar": bar,
        "previous_bar": {}, "target": {"obstacle_price": 120.0}, "trigger": {"zone_trigger_mode": "zone"},
    }
    out = research.record_scan_symbol(
        scan_id="S_PROV", symbol="TEST-USDT", strategy_version="v1", code_commit_sha="abc",
        provider="binance", source="binance_spot", bars_1h=df.to_dict("records"), bars_5m=[bar], df_1h=df,
        demand=[zone], supply=[], diagnostics={"touch_events": [], "rearm_events": [], "zones": {}}, symbol_state={},
        signals=[signal], decision_ts="2026-01-02T00:10:00Z",
        market_context={"context_id": "MC_PROV", "analysis_provider": "binance", "analysis_source": "binance_spot", "context_provider": "bingx", "context_source": "bingx_swap_public", "cross_venue_metric": "binance_bingx_last_price_deviation"},
    )
    assert out["market_context"] == 1
    context = json.loads((tmp_path / "market_context.jsonl").read_text().splitlines()[0])
    assert context["analysis_provider"] == "binance"
    assert context["analysis_source"] == "binance_spot"
    assert context["context_provider"] == "bingx"
    assert context["context_source"] == "bingx_swap_public"
    obs = next(json.loads(x) for x in (tmp_path / "zone_observations.jsonl").read_text().splitlines() if json.loads(x)["event_type"] == "SIGNAL_CREATED")
    assert obs["features"]["context_provider"] == "bingx"
    assert obs["features"]["context_source"] == "bingx_swap_public"


def test_elapsed_minutes_is_monotonic_and_utc_safe():
    import run_once
    assert run_once._elapsed_minutes("2026-01-01T00:00:00Z", "2026-01-01T00:05:30Z") == pytest.approx(5.5)
    assert run_once._elapsed_seconds("2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z") == pytest.approx(1.0)
    assert run_once._elapsed_seconds(None, "2026-01-01T00:00:01Z") is None
    assert run_once._elapsed_seconds("2026-01-01T00:00:02Z", "2026-01-01T00:00:01Z") is None
    assert run_once._elapsed_seconds(1790648100000, 1790648101000) == pytest.approx(1.0)


def test_shadow_context_exposes_buyer_maker_coverage():
    from event_engine import bingx
    ctx = {
        "recent_trades": {
            "valid_trade_count": 3,
            "buyer_maker_field_present_count": 2,
            "buyer_maker_field_missing_count": 1,
            "buyer_maker_field_coverage": 2 / 3,
        }
    }
    # Build from minimal context and verify the exact feature names used by research.
    df = _df_1h()
    features = research.build_research_features(
        symbol="TEST-USDT", direction="LONG",
        zone={"zone_id": "Z", "top": 105, "btm": 95, "poi": 100, "origin_ts_ms": int(df["timestamp"].iloc[0].timestamp() * 1000), "start": 0},
        bar={"timestamp": "2026-01-02T00:00:00Z", "open": 100, "high": 101, "low": 99, "close": 100.5, "volume": 10},
        df_1h=df, market_context=ctx, decision_ts="2026-01-02T00:10:00Z",
    )
    assert features["recent_buyer_maker_present_count"] == 2
    assert features["recent_buyer_maker_missing_count"] == 1
    assert features["recent_buyer_maker_coverage"] == pytest.approx(2 / 3)


def test_quote_snapshot_provenance_fields_are_optional_and_non_ambiguous():
    from event_engine import research
    df = _df_1h()
    zone = {"zone_id": "Z_Q", "top": 105, "btm": 95, "poi": 100, "origin_ts_ms": int(df["timestamp"].iloc[0].timestamp() * 1000), "start": 0}
    f = research.build_research_features(
        symbol="TEST-USDT", direction="SHORT", zone=zone,
        bar={"timestamp": "2026-01-02T00:00:00Z", "open": 100, "high": 101, "low": 99, "close": 100, "volume": 10},
        df_1h=df, decision_ts="2026-01-02T00:05:00Z",
        market_context={"quote_source":"ticker","quote_sources_attempted":["bookTicker","ticker"],"quote_fallback_reason":"bookTicker invalid"},
    )
    assert f["quote_source"] == "ticker"
    assert f["quote_sources_attempted"] == ["bookTicker", "ticker"]
    assert f["quote_fallback_reason"] == "bookTicker invalid"


def test_observation_journal_deduplicates_across_calls_and_counts_skips(tmp_path, monkeypatch):
    import event_engine.research as research
    monkeypatch.setattr(research, "ZONE_OBSERVATIONS_PATH", tmp_path / "zone_observations.jsonl")
    monkeypatch.setattr(research, "RESEARCH_MANIFEST_PATH", tmp_path / "research_manifest.json")
    monkeypatch.setattr(research, "RESEARCH_ERRORS_PATH", tmp_path / "research_persistence_errors.jsonl")
    monkeypatch.setattr(research, "_OBSERVATION_SEEN_IDS", None)
    row = {"observation_id": "OBS_DUP", "event_type": "SIGNAL_CREATED", "symbol": "TEST-USDT", "direction": "LONG", "zone_id": "Z"}
    assert research.record_zone_observations([row]) == 1
    assert research.record_zone_observations([row]) == 0
    lines = (tmp_path / "zone_observations.jsonl").read_text().splitlines()
    assert len(lines) == 1
    manifest = json.loads((tmp_path / "research_manifest.json").read_text())
    assert manifest["observation_duplicates_skipped"] == 1


def test_observation_generation_does_not_claim_execution_age(tmp_path, monkeypatch):
    import event_engine.research as research
    for name in ["ZONE_OBSERVATIONS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH"]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    monkeypatch.setattr(research, "_OBSERVATION_SEEN_IDS", None)
    df = _df_1h()
    ts = "2026-01-02T00:00:00Z"
    zone = {"zone_id":"Z_AGE", "top":105.0, "btm":95.0, "poi":100.0, "origin_ts_ms":int(df["timestamp"].iloc[0].timestamp()*1000), "start":0}
    signal = {"event_id":"E_AGE", "symbol":"TEST-USDT", "type":"LONG", "trigger_bar_time":ts, "time":ts,
              "entry":100.0, "sl":90.0, "tp1":103.0, "tp2":106.0, "zone":zone,
              "zone_visit":{"visit_id":"V_AGE", "touch_count_before_trigger":0},
              "entry_bar":{"timestamp":ts,"open":99.0,"high":101.0,"low":98.0,"close":100.0,"volume":100.0}}
    out = research._observation_from_signal(signal, scan_id="S", strategy_version="v1", code_commit_sha="abc", df_1h=df,
                                            decision_ts="2026-01-02T00:05:00Z")
    assert out["features"]["execution_age_minutes"] is None
    assert out["features"]["execution_age_semantics"] == "not_available_at_observation_generation"
    assert out["features"]["trigger_to_observation_minutes"] == pytest.approx(5.0)




def test_mark_price_bars_persist_to_separate_price_basis_journals(tmp_path, monkeypatch):
    from event_engine import research
    one_path, five_path = tmp_path / "mark_1m.jsonl", tmp_path / "mark_5m.jsonl"
    monkeypatch.setattr(research, "MARK_PRICE_BARS_1M_PATH", one_path)
    monkeypatch.setattr(research, "MARK_PRICE_BARS_5M_PATH", five_path)
    now = pd.Timestamp.now(tz="UTC").floor("min")
    one = [{"timestamp": int((now - pd.Timedelta(minutes=1)).timestamp() * 1000), "close_time": int((now - pd.Timedelta(milliseconds=1)).timestamp() * 1000), "open": 100, "high": 102, "low": 99, "close": 101, "volume": 0, "price_source": "MARK_PRICE"}]
    contract = [{**one[0], "price_source": "CONTRACT"}]
    assert research.persist_mark_price_bars("BTC-USDT", "1m", contract) == 0
    assert research.persist_mark_price_bars("BTC-USDT", "1m", one) == 1
    assert research.persist_mark_price_bars("BTC-USDT", "1m", one) == 0
    assert research.persist_mark_price_bars("BTC-USDT", "5m", [{**one[0], "price_source": "MARK_PRICE"}]) == 1
    row = json.loads(one_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["record_type"] == "MARK_PRICE_BAR"
    assert row["price_basis"] == "MARK_PRICE"
    assert row["provider"] == "bingx_mark_price"
    assert not (tmp_path / "market_bars_5m.jsonl").exists()


@pytest.mark.parametrize("legacy_72h_value", ["missing", None])
def test_update_outcomes_migrates_old_24h_processed_ids_to_72h_pending(tmp_path, monkeypatch, legacy_72h_value):
    import research_forward
    from event_engine import research
    obs = {
        "observation_id": "OBS_OLD_24H", "event_id": "EVT_OLD", "scan_id": "SCAN_OLD",
        "event_type": "SIGNAL_CREATED", "symbol": "TEST-USDT", "direction": "LONG",
        "provider": "binance", "source": "test", "observation_ts": "2026-01-01T00:00:00Z",
        "reference_price": 100.0, "decision_boundary_kind": "CLOSED_5M_TRIGGER_CLOSE",
    }
    state_path = tmp_path / "research_outcome_state.json"
    outcomes_path = tmp_path / "research_outcomes.jsonl"
    obs_path = tmp_path / "zone_observations.jsonl"
    bars_path = tmp_path / "market_bars_5m.jsonl"
    monkeypatch.setattr(research, "RESEARCH_OUTCOME_STATE_PATH", state_path)
    monkeypatch.setattr(research, "RESEARCH_OUTCOMES_PATH", outcomes_path)
    monkeypatch.setattr(research, "ZONE_OBSERVATIONS_PATH", obs_path)
    monkeypatch.setattr(research, "MARKET_BARS_5M_PATH", bars_path)
    monkeypatch.setattr(research, "RESEARCH_MANIFEST_PATH", tmp_path / "manifest.json")
    state_path.write_text(json.dumps({"processed_observation_ids": [obs["observation_id"]], "outcome_state_bootstrap_v1": True}), encoding="utf-8")
    obs_path.write_text("", encoding="utf-8")
    old_outcome = {**obs, "outcome_id": "OUT_OLD_24H", "record_type": "FORWARD_OUTCOME", "outcome_class": "SIGNAL_FORWARD_OUTCOME", "forward_path_complete_24h": True, "data_last_ts": "2026-01-02T00:00:00Z"}
    if legacy_72h_value != "missing":
        old_outcome["forward_path_complete_72h"] = legacy_72h_value
    outcomes_path.write_text(json.dumps(old_outcome) + "\n", encoding="utf-8")
    start = pd.Timestamp(obs["observation_ts"])
    bars = []
    for i in range(865):
        ts = start + pd.Timedelta(minutes=5 * i)
        bars.append({"symbol": "TEST-USDT", "provider": "binance", "timestamp": ts.isoformat(), "close_time": (ts + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1)).isoformat(), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1.0})
    bars_path.write_text("\n".join(json.dumps(row) for row in bars) + "\n", encoding="utf-8")
    monkeypatch.setattr(research_forward.pd.Timestamp, "now", lambda *a, **k: pd.Timestamp("2026-01-04T01:00:00Z"))
    ready, _ = research_forward.update_outcomes(write=True)
    assert ready == 1
    rows = [json.loads(line) for line in outcomes_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[-1]["observation_id"] == obs["observation_id"]
    assert rows[-1]["forward_path_complete_72h"] is True
    saved_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert obs["observation_id"] in saved_state["processed_observation_ids"]


def test_update_outcomes_is_idempotent_for_censored_72h_outcome(tmp_path: Path, monkeypatch):
    """A censored 72h result must not be migrated or appended on the next run."""
    import research_forward

    obs = {
        "observation_id": "OBS_CENSORED_IDEMPOTENCY", "event_id": "EVT_CENSORED_IDEMPOTENCY",
        "scan_id": "SCAN_CENSORED_IDEMPOTENCY", "event_type": "SIGNAL_CREATED",
        "symbol": "EQUITY-USDT", "provider": "bingx", "source": "bingx_equity",
        "direction": "LONG", "observation_ts": "2026-01-01T00:00:00Z",
        "reference_price": 100.0, "decision_boundary_kind": "CLOSED_5M_EVENT_CLOSE",
    }
    obs_path = tmp_path / "zone_observations.jsonl"
    bars_path = tmp_path / "market_bars_5m.jsonl"
    outcomes_path = tmp_path / "research_outcomes.jsonl"
    state_path = tmp_path / "research_outcome_state.json"
    counterfactual_path = tmp_path / "counterfactual_experiments.jsonl"
    monkeypatch.setattr(research_forward.research, "ZONE_OBSERVATIONS_PATH", obs_path)
    monkeypatch.setattr(research_forward.research, "MARKET_BARS_5M_PATH", bars_path)
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOMES_PATH", outcomes_path)
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOME_STATE_PATH", state_path)
    monkeypatch.setattr(research_forward.research, "RESEARCH_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(research_forward.research, "COUNTERFACTUAL_EXPERIMENTS_PATH", counterfactual_path)
    obs_path.write_text(json.dumps(obs) + "\n", encoding="utf-8")

    start = pd.Timestamp(obs["observation_ts"])
    bars = []
    for i in range(864):
        if i == 600:  # one missing 5m candle at hour 50
            continue
        ts = start + pd.Timedelta(minutes=5 * i)
        bars.append({
            "symbol": obs["symbol"], "provider": obs["provider"], "timestamp": ts.isoformat(),
            "close_time": (ts + pd.Timedelta(minutes=5)).isoformat(),
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1.0,
        })
    bars_path.write_text("".join(json.dumps(row) + "\n" for row in bars), encoding="utf-8")
    monkeypatch.setattr(
        research_forward.pd.Timestamp, "now",
        lambda *a, **k: pd.Timestamp("2026-01-04T01:00:00Z"),
    )

    first_ready, _ = research_forward.update_outcomes(write=True)
    assert first_ready == 1
    first_outcome_rows = outcomes_path.read_text(encoding="utf-8").splitlines()
    first_counterfactual_rows = counterfactual_path.read_text(encoding="utf-8").splitlines()
    assert len(first_outcome_rows) == 1
    assert len(first_counterfactual_rows) == 1
    assert json.loads(first_outcome_rows[0])["forward_path_complete_72h"] is False

    second_ready, _ = research_forward.update_outcomes(write=True)
    assert second_ready == 0
    assert len(outcomes_path.read_text(encoding="utf-8").splitlines()) == 1
    assert len(counterfactual_path.read_text(encoding="utf-8").splitlines()) == 1
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert obs["observation_id"] in state["processed_observation_ids"]
    assert obs["observation_id"] not in state[research_forward.PENDING_OBSERVATIONS_STATE_KEY]


def test_pending_forward_symbols_reads_72h_pending_state_without_raw_journal(tmp_path, monkeypatch):
    from event_engine import research
    state_path = tmp_path / "research_outcome_state.json"
    journal_path = tmp_path / "zone_observations.jsonl"
    now = pd.Timestamp.now(tz="UTC")
    state_path.write_text(json.dumps({"pending_observations_v1": {
        "OBS_72H_PENDING": {"observation_ts": (now - pd.Timedelta(hours=48)).isoformat(), "symbol": "BTC-USDT"},
        "OBS_EXPIRED": {"observation_ts": (now - pd.Timedelta(hours=73)).isoformat(), "symbol": "ETH-USDT"},
    }}), encoding="utf-8")
    journal_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(research, "RESEARCH_OUTCOME_STATE_PATH", state_path)
    monkeypatch.setattr(research, "ZONE_OBSERVATIONS_PATH", journal_path)
    assert research.pending_forward_symbols() == {"BTC-USDT"}

def test_pending_forward_symbols_identifies_recent_observations(tmp_path, monkeypatch):
    import event_engine.research as research
    monkeypatch.setattr(research, "ZONE_OBSERVATIONS_PATH", tmp_path / "zone_observations.jsonl")
    recent = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=10)).isoformat()
    old = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=30)).isoformat()
    rows = [
        {"observation_id":"O1", "symbol":"AAA-USDT", "observation_ts":recent},
        {"observation_id":"O2", "symbol":"BBB-USDT", "observation_ts":old},
    ]
    (tmp_path / "zone_observations.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert research.pending_forward_symbols(horizon_hours=24) == {"AAA-USDT"}


def test_record_scan_symbol_persists_pending_forward_bars_without_new_observation(tmp_path, monkeypatch):
    import event_engine.research as research
    for name in ["ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH", "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH"]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    monkeypatch.setattr(research, "_OBSERVATION_SEEN_IDS", None)
    ts = pd.Timestamp.now(tz="UTC").floor("5min") - pd.Timedelta(minutes=5)
    bar5 = {"timestamp": ts.isoformat(), "open":100.0,"high":101.0,"low":99.0,"close":100.5,"volume":10.0}
    bar1 = {"timestamp": (ts.floor("h") - pd.Timedelta(hours=1)).isoformat(), "open":100.0,"high":101.0,"low":99.0,"close":100.5,"volume":100.0}
    out = research.record_scan_symbol(
        scan_id="S_PENDING", symbol="TEST-USDT", strategy_version="v1", code_commit_sha="abc",
        provider="binance", source="binance_spot", bars_1h=[bar1], bars_5m=[bar5],
        df_1h=pd.DataFrame([bar1]), demand=[], supply=[], diagnostics={"touch_events":[],"rearm_events":[],"zones":{}},
        symbol_state={}, signals=[], decision_ts=ts.isoformat(), persist_bars_for_forward=True,
    )
    assert out["observations"] == 0
    assert out["bars_5m"] == 1
    assert out["bars_1h"] == 1


def test_observation_id_remains_stable_across_scans_for_same_signal_event():
    import event_engine.research as research
    ts = "2026-01-02T00:05:00Z"
    a = research.observation_id("SIGNAL_CREATED", "TEST-USDT", "SHORT", "ZONE_1", ts, visit_id="VISIT_1")
    b = research.observation_id("SIGNAL_CREATED", "TEST-USDT", "SHORT", "ZONE_1", int(pd.Timestamp(ts).timestamp() * 1000), visit_id="VISIT_1")
    assert a == b


def test_research_record_scan_symbol_accepts_pending_forward_flag_without_observations(tmp_path, monkeypatch):
    import event_engine.research as research
    for name in ["ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH", "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH"]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    monkeypatch.setattr(research, "_OBSERVATION_SEEN_IDS", None)
    ts = pd.Timestamp.now(tz="UTC").floor("5min") - pd.Timedelta(minutes=5)
    bar5 = {"timestamp": ts.isoformat(), "open":100.0, "high":101.0, "low":99.0, "close":100.5, "volume":10.0}
    bar1 = {"timestamp": (ts.floor("h") - pd.Timedelta(hours=1)).isoformat(), "open":100.0, "high":101.0, "low":99.0, "close":100.5, "volume":100.0}
    out = research.record_scan_symbol(
        scan_id="S_PENDING_FLAG", symbol="TEST-USDT", strategy_version="v1", code_commit_sha="abc",
        provider="binance", source="binance_spot", bars_1h=[bar1], bars_5m=[bar5], df_1h=pd.DataFrame([bar1]),
        demand=[], supply=[], diagnostics={"touch_events":[], "rearm_events":[], "zones":{}}, symbol_state={}, signals=[],
        decision_ts=ts.isoformat(), persist_bars_for_forward=True,
    )
    assert out["observations"] == 0
    assert out["bars_5m"] == 1
    assert out["bars_1h"] == 1


def test_observation_dedup_loads_existing_journal_on_new_process_state(tmp_path, monkeypatch):
    import event_engine.research as research
    monkeypatch.setattr(research, "ZONE_OBSERVATIONS_PATH", tmp_path / "zone_observations.jsonl")
    monkeypatch.setattr(research, "RESEARCH_MANIFEST_PATH", tmp_path / "research_manifest.json")
    monkeypatch.setattr(research, "RESEARCH_ERRORS_PATH", tmp_path / "research_persistence_errors.jsonl")
    (tmp_path / "zone_observations.jsonl").write_text(json.dumps({"observation_id":"OBS_EXISTING", "event_type":"SIGNAL_CREATED"}) + "\n")
    monkeypatch.setattr(research, "_OBSERVATION_SEEN_IDS", None)
    assert research.record_zone_observations([{"observation_id":"OBS_EXISTING", "event_type":"SIGNAL_CREATED"}]) == 0
    assert len((tmp_path / "zone_observations.jsonl").read_text().splitlines()) == 1


def test_observation_dedup_is_thread_safe(tmp_path, monkeypatch):
    import concurrent.futures
    import event_engine.research as research
    monkeypatch.setattr(research, "ZONE_OBSERVATIONS_PATH", tmp_path / "zone_observations.jsonl")
    monkeypatch.setattr(research, "RESEARCH_MANIFEST_PATH", tmp_path / "research_manifest.json")
    monkeypatch.setattr(research, "RESEARCH_ERRORS_PATH", tmp_path / "research_persistence_errors.jsonl")
    monkeypatch.setattr(research, "_OBSERVATION_SEEN_IDS", None)
    row = {"observation_id":"OBS_THREAD", "event_type":"SIGNAL_CREATED", "symbol":"TEST-USDT", "direction":"LONG"}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda _: research.record_zone_observations([row]), range(16)))
    assert sum(results) == 1
    assert len((tmp_path / "zone_observations.jsonl").read_text().splitlines()) == 1


def test_short_shadow_filter_candidates_are_observational_only():
    ts5 = pd.date_range("2026-01-04 00:00", periods=30, freq="5min", tz="UTC")
    df5 = pd.DataFrame({
        "timestamp": ts5,
        "close_time": ts5 + pd.Timedelta(minutes=5),
        "open": [100.0] * 30,
        "high": [100.01] * 30,
        "low": [98.0] * 30,
        "close": [98.1] * 30,
        "volume": [100.0] * 30,
    })
    ts1 = pd.date_range("2026-01-01", periods=60, freq="1h", tz="UTC")
    btc_close = [100.0] * 59 + [101.0]
    btc = pd.DataFrame({
        "timestamp": ts1,
        "close_time": ts1 + pd.Timedelta(hours=1),
        "open": btc_close,
        "high": [x + 0.1 for x in btc_close],
        "low": [x - 0.1 for x in btc_close],
        "close": btc_close,
        "volume": [1000.0] * 60,
    })
    zone = {
        "zone_id": "Z_SHORT",
        "top": 105.0,
        "btm": 95.0,
        "poi": 100.0,
        "origin_ts_ms": int(ts1[0].timestamp() * 1000),
        "age_bars": 20,
    }
    bar = {
        "timestamp": ts5[-1],
        "open": 100.0,
        "high": 100.01,
        "low": 98.0,
        "close": 98.1,
        "volume": 100.0,
    }
    features = research.build_research_features(
        symbol="TEST-USDT",
        direction="SHORT",
        zone=zone,
        bar=bar,
        df_5m=df5,
        df_1h=btc,
        decision_ts=(ts5[-1] + pd.Timedelta(minutes=5)).isoformat(),
        btc_df_1h=btc,
    )
    assert features["shadow_short_filter_experiment"] == "short_entry_filters_v1"
    assert features["body_to_range"] > research.SHADOW_SHORT_BODY_TO_RANGE_GT
    assert features["lower_wick_ratio"] < research.SHADOW_SHORT_LOWER_WICK_LT
    assert features["shadow_short_geometry_bad"] is True
    assert features["btc_ema50_distance_pct"] > research.SHADOW_SHORT_BTC_EMA50_GT_050
    assert features["shadow_short_btc_ema50_gt_025"] is True
    assert features["shadow_short_btc_ema50_gt_050"] is True
    assert features["shadow_short_combined_gt_025"] is True
    assert features["shadow_short_combined_gt_050"] is True


def test_forward_state_bootstrap_preserves_unknown_keys(tmp_path: Path, monkeypatch):
    import research_forward
    monkeypatch.setattr(research_forward.research, "ZONE_OBSERVATIONS_PATH", tmp_path / "zone_observations.jsonl")
    monkeypatch.setattr(research_forward.research, "MARKET_BARS_5M_PATH", tmp_path / "market_bars_5m.jsonl")
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOMES_PATH", tmp_path / "research_outcomes.jsonl")
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOME_STATE_PATH", tmp_path / "research_outcome_state.json")
    state = {
        "schema_version": 1,
        "processed_observation_ids": [],
        "future_extension_state": {"keep": True},
    }
    (tmp_path / "research_outcome_state.json").write_text(json.dumps(state), encoding="utf-8")
    (tmp_path / "zone_observations.jsonl").write_text("", encoding="utf-8")
    research_forward.update_outcomes(write=True)
    stored = json.loads((tmp_path / "research_outcome_state.json").read_text(encoding="utf-8"))
    assert stored["future_extension_state"] == {"keep": True}
    assert stored["outcome_state_bootstrap_v1"] is True
    assert stored["outcome_72h_migration_complete_v1"] is True


def test_update_outcomes_skips_full_outcome_journal_read_after_migration(tmp_path: Path, monkeypatch):
    import research_forward
    from event_engine import research

    outcomes_path = tmp_path / "research_outcomes.jsonl"
    state_path = tmp_path / "research_outcome_state.json"
    observations_path = tmp_path / "zone_observations.jsonl"
    outcomes_path.write_text(json.dumps({"outcome_id": "OUT_EXISTING"}) + "\n", encoding="utf-8")
    observations_path.write_text("", encoding="utf-8")
    state_path.write_text(json.dumps({
        "processed_observation_ids": ["OBS_ALREADY_PROCESSED"],
        "outcome_state_bootstrap_v1": True,
        "outcome_72h_migration_complete_v1": True,
    }), encoding="utf-8")
    monkeypatch.setattr(research, "RESEARCH_OUTCOME_STATE_PATH", state_path)
    monkeypatch.setattr(research, "RESEARCH_OUTCOMES_PATH", outcomes_path)
    monkeypatch.setattr(research, "ZONE_OBSERVATIONS_PATH", observations_path)
    monkeypatch.setattr(research_forward, "_load_bars", lambda **_kwargs: pytest.fail("no bars expected"))

    original_open = Path.open
    def guarded_open(path, *args, **kwargs):
        if path == outcomes_path:
            pytest.fail("research_outcomes.jsonl must not be reread after migration completion")
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded_open)

    ready, total = research_forward.update_outcomes(write=True)
    assert ready == 0
    assert total == 0
    saved = json.loads(original_open(state_path, "r", encoding="utf-8").read())
    assert saved["outcome_72h_migration_complete_v1"] is True


def test_update_outcomes_scales_without_per_observation_dataframe_rescans(tmp_path: Path, monkeypatch):
    import time
    import research_forward
    # This benchmark measures the fixture's 3,000-row bar set, not the separately
    # tested immutable 141k-row packaged recovery seed. Keep the project root
    # isolated so the benchmark remains stable across source-only distributions.
    monkeypatch.setattr(research_forward, "PROJECT_ROOT", tmp_path / "isolated_project")
    monkeypatch.setattr(research_forward.research, "ZONE_OBSERVATIONS_PATH", tmp_path / "zone_observations.jsonl")
    monkeypatch.setattr(research_forward.research, "MARKET_BARS_5M_PATH", tmp_path / "market_bars_5m.jsonl")
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOMES_PATH", tmp_path / "research_outcomes.jsonl")
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOME_STATE_PATH", tmp_path / "research_outcome_state.json")
    monkeypatch.setattr(research_forward.research, "RESEARCH_MANIFEST_PATH", tmp_path / "research_manifest.json")
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    observations = []
    for i in range(0, 2000, 10):
        ts = base + pd.Timedelta(minutes=5 * i)
        observations.append({
            "observation_id": f"OBS_{i}", "event_id": f"E_{i}", "scan_id": "S",
            "event_type": "SIGNAL_CREATED", "symbol": "TEST-USDT", "provider": "binance",
            "direction": "LONG", "observation_ts": ts.isoformat(), "reference_price": 100.0,
        })
    (tmp_path / "zone_observations.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in observations), encoding="utf-8"
    )
    bars = []
    for i in range(3000):
        ts = base + pd.Timedelta(minutes=5 * i)
        bars.append({
            "symbol": "TEST-USDT", "provider": "binance", "timestamp": ts.isoformat(),
            "close_time": (ts + pd.Timedelta(minutes=5)).isoformat(),
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0,
        })
    (tmp_path / "market_bars_5m.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in bars), encoding="utf-8"
    )
    started = time.perf_counter()
    matured, total = research_forward.update_outcomes(write=False)
    elapsed = time.perf_counter() - started
    assert total == len(observations)
    assert matured > 0
    assert elapsed < 5.0


def test_forward_observation_cursor_only_scans_appended_rows(tmp_path: Path, monkeypatch):
    import research_forward
    monkeypatch.setattr(research_forward.research, "ZONE_OBSERVATIONS_PATH", tmp_path / "zone_observations.jsonl")
    monkeypatch.setattr(research_forward.research, "MARKET_BARS_5M_PATH", tmp_path / "market_bars_5m.jsonl")
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOMES_PATH", tmp_path / "research_outcomes.jsonl")
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOME_STATE_PATH", tmp_path / "research_outcome_state.json")
    monkeypatch.setattr(research_forward.research, "RESEARCH_MANIFEST_PATH", tmp_path / "research_manifest.json")

    base = pd.Timestamp("2026-01-01T00:00:00Z")
    obs1 = {"observation_id": "OBS_CURSOR_1", "event_id": "E1", "scan_id": "S", "event_type": "SIGNAL_CREATED", "symbol": "TEST-USDT", "provider": "binance", "direction": "LONG", "observation_ts": base.isoformat(), "reference_price": 100.0}
    (tmp_path / "zone_observations.jsonl").write_text(json.dumps(obs1) + "\n", encoding="utf-8")
    bars = []
    for i in range(865):
        ts = base + pd.Timedelta(minutes=5 * (i + 1))
        bars.append({"symbol": "TEST-USDT", "provider": "binance", "timestamp": ts.isoformat(), "close_time": (ts + pd.Timedelta(minutes=5)).isoformat(), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0})
    (tmp_path / "market_bars_5m.jsonl").write_text("".join(json.dumps(x) + "\n" for x in bars), encoding="utf-8")

    n1, total1 = research_forward.update_outcomes(write=True)
    state1 = json.loads((tmp_path / "research_outcome_state.json").read_text(encoding="utf-8"))
    cursor1 = state1[research_forward.OBS_CURSOR_STATE_KEY]
    assert total1 == 1 and n1 == 1
    assert cursor1["offset"] == (tmp_path / "zone_observations.jsonl").stat().st_size

    obs2 = dict(obs1)
    obs2.update({"observation_id": "OBS_CURSOR_2", "event_id": "E2", "observation_ts": (base + pd.Timedelta(minutes=5)).isoformat()})
    with (tmp_path / "zone_observations.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obs2) + "\n")

    n2, total2 = research_forward.update_outcomes(write=True)
    state2 = json.loads((tmp_path / "research_outcome_state.json").read_text(encoding="utf-8"))
    assert total2 == 2 and n2 == 1
    assert state2["observation_journal_unique_count"] == 2
    assert state2[research_forward.OBS_CURSOR_STATE_KEY]["offset"] == (tmp_path / "zone_observations.jsonl").stat().st_size


def test_forward_cursor_resets_safely_after_journal_rewrite(tmp_path: Path, monkeypatch):
    import research_forward
    # This is a cursor-integrity test, not a seed-ingestion test. Keep the packaged
    # 141k-bar bootstrap out of the hot path so repeated CI runs remain deterministic.
    isolated_project = tmp_path / "isolated_project"
    isolated_project.mkdir()
    monkeypatch.setattr(research_forward, "PROJECT_ROOT", isolated_project)
    monkeypatch.setattr(research_forward.research, "ZONE_OBSERVATIONS_PATH", tmp_path / "zone_observations.jsonl")
    monkeypatch.setattr(research_forward.research, "MARKET_BARS_5M_PATH", tmp_path / "market_bars_5m.jsonl")
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOMES_PATH", tmp_path / "research_outcomes.jsonl")
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOME_STATE_PATH", tmp_path / "research_outcome_state.json")
    monkeypatch.setattr(research_forward.research, "RESEARCH_MANIFEST_PATH", tmp_path / "research_manifest.json")

    base = pd.Timestamp("2026-01-01T00:00:00Z")
    obs = {"observation_id": "OBS_REWRITE", "event_id": "E1", "scan_id": "S", "event_type": "SIGNAL_CREATED", "symbol": "TEST-USDT", "provider": "binance", "direction": "LONG", "observation_ts": base.isoformat(), "reference_price": 100.0}
    (tmp_path / "zone_observations.jsonl").write_text(json.dumps(obs) + "\n", encoding="utf-8")
    (tmp_path / "market_bars_5m.jsonl").write_text("", encoding="utf-8")

    research_forward.update_outcomes(write=True)
    state_before = json.loads((tmp_path / "research_outcome_state.json").read_text(encoding="utf-8"))
    assert state_before[research_forward.OBS_CURSOR_STATE_KEY]["offset"] > 0

    # Simulate retention/compaction rewriting the journal. The cursor must no longer be trusted.
    (tmp_path / "zone_observations.jsonl").write_text(json.dumps({**obs, "event_id": "E_REWRITTEN"}) + "\n", encoding="utf-8")
    n, total = research_forward.update_outcomes(write=True)
    state_after = json.loads((tmp_path / "research_outcome_state.json").read_text(encoding="utf-8"))
    assert total == 1
    assert n == 0
    assert state_after[research_forward.OBS_CURSOR_STATE_KEY]["offset"] == (tmp_path / "zone_observations.jsonl").stat().st_size



def test_pending_state_contains_replay_payload():
    from event_engine import research
    import research_forward

    obs = {
        "observation_id": "OBS_PENDING", "event_id": "E1", "scan_id": "S1",
        "event_type": "SIGNAL_CREATED", "symbol": "BTC-USDT", "direction": "LONG",
        "provider": "binance", "source": "test", "observation_ts": "2026-09-20T00:00:00+00:00",
        "reference_price": 100.0,
    }
    meta = research_forward._pending_meta_from_observation(obs, offset=1234)
    assert research_forward._pending_meta_is_replayable(meta)
    restored = research_forward._observation_from_pending_meta(meta, "OBS_PENDING")
    assert restored["observation_id"] == "OBS_PENDING"
    assert restored["symbol"] == "BTC-USDT"
    assert restored["reference_price"] == 100.0


def test_pending_observation_can_be_replayed_without_raw_journal(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import research_forward
    from event_engine import research

    state_path = tmp_path / "research_outcome_state.json"
    obs_path = tmp_path / "zone_observations.jsonl"
    outcomes_path = tmp_path / "research_outcomes.jsonl"
    ts = "2026-09-20T00:00:00+00:00"
    state = {
        "schema_version": 2,
        "processed_observation_ids": [],
        "pending_observations_v1": {
            "OBS_PENDING": {
                "schema_version": 2, "offset": 0, "observation_id": "OBS_PENDING",
                "event_id": "E1", "scan_id": "S1", "event_type": "SIGNAL_CREATED",
                "symbol": "BTC-USDT", "direction": "LONG", "provider": "binance",
                "source": "test", "observation_ts": ts, "reference_price": 100.0,
            }
        },
    }
    state_path.write_text(json.dumps(state), encoding="utf-8")
    obs_path.write_text("", encoding="utf-8")

    bars = []
    start = pd.Timestamp(ts)
    for i in range(865):
        t = start + pd.Timedelta(minutes=5*i)
        close = 100.0 + i*0.01
        bars.append({"timestamp": t, "open": close, "high": close+0.02, "low": close-0.02, "close": close, "volume": 1.0})

    monkeypatch.setattr(research, "ZONE_OBSERVATIONS_PATH", obs_path)
    monkeypatch.setattr(research, "RESEARCH_OUTCOME_STATE_PATH", state_path)
    monkeypatch.setattr(research, "RESEARCH_OUTCOMES_PATH", outcomes_path)
    monkeypatch.setattr(research_forward, "_load_bars", lambda symbols, observations=None: {"BTC-USDT|binance": pd.DataFrame(bars)})
    monkeypatch.setattr(research_forward.pd.Timestamp, "now", lambda *args, **kwargs: pd.Timestamp("2026-09-23T01:00:00Z"))

    ready, _ = research_forward.update_outcomes(write=True)
    assert ready == 1
    rows = [json.loads(x) for x in outcomes_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert rows[0]["observation_id"] == "OBS_PENDING"


def test_fetch_research_account_snapshot_marks_empty_fill_window_explicitly(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "get_credentials", lambda: ("TEST_PUBLIC_KEY", "TEST_SECRET"))

    def fake_request(method, path, params=None, signed=True, **kwargs):
        if path == bingx.BALANCE_PATH:
            return {"code": 0, "data": [{"asset": "USDT", "balance": "100", "equity": "100", "availableMargin": "90", "usedMargin": "10", "freezedMargin": "0"}]}
        if path == bingx.ALL_FILL_ORDERS_PATH:
            return {"code": 0, "data": []}
        if path == bingx.INCOME_PATH:
            return {"code": 0, "data": []}
        if path == bingx.FORCE_ORDERS_PATH:
            return {"code": 0, "data": []}
        if path == bingx.POSITION_PATH:
            return {"code": 0, "data": []}
        if path == bingx.COMMISSION_RATE_PATH:
            return {"code": 0, "data": {"commission": {"takerCommissionRate": "0.0005", "makerCommissionRate": "0.0002"}}}
        raise AssertionError(path)

    monkeypatch.setattr(bingx, "_request", fake_request)
    snap = bingx.fetch_research_account_snapshot()
    assert snap["recent_fill_status"] == "EMPTY"
    assert snap["recent_fill_financial_status"] == "NO_FILLS"
    assert snap["recent_fill_source"] == "ALL_FILL_ORDERS_EMPTY"
    assert snap["recent_realized_pnl_source"] == "ALL_FILL_ORDERS_EMPTY"
    assert snap["recent_fill_fee_total"] == 0.0
    assert snap["recent_fill_realized_pnl_total"] == 0.0


def test_fetch_research_account_snapshot_does_not_zero_partial_financial_fields(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "get_credentials", lambda: ("TEST_PUBLIC_KEY", "TEST_SECRET"))

    def fake_request(method, path, params=None, signed=True, **kwargs):
        if path == bingx.BALANCE_PATH:
            return {"code": 0, "data": [{"asset": "USDT", "balance": "100", "equity": "100", "availableMargin": "90", "usedMargin": "10", "freezedMargin": "0"}]}
        if path == bingx.ALL_FILL_ORDERS_PATH:
            return {"code": 0, "data": [
                {"tradeId": "T1", "orderId": "O1", "price": "100", "qty": "1", "realizedPnl": "1.5", "time": 1767225500000},
                {"tradeId": "T2", "orderId": "O2", "price": "101", "qty": "1", "realizedPnl": "0.5", "fee": "-0.02", "time": 1767225501000},
            ]}
        if path == bingx.INCOME_PATH:
            return {"code": 0, "data": []}
        if path == bingx.FORCE_ORDERS_PATH:
            return {"code": 0, "data": []}
        if path == bingx.POSITION_PATH:
            return {"code": 0, "data": []}
        if path == bingx.COMMISSION_RATE_PATH:
            return {"code": 0, "data": {"commission": {"takerCommissionRate": "0.0005", "makerCommissionRate": "0.0002"}}}
        raise AssertionError(path)

    monkeypatch.setattr(bingx, "_request", fake_request)
    snap = bingx.fetch_research_account_snapshot()
    assert snap["recent_fill_status"] == "OK"
    assert snap["recent_fill_financial_status"] == "PARTIAL_MISSING_FIELDS"
    assert snap["recent_fill_fee_total"] is None
    assert snap["recent_fill_realized_pnl_total"] == pytest.approx(2.0)
    assert snap["recent_realized_pnl_total"] == pytest.approx(2.0)
    assert snap["recent_realized_pnl_source"] == "ALL_FILL_ORDERS_PARTIAL_MISSING"
    assert snap["recent_fill_fee_status"] == "PARTIAL_MISSING_FIELD"
    assert snap["recent_fill_realized_pnl_status"] == "CONFIRMED"
    assert snap["recent_realized_pnl_source"] == "ALL_FILL_ORDERS_PARTIAL_MISSING"


def test_build_research_features_never_uses_unbounded_volume_tail_without_trigger_timestamp():
    from event_engine import research
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=25, freq="5min")
    df5 = pd.DataFrame({
        "timestamp": ts,
        "open": [100.0] * 25,
        "high": [101.0] * 25,
        "low": [99.0] * 25,
        "close": [100.0] * 25,
        "volume": [10.0] * 24 + [1000.0],
    })
    bar = {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 20.0}
    features = research.build_research_features(
        symbol="TEST-USDT", direction="LONG", zone={"zone_id": "Z", "top": 101.0, "btm": 99.0, "poi": 100.0},
        bar=bar, df_5m=df5
    )
    assert features["volume_ratio_5m20"] is None
    assert features["volume_ratio_5m20_source"] == "UNAVAILABLE_TRIGGER_TIMESTAMP_OR_20_BAR_BASELINE"


def test_fetch_research_account_snapshot_does_not_override_confirmed_fill_realized_with_income(monkeypatch):
    from event_engine import bingx
    monkeypatch.setattr(bingx, "get_credentials", lambda: ("TEST_PUBLIC_KEY", "TEST_SECRET"))

    def fake_request(method, path, params=None, signed=True, **kwargs):
        if path == bingx.BALANCE_PATH:
            return {"code": 0, "data": [{"asset": "USDT", "balance": "100", "equity": "100"}]}
        if path == bingx.ALL_FILL_ORDERS_PATH:
            return {"code": 0, "data": [
                {"tradeId": "T1", "orderId": "O1", "price": "100", "qty": "1", "realizedPnl": "1.5", "fee": None, "time": 1767225500000},
                {"tradeId": "T2", "orderId": "O2", "price": "101", "qty": "1", "realizedPnl": "0.5", "fee": "-0.02", "time": 1767225501000},
            ]}
        if path == bingx.INCOME_PATH:
            return {"code": 0, "data": [{"incomeType": "REALIZED_PNL", "income": "99.0", "time": 1767225502000, "tranId": "I99"}]}
        if path == bingx.FORCE_ORDERS_PATH:
            return {"code": 0, "data": []}
        if path == bingx.POSITION_PATH:
            return {"code": 0, "data": []}
        if path == bingx.COMMISSION_RATE_PATH:
            return {"code": 0, "data": {"commission": {"takerCommissionRate": "0.0005", "makerCommissionRate": "0.0002"}}}
        raise AssertionError(path)

    monkeypatch.setattr(bingx, "_request", fake_request)
    snap = bingx.fetch_research_account_snapshot()
    assert snap["recent_fill_realized_pnl_total"] == pytest.approx(2.0)
    assert snap["recent_realized_pnl_total"] == pytest.approx(2.0)
    assert snap["recent_realized_pnl_source"] == "ALL_FILL_ORDERS_PARTIAL_MISSING"


def test_touch_observation_does_not_change_when_future_5m_bars_are_appended():
    import pandas as pd
    ts = pd.date_range("2026-01-02T00:00:00Z", periods=30, freq="5min")
    base = pd.DataFrame({
        "timestamp": ts[:20], "open": [100.0] * 20, "high": [101.0] * 20,
        "low": [99.0] * 20, "close": [100.0] * 20, "volume": [100.0] * 20,
    })
    future = pd.DataFrame({
        "timestamp": ts[20:], "open": [100.0] * 10, "high": [200.0] * 10,
        "low": [1.0] * 10, "close": [150.0] * 10, "volume": [1_000_000.0] * 10,
    })
    event = {
        "timestamp": ts[19].isoformat(), "reason": "directional_candle_required",
        "entry_ref": 100.0, "touch_mode": "zone",
        "bar": {"timestamp": ts[19].isoformat(), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 200.0},
    }
    zone = {"zone_id": "Z_CAUSAL", "top": 101.0, "btm": 99.0, "poi": 100.0, "origin_ts_ms": int(ts[0].timestamp() * 1000), "start": 0}
    kwargs = dict(event=event, symbol="TEST-USDT", zone=zone, direction="LONG", df_1h=_df_1h(),
                  zone_visit_id="V1", scan_id="S1", decision_ts=ts[19].isoformat(), strategy_version="v1",
                  code_commit_sha="abc", provider="binance", source="test")
    a = research.build_observation_from_touch_event(df_5m=base, **kwargs)
    b = research.build_observation_from_touch_event(df_5m=pd.concat([base, future]), **kwargs)
    assert a["observation_ts"] == b["observation_ts"]
    for key in ("volume_ratio_5m20", "5m_atr14", "5m_return_15m_pct", "market_regime", "session_vwap_approx"):
        assert a["features"].get(key) == b["features"].get(key), key


def test_research_features_ignore_duplicate_market_bar_rows():
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=30, freq="5min")
    base = pd.DataFrame({
        "timestamp": ts, "close_time": ts + pd.Timedelta(minutes=5),
        "open": [100.0] * 30, "high": [101.0] * 30, "low": [99.0] * 30,
        "close": [100.0] * 30, "volume": [100.0] * 30,
    })
    duplicated = pd.concat([base, base.iloc[[10]]], ignore_index=True)
    zone = {"zone_id":"Z_DUP", "top":101.0, "btm":99.0, "poi":100.0, "origin_ts_ms":int(ts[0].timestamp()*1000), "start":0}
    bar = {"timestamp":ts[20].isoformat(), "open":100.0, "high":101.0, "low":99.0, "close":100.0, "volume":100.0}
    a = research.build_research_features(symbol="TEST-USDT", direction="LONG", zone=zone, bar=bar, df_5m=base, decision_ts=(ts[20]+pd.Timedelta(minutes=5)).isoformat())
    b = research.build_research_features(symbol="TEST-USDT", direction="LONG", zone=zone, bar=bar, df_5m=duplicated, decision_ts=(ts[20]+pd.Timedelta(minutes=5)).isoformat())
    for key in ("5m_atr14", "volume_ratio_5m20", "5m_return_15m_pct", "session_vwap_approx"):
        assert a.get(key) == b.get(key), key


def test_bar_index_keeps_ohlc_aligned_after_sort_and_deduplicate():
    import research_forward
    ts0 = pd.Timestamp("2026-01-01T00:00:00Z")
    df = pd.DataFrame([
        {"timestamp": ts0 + pd.Timedelta(minutes=10), "close_time": ts0 + pd.Timedelta(minutes=15), "open": 40.0, "high": 41.0, "low": 39.0, "close": 40.0},
        {"timestamp": ts0, "close_time": ts0 + pd.Timedelta(minutes=5), "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0},
        {"timestamp": ts0 + pd.Timedelta(minutes=5), "close_time": ts0 + pd.Timedelta(minutes=10), "open": 20.0, "high": 21.0, "low": 19.0, "close": 20.0},
        {"timestamp": ts0 + pd.Timedelta(minutes=5), "close_time": ts0 + pd.Timedelta(minutes=10, seconds=1), "open": 30.0, "high": 31.0, "low": 29.0, "close": 30.0},
    ])
    idx = research_forward._BarIndex(df)
    assert idx.n == 3
    assert idx.df["timestamp"].tolist() == [ts0, ts0 + pd.Timedelta(minutes=5), ts0 + pd.Timedelta(minutes=10)]
    assert idx.open.tolist() == [10.0, 30.0, 40.0]
    assert idx.high.tolist() == [11.0, 31.0, 41.0]
    assert idx.low.tolist() == [9.0, 29.0, 39.0]
    assert idx.close.tolist() == [10.0, 30.0, 40.0]
    assert idx.start_at_timestamp(int((ts0 + pd.Timedelta(minutes=5)).value)) == 1


def test_bar_index_derives_close_time_after_normalizing_numeric_epoch_ms():
    import research_forward
    ts0 = pd.Timestamp("2026-01-01T00:00:00Z")
    df = pd.DataFrame([
        {"timestamp": int(ts0.timestamp() * 1000), "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0},
    ])
    idx = research_forward._BarIndex(df)
    assert idx.n == 1
    assert pd.Timestamp(int(idx.close_ts_ns[0]), unit="ns", tz="UTC") == ts0 + pd.Timedelta(minutes=5)


def test_forward_invalid_timestamp_is_terminal_not_pending(tmp_path, monkeypatch):
    import json
    import research_forward
    from event_engine import research
    state_path = tmp_path / "research_outcome_state.json"
    obs_path = tmp_path / "zone_observations.jsonl"
    outcomes_path = tmp_path / "research_outcomes.jsonl"
    ts_bad = "1970-01-01T00:29:51.307799999Z"
    obs = {
        "observation_id": "OBS_BAD_TEMPORAL", "event_id": "E_BAD", "scan_id": "S_BAD",
        "event_type": "SIGNAL_CREATED", "symbol": "TEST-USDT", "direction": "LONG", "provider": "binance", "source": "test",
        "observation_ts": ts_bad, "source_event_ts": "2026-10-06T17:25:00Z", "reference_price": 100.0,
    }
    obs_path.write_text(json.dumps(obs) + "\n", encoding="utf-8")
    state_path.write_text(json.dumps({"schema_version": 2, "processed_observation_ids": [], "pending_observations_v1": {}}), encoding="utf-8")
    outcomes_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(research, "ZONE_OBSERVATIONS_PATH", obs_path)
    monkeypatch.setattr(research, "RESEARCH_OUTCOME_STATE_PATH", state_path)
    monkeypatch.setattr(research, "RESEARCH_OUTCOMES_PATH", outcomes_path)
    monkeypatch.setattr(research, "MARKET_BARS_5M_PATH", tmp_path / "market_bars_5m.jsonl")
    (tmp_path / "market_bars_5m.jsonl").write_text("", encoding="utf-8")
    # Provide a syntactically valid one-row index; temporal validation must fail
    # before any 24h path calculation and become a terminal invalid outcome.
    one = pd.DataFrame([{
        "timestamp": pd.Timestamp("2026-10-07T00:00:00Z"),
        "close_time": pd.Timestamp("2026-10-07T00:05:00Z"),
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0,
    }])
    monkeypatch.setattr(research_forward, "_load_bars", lambda symbols, observations=None: {"TEST-USDT|binance": one})
    monkeypatch.setattr(research_forward.pd.Timestamp, "now", lambda *args, **kwargs: pd.Timestamp("2026-10-07T12:00:00Z"))
    ready, _ = research_forward.update_outcomes(write=True)
    assert ready == 0 or ready == 1
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert "OBS_BAD_TEMPORAL" in set(state.get("processed_observation_ids", [])) or "OBS_BAD_TEMPORAL" not in state.get("pending_observations_v1", {})
    rows = [json.loads(x) for x in outcomes_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert rows and rows[-1]["outcome_class"] == "INVALID_RESEARCH_OBSERVATION"


def test_bar_index_aliases_reuse_same_frame_but_keep_provider_histories_separate():
    ts = pd.date_range("2026-01-01", periods=20, freq="5min", tz="UTC")
    close = [100.0 + i for i in range(len(ts))]
    frame = pd.DataFrame({
        "timestamp": ts,
        "close_time": ts + pd.Timedelta(minutes=5),
        "open": close,
        "high": [x + 1 for x in close],
        "low": [x - 1 for x in close],
        "close": close,
        "volume": [1000.0] * len(ts),
    })
    other_provider = frame.copy()
    indexed = _build_bar_indexes({
        "TEST-USDT|binance": frame,
        "TEST-USDT": frame,
        "TEST-USDT|bingx": other_provider,
    })
    assert indexed["TEST-USDT|binance"] is indexed["TEST-USDT"]
    assert indexed["TEST-USDT|bingx"] is not indexed["TEST-USDT|binance"]
    assert indexed["TEST-USDT|binance"].n == indexed["TEST-USDT|bingx"].n == 20


def test_forward_path_gap_counts_missing_first_bar_at_aligned_observation_boundary():
    import research_forward

    observation = pd.Timestamp("2026-10-20T10:05:00Z")
    target = pd.Timestamp("2026-10-20T10:20:00Z")

    def bars_at(minutes):
        rows = []
        for minute in minutes:
            ts = observation + pd.Timedelta(minutes=minute)
            rows.append({
                "timestamp": ts, "close_time": ts + pd.Timedelta(minutes=5),
                "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0,
            })
        return pd.DataFrame(rows)

    complete = bars_at([0, 5, 10])
    missing_first = bars_at([5, 10])
    assert research_forward._path_gap_count(complete, observation, target, "CLOSED_5M_TRIGGER_CLOSE") == 0
    assert research_forward._path_gap_count(missing_first, observation, target, "CLOSED_5M_TRIGGER_CLOSE") == 1

    complete_idx = research_forward._BarIndex(complete)
    missing_idx = research_forward._BarIndex(missing_first)
    assert research_forward._path_gap_count_indexed(complete_idx, observation.value, target.value, "CLOSED_5M_TRIGGER_CLOSE") == 0
    assert research_forward._path_gap_count_indexed(missing_idx, observation.value, target.value, "CLOSED_5M_TRIGGER_CLOSE") == 1


def test_forward_path_gap_ceil_boundary_for_non_aligned_observation():
    import research_forward

    observation = pd.Timestamp("2026-10-20T10:05:01Z")
    target = pd.Timestamp("2026-10-20T10:20:00Z")
    rows = []
    for minute in [10, 15]:
        ts = pd.Timestamp("2026-10-20T10:00:00Z") + pd.Timedelta(minutes=minute)
        rows.append({"timestamp": ts, "close_time": ts + pd.Timedelta(minutes=5),
                     "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0})
    frame = pd.DataFrame(rows)
    # 10:10 is the first eligible candle after 10:05:01, so no gap should be reported.
    assert research_forward._path_gap_count(frame, observation, target, "CLOSED_5M_TRIGGER_CLOSE") == 0
    index = research_forward._BarIndex(frame)
    assert research_forward._path_gap_count_indexed(index, observation.value, target.value, "CLOSED_5M_TRIGGER_CLOSE") == 0


def test_deferred_account_context_refreshes_prebuilt_shadow_snapshot_for_both_journals(tmp_path, monkeypatch):
    import json
    from event_engine import research

    for name in [
        "ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH",
        "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH",
        "COUNTERFACTUAL_EXPERIMENTS_PATH", "ACCOUNT_CONTEXT_PATH",
    ]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)

    df = _df_1h()
    ts = pd.Timestamp("2026-01-03T00:05:00Z")
    bar = {"timestamp": ts, "open": 101.0, "high": 105.0, "low": 99.0, "close": 104.0, "volume": 2000.0}
    zone = {"zone_id": "Z_AC_SHADOW", "top": 105.0, "btm": 95.0, "poi": 100.0,
            "origin_ts_ms": int(df["timestamp"].iloc[0].timestamp() * 1000), "age_bars": 10}
    stale_snapshot = {"experiments": {"CF_CORRELATION": {"status": "CONTEXT_UNAVAILABLE"}}, "applied": False}
    signal = {
        "event_id": "E_AC_SHADOW", "symbol": "TEST-USDT", "type": "LONG",
        "trigger_bar_time": ts.isoformat(), "decision_boundary_ts": "2026-01-03T00:10:00Z",
        "entry": 104.0, "sl": 93.6, "tp1": 107.12, "tp2": 110.24,
        "zone": zone, "zone_visit": {"visit_id": "V_AC_SHADOW", "touch_count_before_trigger": 0},
        "entry_bar": bar, "previous_bar": {}, "target": {"obstacle_price": 120.0},
        "trigger": {"zone_trigger_mode": "zone"}, "shadow_experiments": stale_snapshot,
    }
    account = {"account_context_id": "AC_SHADOW", "captured_at_ms": int(ts.timestamp() * 1000),
               "persisted": True, "positions": []}
    calls = []

    def build_snapshot(signal_arg, *, df_5m, df_1h, account_context, decision_ts):
        calls.append((account_context, decision_ts))
        status = "NO_OPEN_PEERS" if account_context is not None else "CONTEXT_UNAVAILABLE"
        return {"experiments": {"CF_CORRELATION": {"status": status}}, "applied": False}

    monkeypatch.setattr(research.shadow, "build_entry_snapshot", build_snapshot)
    result = research.record_scan_symbol(
        scan_id="S_AC_SHADOW", symbol="TEST-USDT", strategy_version="v1", code_commit_sha="abc",
        provider="binance", source="binance_spot", bars_1h=df.to_dict("records"), bars_5m=[bar], df_1h=df,
        demand=[zone], supply=[], diagnostics={"touch_events": [], "rearm_events": [], "zones": {}},
        symbol_state={}, signals=[signal], decision_ts="2026-01-03T00:10:00Z", account_context=account,
    )
    assert result["observations"] == 1
    assert calls and calls[0][0]["account_context_id"] == "AC_SHADOW"
    assert signal["shadow_experiments"]["experiments"]["CF_CORRELATION"]["status"] == "NO_OPEN_PEERS"

    observations = [json.loads(line) for line in (tmp_path / "zone_observations.jsonl").read_text().splitlines()]
    counterfactuals = [json.loads(line) for line in (tmp_path / "counterfactual_experiments.jsonl").read_text().splitlines()]
    assert observations[0]["features"]["shadow_experiments"]["experiments"]["CF_CORRELATION"]["status"] == "NO_OPEN_PEERS"
    assert counterfactuals[0]["snapshot"]["experiments"]["CF_CORRELATION"]["status"] == "NO_OPEN_PEERS"


def test_non_batch_scan_does_not_consume_bars_when_observation_write_fails(tmp_path: Path, monkeypatch):
    """A failed observation append must leave source-bar cursors untouched."""
    for name in [
        "ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH",
        "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH",
    ]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    monkeypatch.setattr(research, "RESEARCH_ENABLED", True)
    monkeypatch.setattr(research, "_PERSISTENCE_BATCH", None)
    monkeypatch.setattr(research, "_OBSERVATION_SEEN_IDS", None)
    monkeypatch.setattr(research, "_OBSERVATION_SEEN_IDS_PATH", None)
    monkeypatch.setattr(research, "_observation_from_signal", lambda signal, **kwargs: {
        "observation_id": "OBS_WRITE_FAIL", "event_type": "SIGNAL_CREATED", "symbol": "AAA-USDT",
    })
    monkeypatch.setattr(research.shadow, "build_entry_snapshot", lambda *args, **kwargs: {})
    monkeypatch.setattr(research, "record_counterfactual_snapshot", lambda *args, **kwargs: None)
    persisted_bars = []
    monkeypatch.setattr(research, "persist_market_bars", lambda *args, **kwargs: persisted_bars.append(args) or 1)

    original_append = research._append_jsonl_locked

    def fail_observation_append(path, rows):
        if path == research.ZONE_OBSERVATIONS_PATH:
            raise OSError("simulated observation write failure")
        return original_append(path, rows)

    monkeypatch.setattr(research, "_append_jsonl_locked", fail_observation_append)
    source_bar = {
        "timestamp": "2026-01-01T00:00:00+00:00", "open": 100.0,
        "high": 101.0, "low": 99.0, "close": 100.5, "volume": 10.0,
    }
    result = research.record_scan_symbol(
        scan_id="SCAN_WRITE_FAIL", symbol="AAA-USDT", strategy_version="v1",
        code_commit_sha="abc", provider="binance", source="test",
        bars_1h=[source_bar], bars_5m=[], df_1h=pd.DataFrame(), demand=[], supply=[],
        diagnostics={}, symbol_state={}, signals=[{"event_id": "EVT_WRITE_FAIL", "symbol": "AAA-USDT"}],
        persist_bars_for_forward=True,
    )

    assert result["observations"] == 0
    assert result["bars_1h"] == result["bars_5m"] == 0
    assert persisted_bars == []
    assert not (tmp_path / "research_bar_cursors.json").exists()


def test_penetration_70_to_100_is_recorded_as_shadow_priority_for_long_and_short():
    long_zone = {"zone_id": "Z_LONG", "top": 105.0, "btm": 95.0, "poi": 100.0}
    long_bar = {"timestamp": "2026-01-02T00:00:00Z", "open": 104.0, "high": 105.0, "low": 96.0, "close": 100.0, "volume": 100.0}
    long_features = research.build_research_features(
        symbol="AAA-USDT", direction="LONG", zone=long_zone, bar=long_bar,
        df_1h=_df_1h(), touch_count_before_trigger=0, structure_room_r=1.0,
    )
    assert long_features["zone_penetration_ratio"] == pytest.approx(0.9)
    assert long_features["shadow_penetration_70_100pct"] is True
    assert long_features["shadow_penetration_priority"] == "HIGH"
    assert long_features["shadow_penetration_priority_applied"] is False

    short_zone = {"zone_id": "Z_SHORT", "top": 105.0, "btm": 95.0, "poi": 100.0}
    short_bar = {"timestamp": "2026-01-02T00:00:00Z", "open": 96.0, "high": 104.0, "low": 95.0, "close": 100.0, "volume": 100.0}
    short_features = research.build_research_features(
        symbol="AAA-USDT", direction="SHORT", zone=short_zone, bar=short_bar,
        df_1h=_df_1h(), touch_count_before_trigger=0, structure_room_r=1.0,
    )
    assert short_features["zone_penetration_ratio"] == pytest.approx(0.9)
    assert short_features["shadow_penetration_70_100pct"] is True
    assert short_features["shadow_penetration_priority"] == "HIGH"
    assert short_features["shadow_penetration_priority_applied"] is False


def test_penetration_priority_remains_normal_outside_70_to_100_percent():
    zone = {"zone_id": "Z_LONG", "top": 105.0, "btm": 95.0, "poi": 100.0}
    bar = {"timestamp": "2026-01-02T00:00:00Z", "open": 104.0, "high": 105.0, "low": 103.0, "close": 104.0, "volume": 100.0}
    features = research.build_research_features(
        symbol="AAA-USDT", direction="LONG", zone=zone, bar=bar,
        df_1h=_df_1h(), touch_count_before_trigger=0, structure_room_r=1.0,
    )
    assert features["zone_penetration_ratio"] == pytest.approx(0.2)
    assert features["shadow_penetration_70_100pct"] is False
    assert features["shadow_penetration_priority"] == "NORMAL"
    assert features["shadow_penetration_priority_applied"] is False


def test_pre_entry_utc_session_vwap_uses_only_closed_bars_at_decision_boundary():
    from event_engine import research

    ts = pd.to_datetime([
        "2026-11-08T09:50:00Z",
        "2026-11-08T09:55:00Z",
        "2026-11-08T10:00:00Z",
    ], utc=True)
    bars = pd.DataFrame([
        {"timestamp": ts[0], "close_time": ts[0] + pd.Timedelta(minutes=5), "open": 99.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 10.0},
        {"timestamp": ts[1], "close_time": ts[1] + pd.Timedelta(minutes=5), "open": 100.0, "high": 103.0, "low": 99.0, "close": 102.0, "volume": 20.0},
        # This candle closes after the decision boundary and must not leak.
        {"timestamp": ts[2], "close_time": ts[2] + pd.Timedelta(minutes=5), "open": 102.0, "high": 200.0, "low": 1.0, "close": 150.0, "volume": 10_000.0},
    ])
    decision_ts = "2026-11-08T10:00:00Z"
    features = research._derive_time_series_features(
        direction="LONG", df_5m=bars, df_1h=pd.DataFrame(),
        decision_ts=decision_ts, btc_df_5m=pd.DataFrame(), btc_df_1h=pd.DataFrame(),
    )
    first_typical = (101.0 + 99.0 + 100.0) / 3.0
    second_typical = (103.0 + 99.0 + 102.0) / 3.0
    expected = (first_typical * 10.0 + second_typical * 20.0) / 30.0
    assert features["session_vwap_kind"] == "PARTIAL_UTC_DAY_TP_VWAP"
    assert features["session_vwap_coverage"] == "PARTIAL"
    assert features["session_vwap_approx"] == pytest.approx(expected)
    assert features["btc_return_1h_pct"] is None


def test_record_scan_symbol_does_not_attach_account_context_captured_after_event_boundary(tmp_path: Path, monkeypatch):
    for name in [
        "ZONE_OBSERVATIONS_PATH", "MARKET_BARS_1H_PATH", "MARKET_BARS_5M_PATH",
        "RESEARCH_BAR_CURSORS_PATH", "RESEARCH_MANIFEST_PATH", "RESEARCH_ERRORS_PATH",
        "ACCOUNT_CONTEXT_PATH",
    ]:
        monkeypatch.setattr(research, name, tmp_path / getattr(research, name).name)
    df = _df_1h()
    ts = pd.Timestamp("2026-01-03T00:05:00Z")
    bar = {"timestamp": ts, "open": 101.0, "high": 105.0, "low": 99.0, "close": 104.0, "volume": 2000.0}
    zone = {"zone_id": "Z_LATE_AC", "top": 105.0, "btm": 95.0, "poi": 100.0,
            "origin_ts_ms": int(df["timestamp"].iloc[0].timestamp() * 1000), "age_bars": 10}
    signal = {
        "event_id": "E_LATE_AC", "symbol": "TEST-USDT", "type": "LONG",
        "trigger_bar_time": ts.isoformat(), "decision_boundary_ts": "2026-01-03T00:10:00Z",
        "entry": 104.0, "sl": 93.6, "tp1": 107.12, "tp2": 110.24,
        "zone": zone, "zone_visit": {"visit_id": "V_LATE_AC", "touch_count_before_trigger": 0},
        "entry_bar": bar,
    }
    late_capture = pd.Timestamp("2026-01-03T00:11:00Z")
    account = {
        "account_context_id": "AC_TOO_LATE", "captured_at": late_capture.isoformat(),
        "captured_at_ms": int(late_capture.timestamp() * 1000), "equity": 120.0,
        "available_margin": 100.0,
    }
    research.record_scan_symbol(
        scan_id="SCAN_LATE_AC", symbol="TEST-USDT", strategy_version="v1", code_commit_sha="abc",
        provider="binance", source="binance_spot", bars_1h=df.to_dict("records"), bars_5m=[bar], df_1h=df,
        demand=[zone], supply=[], diagnostics={"touch_events": [], "rearm_events": [], "zones": {}},
        symbol_state={}, signals=[signal], decision_ts="2026-01-03T00:15:45Z", account_context=account,
    )
    rows = [json.loads(line) for line in (tmp_path / "zone_observations.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["account_context_id"] is None
    assert rows[0]["account_context_status"] == "NOT_AVAILABLE_AT_DECISION"
    assert rows[0]["account_context_persisted"] is False
    assert rows[0]["account_context_age_ms_at_decision"] is None
    assert "account_equity" not in rows[0]["features"]


def test_matured_gapped_72h_observation_is_finalized_with_censored_path(tmp_path: Path, monkeypatch):
    import research_forward

    obs = {
        "observation_id": "OBS_GAPPED_72H", "event_id": "EVT_GAPPED_72H",
        "scan_id": "SCAN_GAPPED_72H", "event_type": "SIGNAL_CREATED",
        "symbol": "EQUITY-USDT", "provider": "bingx", "source": "bingx_equity",
        "direction": "LONG", "observation_ts": "2026-01-01T00:00:00Z",
        "reference_price": 100.0, "decision_boundary_kind": "CLOSED_5M_EVENT_CLOSE",
    }
    obs_path = tmp_path / "zone_observations.jsonl"
    bars_path = tmp_path / "market_bars_5m.jsonl"
    outcomes_path = tmp_path / "research_outcomes.jsonl"
    state_path = tmp_path / "research_outcome_state.json"
    monkeypatch.setattr(research_forward.research, "ZONE_OBSERVATIONS_PATH", obs_path)
    monkeypatch.setattr(research_forward.research, "MARKET_BARS_5M_PATH", bars_path)
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOMES_PATH", outcomes_path)
    monkeypatch.setattr(research_forward.research, "RESEARCH_OUTCOME_STATE_PATH", state_path)
    monkeypatch.setattr(research_forward.research, "RESEARCH_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(research_forward.research, "COUNTERFACTUAL_EXPERIMENTS_PATH", tmp_path / "counterfactual_experiments.jsonl")
    obs_path.write_text(json.dumps(obs) + "\n", encoding="utf-8")

    start = pd.Timestamp(obs["observation_ts"])
    bars = []
    for i in range(864):
        if i == 600:  # one missing 5m candle at hour 50
            continue
        ts = start + pd.Timedelta(minutes=5 * i)
        bars.append({
            "symbol": obs["symbol"], "provider": obs["provider"],
            "timestamp": ts.isoformat(),
            "close_time": (ts + pd.Timedelta(minutes=5)).isoformat(),
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1.0,
        })
    bars_path.write_text("\n".join(json.dumps(row) for row in bars) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        research_forward.pd.Timestamp, "now",
        lambda *a, **k: pd.Timestamp("2026-01-04T01:00:00Z"),
    )

    ready, total = research_forward.update_outcomes(write=True)

    assert (ready, total) == (1, 1)
    outcome = json.loads(outcomes_path.read_text(encoding="utf-8").splitlines()[0])
    assert outcome["forward_path_complete_24h"] is True
    assert outcome["forward_path_complete_72h"] is False
    assert outcome["censored_path_4320m"] is True
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert "OBS_GAPPED_72H" not in state[research_forward.PENDING_OBSERVATIONS_STATE_KEY]
    assert "OBS_GAPPED_72H" in state["processed_observation_ids"]

    # A subsequent 5-minute run must treat False as a terminal censored result,
    # not migrate it back to pending or append duplicate outcome/experiment rows.
    ready_again, total_again = research_forward.update_outcomes(write=True)
    assert (ready_again, total_again) == (0, 1)
    outcome_rows = [json.loads(line) for line in outcomes_path.read_text(encoding="utf-8").splitlines()]
    counterfactual_path = tmp_path / "counterfactual_experiments.jsonl"
    counterfactual_rows = [json.loads(line) for line in counterfactual_path.read_text(encoding="utf-8").splitlines()]
    assert len(outcome_rows) == 1
    assert len(counterfactual_rows) == 1
    state_again = json.loads(state_path.read_text(encoding="utf-8"))
    assert "OBS_GAPPED_72H" not in state_again[research_forward.PENDING_OBSERVATIONS_STATE_KEY]
    assert "OBS_GAPPED_72H" in state_again["processed_observation_ids"]
