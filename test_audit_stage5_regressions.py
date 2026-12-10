from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


MODULE_PATH = Path("event_engine/research_cache_backtest.py")


def _load_backtest_module():
    spec = importlib.util.spec_from_file_location("audit_research_cache_backtest", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_engine_version_is_advanced_from_stage5_baseline():
    from event_engine.version import ENGINE_VERSION

    assert ENGINE_VERSION == "5.5.44"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"stop_pct": -1.0}, "stop_pct"),
        ({"fee_rate": -0.001}, "fee_rate"),
        ({"slippage_bps": -1.0}, "slippage_bps"),
        ({"frac1": 0.7, "frac2": 0.4}, "sum to 1.0"),
        ({"tp1": 6.0, "tp2": 3.0}, "0 < tp1 < tp2"),
        ({"stop_pct": 100.0}, "stop_pct"),
    ],
)
def test_backtest_rejects_invalid_execution_grid_parameters(overrides, message):
    module = _load_backtest_module()
    config = {
        "tp1": 3.0, "tp2": 6.0, "frac1": 0.5, "frac2": 0.5,
        "stop_pct": 10.0, "fee_rate": 0.0005, "slippage_bps": 0.0,
    }
    config.update(overrides)
    with pytest.raises(ValueError, match=message):
        module._validate_replay_config(**config)


def test_backtest_aggregate_uses_true_median_for_even_trade_count(tmp_path):
    module = _load_backtest_module()
    entries_path = tmp_path / "entries.jsonl"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    output_path = tmp_path / "grid.csv"
    entries = [
        {"event_id": "E1", "symbol": "AAA-USDT", "direction": "LONG", "entry_ts_ms": 1_000, "entry_price": 100.0},
        {"event_id": "E2", "symbol": "BBB-USDT", "direction": "LONG", "entry_ts_ms": 2_000, "entry_price": 100.0},
    ]
    entries_path.write_text("".join(json.dumps(row) + "\n" for row in entries), encoding="utf-8")
    candles = [
        ("AAAUSDT", {"symbol": "AAA-USDT", "timestamp": 1_000, "open": 100.0, "high": 101.0, "low": 100.0, "close": 101.0}),
        ("BBBUSDT", {"symbol": "BBB-USDT", "timestamp": 2_000, "open": 100.0, "high": 102.0, "low": 100.0, "close": 102.0}),
    ]
    for cache_symbol, candle in candles:
        cache_path = cache_dir / f"{cache_symbol}__mark_price__1m.jsonl"
        cache_path.write_text(json.dumps(candle) + "\n", encoding="utf-8")

    assert module.run_grid(
        entries_path, cache_dir, output_path, source="mark_price", stop_pct=10.0,
        fee_rate=0.0005, slippage_bps=0.0, be_after_tp1=True,
    ) == 0
    aggregate_path = output_path.with_name("grid_aggregate.json")
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    row = next(
        item for item in aggregate["results"]
        if item["tp1_pct"] == 2.0 and item["tp2_pct"] == 4.0
        and item["tp1_fraction"] == 0.5 and item["tp2_fraction"] == 0.5
    )
    assert row["trades"] == 2
    # The first entry remains marked at +1%; the second reaches TP1 at +2%
    # and closes half the position. The true median averages those two net
    # outcomes; the previous upper-middle implementation returned only E2.
    assert row["median_net_return_pct"] == pytest.approx(1.43725)
