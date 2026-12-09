from __future__ import annotations

import os

import pytest

# Unit tests must never make signed calls to the live exchange, even when a
# developer shell or CI job exports production credentials. Individual tests
# that need exchange behavior mock the request layer and can still test it.
os.environ["ZONE_ENGINE_TESTS_ISOLATED"] = "1"


@pytest.fixture(autouse=True)
def isolate_repository_research_data(monkeypatch, tmp_path):
    """Never allow pytest research tests to mutate the repository's production data/."""
    from event_engine import research, bingx, telemetry, tracker
    # Default deterministic unit-test account mode is one-way; tests that exercise
    # hedge mode explicitly override the cache or mock position_side_param.
    bingx._POSITION_MODE_CACHE.update({"ts": 9999999999, "dual": False})
    # Tracker unit tests must not make live public MARK_PRICE requests.
    # Endpoint behavior is covered by dedicated bingx tests with a mocked request.
    monkeypatch.setattr(tracker, "fetch_mark_price_klines", lambda *args, **kwargs: [])

    runtime_data = tmp_path / "research-data"
    runtime_data.mkdir(parents=True, exist_ok=True)
    (runtime_data / "active_trades.json").write_text("{}", encoding="utf-8")
    (runtime_data / "event_execution_claims.json").write_text("{}", encoding="utf-8")

    # Telemetry is imported by run_once, tracker, and several test modules. Isolate
    # its shared module-level paths globally, not only in test_all.py, so any test
    # that exercises reconciliation cannot append to the restored production journal.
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
    # The durable income cursor is runtime research state too; keep it inside
    # each test's isolated data directory instead of the repository checkout.
    monkeypatch.setattr(bingx, "INCOME_CURSOR_PATH", runtime_data / "research_income_cursor.json")

    # Do not create any other runtime data up-front: individual tests may intentionally
    # construct their own tmp/data directory for retention-policy assertions.
    research_paths = {
        "DATA_DIR": runtime_data,
        "ZONE_OBSERVATIONS_PATH": runtime_data / "zone_observations.jsonl",
        "ENTRY_DECISIONS_PATH": runtime_data / "entry_decisions.jsonl",
        "MARKET_BARS_1H_PATH": runtime_data / "market_bars_1h.jsonl",
        "MARKET_BARS_5M_PATH": runtime_data / "market_bars_5m.jsonl",
        "MARK_PRICE_BARS_1M_PATH": runtime_data / "mark_price_bars_1m.jsonl",
        "MARK_PRICE_BARS_5M_PATH": runtime_data / "mark_price_bars_5m.jsonl",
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
