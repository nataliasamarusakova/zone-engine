from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
import logging
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from event_engine import shadow

log = logging.getLogger("event_engine.research")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

RESEARCH_ENABLED = os.environ.get("RESEARCH_ENABLED", "true").lower() == "true"
RESEARCH_SCHEMA_VERSION = 3

ZONE_OBSERVATIONS_PATH = DATA_DIR / "zone_observations.jsonl"
ENTRY_DECISIONS_PATH = DATA_DIR / "entry_decisions.jsonl"
MARKET_BARS_1H_PATH = DATA_DIR / "market_bars_1h.jsonl"
MARKET_BARS_5M_PATH = DATA_DIR / "market_bars_5m.jsonl"
MARK_PRICE_BARS_1M_PATH = DATA_DIR / "mark_price_bars_1m.jsonl"
MARK_PRICE_BARS_5M_PATH = DATA_DIR / "mark_price_bars_5m.jsonl"
RESEARCH_BAR_CURSORS_PATH = DATA_DIR / "research_bar_cursors.json"
RESEARCH_MANIFEST_PATH = DATA_DIR / "research_manifest.json"
RESEARCH_ERRORS_PATH = DATA_DIR / "research_persistence_errors.jsonl"
RESEARCH_OUTCOMES_PATH = DATA_DIR / "research_outcomes.jsonl"
RESEARCH_OUTCOME_STATE_PATH = DATA_DIR / "research_outcome_state.json"
COUNTERFACTUAL_EXPERIMENTS_PATH = DATA_DIR / "counterfactual_experiments.jsonl"
MARKET_CONTEXT_PATH = DATA_DIR / "market_context.jsonl"
ACCOUNT_CONTEXT_PATH = DATA_DIR / "account_context.jsonl"

INITIAL_1H_BARS = max(1, int(os.environ.get("RESEARCH_INITIAL_1H_BARS", "1000")))
INITIAL_5M_BARS = max(1, int(os.environ.get("RESEARCH_INITIAL_5M_BARS", "24")))
NEAREST_APPROACH_MAX_PCT = max(0.0, float(os.environ.get("RESEARCH_NEAREST_APPROACH_MAX_PCT", "1.0")))

# Frozen discovery thresholds for the SHORT-entry shadow experiment. These fields
# are observational only and never block or alter production execution. Changing
# them intentionally changes the experiment specification and therefore must be
# accompanied by a new code revision / experiment version.
SHADOW_SHORT_FILTER_EXPERIMENT = "short_entry_filters_v1"
SHADOW_SHORT_BODY_TO_RANGE_GT = 0.70
SHADOW_SHORT_LOWER_WICK_LT = 0.05
SHADOW_SHORT_BTC_EMA50_GT_025 = 0.25
SHADOW_SHORT_BTC_EMA50_GT_050 = 0.50

_OBSERVATION_SEEN_IDS: set[str] | None = None
_OBSERVATION_SEEN_IDS_PATH: str | None = None
_OBSERVATION_SEEN_LOCK = threading.RLock()
_COUNTERFACTUAL_SEEN_IDS: set[str] | None = None
_COUNTERFACTUAL_SEEN_LOCK = threading.RLock()

# Market-bar journals can contain hundreds of thousands of JSONL rows. Research
# flushes append in several batches; rebuild the deduplication index only when
# the backing file changes. The OS file lock remains the cross-process authority.
_MARKET_BAR_INDEX_CACHE: dict[str, dict[str, Any]] = {}
_MARKET_BAR_INDEX_LOCK = threading.RLock()

# Enabled only around the single-threaded post-execution research flush. This
# batches fsync-heavy research writes without changing the live signal/order path.
_PERSISTENCE_BATCH: dict[str, Any] | None = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_timestamp(value: Any) -> pd.Timestamp | None:
    """Parse ISO or epoch ns/us/ms/s timestamps deterministically as UTC."""
    if value is None:
        return None
    try:
        if isinstance(value, pd.Timestamp):
            ts = value
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            numeric = float(value)
            if not math.isfinite(numeric):
                return None
            magnitude = abs(numeric)
            unit = (
                "ns" if magnitude >= 1e17 else
                "us" if magnitude >= 1e14 else
                "ms" if magnitude >= 1e11 else
                "s" if magnitude >= 1e8 else None
            )
            ts = pd.to_datetime(value, unit=unit, utc=True) if unit else pd.to_datetime(value, utc=True)
        else:
            text = str(value).strip()
            if not text:
                return None
            numeric = pd.to_numeric(text, errors="coerce")
            if pd.notna(numeric):
                numeric = float(numeric)
                magnitude = abs(numeric)
                unit = (
                    "ns" if magnitude >= 1e17 else
                    "us" if magnitude >= 1e14 else
                    "ms" if magnitude >= 1e11 else
                    "s" if magnitude >= 1e8 else None
                )
                ts = pd.to_datetime(numeric, unit=unit, utc=True) if unit else pd.to_datetime(text, utc=True)
            else:
                ts = pd.to_datetime(text, utc=True)
        if pd.isna(ts):
            return None
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts
    except Exception:
        return None

def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def sanitize(value: Any) -> Any:
    """Convert pandas/numpy values and non-finite floats to JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [sanitize(v) for v in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return sanitize(value.item())
        except Exception:
            pass
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def stable_id(*parts: Any, prefix: str = "") -> str:
    raw = "|".join("" if part is None else str(part) for part in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest().upper()[:24]
    return f"{prefix}{digest}" if prefix else digest


def bar_id(symbol: str, timeframe: str, ts: Any, provider: str = "") -> str:
    return stable_id(str(symbol).upper(), str(timeframe).lower(), str(ts), str(provider).lower(), prefix="BAR_")


def observation_id(event_type: str, symbol: str, direction: str, zone_id: str, ts: Any, *, visit_id: str = "") -> str:
    parsed = _parse_timestamp(ts)
    canonical_ts = parsed.isoformat() if parsed is not None else str(ts)
    return stable_id(
        "observation-v1", event_type, str(symbol).upper(), str(direction).upper(), zone_id, visit_id, canonical_ts,
        prefix="OBS_",
    )


def decision_id(scan_id: str, event_id: str, stage: str, reason: str, attempt_id: str | None = None) -> str:
    return stable_id(
        "decision-v1", scan_id, event_id, stage, reason, attempt_id or "", prefix="DEC_"
    )


def _lock_path(path: Path) -> Path:
    return path.with_name(path.name + ".lock")


class _FileLock:
    def __init__(self, path: Path) -> None:
        self.path = _lock_path(path)
        self.handle = None

    def __enter__(self) -> "_FileLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+")
        fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.handle is not None:
            try:
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            finally:
                self.handle.close()


def _append_jsonl_locked(path: Path, records: Iterable[dict[str, Any]]) -> int:
    rows = [sanitize(r) for r in records]
    if not rows:
        return 0
    with _FileLock(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    return len(rows)


def _market_bar_identity(row: dict[str, Any]) -> tuple[str, str, str, str]:
    """Stable identity for a market bar, independent of the journaling attempt."""
    return (
        str(row.get("symbol", "")).upper(),
        str(row.get("timeframe", "")).lower(),
        str(row.get("provider", "")).lower(),
        str(row.get("timestamp", "")),
    )


def market_bar_stream_key(symbol: str, timeframe: str, provider: str) -> tuple[str, str, str]:
    """Return the canonical key used for one symbol/timeframe/provider bar stream."""
    return (str(symbol).upper(), str(timeframe).lower(), str(provider).lower())


def load_market_bar_streams(
    stream_keys: Iterable[tuple[str, str, str]],
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Load selected persisted bar streams in one pass over their JSONL journals.

    This is intentionally a batch operation: deferred research may process dozens
    of symbols, and opening/scanning the full journal once per symbol would turn
    history reconstruction into avoidable O(symbols * file_size) I/O.
    """
    wanted = {market_bar_stream_key(*key) for key in stream_keys}
    wanted = {key for key in wanted if key[1] in {"5m", "1h"}}
    if not wanted:
        return {}

    paths = {
        "5m": MARKET_BARS_5M_PATH,
        "1h": MARKET_BARS_1H_PATH,
    }
    result: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {key: {} for key in wanted}
    for timeframe, path in paths.items():
        timeframe_keys = {key for key in wanted if key[1] == timeframe}
        if not timeframe_keys or not path.exists():
            continue
        with _FileLock(path):
            with path.open("r", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, 1):
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        row = json.loads(text)
                    except json.JSONDecodeError:
                        log.warning("[RESEARCH_BAR_HISTORY] skipping malformed row path=%s line=%d", path.name, line_no)
                        continue
                    if not isinstance(row, dict):
                        continue
                    key = market_bar_stream_key(
                        str(row.get("symbol") or ""),
                        str(row.get("timeframe") or ""),
                        str(row.get("provider") or ""),
                    )
                    if key not in timeframe_keys:
                        continue
                    ts = _parse_timestamp(row.get("timestamp"))
                    if ts is None:
                        log.warning("[RESEARCH_BAR_HISTORY] skipping row with invalid timestamp path=%s line=%d", path.name, line_no)
                        continue
                    normalized = dict(row)
                    normalized["timestamp"] = ts.isoformat()
                    result[key][ts.isoformat()] = normalized

    # Every dictionary key above is already a normalized UTC ISO-8601 string
    # produced by ``Timestamp.isoformat()``. Lexicographic ordering therefore
    # preserves chronological ordering and avoids parsing every timestamp a
    # second time merely to sort the stream.
    return {
        key: [rows[stamp] for stamp in sorted(rows)]
        for key, rows in result.items()
    }


def merge_market_bar_history(
    persisted_bars: Iterable[dict[str, Any]] | None,
    current_bars: Iterable[dict[str, Any]] | None,
    *,
    timeframe: str,
) -> list[dict[str, Any]]:
    """Merge persisted and current exchange bars; current rows win on timestamp.

    The merge is causal only when consumed through ``_closed_market_frame``,
    which filters by each observation's decision boundary. Do not truncate the
    result to the current REST response length.
    """
    tf = str(timeframe).lower()
    if tf not in {"5m", "1h"}:
        raise ValueError(f"unsupported market-bar timeframe: {timeframe}")
    merged: dict[str, dict[str, Any]] = {}
    for source in (persisted_bars or [], current_bars or []):
        for raw in source:
            if not isinstance(raw, dict):
                continue
            ts = _parse_timestamp(raw.get("timestamp"))
            if ts is None:
                continue
            row = dict(raw)
            row["timestamp"] = ts.isoformat()
            # Persisted close_time values are commonly ISO strings while fresh
            # Binance REST rows carry epoch milliseconds. Normalize both fields
            # at merge time so downstream pandas consumers never receive a mixed
            # object column with ambiguous epoch units.
            close_ts = _parse_timestamp(row.get("close_time"))
            if close_ts is not None:
                row["close_time"] = close_ts.isoformat()
            existing = merged.get(ts.isoformat())
            if existing is not None:
                # Prefer every non-null field from the current exchange payload,
                # but retain richer persisted fields when the current source omits
                # them (for example, quote volume / taker-flow diagnostics).
                combined = dict(existing)
                combined.update({key: value for key, value in row.items() if value is not None})
                row = combined
            merged[ts.isoformat()] = row
    # Keys are normalized UTC ISO-8601 timestamps, so string ordering is
    # chronological. Do not repeat pandas timestamp parsing during sorting.
    return [merged[key] for key in sorted(merged)]


def requires_observation_build(
    signals: Iterable[dict[str, Any]] | None,
    diagnostics: dict[str, Any] | None,
) -> bool:
    """Whether a scan payload creates research observations, not only bars.

    Bar-only payloads still persist current candles for pending forward
    outcomes, but they do not consume the previously persisted 5m history.
    Keep this predicate shared by the recorder and deferred-history loader so
    the optimization cannot silently skip data needed by an observation.
    """
    if signals:
        return True
    diag = diagnostics if isinstance(diagnostics, dict) else {}
    if any(
        isinstance(event, dict) and str(event.get("reason", "")) != "signal_created"
        for event in (diag.get("touch_events") or [])
    ):
        return True
    if diag.get("rearm_events"):
        return True
    for zone_diag in (diag.get("zones") or {}).values():
        if not isinstance(zone_diag, dict) or not isinstance(zone_diag.get("closest_midpoint_bar"), dict):
            continue
        try:
            distance = float(zone_diag.get("closest_midpoint_distance_pct"))
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(distance) and 0.0 < distance <= NEAREST_APPROACH_MAX_PCT:
            return True
    return False


def _market_bar_file_signature(path: Path) -> tuple[int, int, int, int, int] | None:
    """Return a signature that changes on append, rewrite, or atomic replacement."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )


def _read_market_bar_identity_index(path: Path) -> dict[tuple[str, str, str], set[str]]:
    """Build a compact identity index while preserving legacy malformed-line handling."""
    identities: dict[tuple[str, str, str], set[str]] = {}
    if not path.exists():
        return identities
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            try:
                saved = json.loads(text)
            except json.JSONDecodeError:
                # A previously interrupted final JSONL write must not be
                # mistaken for a known bar. The valid rows around it remain
                # available for de-duplication; malformed rows are handled by
                # the normal research-journal validation tooling.
                continue
            if not isinstance(saved, dict):
                continue
            symbol, timeframe, provider, timestamp = _market_bar_identity(saved)
            identities.setdefault((symbol, timeframe, provider), set()).add(timestamp)
    return identities


def _append_market_bars_idempotent_locked(path: Path, records: Iterable[dict[str, Any]]) -> int:
    """Append only market bars not already present in the JSONL journal.

    Bars are durable before their cursor is committed. If that cursor write fails,
    the next scan retries the same bars. Deduplicating under the journal's file lock
    makes that retry safe and still lets the caller advance the cursor after it has
    verified that every requested bar is already on disk or was appended now.

    A process-local index avoids reparsing the entire growing JSONL file on every
    post-execution research batch. Its stat signature detects writes from other
    processes, retention compaction, and atomic replacements. The file lock remains
    authoritative across processes; the in-memory cache is only an optimization.

    Returns the number of newly appended rows; returns zero if all rows were already
    persisted. Raises on read/write errors so callers do not commit a cursor blindly.
    """
    rows = [sanitize(row) for row in records]
    if not rows:
        return 0

    with _FileLock(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        cache_key = str(path.resolve())
        with _MARKET_BAR_INDEX_LOCK:
            signature = _market_bar_file_signature(path)
            cached = _MARKET_BAR_INDEX_CACHE.get(cache_key)
            if cached is None or cached.get("signature") != signature:
                identities = _read_market_bar_identity_index(path)
                signature_after_read = _market_bar_file_signature(path)
                if signature_after_read != signature:
                    # An external non-cooperating writer changed the file while
                    # it was being indexed. Re-read once against the new snapshot;
                    # if it changes again, fail closed rather than risk duplicates.
                    identities = _read_market_bar_identity_index(path)
                    signature_after_read = _market_bar_file_signature(path)
                    signature_stability_check = _market_bar_file_signature(path)
                    if signature_after_read != signature_stability_check:
                        raise OSError(f"market-bar journal changed while indexing: {path}")
                    signature_after_read = signature_stability_check
                cached = {"signature": signature_after_read, "identities": identities}
                _MARKET_BAR_INDEX_CACHE[cache_key] = cached

            identities = cached["identities"]
            fresh: list[dict[str, Any]] = []
            pending: set[tuple[str, str, str, str]] = set()
            for row in rows:
                identity = _market_bar_identity(row)
                stream_key = identity[:3]
                timestamp = identity[3]
                if timestamp in identities.get(stream_key, set()) or identity in pending:
                    continue
                fresh.append(row)
                pending.add(identity)

            if not fresh:
                return 0
            serialized_rows = [
                json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
                for row in fresh
            ]
            previous_signature = _market_bar_file_signature(path)
            expected_size = (previous_signature[2] if previous_signature is not None else 0) + sum(
                len(line.encode("utf-8")) for line in serialized_rows
            )
            with path.open("a", encoding="utf-8") as fh:
                fh.writelines(serialized_rows)
                fh.flush()
                os.fsync(fh.fileno())

            # Publish the new identities only after the durable append succeeds.
            # If an external writer replaced/appended to the journal outside our
            # file lock, invalidate instead of blessing an incomplete cache.
            final_signature = _market_bar_file_signature(path)
            same_file = (
                previous_signature is None
                or final_signature is not None
                and final_signature[:2] == previous_signature[:2]
            )
            if final_signature is None or final_signature[2] != expected_size or not same_file:
                _MARKET_BAR_INDEX_CACHE.pop(cache_key, None)
            else:
                for symbol, timeframe, provider, timestamp in pending:
                    identities.setdefault((symbol, timeframe, provider), set()).add(timestamp)
                cached["signature"] = final_signature
    return len(fresh)


def _load_json(path: Path, default: Any) -> Any:
    try:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        log.error("[RESEARCH_STATE_CORRUPT] path=%s error_type=%s error=%s", path, type(exc).__name__, exc)
        return default


def _fsync_parent_directory(path: Path) -> None:
    try:
        flags = getattr(os, "O_DIRECTORY", 0) | os.O_RDONLY
        fd = os.open(str(path.parent), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_json_atomic_unlocked(path: Path, payload: Any) -> None:
    """Atomically write JSON. Caller must hold _FileLock for shared state files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(sanitize(payload), fh, ensure_ascii=False, indent=2, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        _fsync_parent_directory(path)
    finally:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass


def _atomic_json_locked(path: Path, payload: Any) -> None:
    with _FileLock(path):
        _write_json_atomic_unlocked(path, payload)


def _record_error(kind: str, path: Path, exc: Exception, *, symbol: str | None = None) -> None:
    payload = {
        "ts": _now_iso(),
        "kind": kind,
        "path": str(path.relative_to(PROJECT_ROOT)) if path.is_absolute() and path.is_relative_to(PROJECT_ROOT) else str(path),
        "symbol": symbol,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }
    try:
        _append_jsonl_locked(RESEARCH_ERRORS_PATH, [payload])
    except Exception:
        import logging
        logging.getLogger(__name__).error("research persistence error: %s", payload)


def _apply_manifest_deltas(deltas: dict[str, int]) -> None:
    """Apply multiple research counters using a single atomic manifest rewrite."""
    deltas = {str(k): int(v) for k, v in deltas.items() if int(v) != 0}
    if not deltas:
        return
    with _FileLock(RESEARCH_MANIFEST_PATH):
        current = _load_json(RESEARCH_MANIFEST_PATH, {})
        if not isinstance(current, dict):
            current = {}
        current.setdefault("schema_version", RESEARCH_SCHEMA_VERSION)
        current.setdefault("created_at", _now_iso())
        current["updated_at"] = _now_iso()
        for key, amount in deltas.items():
            current[key] = int(current.get(key, 0) or 0) + amount
        current["research_enabled"] = RESEARCH_ENABLED
        _write_json_atomic_unlocked(RESEARCH_MANIFEST_PATH, current)


def _flush_persistence_batch(state: dict[str, Any]) -> dict[str, Any]:
    """Durably flush buffered research data and report what was actually written.

    Observations are written before market bars/cursors. If the observation journal
    cannot be committed, the batch does not commit bars or advance their cursors;
    this avoids widening the crash window in which an event observation could be
    lost while its source bars have already been marked as consumed.
    """
    global _OBSERVATION_SEEN_IDS, _OBSERVATION_SEEN_IDS_PATH
    errors: list[tuple[str, Path, Exception, str | None]] = []
    manifest_deltas: dict[str, int] = dict(state.get("manifest_deltas") or {})
    successful_timeframes: set[str] = set()
    result: dict[str, Any] = {
        "observations_written": 0,
        "bars_1h_written": 0,
        "bars_5m_written": 0,
        "cursor_updates_written": 0,
        "persistence_errors": 0,
        "bar_cursor_commit_skipped_observation_failure": False,
    }

    observations = state.get("observations", [])
    observations_ok = True
    # Commit observations first. If this fails, don't commit the corresponding
    # bars/cursors: the next run must be allowed to revisit the same source bars.
    if observations:
        try:
            written = _append_jsonl_locked(ZONE_OBSERVATIONS_PATH, observations)
            result["observations_written"] = written
            if written:
                manifest_deltas["zone_observations_written"] = manifest_deltas.get("zone_observations_written", 0) + written
                with _OBSERVATION_SEEN_LOCK:
                    current_path = str(ZONE_OBSERVATIONS_PATH.resolve())
                    if _OBSERVATION_SEEN_IDS is None or _OBSERVATION_SEEN_IDS_PATH != current_path:
                        _OBSERVATION_SEEN_IDS = _load_existing_observation_ids()
                    _OBSERVATION_SEEN_IDS_PATH = current_path
                    _OBSERVATION_SEEN_IDS.update(str(r["observation_id"]) for r in observations if r.get("observation_id"))
        except Exception as exc:
            observations_ok = False
            manifest_deltas["persistence_errors"] = manifest_deltas.get("persistence_errors", 0) + 1
            errors.append(("zone_observation_batch_write", ZONE_OBSERVATIONS_PATH, exc, None))

    if not observations_ok:
        result["bar_cursor_commit_skipped_observation_failure"] = True
        log.error(
            "[RESEARCH_BATCH_ABORTED] reason=observation_write_failed bars_and_cursors_not_committed observations=%d",
            len(observations),
        )
    else:
        # Write bars before their cursors. If a bar append fails, its cursor must
        # not advance or the missing historical candles would be skipped later.
        for timeframe, path in (("1h", MARKET_BARS_1H_PATH), ("5m", MARKET_BARS_5M_PATH)):
            rows = state.get("market_bars", {}).get(timeframe, [])
            if not rows:
                continue
            try:
                # The cursor write may fail after the bars have been fsynced.
                # Replaying the batch must therefore be idempotent by bar identity.
                written = _append_market_bars_idempotent_locked(path, rows)
                successful_timeframes.add(timeframe)
                result["bars_1h_written" if timeframe == "1h" else "bars_5m_written"] = written
                if written:
                    counter = "market_bars_1h_written" if timeframe == "1h" else "market_bars_5m_written"
                    manifest_deltas[counter] = manifest_deltas.get(counter, 0) + written
            except Exception as exc:
                manifest_deltas["persistence_errors"] = manifest_deltas.get("persistence_errors", 0) + 1
                errors.append(("market_bar_batch_write", path, exc, None))

        cursor_updates = {
            key: value for key, value in (state.get("cursor_updates") or {}).items()
            if len(key.split("|")) >= 3 and key.split("|")[1].lower() in successful_timeframes
        }
        if cursor_updates:
            try:
                with _FileLock(RESEARCH_BAR_CURSORS_PATH):
                    existing = _load_json(RESEARCH_BAR_CURSORS_PATH, {})
                    if not isinstance(existing, dict):
                        existing = {}
                    for key, value in cursor_updates.items():
                        old_value = existing.get(key) if isinstance(existing.get(key), dict) else {}
                        old_ts = str(old_value.get("last_timestamp") or "")
                        new_ts = str(value.get("last_timestamp") or "")
                        if not old_ts or new_ts >= old_ts:
                            existing[key] = value
                    _write_json_atomic_unlocked(RESEARCH_BAR_CURSORS_PATH, existing)
                result["cursor_updates_written"] = len(cursor_updates)
            except Exception as exc:
                manifest_deltas["persistence_errors"] = manifest_deltas.get("persistence_errors", 0) + 1
                errors.append(("bar_cursor_batch_write", RESEARCH_BAR_CURSORS_PATH, exc, None))

    # MARK_PRICE bars are independent of observation/cursor commits. They are
    # collected by final_tracker after execution and flushed in one append per
    # timeframe, with their counters included in the same manifest rewrite.
    for timeframe, path in (("1m", MARK_PRICE_BARS_1M_PATH), ("5m", MARK_PRICE_BARS_5M_PATH)):
        rows = state.get("mark_price_bars", {}).get(timeframe, [])
        if not rows:
            continue
        try:
            written = _append_market_bars_idempotent_locked(path, rows)
            result[f"mark_price_bars_{timeframe}_written"] = written
            if written:
                counter = f"mark_price_bars_{timeframe}_written"
                manifest_deltas[counter] = manifest_deltas.get(counter, 0) + written
        except Exception as exc:
            manifest_deltas["persistence_errors"] = manifest_deltas.get("persistence_errors", 0) + 1
            errors.append(("mark_price_bar_batch_write", path, exc, None))

    if manifest_deltas:
        try:
            _apply_manifest_deltas(manifest_deltas)
        except Exception as exc:
            errors.append(("manifest_batch_write", RESEARCH_MANIFEST_PATH, exc, None))

    # Error logging occurs outside the batch so it is not itself buffered.
    for kind, path, exc, symbol in errors:
        log.error("[RESEARCH_BATCH_WRITE_FAILED] kind=%s path=%s error=%s", kind, path, exc)
        _record_error(kind, path, exc, symbol=symbol)
    result["persistence_errors"] = len(errors)
    state["flush_result"] = result
    log.info(
        "[RESEARCH_BATCH_PERSISTED] observations=%d bars_1h=%d bars_5m=%d cursors=%d errors=%d skipped_bar_cursor_commit=%s",
        result["observations_written"], result["bars_1h_written"], result["bars_5m_written"],
        result["cursor_updates_written"], result["persistence_errors"], result["bar_cursor_commit_skipped_observation_failure"],
    )
    return result


@contextmanager
def batch_persistence():
    """Batch research-only append/cursor/manifest I/O for a small group of symbols.

    Intended for the single-threaded deferred research phase after all live order
    decisions are finished. It must not wrap signal generation or execution.
    The yielded state exposes the actual flush result after the context exits.
    """
    global _PERSISTENCE_BATCH
    if _PERSISTENCE_BATCH is not None:
        # Nested callers share the outer transaction-like batch.
        yield _PERSISTENCE_BATCH
        return
    state: dict[str, Any] = {
        "observations": [],
        "observation_ids": set(),
        "manifest_deltas": {},
        "cursor_cache": None,
        "cursor_updates": {},
        "market_bars": {"1h": [], "5m": []},
        "mark_price_bars": {"1m": [], "5m": []},
        "flush_result": {},
    }
    _PERSISTENCE_BATCH = state
    try:
        yield state
    finally:
        _PERSISTENCE_BATCH = None
        _flush_persistence_batch(state)


def _load_existing_observation_ids() -> set[str]:
    """Load existing observation IDs, reusing the current journal's in-process index."""
    global _OBSERVATION_SEEN_IDS, _OBSERVATION_SEEN_IDS_PATH
    path_key = str(ZONE_OBSERVATIONS_PATH.resolve())
    with _OBSERVATION_SEEN_LOCK:
        if _OBSERVATION_SEEN_IDS is not None and _OBSERVATION_SEEN_IDS_PATH == path_key:
            return set(_OBSERVATION_SEEN_IDS)
        ids: set[str] = set()
        path = ZONE_OBSERVATIONS_PATH
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        text = line.strip()
                        if not text:
                            continue
                        try:
                            row = json.loads(text)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(row, dict) and row.get("observation_id"):
                            ids.add(str(row["observation_id"]))
            except OSError as exc:
                # Preserve the pre-optimization best-effort behavior: keep any IDs
                # read before the error and let the append path decide whether writes work.
                log.warning("[RESEARCH_OBSERVATION_INDEX_LOAD_FAILED] path=%s error=%s", path, exc)
        _OBSERVATION_SEEN_IDS = ids
        _OBSERVATION_SEEN_IDS_PATH = path_key
        return set(ids)


def pending_forward_symbols(*, horizon_hours: float = 72.0) -> set[str]:
    """Return symbols with unfinished forward observations, including 72h state.

    The outcome-state pending map survives journal retention and is authoritative
    for observations already moved out of zone_observations.jsonl.
    """
    global _OBSERVATION_SEEN_IDS, _OBSERVATION_SEEN_IDS_PATH
    if not RESEARCH_ENABLED:
        return set()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=max(1.0, float(horizon_hours)))
    out: set[str] = set()
    ids: set[str] = set()
    state = _load_json(RESEARCH_OUTCOME_STATE_PATH, {})
    pending_state = state.get("pending_observations_v1", {}) if isinstance(state, dict) else {}
    if isinstance(pending_state, dict):
        for oid, meta in pending_state.items():
            if not isinstance(meta, dict):
                continue
            ts = _parse_timestamp(meta.get("observation_ts"))
            symbol = str(meta.get("symbol", "")).upper().strip()
            if symbol and ts is not None and ts >= cutoff:
                out.add(symbol)
    try:
        if ZONE_OBSERVATIONS_PATH.exists():
            with ZONE_OBSERVATIONS_PATH.open("r", encoding="utf-8") as fh:
                for line in fh:
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        row = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(row, dict):
                        continue
                    oid = row.get("observation_id")
                    if oid:
                        ids.add(str(oid))
                    try:
                        ts = _parse_timestamp(row.get("observation_ts"))
                    except Exception:
                        ts = None
                    symbol = str(row.get("symbol", "")).upper().strip()
                    if symbol and ts is not None and ts >= cutoff:
                        out.add(symbol)
    except OSError as exc:
        # Preserve the partial result as before, but never cache a partial ID set.
        # A later observation write can attempt to load the complete journal again.
        log.warning("[RESEARCH_PENDING_SYMBOLS_FAILED] path=%s error=%s", ZONE_OBSERVATIONS_PATH, exc)
        return out
    with _OBSERVATION_SEEN_LOCK:
        _OBSERVATION_SEEN_IDS = ids
        _OBSERVATION_SEEN_IDS_PATH = str(ZONE_OBSERVATIONS_PATH.resolve())
    return out


def record_zone_observations(records: Iterable[dict[str, Any]], *, raise_on_error: bool = False) -> int:
    global _OBSERVATION_SEEN_IDS, _OBSERVATION_SEEN_IDS_PATH
    if not RESEARCH_ENABLED:
        return 0
    rows = []
    for row in records:
        payload = dict(row)
        payload.setdefault("schema_version", RESEARCH_SCHEMA_VERSION)
        payload.setdefault("record_type", "ZONE_OBSERVATION")
        payload.setdefault("recorded_at", _now_iso())
        if not payload.get("observation_id"):
            payload["observation_id"] = observation_id(
                payload.get("event_type", "UNKNOWN"),
                payload.get("symbol", ""),
                payload.get("direction", ""),
                payload.get("zone_id", ""),
                payload.get("observation_ts", payload.get("ts", "")),
                visit_id=str(payload.get("zone_visit_id", "")),
            )
        rows.append(payload)

    # Cross-scan idempotency: observation_id is the logical research boundary ID.
    # Keep only the first occurrence so repeated cron scans cannot overweight one event.
    with _OBSERVATION_SEEN_LOCK:
        current_path = str(ZONE_OBSERVATIONS_PATH.resolve())
        if _OBSERVATION_SEEN_IDS is None or _OBSERVATION_SEEN_IDS_PATH != current_path:
            _OBSERVATION_SEEN_IDS = _load_existing_observation_ids()
        _OBSERVATION_SEEN_IDS_PATH = current_path
        unique_rows: list[dict[str, Any]] = []
        batch_seen: set[str] = set()
        skipped = 0
        for row in rows:
            oid = str(row.get("observation_id", ""))
            if oid and (oid in _OBSERVATION_SEEN_IDS or oid in batch_seen):
                skipped += 1
                continue
            if oid:
                batch_seen.add(oid)
            unique_rows.append(row)
        if _PERSISTENCE_BATCH is not None:
            batch = _PERSISTENCE_BATCH
            prior_ids = batch["observation_ids"]
            buffered_unique = []
            for row in unique_rows:
                oid = str(row.get("observation_id", ""))
                if oid and oid in prior_ids:
                    skipped += 1
                    continue
                if oid:
                    prior_ids.add(oid)
                buffered_unique.append(row)
            batch["observations"].extend(buffered_unique)
            if skipped:
                _bump_manifest("observation_duplicates_skipped", skipped)
            return len(buffered_unique)
        try:
            count = _append_jsonl_locked(ZONE_OBSERVATIONS_PATH, unique_rows)
            if count:
                _OBSERVATION_SEEN_IDS.update(str(r["observation_id"]) for r in unique_rows if r.get("observation_id"))
            if count:
                _bump_manifest("zone_observations_written", count)
            if skipped:
                _bump_manifest("observation_duplicates_skipped", skipped)
            return count
        except Exception as exc:
            if raise_on_error:
                raise
            _record_error("zone_observation_write", ZONE_OBSERVATIONS_PATH, exc)
            _bump_manifest("persistence_errors", 1)
            return 0


def record_entry_decision(row: dict[str, Any], *, path: Path | None = None) -> bool:
    if not RESEARCH_ENABLED:
        return False
    payload = dict(row)
    payload.setdefault("schema_version", RESEARCH_SCHEMA_VERSION)
    payload.setdefault("record_type", "ENTRY_DECISION")
    payload.setdefault("recorded_at", _now_iso())
    payload.setdefault(
        "decision_id",
        decision_id(
            str(payload.get("scan_id", "")), str(payload.get("event_id", "")),
            str(payload.get("stage", "")), str(payload.get("reason", "")), payload.get("attempt_id"),
        ),
    )
    target = path or ENTRY_DECISIONS_PATH
    try:
        count = _append_jsonl_locked(target, [payload])
        if target == ENTRY_DECISIONS_PATH:
            _bump_manifest("entry_decisions_written", count)
        return bool(count)
    except Exception as exc:
        _record_error("entry_decision_write", target, exc, symbol=str(payload.get("symbol", "")))
        if target == ENTRY_DECISIONS_PATH:
            _bump_manifest("persistence_errors", 1)
        return False


def record_counterfactual_snapshot(
    *,
    event_id: str,
    symbol: str,
    direction: str,
    snapshot: dict[str, Any],
    stage: str = "SIGNAL_CREATED",
    scan_id: str | None = None,
    strategy_version: str | None = None,
    code_commit_sha: str | None = None,
    ts: str | None = None,
) -> bool:
    global _COUNTERFACTUAL_SEEN_IDS
    if not event_id:
        return False
    snapshot_id = stable_id("counterfactual-snapshot-v1", event_id, shadow.SHADOW_EXPERIMENT_VERSION, prefix="CF_")
    with _COUNTERFACTUAL_SEEN_LOCK:
        if _COUNTERFACTUAL_SEEN_IDS is None:
            _COUNTERFACTUAL_SEEN_IDS = set()
            if COUNTERFACTUAL_EXPERIMENTS_PATH.exists():
                try:
                    with COUNTERFACTUAL_EXPERIMENTS_PATH.open("r", encoding="utf-8") as fh:
                        for line in fh:
                            try:
                                row = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(row, dict) and row.get("record_type") == "COUNTERFACTUAL_SNAPSHOT":
                                value = row.get("counterfactual_snapshot_id")
                                if value:
                                    _COUNTERFACTUAL_SEEN_IDS.add(str(value))
                except OSError:
                    pass
        if snapshot_id in _COUNTERFACTUAL_SEEN_IDS:
            return False
        payload = {
            "record_type": "COUNTERFACTUAL_SNAPSHOT",
            "schema_version": shadow.SHADOW_SCHEMA_VERSION,
            "experiment_version": shadow.SHADOW_EXPERIMENT_VERSION,
            "counterfactual_snapshot_id": snapshot_id,
            "recorded_at": ts or _now_iso(),
            "event_id": str(event_id),
            "symbol": str(symbol).upper(),
            "direction": str(direction).upper(),
            "stage": str(stage),
            "scan_id": scan_id,
            "strategy_version": strategy_version,
            "code_commit_sha": code_commit_sha,
            "applied": False,
            "snapshot": sanitize(snapshot),
        }
        try:
            ok = bool(_append_jsonl_locked(COUNTERFACTUAL_EXPERIMENTS_PATH, [payload]))
            if ok:
                _COUNTERFACTUAL_SEEN_IDS.add(snapshot_id)
            return ok
        except Exception as exc:
            _record_error("counterfactual_snapshot_write", COUNTERFACTUAL_EXPERIMENTS_PATH, exc, symbol=symbol)
            return False


def record_counterfactual_outcome(
    *,
    observation: dict[str, Any],
    outcomes: dict[str, Any],
    outcome_id: str | None = None,
) -> bool:
    payload = {
        "record_type": "COUNTERFACTUAL_OUTCOME",
        "schema_version": shadow.SHADOW_SCHEMA_VERSION,
        "experiment_version": shadow.SHADOW_EXPERIMENT_VERSION,
        "counterfactual_outcome_id": stable_id("counterfactual-outcome-v1", outcome_id or observation.get("observation_id"), prefix="CFO_"),
        "forward_outcome_id": outcome_id,
        "recorded_at": _now_iso(),
        "event_id": observation.get("event_id"),
        "observation_id": observation.get("observation_id"),
        "symbol": str(observation.get("symbol", "")).upper(),
        "direction": str(observation.get("direction", "")).upper(),
        "source_event_ts": observation.get("source_event_ts"),
        "outcomes": sanitize(outcomes),
        "applied": False,
    }
    try:
        return bool(_append_jsonl_locked(COUNTERFACTUAL_EXPERIMENTS_PATH, [payload]))
    except Exception as exc:
        _record_error("counterfactual_outcome_write", COUNTERFACTUAL_EXPERIMENTS_PATH, exc, symbol=str(observation.get("symbol", "")))
        return False


def _cursor_key(symbol: str, timeframe: str, provider: str) -> str:
    return f"{str(symbol).upper()}|{str(timeframe).lower()}|{str(provider).lower()}"


def market_bar_history_seeded(
    symbol: str,
    timeframe: str = "5m",
    provider: str = "binance",
    *,
    cursor_snapshot: dict[str, Any] | None = None,
) -> bool:
    """Whether the one-time historical backfill is durably recorded for a bar stream."""
    cursors = cursor_snapshot if isinstance(cursor_snapshot, dict) else _load_cursors()
    cursor = cursors.get(_cursor_key(symbol, timeframe, provider))
    return isinstance(cursor, dict) and cursor.get("history_seeded") is True


def _load_cursors() -> dict[str, Any]:
    if _PERSISTENCE_BATCH is not None:
        cache = _PERSISTENCE_BATCH.get("cursor_cache")
        if cache is None:
            raw = _load_json(RESEARCH_BAR_CURSORS_PATH, {})
            cache = raw if isinstance(raw, dict) else {}
            _PERSISTENCE_BATCH["cursor_cache"] = cache
        return cache
    raw = _load_json(RESEARCH_BAR_CURSORS_PATH, {})
    return raw if isinstance(raw, dict) else {}


def _save_cursors(cursors: dict[str, Any]) -> None:
    _atomic_json_locked(RESEARCH_BAR_CURSORS_PATH, cursors)


def _update_cursor(key: str, value: dict[str, Any]) -> None:
    """Atomically update one cursor key without losing concurrent workers' keys."""
    if _PERSISTENCE_BATCH is not None:
        cache = _load_cursors()
        cache[key] = value
        _PERSISTENCE_BATCH["cursor_updates"][key] = value
        return
    with _FileLock(RESEARCH_BAR_CURSORS_PATH):
        cursors = _load_json(RESEARCH_BAR_CURSORS_PATH, {})
        if not isinstance(cursors, dict):
            cursors = {}
        cursors[key] = value
        RESEARCH_BAR_CURSORS_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=RESEARCH_BAR_CURSORS_PATH.name + ".", suffix=".tmp", dir=str(RESEARCH_BAR_CURSORS_PATH.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(sanitize(cursors), fh, ensure_ascii=False, indent=2, allow_nan=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, RESEARCH_BAR_CURSORS_PATH)
        finally:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass


def _filter_epoch_ms_bars_after_cursor(
    bars: list[dict[str, Any]],
    previous_timestamp: str,
) -> list[dict[str, Any]] | None:
    """Return only newer, structurally valid epoch-ms bars when safe.

    The Binance and BingX kline adapters emit integer epoch milliseconds.
    When that contract and the OHLCV validity checks hold, old rows can be
    excluded with integer comparisons instead of converting every historical
    timestamp through pandas. ``None`` asks the caller to use the full
    validator so malformed legacy rows retain their existing diagnostics.
    """
    cursor_ts = _parse_timestamp(previous_timestamp)
    if cursor_ts is None:
        return None
    cursor_ns = int(cursor_ts.value)
    newer: list[dict[str, Any]] = []

    for raw in bars:
        if not isinstance(raw, dict):
            return None
        raw_timestamp = raw.get("timestamp")
        if isinstance(raw_timestamp, bool) or not isinstance(raw_timestamp, (int, float)):
            return None
        try:
            timestamp_number = float(raw_timestamp)
            if not math.isfinite(timestamp_number) or not timestamp_number.is_integer():
                return None
            timestamp_ms = int(timestamp_number)
            # Restrict the shortcut to contemporary epoch milliseconds.
            # Seconds, microseconds, nanoseconds and string formats fall back.
            if not 100_000_000_000 <= timestamp_ms < 100_000_000_000_000:
                return None
            open_price = float(raw.get("open"))
            high = float(raw.get("high"))
            low = float(raw.get("low"))
            close = float(raw.get("close"))
            volume = float(raw.get("volume"))
        except (TypeError, ValueError, OverflowError):
            return None

        values = (open_price, high, low, close, volume)
        if (
            not all(math.isfinite(value) for value in values)
            or min(open_price, high, low, close) <= 0
            or volume < 0
            or high < low
            or high < max(open_price, close)
            or low > min(open_price, close)
        ):
            # Let the full validator count and report malformed rows.
            return None

        if timestamp_ms * 1_000_000 > cursor_ns:
            newer.append(raw)

    return newer


def persist_market_bars(
    symbol: str,
    timeframe: str,
    bars: Iterable[dict[str, Any]] | pd.DataFrame,
    *,
    provider: str,
    source: str,
    scan_id: str,
    code_commit_sha: str | None = None,
    seed_history: bool = False,
) -> int:
    if not RESEARCH_ENABLED:
        return 0
    tf = str(timeframe).lower()
    if tf not in {"1h", "5m"}:
        raise ValueError(f"unsupported research timeframe: {timeframe}")
    try:
        iterable = bars.to_dict("records") if isinstance(bars, pd.DataFrame) else list(bars)
        if not iterable:
            return 0
        key = _cursor_key(symbol, tf, provider)
        cursors = _load_cursors()
        previous_cursor = cursors.get(key) if isinstance(cursors.get(key), dict) else {}
        previous = str(previous_cursor.get("last_timestamp", ""))
        if not seed_history and previous:
            fast_rows = _filter_epoch_ms_bars_after_cursor(iterable, previous)
            if fast_rows is not None:
                if not fast_rows:
                    return 0
                iterable = fast_rows

        delta = pd.Timedelta(hours=1) if tf == "1h" else pd.Timedelta(minutes=5)
        now = pd.Timestamp.now(tz="UTC")
        normalized: list[dict[str, Any]] = []
        invalid_count = 0
        for raw in iterable:
            ts_value = _parse_timestamp(raw.get("timestamp"))
            if ts_value is None:
                invalid_count += 1
                continue
            try:
                open_price = float(raw.get("open")); high = float(raw.get("high")); low = float(raw.get("low")); close = float(raw.get("close")); volume = float(raw.get("volume"))
            except (TypeError, ValueError):
                invalid_count += 1
                continue
            if not all(math.isfinite(v) for v in (open_price, high, low, close, volume)):
                invalid_count += 1
                continue
            if min(open_price, high, low, close) <= 0 or volume < 0 or high < low or high < max(open_price, close) or low > min(open_price, close):
                invalid_count += 1
                continue
            raw_close_ts = _parse_timestamp(raw.get("close_time") or raw.get("closeTime"))
            effective_close_ts = raw_close_ts if raw_close_ts is not None else ts_value + delta
            if effective_close_ts > now:
                continue
            record = {
                "bar_id": bar_id(symbol, tf, ts_value.isoformat(), provider),
                "record_type": "MARKET_BAR", "schema_version": RESEARCH_SCHEMA_VERSION,
                "symbol": str(symbol).upper(), "timeframe": tf, "provider": str(provider).lower(),
                "source": source, "timestamp": ts_value.isoformat(), "close_time": effective_close_ts.isoformat(),
                "open": open_price, "high": high, "low": low, "close": close, "volume": volume,
                "scan_id": scan_id, "code_commit_sha": code_commit_sha, "recorded_at": _now_iso(),
            }
            for raw_key in ("quote_volume", "taker_buy_base", "taker_buy_quote", "taker_flow_valid", "bar_delta_usdt", "trade_count"):
                if raw.get(raw_key) is not None:
                    value = raw.get(raw_key)
                    if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isfinite(float(value)):
                        continue
                    record[raw_key] = value
            normalized.append(record)
        if invalid_count:
            _bump_manifest("market_bars_invalid", invalid_count)
        normalized.sort(key=lambda r: str(r["timestamp"]))
        unique_by_timestamp = {}
        for row in normalized:
            unique_by_timestamp[str(row["timestamp"])] = row
        normalized = list(unique_by_timestamp.values())
        if seed_history and tf == "5m":
            # A scan cursor may already point at the newest 5m candle even though
            # the older part of a requested 300-bar history was never archived.
            # Seed the complete bounded response once; append is idempotent and
            # cursor advancement remains monotonic.
            fresh = normalized
        elif previous:
            fresh = [r for r in normalized if str(r["timestamp"]) > previous]
        else:
            bootstrap = INITIAL_1H_BARS if tf == "1h" else INITIAL_5M_BARS
            fresh = normalized[-bootstrap:]
        if not fresh and not (seed_history and tf == "5m"):
            return 0
        path = MARKET_BARS_1H_PATH if tf == "1h" else MARKET_BARS_5M_PATH
        latest_row = normalized[-1]
        if previous and previous >= str(latest_row["timestamp"]):
            last_timestamp = previous
            last_bar_id = str(previous_cursor.get("last_bar_id") or latest_row["bar_id"])
        else:
            last_timestamp = str(latest_row["timestamp"])
            last_bar_id = str(latest_row["bar_id"])
        cursor_value = {
            **previous_cursor,
            "last_timestamp": last_timestamp,
            "last_bar_id": last_bar_id,
            "updated_at": _now_iso(),
            "scan_id": scan_id,
        }
        if seed_history and tf == "5m":
            cursor_value.update({
                "history_seeded": True,
                "history_seeded_count": len(normalized),
                "history_seeded_at": _now_iso(),
            })
        if _PERSISTENCE_BATCH is not None:
            # Actual append and cursor advancement happen together at batch flush.
            _PERSISTENCE_BATCH["market_bars"][tf].extend(fresh)
            _update_cursor(key, cursor_value)
            return len(fresh)
        written = _append_market_bars_idempotent_locked(path, fresh)
        # Count newly durable rows immediately after append, before the cursor
        # commit. If cursor persistence fails, the next idempotent retry may append
        # zero rows; moving this counter after the cursor would permanently lose the
        # audit count for rows already written to the journal.
        if written:
            _bump_manifest(f"market_bars_{tf}_written", written)
        # Even when all candidate bars were already present from a prior run whose
        # cursor write failed, the successful idempotent check lets us repair cursor.
        _update_cursor(key, cursor_value)
        return written
    except Exception as exc:
        target = MARKET_BARS_1H_PATH if tf == "1h" else MARKET_BARS_5M_PATH
        _record_error("market_bar_write", target, exc, symbol=symbol)
        _bump_manifest("persistence_errors", 1)
        return 0


def persist_mark_price_bars(
    symbol: str, timeframe: str, bars: Iterable[dict[str, Any]] | pd.DataFrame, *,
    source: str = "bingx_mark_price_klines", scan_id: str = "tracker",
    code_commit_sha: str | None = None,
) -> int:
    """Persist MARK_PRICE OHLC in isolated 1m/5m journals, never contract/spot files."""
    if not RESEARCH_ENABLED:
        return 0
    tf = str(timeframe).lower()
    if tf not in {"1m", "5m"}:
        raise ValueError(f"unsupported MARK_PRICE timeframe: {timeframe}")
    try:
        iterable = bars.to_dict("records") if isinstance(bars, pd.DataFrame) else list(bars)
        normalized: list[dict[str, Any]] = []
        now = pd.Timestamp.now(tz="UTC")
        delta = pd.Timedelta(minutes=1 if tf == "1m" else 5)
        for raw in iterable:
            if not isinstance(raw, dict) or str(raw.get("price_source", "MARK_PRICE")).upper() != "MARK_PRICE":
                continue
            ts = _parse_timestamp(raw.get("timestamp", raw.get("open_time")))
            close_ts = _parse_timestamp(raw.get("close_time"))
            try:
                opn, high = float(raw.get("open")), float(raw.get("high"))
                low, close = float(raw.get("low")), float(raw.get("close"))
                volume = float(raw.get("volume", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if ts is None or not all(math.isfinite(x) for x in (opn, high, low, close, volume)):
                continue
            close_ts = close_ts or (ts + delta - pd.Timedelta(milliseconds=1))
            if close_ts > now or min(opn, high, low, close) <= 0 or volume < 0 or high < max(opn, close, low) or low > min(opn, close):
                continue
            provider = "bingx_mark_price"
            normalized.append({
                "bar_id": bar_id(symbol, tf, ts.isoformat(), provider),
                "record_type": "MARK_PRICE_BAR", "schema_version": RESEARCH_SCHEMA_VERSION,
                "symbol": str(symbol).upper(), "timeframe": tf, "provider": provider,
                "price_basis": "MARK_PRICE", "source": source,
                "timestamp": ts.isoformat(), "close_time": close_ts.isoformat(),
                "open": opn, "high": high, "low": low, "close": close, "volume": volume,
                "scan_id": scan_id, "code_commit_sha": code_commit_sha, "recorded_at": _now_iso(),
            })
        if not normalized:
            return 0
        if _PERSISTENCE_BATCH is not None:
            _PERSISTENCE_BATCH["mark_price_bars"][tf].extend(normalized)
            return len(normalized)
        path = MARK_PRICE_BARS_1M_PATH if tf == "1m" else MARK_PRICE_BARS_5M_PATH
        written = _append_market_bars_idempotent_locked(path, normalized)
        if written:
            _bump_manifest(f"mark_price_bars_{tf}_written", written)
        return written
    except Exception as exc:
        path = MARK_PRICE_BARS_1M_PATH if tf == "1m" else MARK_PRICE_BARS_5M_PATH
        _record_error("mark_price_bar_write", path, exc, symbol=symbol)
        _bump_manifest("persistence_errors", 1)
        return 0


def _bump_manifest(key: str, amount: int) -> None:
    if _PERSISTENCE_BATCH is not None:
        deltas = _PERSISTENCE_BATCH["manifest_deltas"]
        deltas[key] = int(deltas.get(key, 0)) + int(amount)
        return
    try:
        _apply_manifest_deltas({key: amount})
    except Exception as exc:
        _record_error("manifest_update", RESEARCH_MANIFEST_PATH, exc)


def update_manifest_run(*, scan_id: str, code_commit_sha: str | None, effective_config: dict[str, Any]) -> None:
    if not RESEARCH_ENABLED:
        return
    try:
        with _FileLock(RESEARCH_MANIFEST_PATH):
            current = _load_json(RESEARCH_MANIFEST_PATH, {})
            if not isinstance(current, dict):
                current = {}
            current.setdefault("schema_version", RESEARCH_SCHEMA_VERSION)
            current.setdefault("created_at", _now_iso())
            current.update({
                "updated_at": _now_iso(),
                "last_scan_id": scan_id,
                "last_code_commit_sha": code_commit_sha,
                "effective_config": sanitize(effective_config),
                "files": {
                    "zone_observations": str(ZONE_OBSERVATIONS_PATH.relative_to(PROJECT_ROOT)),
                    "entry_decisions": str(ENTRY_DECISIONS_PATH.relative_to(PROJECT_ROOT)),
                    "market_bars_1h": str(MARKET_BARS_1H_PATH.relative_to(PROJECT_ROOT)),
                    "market_bars_5m": str(MARKET_BARS_5M_PATH.relative_to(PROJECT_ROOT)),
                    "bar_cursors": str(RESEARCH_BAR_CURSORS_PATH.relative_to(PROJECT_ROOT)),
                    "outcomes": str(RESEARCH_OUTCOMES_PATH.relative_to(PROJECT_ROOT)),
                    "outcome_state": str(RESEARCH_OUTCOME_STATE_PATH.relative_to(PROJECT_ROOT)),
                    "manifest": str(RESEARCH_MANIFEST_PATH.relative_to(PROJECT_ROOT)),
                    "errors": str(RESEARCH_ERRORS_PATH.relative_to(PROJECT_ROOT)),
                    "market_context": str(MARKET_CONTEXT_PATH.relative_to(PROJECT_ROOT)),
                    "account_context": str(ACCOUNT_CONTEXT_PATH.relative_to(PROJECT_ROOT)),
                },
            })
            fd, tmp_name = tempfile.mkstemp(prefix=RESEARCH_MANIFEST_PATH.name + ".", suffix=".tmp", dir=str(RESEARCH_MANIFEST_PATH.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(sanitize(current), fh, ensure_ascii=False, indent=2, allow_nan=False)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, RESEARCH_MANIFEST_PATH)
                _fsync_parent_directory(RESEARCH_MANIFEST_PATH)
            finally:
                try:
                    os.unlink(tmp_name)
                except FileNotFoundError:
                    pass
    except Exception as exc:
        _record_error("manifest_run_update", RESEARCH_MANIFEST_PATH, exc)




def _closed_market_frame(df: pd.DataFrame | None, decision_ts: Any, timeframe: str) -> pd.DataFrame:
    if df is None or df.empty or "timestamp" not in df.columns:
        return pd.DataFrame()
    x = df.copy()
    x["timestamp"] = x["timestamp"].map(_parse_timestamp)
    delta = pd.Timedelta(minutes=5) if str(timeframe).lower() == "5m" else pd.Timedelta(hours=1)
    if "close_time" in x.columns:
        x["close_time"] = x["close_time"].map(_parse_timestamp)
    else:
        x["close_time"] = x["timestamp"] + delta
    for col in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote", "bar_delta_usdt"):
        if col in x.columns:
            x[col] = pd.to_numeric(x[col], errors="coerce")
    x = (
        x.dropna(subset=["timestamp", "close_time", "close"])
        .sort_values(["close_time", "timestamp"])
        .drop_duplicates("timestamp", keep="last")
        .sort_values("timestamp")
    )
    asof = _parse_timestamp(decision_ts)
    if asof is not None:
        x = x.loc[x["close_time"] <= asof]
    return x.reset_index(drop=True)


def _contiguous_history_suffix(df: pd.DataFrame, interval: pd.Timedelta) -> pd.DataFrame:
    """Return the latest uninterrupted candle sequence, preserving source columns."""
    if df is None or df.empty or "timestamp" not in df.columns:
        return pd.DataFrame(columns=df.columns if isinstance(df, pd.DataFrame) else None)
    x = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    if len(x) <= 1:
        return x
    timestamps = pd.to_datetime(x["timestamp"], utc=True, errors="coerce")
    valid = timestamps.notna()
    x = x.loc[valid].reset_index(drop=True)
    timestamps = timestamps.loc[valid].reset_index(drop=True)
    if len(x) <= 1:
        return x
    interval_ns = int(interval.value)
    ts_ns = timestamps.astype("int64").to_numpy()
    # Exchange kline opens are expected to be aligned to their timeframe grid.
    breaks = [
        (int(ts_ns[i]) - int(ts_ns[i - 1])) != interval_ns
        or (int(ts_ns[i]) % interval_ns) != 0
        or (int(ts_ns[i - 1]) % interval_ns) != 0
        for i in range(1, len(ts_ns))
    ]
    break_positions = [i for i, has_break in enumerate(breaks) if has_break]
    start = int(break_positions[-1] + 1) if break_positions else 0
    return x.iloc[start:].reset_index(drop=True)


def _simple_atr(df: pd.DataFrame, period: int = 14) -> float | None:
    if len(df) < period or not all(c in df.columns for c in ("high", "low", "close")):
        return None
    # ATR is a sequential-bar statistic. Do not compress missing 5m candles.
    tail = df.tail(period).copy()
    if "timestamp" in tail.columns and len(tail) > 1:
        timestamps = pd.to_datetime(tail["timestamp"], utc=True, errors="coerce")
        if timestamps.isna().any() or not timestamps.diff().dropna().eq(pd.Timedelta(minutes=5)).all():
            return None
    prev = tail["close"].shift(1)
    tr = pd.concat([tail["high"] - tail["low"], (tail["high"] - prev).abs(), (tail["low"] - prev).abs()], axis=1).max(axis=1)
    value = tr.tail(period).mean()
    return float(value) if pd.notna(value) and math.isfinite(float(value)) else None


def _session_name(ts: pd.Timestamp | None) -> str | None:
    if ts is None:
        return None
    h = int(ts.hour)
    if 13 <= h < 16:
        return "LONDON_NY_OVERLAP"
    if 7 <= h < 13:
        return "LONDON"
    if 16 <= h < 21:
        return "NEW_YORK"
    return "ASIA_OFF_HOURS"


def _derive_time_series_features(*, direction: str, df_5m: pd.DataFrame | None, df_1h: pd.DataFrame | None, decision_ts: Any, btc_df_5m: pd.DataFrame | None, btc_df_1h: pd.DataFrame | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "session_utc": _session_name(_parse_timestamp(decision_ts)),
        "5m_atr14": None, "5m_range_atr": None,
        "5m_return_5m_pct": None, "5m_return_15m_pct": None, "5m_return_30m_pct": None, "5m_return_1h_pct": None,
        "5m_return_3h_pct": None, "5m_return_6h_pct": None, "5m_return_12h_pct": None, "5m_return_24h_pct": None,
        "5m_ema20_distance_pct": None, "5m_ema50_distance_pct": None,
        "5m_ema20_slope_5m_pct": None, "5m_ema50_slope_5m_pct": None,
        "5m_atr_pct": None, "5m_return_volatility_20": None, "market_regime": None,
        "session_vwap_approx": None, "session_vwap_kind": "NOT_CAPTURED", "session_vwap_distance_pct": None, "session_cvd_proxy_quote": None,
        "structure_high_20": None, "structure_low_20": None, "distance_to_structure_high_pct": None, "distance_to_structure_low_pct": None,
        "break_above_prior_20": False, "break_below_prior_20": False,
        "liquidity_sweep_bullish_20": False, "liquidity_sweep_bearish_20": False,
        "fvg_bullish_5m": False, "fvg_bearish_5m": False,
        "htf4h_return_4h_pct": None, "htf4h_ema50_distance_pct": None, "htf4h_ema200_distance_pct": None,
        "htf4h_trend": None,
        "btc_return_5m_pct": None, "btc_return_1h_pct": None,
        "btc_return_5m_status": "NOT_CAPTURED", "btc_return_1h_status": "NOT_CAPTURED",
        "btc_ema50_distance_pct": None, "btc_ema200_distance_pct": None, "btc_ema50_status": "NOT_CAPTURED",
        "5m_history_bars_available": 0, "5m_history_start_ts": None, "5m_history_end_ts": None,
        "5m_atr14_status": "NOT_CAPTURED", "5m_ema20_status": "NOT_CAPTURED", "5m_ema50_status": "NOT_CAPTURED",
        "5m_return_volatility_20_status": "NOT_CAPTURED", "structure_20_status": "NOT_CAPTURED", "fvg_5m_status": "NOT_CAPTURED",
        "5m_return_5m_status": "NOT_CAPTURED", "5m_return_15m_status": "NOT_CAPTURED",
        "5m_return_30m_status": "NOT_CAPTURED", "5m_return_1h_status": "NOT_CAPTURED",
        "5m_return_3h_status": "NOT_CAPTURED", "5m_return_6h_status": "NOT_CAPTURED",
        "5m_return_12h_status": "NOT_CAPTURED", "5m_return_24h_status": "NOT_CAPTURED",
        "session_vwap_coverage": "NOT_CAPTURED", "session_vwap_available_bars": 0, "session_vwap_expected_bars": 0,
        "session_cvd_coverage": "NOT_CAPTURED", "session_cvd_available_bars": 0, "session_cvd_expected_bars": 0,
        "1h_history_bars_available": 0, "1h_history_start_ts": None, "1h_history_end_ts": None,
        "4h_complete_bars_available": 0, "htf4h_ema200_status": "NOT_CAPTURED",
        "btc_1h_history_bars_available": 0, "btc_ema200_status": "NOT_CAPTURED",
    }
    x5 = _closed_market_frame(df_5m, decision_ts, "5m")
    out["5m_history_bars_available"] = int(len(x5))
    if not x5.empty:
        out["5m_history_start_ts"] = x5["timestamp"].iloc[0].isoformat()
        out["5m_history_end_ts"] = x5["timestamp"].iloc[-1].isoformat()
    if not x5.empty:
        for status_key in (
            "5m_return_5m_status", "5m_return_15m_status", "5m_return_30m_status",
            "5m_return_1h_status", "5m_return_3h_status", "5m_return_6h_status",
            "5m_return_12h_status", "5m_return_24h_status",
        ):
            out[status_key] = "INSUFFICIENT_HISTORY"
    if len(x5) >= 2:
        current = _safe_float(x5["close"].iloc[-1])
        if current:
            for n, key, status_key in (
                (1, "5m_return_5m_pct", "5m_return_5m_status"),
                (3, "5m_return_15m_pct", "5m_return_15m_status"),
                (6, "5m_return_30m_pct", "5m_return_30m_status"),
                (12, "5m_return_1h_pct", "5m_return_1h_status"),
                (36, "5m_return_3h_pct", "5m_return_3h_status"),
                (72, "5m_return_6h_pct", "5m_return_6h_status"),
                (144, "5m_return_12h_pct", "5m_return_12h_status"),
                (288, "5m_return_24h_pct", "5m_return_24h_status"),
            ):
                if len(x5) <= n:
                    continue
                elapsed = x5["timestamp"].iloc[-1] - x5["timestamp"].iloc[-1-n]
                expected_elapsed = pd.Timedelta(minutes=5 * n)
                if elapsed != expected_elapsed:
                    out[status_key] = "GAPPED_HISTORY"
                    continue
                prev = _safe_float(x5["close"].iloc[-1-n])
                if prev and prev > 0:
                    raw = (current / prev - 1.0) * 100.0
                    out[key] = raw if str(direction).upper() == "LONG" else -raw
                    out[status_key] = "AVAILABLE"
        atr = _simple_atr(x5, 14)
        atr_tail = _contiguous_history_suffix(x5, pd.Timedelta(minutes=5))
        if atr is not None:
            out["5m_atr14_status"] = "AVAILABLE"
            out["5m_atr14"] = atr
        elif len(x5) >= 14 and len(atr_tail) < 14:
            out["5m_atr14_status"] = "GAPPED_HISTORY"
        else:
            out["5m_atr14_status"] = "INSUFFICIENT_HISTORY"
        if atr and current:
            out["5m_range_atr"] = float((float(x5["high"].iloc[-1]) - float(x5["low"].iloc[-1])) / atr)
            out["5m_atr_pct"] = float(atr / current * 100.0)

        contiguous_5m = atr_tail
        for span, key, slope_key, status_key in (
            (20, "5m_ema20_distance_pct", "5m_ema20_slope_5m_pct", "5m_ema20_status"),
            (50, "5m_ema50_distance_pct", "5m_ema50_slope_5m_pct", "5m_ema50_status"),
        ):
            if len(contiguous_5m) < span:
                out[status_key] = "GAPPED_HISTORY" if len(x5) >= span else "INSUFFICIENT_HISTORY"
                continue
            ema_series = contiguous_5m["close"].ewm(span=span, adjust=False, min_periods=span).mean()
            ema = ema_series.iloc[-1]
            out[status_key] = "AVAILABLE" if len(contiguous_5m) == len(x5) else "AVAILABLE_CONTIGUOUS_SUFFIX"
            if current and pd.notna(ema) and float(ema) > 0:
                out[key] = float((current / float(ema) - 1.0) * 100.0)
                if len(ema_series) >= 2 and pd.notna(ema_series.iloc[-2]) and float(ema_series.iloc[-2]) > 0:
                    out[slope_key] = float((float(ema) / float(ema_series.iloc[-2]) - 1.0) * 100.0)

        if len(x5) >= 21:
            tail21 = x5.tail(21)
            tail21_ts = pd.to_datetime(tail21["timestamp"], utc=True, errors="coerce")
            contiguous21 = (
                not tail21_ts.isna().any()
                and tail21_ts.diff().dropna().eq(pd.Timedelta(minutes=5)).all()
            )
            if contiguous21:
                rets = tail21["close"].pct_change().dropna()
                if len(rets) == 20:
                    out["5m_return_volatility_20"] = float(rets.std(ddof=1))
                    out["5m_return_volatility_20_status"] = "AVAILABLE"
            else:
                out["5m_return_volatility_20_status"] = "GAPPED_HISTORY"
            if len(contiguous_5m) >= 50:
                ema20 = contiguous_5m["close"].ewm(span=20, adjust=False, min_periods=20).mean().iloc[-1]
                ema50 = contiguous_5m["close"].ewm(span=50, adjust=False, min_periods=50).mean().iloc[-1]
                if pd.notna(ema20) and pd.notna(ema50) and current and current > 0:
                    dist20 = abs(current / float(ema20) - 1.0) * 100.0 if float(ema20) > 0 else 0.0
                    dist50 = abs(current / float(ema50) - 1.0) * 100.0 if float(ema50) > 0 else 0.0
                    if float(ema20) > float(ema50) and current > float(ema20):
                        out["market_regime"] = "TREND_UP"
                    elif float(ema20) < float(ema50) and current < float(ema20):
                        out["market_regime"] = "TREND_DOWN"
                    elif max(dist20, dist50) < 1.0:
                        out["market_regime"] = "RANGE_NEAR_EMAS"
                    else:
                        out["market_regime"] = "TRANSITION"

        dts = _parse_timestamp(decision_ts)
        day_start = dts.normalize() if dts is not None else x5["timestamp"].iloc[-1].normalize()
        day = x5.loc[x5["timestamp"] >= day_start].copy()
        out["session_vwap_available_bars"] = int(len(day))
        out["session_cvd_available_bars"] = int(len(day))
        if dts is not None:
            # Count candles whose *close_time* is at or before the decision
            # boundary. Decisions commonly use exchange close timestamps
            # such as 15:49:59.999 for the 15:45 candle. Flooring elapsed
            # minutes alone undercounts that final completed candle by one,
            # which can both mislabel a complete session PARTIAL and miss a
            # genuinely missing last candle.
            bar_delta = pd.Timedelta(minutes=5)
            if not day.empty and "close_time" in day.columns:
                close_offsets = day["close_time"] - day["timestamp"]
                close_offsets = close_offsets.dropna()
            else:
                close_offsets = pd.Series(dtype="timedelta64[ns]")
            close_offset_consistent = True
            if not close_offsets.empty:
                expected_close_offset = close_offsets.median()
                close_offset_consistent = bool(close_offsets.eq(expected_close_offset).all())
            else:
                # _closed_market_frame uses open + timeframe when the source
                # does not provide an exchange close_time.
                expected_close_offset = bar_delta
            last_expected_open_delta = dts - day_start - expected_close_offset
            expected_day_bars = (
                max(0, int(last_expected_open_delta // bar_delta) + 1)
                if last_expected_open_delta >= pd.Timedelta(0) else 0
            )
        else:
            expected_day_bars = int(len(day))
            close_offset_consistent = True
        out["session_vwap_expected_bars"] = expected_day_bars
        out["session_cvd_expected_bars"] = expected_day_bars
        expected_timestamps = (
            pd.date_range(day_start, periods=expected_day_bars, freq="5min")
            if expected_day_bars > 0 else pd.DatetimeIndex([])
        )
        actual_timestamps = pd.DatetimeIndex(day["timestamp"].tolist()) if not day.empty else pd.DatetimeIndex([])
        has_full_day_coverage = (
            expected_day_bars > 0
            and close_offset_consistent
            and len(actual_timestamps) == expected_day_bars
            and actual_timestamps.equals(expected_timestamps)
        )
        if not day.empty and "volume" in day.columns:
            vol_sum = float(day["volume"].sum())
            if vol_sum > 0:
                typical = (day["high"] + day["low"] + day["close"]) / 3.0
                vwap = float((typical * day["volume"]).sum() / vol_sum)
                out["session_vwap_approx"] = vwap
                out["session_vwap_coverage"] = "FULL" if has_full_day_coverage else "PARTIAL"
                out["session_vwap_kind"] = "UTC_DAY_TP_VWAP" if has_full_day_coverage else "PARTIAL_UTC_DAY_TP_VWAP"
                if current:
                    out["session_vwap_distance_pct"] = float((current / vwap - 1.0) * 100.0)
        if "bar_delta_usdt" in day.columns:
            delta_all = pd.to_numeric(day["bar_delta_usdt"], errors="coerce")
            delta = delta_all.dropna()
            if not delta.empty:
                out["session_cvd_proxy_quote"] = float(delta.sum())
                out["session_cvd_coverage"] = (
                    "FULL" if has_full_day_coverage and len(delta_all) == expected_day_bars and delta_all.notna().all()
                    else "PARTIAL"
                )
        if len(x5) >= 21:
            prior_plus_trigger = x5.tail(21)
            seq_ts = pd.to_datetime(prior_plus_trigger["timestamp"], utc=True, errors="coerce")
            contiguous_structure = not seq_ts.isna().any() and seq_ts.diff().dropna().eq(pd.Timedelta(minutes=5)).all()
            if contiguous_structure:
                prior20 = prior_plus_trigger.iloc[:-1]
                ph, pl = float(prior20["high"].max()), float(prior20["low"].min())
                out["structure_20_status"] = "AVAILABLE"
                out["structure_high_20"], out["structure_low_20"] = ph, pl
                if current:
                    out["distance_to_structure_high_pct"] = float((ph / current - 1.0) * 100.0)
                    out["distance_to_structure_low_pct"] = float((current / pl - 1.0) * 100.0)
                latest = x5.iloc[-1]
                out["break_above_prior_20"] = bool(float(latest["close"]) > ph)
                out["break_below_prior_20"] = bool(float(latest["close"]) < pl)
                out["liquidity_sweep_bullish_20"] = bool(float(latest["low"]) < pl and float(latest["close"]) > pl)
                out["liquidity_sweep_bearish_20"] = bool(float(latest["high"]) > ph and float(latest["close"]) < ph)
            else:
                out["structure_20_status"] = "GAPPED_HISTORY"
        else:
            out["structure_20_status"] = "INSUFFICIENT_HISTORY"
        if len(x5) >= 3:
            last3 = x5.tail(3)
            seq_ts = pd.to_datetime(last3["timestamp"], utc=True, errors="coerce")
            if not seq_ts.isna().any() and seq_ts.diff().dropna().eq(pd.Timedelta(minutes=5)).all():
                a, c = last3.iloc[0], last3.iloc[-1]
                out["fvg_5m_status"] = "AVAILABLE"
                out["fvg_bullish_5m"] = bool(float(c["low"]) > float(a["high"]))
                out["fvg_bearish_5m"] = bool(float(c["high"]) < float(a["low"]))
            else:
                out["fvg_5m_status"] = "GAPPED_HISTORY"
        else:
            out["fvg_5m_status"] = "INSUFFICIENT_HISTORY"
    # Derive a closed 4H context from 1H bars without requiring another API call.
    if df_1h is not None and not df_1h.empty:
        try:
            h1 = _closed_market_frame(df_1h, decision_ts, "1h")
            out["1h_history_bars_available"] = int(len(h1))
            if not h1.empty:
                out["htf4h_ema200_status"] = "INSUFFICIENT_HISTORY"
                out["1h_history_start_ts"] = h1["timestamp"].iloc[0].isoformat()
                out["1h_history_end_ts"] = h1["timestamp"].iloc[-1].isoformat()
                indexed_h1 = h1.set_index("timestamp")
                raw_agg = indexed_h1.resample("4h", label="left", closed="left").agg(
                    open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                    volume=("volume", "sum"), bar_count=("close", "count"),
                ).dropna(subset=["open", "high", "low", "close"])
                # A four-row bucket is not necessarily a complete 4h candle if
                # timestamps are malformed/off-grid. Verify the exact four opens.
                complete_buckets = []
                for bucket_start, group in indexed_h1.groupby(indexed_h1.index.floor("4h")):
                    expected = pd.date_range(bucket_start, periods=4, freq="1h", tz="UTC")
                    if len(group) == 4 and group.index.equals(expected):
                        complete_buckets.append(bucket_start)
                agg = raw_agg.loc[raw_agg.index.isin(complete_buckets)].copy()
                out["4h_complete_bars_available"] = int(len(agg))
                agg_for_calc = agg.reset_index(names="timestamp")
                contiguous_4h = _contiguous_history_suffix(agg_for_calc, pd.Timedelta(hours=4))
                if len(contiguous_4h) >= 200:
                    out["htf4h_ema200_status"] = "AVAILABLE" if len(contiguous_4h) == len(agg) else "AVAILABLE_CONTIGUOUS_SUFFIX"
                elif len(agg) >= 200:
                    out["htf4h_ema200_status"] = "GAPPED_OR_INCOMPLETE_HISTORY"
                elif len(h1) >= 804:
                    out["htf4h_ema200_status"] = "GAPPED_OR_INCOMPLETE_HISTORY"
                if len(contiguous_4h) >= 2:
                    c4 = float(contiguous_4h["close"].iloc[-1])
                    previous_c4 = float(contiguous_4h["close"].iloc[-2])
                    out["htf4h_return_4h_pct"] = (c4 / previous_c4 - 1.0) * 100.0 if previous_c4 > 0 else None
                if len(contiguous_4h) >= 50:
                    c4 = float(contiguous_4h["close"].iloc[-1])
                    ema50_4h = contiguous_4h["close"].ewm(span=50, adjust=False, min_periods=50).mean().iloc[-1]
                    out["htf4h_ema50_distance_pct"] = float((c4 / float(ema50_4h) - 1.0) * 100.0) if pd.notna(ema50_4h) and float(ema50_4h) > 0 else None
                    if pd.notna(ema50_4h):
                        out["htf4h_trend"] = "UP" if c4 > float(ema50_4h) else "DOWN"
                if len(contiguous_4h) >= 200:
                    c4 = float(contiguous_4h["close"].iloc[-1])
                    ema200_4h = contiguous_4h["close"].ewm(span=200, adjust=False, min_periods=200).mean().iloc[-1]
                    out["htf4h_ema200_distance_pct"] = float((c4 / float(ema200_4h) - 1.0) * 100.0) if pd.notna(ema200_4h) and float(ema200_4h) > 0 else None
        except Exception:
            out["htf4h_ema200_status"] = "CALCULATION_ERROR"

    bx5 = _closed_market_frame(btc_df_5m, decision_ts, "5m")
    btc5_suffix = _contiguous_history_suffix(bx5, pd.Timedelta(minutes=5))
    if len(btc5_suffix) >= 2:
        bc = _safe_float(btc5_suffix["close"].iloc[-1]); p1 = _safe_float(btc5_suffix["close"].iloc[-2])
        if bc and p1 and p1 > 0:
            out["btc_return_5m_pct"] = (bc / p1 - 1.0) * 100.0
            out["btc_return_5m_status"] = "AVAILABLE" if len(btc5_suffix) == len(bx5) else "AVAILABLE_CONTIGUOUS_SUFFIX"
    elif len(bx5) >= 2:
        out["btc_return_5m_status"] = "GAPPED_HISTORY"
    else:
        out["btc_return_5m_status"] = "INSUFFICIENT_HISTORY"
    if len(btc5_suffix) >= 13:
        bc = _safe_float(btc5_suffix["close"].iloc[-1]); p12 = _safe_float(btc5_suffix["close"].iloc[-13])
        if bc and p12 and p12 > 0:
            out["btc_return_1h_pct"] = (bc / p12 - 1.0) * 100.0
            out["btc_return_1h_status"] = "AVAILABLE" if len(btc5_suffix) == len(bx5) else "AVAILABLE_CONTIGUOUS_SUFFIX"
    elif len(bx5) >= 13:
        out["btc_return_1h_status"] = "GAPPED_HISTORY"
    else:
        out["btc_return_1h_status"] = "INSUFFICIENT_HISTORY"

    bx1 = _closed_market_frame(btc_df_1h, decision_ts, "1h")
    out["btc_1h_history_bars_available"] = int(len(bx1))
    btc1_suffix = _contiguous_history_suffix(bx1, pd.Timedelta(hours=1))
    if not bx1.empty:
        out["btc_ema200_status"] = "INSUFFICIENT_HISTORY"
        out["btc_ema50_status"] = "INSUFFICIENT_HISTORY"
    if len(btc1_suffix) >= 50:
        bc = _safe_float(btc1_suffix["close"].iloc[-1])
        ema = btc1_suffix["close"].ewm(span=50, adjust=False, min_periods=50).mean().iloc[-1]
        if bc and pd.notna(ema) and float(ema) > 0:
            out["btc_ema50_distance_pct"] = (bc / float(ema) - 1.0) * 100.0
            out["btc_ema50_status"] = "AVAILABLE" if len(btc1_suffix) == len(bx1) else "AVAILABLE_CONTIGUOUS_SUFFIX"
    elif len(bx1) >= 50:
        out["btc_ema50_status"] = "GAPPED_HISTORY"
    if len(btc1_suffix) >= 200:
        bc = _safe_float(btc1_suffix["close"].iloc[-1])
        ema = btc1_suffix["close"].ewm(span=200, adjust=False, min_periods=200).mean().iloc[-1]
        if bc and pd.notna(ema) and float(ema) > 0:
            out["btc_ema200_distance_pct"] = (bc / float(ema) - 1.0) * 100.0
            out["btc_ema200_status"] = "AVAILABLE" if len(btc1_suffix) == len(bx1) else "AVAILABLE_CONTIGUOUS_SUFFIX"
    elif len(bx1) >= 200:
        out["btc_ema200_status"] = "GAPPED_HISTORY"
    return out

def build_research_features(
    *,
    symbol: str,
    direction: str,
    zone: dict[str, Any],
    bar: dict[str, Any],
    df_1h: pd.DataFrame | None = None,
    df_5m: pd.DataFrame | None = None,
    touch_count_before_trigger: int | None = None,
    structure_room_r: float | None = None,
    decision_ts: str | None = None,
    market_context: dict[str, Any] | None = None,
    account_context: dict[str, Any] | None = None,
    btc_df_5m: pd.DataFrame | None = None,
    btc_df_1h: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute shadow-only features known no later than the research decision time."""
    # Callers normally pass the canonical decision boundary explicitly. For
    # compatibility with direct/helper callers, infer the same boundary from
    # the event bar when it is omitted; otherwise time-series helpers would
    # receive None and include every later candle in the supplied frame.
    parsed_decision_ts = _parse_timestamp(
        decision_ts
        or bar.get("decision_ts")
        or bar.get("observation_ts")
        or bar.get("close_time")
    )
    if parsed_decision_ts is None:
        trigger_open_ts = _parse_timestamp(bar.get("timestamp"))
        if trigger_open_ts is not None:
            parsed_decision_ts = trigger_open_ts + pd.Timedelta(minutes=5)
    decision_ts = parsed_decision_ts.isoformat() if parsed_decision_ts is not None else None
    if parsed_decision_ts is None:
        # Without a valid event/decision timestamp there is no safe as-of
        # boundary. Keep bar-local geometry, but do not derive time-series
        # features from an unbounded frame that may contain future candles.
        df_1h = None
        df_5m = None
        btc_df_5m = None
        btc_df_1h = None

    top = _safe_float(zone.get("top"))
    bottom = _safe_float(zone.get("btm"))
    poi = _safe_float(zone.get("poi"))
    close = _safe_float(bar.get("close"))
    high = _safe_float(bar.get("high"))
    low = _safe_float(bar.get("low"))
    open_ = _safe_float(bar.get("open"))
    volume = _safe_float(bar.get("volume"))
    width = top - bottom if top is not None and bottom is not None else None
    rng = high - low if high is not None and low is not None else None
    body = abs(close - open_) if close is not None and open_ is not None else None
    features: dict[str, Any] = {
        "zone_age_bars": zone.get("age_bars"),
        "zone_origin_ts_ms": zone.get("origin_ts_ms"),
        "zone_age_hours": None,
        "departure_impulse_atr": None,
        "departure_body_to_range": None,
        "departure_volume_ratio_20": None,
        "departure_impulse_status": "NOT_CAPTURED",
        "departure_volume_ratio_20_status": "NOT_CAPTURED",
        "ema50_history_status": "NOT_CAPTURED",
        "ema200_history_status": "NOT_CAPTURED",
        "market_context_id": (market_context or {}).get("context_id"),
        "market_context_status": (market_context or {}).get("status"),
        "market_context_persisted": (market_context or {}).get("persisted"),
        "market_context_persisted_at_ms": (market_context or {}).get("persisted_at_ms"),
        "market_context_persist_write_started_at_ms": (market_context or {}).get("persist_write_started_at_ms"),
        "account_context_id": (market_context or {}).get("account_context_id"),
        "feature_availability_ts": decision_ts,
        "zone_width_abs": width if width is not None and width > 0 else None,
        "zone_width_pct": (width / close * 100.0) if width is not None and close and close > 0 else None,
        "distance_to_midpoint_pct": (abs(close - poi) / poi * 100.0) if close is not None and poi and poi > 0 else None,
        "zone_penetration_ratio": None,
        "body_to_range": (body / rng) if body is not None and rng and rng > 0 else None,
        "upper_wick_ratio": ((high - max(open_, close)) / rng) if high is not None and open_ is not None and close is not None and rng and rng > 0 else None,
        "lower_wick_ratio": ((min(open_, close) - low) / rng) if low is not None and open_ is not None and close is not None and rng and rng > 0 else None,
        "close_location": ((close - low) / rng) if close is not None and low is not None and rng and rng > 0 else None,
        "range_pct": (rng / close * 100.0) if rng is not None and close and close > 0 else None,
        "volume": volume,
        "volume_ratio_5m20_status": "NOT_CAPTURED",
        "touch_count_before_trigger": touch_count_before_trigger,
        "structure_room_R": structure_room_r,
        "directional_candle_ok_current": (close >= open_) if direction == "LONG" and close is not None and open_ is not None else (close <= open_ if direction == "SHORT" and close is not None and open_ is not None else None),
        "directional_close_location": None,
        "5m_range_atr": None,
        "5m_body_atr": None,
        "trigger_hour_utc": None,
        "decision_hour_utc": None,
        "trigger_session_utc": None,
        "decision_session_utc": None,
        "shadow_directional_candle_ok": None,
        "shadow_directional_threshold": 0.30,
        "shadow_penetration_le_20pct": None,
        "shadow_penetration_le_50pct": None,
        "shadow_penetration_70_100pct": None,
        "shadow_penetration_priority": "UNKNOWN",
        "shadow_penetration_priority_applied": False,
        "shadow_volume_ge_0_8": None,
        "shadow_volume_ge_1_2": None,
        "shadow_volume_ge_1_5": None,
        "shadow_structure_ge_0_5R": None,
        "shadow_structure_ge_1_0R": None,
        "shadow_structure_ge_1_2R": None,
        "shadow_structure_ge_1_5R": None,
        "shadow_age_le_24h": None,
        "shadow_age_le_48h": None,
        "shadow_age_le_72h": None,
    }
    if features.get("zone_age_bars") is None and df_1h is not None and not df_1h.empty:
        x1_causal = _closed_market_frame(df_1h, decision_ts, "1h")
        if not x1_causal.empty:
            current_idx = len(x1_causal) - 1
            try:
                zone_start = int(zone.get("start", current_idx))
            except (TypeError, ValueError):
                zone_start = current_idx
            features["zone_age_bars"] = max(0, int(current_idx - zone_start))
    if width is not None and width > 0 and high is not None and low is not None:
        penetration = ((top - low) / width) if direction == "LONG" and top is not None else ((high - bottom) / width if direction == "SHORT" and bottom is not None else None)
        features["zone_penetration_ratio"] = penetration
        if penetration is not None:
            features["shadow_penetration_le_20pct"] = penetration <= 0.20
            features["shadow_penetration_le_50pct"] = penetration <= 0.50
            deep_penetration = 0.70 <= penetration <= 1.00
            features["shadow_penetration_70_100pct"] = deep_penetration
            features["shadow_penetration_priority"] = "HIGH" if deep_penetration else "NORMAL"
            # Informational research annotation only. It is never consumed by
            # run_once execution gates, scoring, or signal ordering.
            features["shadow_penetration_priority_applied"] = False

    trigger_ts_for_features = _parse_timestamp(bar.get("timestamp"))
    decision_ts_for_features = _parse_timestamp(decision_ts)
    if trigger_ts_for_features is not None:
        features["trigger_hour_utc"] = int(trigger_ts_for_features.hour)
        features["trigger_session_utc"] = _session_name(trigger_ts_for_features)
    if decision_ts_for_features is not None:
        features["decision_hour_utc"] = int(decision_ts_for_features.hour)
        features["decision_session_utc"] = _session_name(decision_ts_for_features)

    vr = None
    if volume is not None and df_5m is not None and not df_5m.empty and "volume" in df_5m.columns and "timestamp" in df_5m.columns:
        try:
            trigger_ts = _parse_timestamp(bar.get("timestamp"))
            x5 = df_5m.copy()
            x5["timestamp"] = x5["timestamp"].map(_parse_timestamp)
            x5["volume"] = pd.to_numeric(x5["volume"], errors="coerce")
            x5 = x5.dropna(subset=["timestamp", "volume"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
            prior = x5.loc[x5["timestamp"] < trigger_ts].tail(20) if trigger_ts is not None else x5.iloc[0:0]
            if trigger_ts is None:
                features["volume_ratio_5m20_status"] = "INVALID_TRIGGER_TIMESTAMP"
            elif len(prior) < 20:
                features["volume_ratio_5m20_status"] = "INSUFFICIENT_HISTORY"
            else:
                prior_ts = prior["timestamp"]
                contiguous = (
                    prior_ts.diff().dropna().eq(pd.Timedelta(minutes=5)).all()
                    and prior_ts.iloc[-1] + pd.Timedelta(minutes=5) == trigger_ts
                )
                if not contiguous:
                    features["volume_ratio_5m20_status"] = "GAPPED_HISTORY"
                else:
                    avg = float(prior["volume"].mean())
                    if math.isfinite(avg) and avg > 0:
                        vr = volume / avg
                        features["volume_ratio_5m20_status"] = "AVAILABLE"
                    else:
                        features["volume_ratio_5m20_status"] = "INVALID_BASELINE"
        except Exception:
            vr = None
            features["volume_ratio_5m20_status"] = "CALCULATION_ERROR"
    features["volume_ratio_5m20"] = vr
    # Preserve the pre-existing source vocabulary for downstream readers; the
    # precise reason for an unavailable value is exposed independently in
    # volume_ratio_5m20_status.
    features["volume_ratio_5m20_source"] = (
        "5M_PREVIOUS_20_CONSECUTIVE_CLOSED_BARS"
        if vr is not None
        else "UNAVAILABLE_TRIGGER_TIMESTAMP_OR_20_BAR_BASELINE"
    )

    # Match the forensic candle geometry from the trigger boundary, but keep it
    # explicitly 5m/ATR14 so it cannot be confused with the strategy's existing
    # 1H ATR50 zone-forensic fields.
    try:
        x5_forensic = _closed_market_frame(df_5m, decision_ts, "5m") if df_5m is not None and not df_5m.empty else pd.DataFrame()
        if len(x5_forensic) >= 14 and close is not None and rng is not None and rng >= 0:
            atr14 = _simple_atr(x5_forensic, 14)
            if atr14 is not None and atr14 > 0:
                features["5m_range_atr"] = rng / atr14
                features["5m_body_atr"] = (body / atr14) if body is not None else None
    except Exception:
        pass
    if features.get("close_location") is not None:
        features["directional_close_location"] = (
            features["close_location"] if str(direction).upper() == "LONG"
            else 1.0 - float(features["close_location"])
            if str(direction).upper() == "SHORT" else None
        )
    # Explicit approach-to-zone metrics are computed from bars strictly before the trigger bar.
    if df_5m is not None and not df_5m.empty and bar.get("timestamp") is not None:
        try:
            trigger_ts = _parse_timestamp(bar.get("timestamp"))
            x5a = _closed_market_frame(df_5m, decision_ts, "5m")
            if trigger_ts is not None and not x5a.empty:
                pre = x5a.loc[x5a["timestamp"] < trigger_ts].copy()
                if not pre.empty:
                    approach_close = _safe_float(pre["close"].iloc[-1])
                    for n, key in ((1, "approach_return_5m_pct"), (3, "approach_return_15m_pct"), (6, "approach_return_30m_pct"), (12, "approach_return_1h_pct")):
                        if len(pre) > n and approach_close and approach_close > 0:
                            current_ts = _parse_timestamp(pre["timestamp"].iloc[-1])
                            previous_ts = _parse_timestamp(pre["timestamp"].iloc[-1-n])
                            if current_ts is None or previous_ts is None or current_ts - previous_ts != pd.Timedelta(minutes=5*n):
                                continue
                            prev = _safe_float(pre["close"].iloc[-1-n])
                            if prev and prev > 0:
                                raw = (approach_close / prev - 1.0) * 100.0
                                features[key] = raw if direction == "LONG" else -raw
                    if features.get("approach_return_15m_pct") is not None:
                        features["approach_speed_15m_pct_per_min"] = abs(float(features["approach_return_15m_pct"])) / 15.0
                    if features.get("approach_return_30m_pct") is not None:
                        features["approach_speed_30m_pct_per_min"] = abs(float(features["approach_return_30m_pct"])) / 30.0
                    approach_atr = _simple_atr(pre, 14)
                    if approach_atr and approach_atr > 0:
                        for count, key in ((3, "approach_range_atr_15m"), (6, "approach_range_atr_30m")):
                            if len(pre) >= count:
                                rr = float((pre["high"].tail(count) - pre["low"].tail(count)).sum()) / approach_atr
                                features[key] = rr
                    # Count consecutive close-to-close moves in the signal direction; this
                    # remains meaningful even when individual candles are small/doji-like.
                    streak = 0
                    desired_positive = direction == "LONG"
                    for i in range(len(pre) - 1, 0, -1):
                        previous_ts = _parse_timestamp(pre["timestamp"].iloc[i - 1])
                        current_ts = _parse_timestamp(pre["timestamp"].iloc[i])
                        if previous_ts is None or current_ts is None or current_ts - previous_ts != pd.Timedelta(minutes=5):
                            break
                        prev_close = _safe_float(pre["close"].iloc[i - 1]); curr_close = _safe_float(pre["close"].iloc[i])
                        if prev_close is None or curr_close is None or curr_close == prev_close:
                            break
                        same = curr_close > prev_close if desired_positive else curr_close < prev_close
                        if not same:
                            break
                        streak += 1
                    features["approach_directional_streak"] = streak
        except Exception:
            pass

    if vr is not None:
        features["shadow_volume_ge_0_8"] = vr >= 0.8
        features["shadow_volume_ge_1_2"] = vr >= 1.2
        features["shadow_volume_ge_1_5"] = vr >= 1.5

    if structure_room_r is not None:
        try:
            room = float(structure_room_r)
            if math.isfinite(room):
                features["shadow_structure_ge_0_5R"] = room >= 0.5
                features["shadow_structure_ge_1_0R"] = room >= 1.0
                features["shadow_structure_ge_1_2R"] = room >= 1.2
                features["shadow_structure_ge_1_5R"] = room >= 1.5
        except (TypeError, ValueError):
            pass

    if close is not None and open_ is not None and rng and rng > 0 and high is not None and low is not None:
        body_ratio = abs(close - open_) / rng
        if direction == "LONG":
            features["shadow_directional_candle_ok"] = close > open_ and ((close - low) / rng) >= 0.70 and body_ratio >= 0.30
        elif direction == "SHORT":
            features["shadow_directional_candle_ok"] = close < open_ and ((high - close) / rng) >= 0.70 and body_ratio >= 0.30

    origin_ms = zone.get("origin_ts_ms")
    try:
        origin_num = float(origin_ms) if origin_ms is not None else None
        origin = pd.to_datetime(int(origin_num), unit="ms", utc=True) if origin_num is not None and math.isfinite(origin_num) and origin_num > 0 else None
        trigger = _parse_timestamp(bar.get("timestamp"))
        if origin is not None and trigger is not None and origin <= trigger:
            features["zone_age_hours"] = (trigger - origin).total_seconds() / 3600.0
    except (TypeError, ValueError, OverflowError):
        pass
    age_h = features.get("zone_age_hours")
    if age_h is not None:
        features["shadow_age_le_24h"] = age_h <= 24
        features["shadow_age_le_48h"] = age_h <= 48
        features["shadow_age_le_72h"] = age_h <= 72

    # Higher-timeframe features are anchored to the latest fully closed 1H candle
    # known at the decision timestamp, preventing use of an in-progress 1H candle.
    if df_1h is not None and not df_1h.empty and "close" in df_1h.columns:
        try:
            asof_ts = _parse_timestamp(decision_ts or bar.get("decision_ts") or bar.get("observation_ts")) or _parse_timestamp(bar.get("timestamp"))
            x1 = df_1h.copy()
            x1["timestamp"] = x1["timestamp"].map(_parse_timestamp)
            x1["close"] = pd.to_numeric(x1["close"], errors="coerce")
            x1 = x1.dropna(subset=["timestamp", "close"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
            if asof_ts is not None:
                x1 = x1.loc[x1["timestamp"] + pd.Timedelta(hours=1) <= asof_ts].reset_index(drop=True)
            closes = x1["close"]
            features["ema50_history_status"] = "INSUFFICIENT_HISTORY"
            features["ema200_history_status"] = "INSUFFICIENT_HISTORY"
            if len(closes) >= 2:
                current = float(closes.iloc[-1])
                for label, bars_back in (("1h",1),("3h",3),("6h",6),("12h",12),("24h",24)):
                    if len(closes) > bars_back and current > 0:
                        elapsed = x1["timestamp"].iloc[-1] - x1["timestamp"].iloc[-1-bars_back]
                        if elapsed != pd.Timedelta(hours=bars_back):
                            continue
                        prior = float(closes.iloc[-1-bars_back])
                        if math.isfinite(prior) and prior > 0:
                            features[f"return_{label}_pct"] = (current / prior - 1.0) * 100.0

            contiguous_1h = _contiguous_history_suffix(x1, pd.Timedelta(hours=1))
            gap_exists = len(contiguous_1h) < len(x1)
            if len(contiguous_1h) >= 50:
                ema50_series = contiguous_1h["close"].ewm(span=50, adjust=False, min_periods=50).mean()
                ema50 = ema50_series.iloc[-1]
                if current > 0 and pd.notna(ema50) and float(ema50) > 0:
                    features["ema50_distance_pct"] = (current / float(ema50) - 1.0) * 100.0
                if len(ema50_series) > 1 and pd.notna(ema50) and pd.notna(ema50_series.iloc[-2]):
                    features["ema50_trend_up"] = bool(ema50 > ema50_series.iloc[-2])
                features["ema50_history_status"] = "AVAILABLE_CONTIGUOUS_SUFFIX" if gap_exists else "AVAILABLE"
            elif len(x1) >= 50:
                features["ema50_history_status"] = "GAPPED_HISTORY"

            if len(contiguous_1h) >= 200:
                ema200_series = contiguous_1h["close"].ewm(span=200, adjust=False, min_periods=200).mean()
                ema200 = ema200_series.iloc[-1]
                if current > 0 and pd.notna(ema200) and float(ema200) > 0:
                    features["ema200_distance_pct"] = (current / float(ema200) - 1.0) * 100.0
                if len(ema200_series) > 1 and pd.notna(ema200) and pd.notna(ema200_series.iloc[-2]):
                    features["ema200_trend_up"] = bool(ema200 > ema200_series.iloc[-2])
                features["ema200_history_status"] = "AVAILABLE_CONTIGUOUS_SUFFIX" if gap_exists else "AVAILABLE"
            elif len(x1) >= 200:
                features["ema200_history_status"] = "GAPPED_HISTORY"
        except Exception:
            features["ema50_history_status"] = "CALCULATION_ERROR"
            features["ema200_history_status"] = "CALCULATION_ERROR"
    features.update(_derive_time_series_features(
        direction=direction, df_5m=df_5m, df_1h=df_1h, decision_ts=decision_ts,
        btc_df_5m=btc_df_5m, btc_df_1h=btc_df_1h,
    ))

    # SHORT filter candidates from the approved discovery design.  These are
    # deliberately stored as booleans/UNKNOWN values for OOS evaluation only.
    # No production execution gate reads these fields.
    btc_distance = features.get("btc_ema50_distance_pct")
    body_ratio = features.get("body_to_range")
    lower_wick_ratio = features.get("lower_wick_ratio")
    is_short = str(direction).upper() == "SHORT"
    geometry_bad = (
        is_short
        and body_ratio is not None
        and lower_wick_ratio is not None
        and float(body_ratio) > SHADOW_SHORT_BODY_TO_RANGE_GT
        and float(lower_wick_ratio) < SHADOW_SHORT_LOWER_WICK_LT
    )
    btc_gt_025 = None if btc_distance is None else bool(is_short and float(btc_distance) > SHADOW_SHORT_BTC_EMA50_GT_025)
    btc_gt_050 = None if btc_distance is None else bool(is_short and float(btc_distance) > SHADOW_SHORT_BTC_EMA50_GT_050)
    features.update({
        "shadow_short_filter_experiment": SHADOW_SHORT_FILTER_EXPERIMENT,
        "shadow_short_geometry_bad": geometry_bad,
        "shadow_short_geometry_body_to_range_gt": SHADOW_SHORT_BODY_TO_RANGE_GT,
        "shadow_short_geometry_lower_wick_lt": SHADOW_SHORT_LOWER_WICK_LT,
        "shadow_short_btc_ema50_gt_025": btc_gt_025,
        "shadow_short_btc_ema50_gt_050": btc_gt_050,
        "shadow_short_combined_gt_025": (None if btc_gt_025 is None else bool(geometry_bad and btc_gt_025)),
        "shadow_short_combined_gt_050": (None if btc_gt_050 is None else bool(geometry_bad and btc_gt_050)),
    })
    context = dict(market_context or {})
    context_phase = str(context.get("capture_phase") or "").upper()
    if context:
        features["market_context_id"] = context.get("context_id")
        features["market_context_capture_phase"] = context_phase or "UNSPECIFIED"
        features["market_context_feature_time_semantics"] = context.get("feature_time_semantics")
        features["market_context_captured_at_ms"] = context.get("captured_at_ms")
        features["market_context_capture_completed_at_ms"] = context.get("capture_completed_at_ms")
        features["market_context_context_capture_span_ms"] = context.get("context_capture_span_ms")
        features["market_context_trigger_to_capture_ms"] = context.get("trigger_to_context_capture_ms")
        features["market_context_age_ms_at_order_ready"] = context.get("context_age_ms_at_order_ready")
        features["market_context_lag_ms_from_decision_boundary"] = context.get("context_lag_ms_from_decision_boundary")
    if account_context:
        context["account_context"] = account_context
    account = context.get("account_context") or {}
    if isinstance(account, dict):
        for src, dst in (("account_context_id", "account_context_id"), ("equity", "account_equity"), ("available_margin", "account_available_margin"), ("used_margin", "account_used_margin"), ("unrealized_profit", "account_unrealized_profit"), ("realized_profit", "account_realized_profit"), ("freezed_margin", "account_freezed_margin"), ("open_positions_count", "account_open_positions_count"), ("long_positions_count", "account_long_positions_count"), ("short_positions_count", "account_short_positions_count"), ("open_positions_notional_usdt", "account_open_positions_notional_usdt"), ("open_positions_unrealized_profit", "account_open_positions_unrealized_profit"), ("recent_fill_count", "account_recent_fill_count"), ("recent_fill_fee_total", "account_recent_fill_fee_total"), ("recent_fill_realized_pnl_total", "account_recent_fill_realized_pnl_total"), ("recent_realized_pnl_total", "account_recent_realized_pnl_total"), ("recent_realized_pnl_source", "account_recent_realized_pnl_source"), ("recent_fill_source", "account_recent_fill_source"), ("recent_force_order_count", "account_recent_force_order_count"), ("recent_liquidation_count", "account_recent_liquidation_count"), ("recent_adl_count", "account_recent_adl_count")):
            if src in account:
                features[dst] = account.get(src)
        try:
            used = float(account.get("used_margin")); equity = float(account.get("equity"))
            if math.isfinite(used) and math.isfinite(equity) and equity > 0:
                features["account_used_margin_ratio"] = used / equity
        except (TypeError, ValueError):
            features["account_used_margin_ratio"] = None
    # Rich market context captured after the trigger boundary is never flattened
    # into causal signal-time columns. Keep it under an explicit pre-execution
    # namespace so downstream analysis cannot accidentally treat later data as
    # though it existed at trigger-bar close.
    if context and context_phase == "PRE_EXECUTION":
        book = context.get("order_book") or {}
        trades = context.get("recent_trades") or {}
        features["pre_execution_context"] = sanitize({
            "context_id": context.get("context_id"),
            "status": context.get("status"),
            "capture_phase": context.get("capture_phase"),
            "captured_at_ms": context.get("captured_at_ms"),
            "capture_completed_at_ms": context.get("capture_completed_at_ms"),
            "context_capture_span_ms": context.get("context_capture_span_ms"),
            "decision_boundary_ts": context.get("decision_boundary_ts"),
            "pre_execution_decision_ts": context.get("pre_execution_decision_ts"),
            "context_age_ms_at_order_ready": context.get("context_age_ms_at_order_ready"),
            "context_age_ms_at_execution_call_start": context.get("context_age_ms_at_execution_call_start"),
            "context_lag_ms_from_decision_boundary": context.get("context_lag_ms_from_decision_boundary"),
            "funding_rate": context.get("funding_rate"),
            "funding_rate_pct": context.get("funding_rate_pct"),
            "funding_rate_unit": context.get("funding_rate_unit"),
            "next_funding_time_ms": context.get("next_funding_time_ms"),
            "open_interest": context.get("open_interest"),
            "open_interest_raw": context.get("open_interest_raw"),
            "open_interest_unit": context.get("open_interest_unit"),
            "open_interest_ts": context.get("open_interest_ts"),
            "mark_price": context.get("mark_price"),
            "index_price": context.get("index_price"),
            "mark_index_basis_pct": context.get("mark_index_basis_pct"),
            "order_book": book,
            "recent_trades": trades,
        })
    else:
        for src, dst in (("funding_rate","funding_rate"),("funding_rate_pct","funding_rate_pct"),("funding_rate_unit","funding_rate_unit"),("mark_price","mark_price"),("index_price","index_price"),("mark_index_basis_pct","mark_index_basis_pct"),("open_interest","open_interest"),("open_interest_raw","open_interest_raw"),("open_interest_unit","open_interest_unit"),("open_interest_ts","open_interest_ts"),("premium_index_ts","premium_index_ts"),("next_funding_time_ms","next_funding_time_ms"),("analysis_provider","analysis_provider"),("analysis_source","analysis_source"),("context_provider","context_provider"),("context_source","context_source"),("cross_venue_binance_price","cross_venue_binance_price"),("cross_venue_bingx_price","cross_venue_bingx_price"),("cross_venue_deviation_pct","cross_venue_deviation_pct"),("cross_venue_metric","cross_venue_metric")):
            if src in context: features[dst] = context.get(src)
        book = context.get("order_book") or {}
        for src, dst in (("best_bid","book_best_bid"),("best_ask","book_best_ask"),("spread_pct","book_spread_pct"),("book_mid_price","book_mid_price"),("depth_reference_type","book_depth_reference_type"),("depth_reference_price","book_depth_reference_price"),("bid_qty_5","book_bid_qty_5"),("ask_qty_5","book_ask_qty_5"),("bid_qty_10","book_bid_qty_10"),("ask_qty_10","book_ask_qty_10"),("book_imbalance_5","book_imbalance_5"),("book_imbalance_10","book_imbalance_10"),("bid_quote_5","book_bid_quote_5"),("ask_quote_5","book_ask_quote_5"),("bid_quote_10","book_bid_quote_10"),("ask_quote_10","book_ask_quote_10"),("book_quote_imbalance_5","book_quote_imbalance_5"),("book_quote_imbalance_10","book_quote_imbalance_10"),("microprice","book_microprice"),("microprice_distance_pct","book_microprice_distance_pct"),("bid_depth_quote_0_1pct","book_bid_depth_quote_0_1pct"),("ask_depth_quote_0_1pct","book_ask_depth_quote_0_1pct"),("bid_depth_quote_0_5pct","book_bid_depth_quote_0_5pct"),("ask_depth_quote_0_5pct","book_ask_depth_quote_0_5pct"),("bid_depth_quote_1pct","book_bid_depth_quote_1pct"),("ask_depth_quote_1pct","book_ask_depth_quote_1pct")):
            if src in book: features[dst] = book.get(src)
        features["quote_source"] = context.get("quote_source")
        features["quote_sources_attempted"] = context.get("quote_sources_attempted")
        features["quote_fallback_reason"] = context.get("quote_fallback_reason")
        features["quote_captured_at"] = context.get("captured_at")
        trades = context.get("recent_trades") or {}
        for src, dst in (("valid_trade_count","recent_trade_count"),("buy_aggressor_quote","recent_buy_aggressor_quote"),("sell_aggressor_quote","recent_sell_aggressor_quote"),("aggressor_delta_quote","recent_aggressor_delta_quote"),("buy_aggressor_ratio","recent_buy_aggressor_ratio"),("buyer_maker_field_present_count","recent_buyer_maker_present_count"),("buyer_maker_field_missing_count","recent_buyer_maker_missing_count"),("buyer_maker_field_coverage","recent_buyer_maker_coverage"),("trade_min_price","recent_trade_min_price"),("trade_max_price","recent_trade_max_price"),("last_trade_ts","recent_last_trade_ts"),("first_trade_ts","recent_first_trade_ts"),("sample_span_seconds","recent_trade_sample_span_seconds"),("avg_trade_quote","recent_avg_trade_quote")):
            if src in trades: features[dst] = trades.get(src)
    # Zone-departure measurements from the existing origin; these never gate production.
    if df_1h is not None and not df_1h.empty and zone.get("start") is not None:
        features["departure_impulse_status"] = "INSUFFICIENT_HISTORY"
        features["departure_volume_ratio_20_status"] = "INSUFFICIENT_HISTORY"
        try:
            x1 = _closed_market_frame(df_1h, decision_ts, "1h")
            start = int(zone.get("start"))
            if 0 <= start < len(x1):
                base_row = x1.iloc[start]
                o=_safe_float(base_row.get("open")); h=_safe_float(base_row.get("high")); l=_safe_float(base_row.get("low")); c=_safe_float(base_row.get("close")); v=_safe_float(base_row.get("volume"))
                if o is not None and h is not None and l is not None and c is not None and h>l:
                    features["departure_body_to_range"] = abs(c-o)/(h-l)
                if start + 6 < len(x1):
                    impulse_window = x1.iloc[start:start+7]
                    impulse_ts = pd.to_datetime(impulse_window["timestamp"], utc=True, errors="coerce")
                    if not impulse_ts.isna().any() and impulse_ts.diff().dropna().eq(pd.Timedelta(hours=1)).all():
                        base = _safe_float(impulse_window.iloc[0].get("close"))
                        endc = _safe_float(impulse_window.iloc[-1].get("close"))
                        atr = _safe_float(impulse_window.iloc[0].get("atr50")) if "atr50" in impulse_window.columns else None
                        if base is not None and endc is not None and atr is not None and atr > 0:
                            features["departure_impulse_atr"] = abs(endc-base)/atr
                            features["departure_impulse_status"] = "AVAILABLE"
                        else:
                            features["departure_impulse_status"] = "INVALID_BASELINE"
                    else:
                        features["departure_impulse_status"] = "GAPPED_HISTORY"
                if v is not None and start >= 20:
                    baseline_window = x1.iloc[start-20:start+1]
                    baseline_ts = pd.to_datetime(baseline_window["timestamp"], utc=True, errors="coerce")
                    if not baseline_ts.isna().any() and baseline_ts.diff().dropna().eq(pd.Timedelta(hours=1)).all():
                        pv=pd.to_numeric(baseline_window.iloc[:-1]["volume"],errors="coerce").dropna()
                        if len(pv)==20 and float(pv.mean())>0:
                            features["departure_volume_ratio_20"] = v/float(pv.mean())
                            features["departure_volume_ratio_20_status"] = "AVAILABLE"
                        else:
                            features["departure_volume_ratio_20_status"] = "INVALID_BASELINE"
                    else:
                        features["departure_volume_ratio_20_status"] = "GAPPED_HISTORY"
        except Exception:
            features["departure_impulse_status"] = "CALCULATION_ERROR"
            features["departure_volume_ratio_20_status"] = "CALCULATION_ERROR"
    return sanitize(features)


def _elapsed_minutes_safe(start_ts: Any, end_ts: Any) -> float | None:
    try:
        a = _parse_timestamp(start_ts); b = _parse_timestamp(end_ts)
        if a is None or b is None:
            return None
        return max(0.0, (b - a).total_seconds() / 60.0)
    except Exception:
        return None


def _safe_float(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _event_decision_boundary_ts(event: dict[str, Any]) -> str | None:
    """Return the close timestamp of the event's 5m bar, never scan wall-clock."""
    raw = event.get("timestamp") or (event.get("bar") or {}).get("timestamp")
    ts = _parse_timestamp(raw)
    return (ts + pd.Timedelta(minutes=5)).isoformat() if ts is not None else None


def build_observation_from_touch_event(
    *,
    event: dict[str, Any],
    symbol: str,
    zone: dict[str, Any] | None,
    direction: str,
    df_1h: pd.DataFrame | None,
    df_5m: pd.DataFrame | None = None,
    zone_visit_id: str | None = None,
    scan_id: str,
    decision_ts: str | None = None,
    strategy_version: str,
    code_commit_sha: str | None,
    provider: str | None = None,
    source: str | None = None,
    market_context: dict[str, Any] | None = None,
    account_context: dict[str, Any] | None = None,
    btc_df_5m: pd.DataFrame | None = None,
    btc_df_1h: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    zone = dict(zone or {})
    bar = dict(event.get("bar") or {})
    ts = event.get("timestamp")
    if not ts:
        return None
    event_decision_ts = _event_decision_boundary_ts(event) or decision_ts
    # The outer event timestamp is the authoritative 5m event boundary. Keep it
    # inside entry_bar as well so downstream feature calculations never fall back
    # to an unbounded tail of bars (which would permit lookahead).
    bar.setdefault("timestamp", ts)
    zone_id_value = str(zone.get("zone_id") or event.get("zone_key") or "")
    if not zone_id_value:
        zone_kind = str(zone.get("kind") or ("DEMAND" if str(direction).upper() == "LONG" else "SUPPLY")).upper()
        origin_ts_ms = int(zone.get("origin_ts_ms") or -1)
        zone_id_value = stable_id(
            f"ZONE:{str(symbol).upper()}:{zone_kind}:{origin_ts_ms}",
            prefix="ZID_",
        )
    event_type_raw = str(event.get("reason", "UNKNOWN"))
    mapping = {
        "signal_created": "SIGNAL_CREATED",
        "ambiguous_overlap": "TOUCH_BLOCKED",
        "previous_5m_midpoint_touch": "TOUCH_BLOCKED",
        "previous_5m_zone_touch": "TOUCH_BLOCKED",
        "stale_midpoint_touch_ignored": "TOUCH_STALE",
        "stale_zone_touch_ignored": "TOUCH_STALE",
        "directional_candle_required": "TOUCH_REJECTED",
        "zone_not_active": "ACTIVATION_BLOCK",
    }
    event_type = mapping.get(event_type_raw, "TOUCH_REJECTED")
    structure_room = None
    structural_distance = None
    try:
        raw_distance = event.get("structural_distance")
        if raw_distance is not None:
            structural_distance = float(raw_distance)
        else:
            raw_room = event.get("structure_room_R")
            structure_room = float(raw_room) if raw_room is not None else None
        if structural_distance is not None and math.isfinite(structural_distance):
            reference_for_r = event.get("entry_ref") or bar.get("close")
            reference_for_r = float(reference_for_r)
            stop_pct = float(os.environ.get("FIXED_STOP_PCT", "10.0"))
            nominal_risk = reference_for_r * (stop_pct / 100.0)
            if reference_for_r > 0 and nominal_risk > 0 and math.isfinite(nominal_risk):
                structure_room = structural_distance / nominal_risk
        if structural_distance is not None:
            event["structural_distance_price"] = structural_distance
    except Exception:
        structure_room = None
    if zone.get("age_bars") is None and df_1h is not None and not df_1h.empty:
        causal_df = _closed_market_frame(df_1h, event_decision_ts, "1h")
        if not causal_df.empty:
            current_idx = len(causal_df) - 1
            try:
                zone_start = int(zone.get("start", current_idx))
            except (TypeError, ValueError):
                zone_start = current_idx
            zone["age_bars"] = max(0, int(current_idx - zone_start))
    features = build_research_features(
        symbol=symbol,
        direction=direction,
        zone=zone,
        bar=bar,
        df_1h=df_1h,
        df_5m=df_5m,
        touch_count_before_trigger=event.get("touch_count_before_trigger"),
        decision_ts=event_decision_ts,
        structure_room_r=structure_room,
        market_context=market_context, account_context=account_context, btc_df_5m=btc_df_5m, btc_df_1h=btc_df_1h,
    )
    reference_price = event.get("entry_ref")
    if reference_price is None:
        reference_price = bar.get("close")
    return {
        "observation_id": observation_id(event_type, symbol, direction, zone_id_value, ts, visit_id=str(zone_visit_id or "")),
        "schema_version": RESEARCH_SCHEMA_VERSION,
        "record_type": "ZONE_OBSERVATION",
        "event_type": event_type,
        "source_event_reason": event_type_raw,
        "scan_id": scan_id,
        "strategy_version": strategy_version,
        "code_commit_sha": code_commit_sha,
        "provider": provider,
        "source": source,
        "market_context_id": (market_context or {}).get("context_id"),
        "market_context_persisted": (market_context or {}).get("persisted"),
        "market_context_persisted_at_ms": (market_context or {}).get("persisted_at_ms"),
        "market_context_persist_write_started_at_ms": (market_context or {}).get("persist_write_started_at_ms"),
        "market_context_status": "PERSISTED" if (market_context or {}).get("persisted") is True else "PERSISTENCE_FAILED" if (market_context or {}).get("persisted") is False else (market_context or {}).get("status"),
        "account_context_id": (account_context or {}).get("account_context_id"),
        "symbol": str(symbol).upper(),
        "direction": str(direction).upper(),
        "observation_ts": event_decision_ts or _now_iso(),
        "source_event_ts": ts,
        "counterfactual_path_start_ts": event_decision_ts or _now_iso(),
        "decision_boundary_ts": event_decision_ts,
        "decision_boundary_kind": "CLOSED_5M_EVENT_CLOSE",
        "reference_price": reference_price,
        "zone_id": zone_id_value,
        "zone_visit_id": zone_visit_id or event.get("zone_visit_id"),
        "zone": sanitize(zone),
        "entry_bar": sanitize(bar),
        "previous_bar": sanitize(event.get("previous_bar") or {}),
        "trigger": {
            "touch_mode": event.get("touch_mode") or event.get("zone_trigger_mode") or os.environ.get("ZONE_TRIGGER_MODE"),
            "midpoint": event.get("midpoint"),
            "event_id": event.get("event_id"),
            "age_min": event.get("age_min"),
        },
        "features": features,
        "research": {
            "source": "shadow_research_v1",
            "production_gate_applied": False,
            "outcome_class": "HYPOTHETICAL_FORWARD_OUTCOME" if event_type != "SIGNAL_CREATED" else "SIGNAL_FORWARD_OUTCOME",
        },
        "recorded_at": _now_iso(),
    }


def _zone_lookup(demand: list[dict[str, Any]], supply: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index zones with the same fallback identity used by run_once zone visits."""
    out: dict[str, dict[str, Any]] = {}
    for kind, zones in (("DEMAND", demand), ("SUPPLY", supply)):
        for zone in zones:
            zone_row = dict(zone)
            zone_row.setdefault("kind", kind)
            zid = str(zone_row.get("zone_id", "")).strip()
            if zid:
                key = f"{kind}:{zid}"
            else:
                origin_ts_ms = int(zone_row.get("origin_ts_ms", -1) or -1)
                if origin_ts_ms > 0:
                    key = f"{kind}:ORIGIN:{origin_ts_ms}"
                else:
                    # No stable origin timestamp is available. Avoid making
                    # floating geometry part of identity; this fallback is
                    # explicitly local to the current source window.
                    key = f"{kind}:START:{int(zone_row.get('start', -1))}"
            out[key] = zone_row
    return out


def _structure_room_for_signal(signal: dict[str, Any]) -> float | None:
    try:
        entry = float(signal.get("entry"))
        stop = float(signal.get("sl"))
        obstacle = (signal.get("target") or {}).get("obstacle_price")
        if entry <= 0 or obstacle is None:
            return None
        risk = abs(entry - stop)
        if risk <= 0:
            return None
        direction = str(signal.get("type", "")).upper()
        distance = float(obstacle) - entry if direction == "LONG" else entry - float(obstacle)
        return distance / risk
    except (TypeError, ValueError):
        return None


def _observation_from_signal(
    signal: dict[str, Any],
    *,
    scan_id: str,
    strategy_version: str,
    code_commit_sha: str | None,
    df_1h: pd.DataFrame,
    df_5m: pd.DataFrame | None = None,
    provider: str | None = None,
    source: str | None = None,
    decision_ts: str | None = None,
    market_context: dict[str, Any] | None = None,
    account_context: dict[str, Any] | None = None,
    btc_df_5m: pd.DataFrame | None = None,
    btc_df_1h: pd.DataFrame | None = None,
) -> dict[str, Any]:
    zone = dict(signal.get("zone") or {})
    direction = str(signal.get("type", "")).upper()
    bar = dict(signal.get("entry_bar") or {})
    ts = signal.get("trigger_bar_time") or signal.get("time")
    features = build_research_features(
        symbol=str(signal.get("symbol", "")),
        direction=direction,
        zone=zone,
        bar=bar,
        df_1h=df_1h,
        df_5m=df_5m,
        touch_count_before_trigger=(signal.get("zone_visit") or {}).get("touch_count_before_trigger"),
        decision_ts=decision_ts,
        structure_room_r=_structure_room_for_signal(signal),
        market_context=market_context, account_context=account_context, btc_df_5m=btc_df_5m, btc_df_1h=btc_df_1h,
    )
    features.update({
        "signal_score": signal.get("score"),
        "tp1_rr": signal.get("tp1_rr"),
        "tp2_rr": signal.get("tp2_rr"),
        "signal_drift_pct": signal.get("signal_drift_pct"),
        "market_spread_pct": (signal.get("market_snapshot") or {}).get("market_spread_pct"),
        "venue_price_deviation_pct": (signal.get("market_snapshot") or {}).get("venue_price_deviation_pct"),
        # Execution age does not exist yet when this observation is created: the
        # observation is persisted before the execution stage. Keep it explicitly
        # null rather than copying a later-mutated signal field. Join actual
        # execution age later via event_id -> entry_decisions / trades.
        "execution_age_minutes": None,
        "execution_age_bars": signal.get("execution_age_bars"),
        "execution_age_semantics": "not_available_at_observation_generation",
        "trigger_to_observation_minutes": _elapsed_minutes_safe(ts, decision_ts),
    })
    features["trend_filter"] = sanitize(signal.get("trend_filter") or {})
    signal_forensics = signal.get("signal_forensics") if isinstance(signal.get("signal_forensics"), dict) else {}
    features["entry_risk_telemetry"] = sanitize({
        "volume_ratio_5m20": features.get("volume_ratio_5m20"),
        "volume_ratio_1h20": signal.get("volume_ratio_1h20"),
        "body_atr": signal_forensics.get("body_atr"),
        "range_atr": signal_forensics.get("range_atr"),
        "body_to_range": signal_forensics.get("body_to_range", features.get("body_to_range")),
        "5m_body_atr": features.get("5m_body_atr"),
        "5m_range_atr": features.get("5m_range_atr"),
        "directional_close_location": features.get("directional_close_location"),
        "zone_age_hours": features.get("zone_age_hours"),
        "zone_penetration_ratio": features.get("zone_penetration_ratio"),
        "shadow_penetration_70_100pct": features.get("shadow_penetration_70_100pct"),
        "shadow_penetration_priority": features.get("shadow_penetration_priority"),
        "shadow_penetration_priority_applied": False,
    })

    shadow_snapshot = signal.get("shadow_experiments")
    if not isinstance(shadow_snapshot, dict):
        shadow_snapshot = shadow.build_entry_snapshot(
            signal, df_5m=df_5m, df_1h=df_1h, account_context=account_context, decision_ts=decision_ts
        )
    features["shadow_experiments"] = shadow_snapshot
    canonical_decision_ts = decision_ts or _now_iso()
    event_id = str(signal.get("event_id", ""))
    zid = str(zone.get("zone_id", ""))
    visit_id = str((signal.get("zone_visit") or {}).get("visit_id") or (signal.get("trigger") or {}).get("zone_visit_id") or "")
    return {
        "observation_id": observation_id("SIGNAL_CREATED", str(signal.get("symbol", "")), direction, zid, ts, visit_id=visit_id),
        "schema_version": RESEARCH_SCHEMA_VERSION,
        "record_type": "ZONE_OBSERVATION",
        "event_type": "SIGNAL_CREATED",
        "source_event_reason": "signal_created",
        "scan_id": scan_id,
        "strategy_version": strategy_version,
        "code_commit_sha": code_commit_sha,
        "provider": provider,
        "source": source,
        "market_context_id": (market_context or {}).get("context_id"),
        "market_context_persisted": (market_context or {}).get("persisted"),
        "market_context_persisted_at_ms": (market_context or {}).get("persisted_at_ms"),
        "market_context_persist_write_started_at_ms": (market_context or {}).get("persist_write_started_at_ms"),
        "market_context_status": "PERSISTED" if (market_context or {}).get("persisted") is True else "PERSISTENCE_FAILED" if (market_context or {}).get("persisted") is False else (market_context or {}).get("status"),
        "account_context_id": (account_context or {}).get("account_context_id"),
        "symbol": str(signal.get("symbol", "")).upper(),
        "direction": direction,
        "observation_ts": canonical_decision_ts,
        "source_event_ts": ts,
        "counterfactual_path_start_ts": canonical_decision_ts,
        "decision_boundary_ts": canonical_decision_ts,
        "decision_boundary_kind": "CLOSED_5M_TRIGGER_CLOSE",
        "reference_price": signal.get("entry"),
        "event_id": event_id,
        "zone_id": zid,
        "zone_visit_id": visit_id,
        "zone": sanitize(zone),
        "entry_bar": sanitize(bar),
        "previous_bar": sanitize(signal.get("previous_bar") or {}),
        "trigger": sanitize(signal.get("trigger") or {}),
        "features": sanitize(features),
        "production_status_at_generation": "SIGNAL_CREATED",
        "research": {
            "source": "shadow_research_v1",
            "production_gate_applied": False,
            "outcome_class": "SIGNAL_FORWARD_OUTCOME",
        },
        "recorded_at": _now_iso(),
    }


def record_market_context(row: dict[str, Any]) -> bool:
    if not RESEARCH_ENABLED or not row:
        return False
    payload = sanitize(dict(row))
    payload.setdefault("schema_version", RESEARCH_SCHEMA_VERSION)
    payload.setdefault("record_type", "MARKET_CONTEXT")
    payload.setdefault("recorded_at", _now_iso())
    payload.setdefault("context_capture_phase", payload.get("capture_phase") or "UNSPECIFIED")

    # A market-context record describes the venue snapshot itself. Its provider
    # must therefore name the venue that supplied the context, not the provider
    # used for the analytical candles. Older call sites passed the analysis
    # provider in `provider`, so normalize those records here and preserve the
    # analytical provenance in dedicated fields.
    source = str(payload.get("source") or "")
    schema = str(payload.get("schema") or "")
    looks_like_bingx_context = (
        str(payload.get("context_provider") or "").lower() == "bingx"
        or str(payload.get("bingx_symbol") or "").strip() != ""
        or schema.startswith("bingx_")
        or source == "pre_execution_entry_context"
    )
    if looks_like_bingx_context:
        existing_provider = str(payload.get("provider") or "").strip().lower() or None
        if payload.get("analysis_provider") in (None, "") and existing_provider not in (None, "", "bingx"):
            payload["analysis_provider"] = existing_provider
        payload["provider"] = "bingx"
        payload.setdefault("context_provider", "bingx")
        payload.setdefault("context_source", "bingx_swap_public")
        payload.setdefault("provenance_version", 1)
    payload.setdefault("context_id", stable_id("market-context-v3", payload.get("scan_id", ""), payload.get("event_id", ""), payload.get("attempt_id", ""), payload.get("symbol", ""), payload.get("provider", ""), payload.get("captured_at_ms", ""), prefix="MC_"))
    persistence_started_at_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    payload["persistence_started_at_ms"] = persistence_started_at_ms
    row.update({
        "schema_version": payload.get("schema_version"),
        "record_type": payload.get("record_type"),
        "recorded_at": payload.get("recorded_at"),
        "context_capture_phase": payload.get("context_capture_phase"),
        "context_id": payload.get("context_id"),
        "persistence_started_at_ms": persistence_started_at_ms,
    })
    try:
        # The immutable journal row records the time immediately before append;
        # the caller receives a later in-memory completion timestamp after the
        # append+fsync operation returns. Both are explicit and comparable.
        payload["persist_write_started_at_ms"] = int(datetime.now(timezone.utc).timestamp() * 1000)
        row["persist_write_started_at_ms"] = payload["persist_write_started_at_ms"]
        written = _append_jsonl_locked(MARKET_CONTEXT_PATH, [payload])
        if written:
            completed_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            row["persisted_at_ms"] = completed_ms
            row["persisted"] = True
            _bump_manifest("market_context_written", written)
        return bool(written)
    except Exception as exc:
        row["persisted"] = False
        row["persisted_at_ms"] = None
        _record_error("market_context_write", MARKET_CONTEXT_PATH, exc, symbol=str(payload.get("symbol", "")))
        _bump_manifest("persistence_errors", 1)
        return False

def record_account_context(row: dict[str, Any]) -> bool:
    if not RESEARCH_ENABLED:
        return False
    payload = sanitize(dict(row))
    payload.setdefault("schema_version", RESEARCH_SCHEMA_VERSION)
    payload.setdefault("record_type", "ACCOUNT_CONTEXT")
    payload.setdefault("recorded_at", _now_iso())
    payload.setdefault("account_context_id", stable_id("account-context-v1", payload.get("scan_id", ""), payload.get("captured_at_ms", ""), prefix="AC_"))
    try:
        written = _append_jsonl_locked(ACCOUNT_CONTEXT_PATH, [payload])
        if written:
            _bump_manifest("account_context_written", written)
        return bool(written)
    except Exception as exc:
        _record_error("account_context_write", ACCOUNT_CONTEXT_PATH, exc)
        _bump_manifest("persistence_errors", 1)
        return False


def record_scan_symbol(
    *,
    scan_id: str,
    symbol: str,
    strategy_version: str,
    code_commit_sha: str | None,
    provider: str,
    source: str,
    bars_1h: Iterable[dict[str, Any]],
    bars_5m: Iterable[dict[str, Any]],
    df_1h: pd.DataFrame,
    demand: list[dict[str, Any]],
    supply: list[dict[str, Any]],
    diagnostics: dict[str, Any],
    symbol_state: dict[str, Any],
    signals: list[dict[str, Any]],
    decision_ts: str | None = None,
    market_context: dict[str, Any] | None = None,
    account_context: dict[str, Any] | None = None,
    btc_df_5m: pd.DataFrame | None = None,
    btc_df_1h: pd.DataFrame | None = None,
    persist_bars_for_forward: bool = False,
    seed_5m_history: bool = False,
) -> dict[str, int]:
    """Persist one symbol's shadow observations and market bars.

    This function never decides whether a production signal is valid; it only
    records what the existing decision path observed and what shadow filters
    would have said about the same bar.
    """
    if not RESEARCH_ENABLED:
        return {"observations": 0, "bars_1h": 0, "bars_5m": 0}

    decision_ts = decision_ts or _now_iso()
    bars_1h = list(bars_1h)
    bars_5m = list(bars_5m)
    counts = {"observations": 0, "bars_1h": 0, "bars_5m": 0, "market_context": 0}
    # None means market context was not collected for this symbol. False is
    # reserved for a context write that was actually attempted and failed.
    # Collapsing the two states incorrectly labels every observation as a
    # persistence failure when rich context collection is disabled.
    market_context_persisted: bool | None = None
    if account_context and "persisted" not in account_context:
        account_payload = dict(account_context)
        account_payload.update({"scan_id": scan_id, "strategy_version": strategy_version, "code_commit_sha": code_commit_sha})
        account_payload.setdefault("account_context_id", stable_id("account-context-v1", scan_id, account_payload.get("captured_at_ms", ""), prefix="AC_"))
        if record_account_context(account_payload):
            account_payload["persisted"] = True
            account_context = account_payload
        else:
            account_context = dict(account_payload, persisted=False)
    account_context_captured_at = (
        _parse_timestamp(account_context.get("captured_at") or account_context.get("captured_at_ms"))
        if account_context else None
    )

    def _account_context_for_boundary(boundary_ts: Any) -> dict[str, Any] | None:
        if not isinstance(account_context, dict) or account_context_captured_at is None:
            return None
        boundary = _parse_timestamp(boundary_ts)
        if boundary is None or account_context_captured_at > boundary:
            return None
        return account_context

    if market_context:
        context_payload = dict(market_context)
        context_payload.update({"scan_id": scan_id, "strategy_version": strategy_version, "code_commit_sha": code_commit_sha, "symbol": symbol.upper(), "provider": provider, "source": source})
        context_payload.setdefault("analysis_provider", provider)
        context_payload.setdefault("analysis_source", source)
        context_payload.setdefault("context_provider", "bingx")
        context_payload.setdefault("context_source", "bingx_swap_public")
        context_payload.setdefault("context_id", stable_id("market-context-v2", scan_id, context_payload.get("event_id", ""), context_payload.get("attempt_id", ""), symbol, provider, context_payload.get("captured_at_ms", ""), prefix="MC_"))
        context_payload["decision_ts"] = decision_ts
        context_payload["context_age_ms_at_decision"] = None
        context_payload["context_lag_ms_from_decision_boundary"] = None
        context_payload.setdefault("decision_boundary_ts", decision_ts)
        context_payload.setdefault("context_capture_phase", context_payload.get("capture_phase") or "UNSPECIFIED")
        captured_at = _parse_timestamp(context_payload.get("captured_at"))
        decision_parsed = _parse_timestamp(context_payload.get("decision_boundary_ts") or decision_ts)
        if captured_at is not None and decision_parsed is not None:
            delta_ms = (captured_at - decision_parsed).total_seconds() * 1000.0
            if delta_ms > 0:
                context_payload["context_lag_ms_from_decision_boundary"] = delta_ms
            else:
                context_payload["context_age_ms_at_decision"] = -delta_ms
        market_context_persisted = record_market_context(context_payload)
        counts["market_context"] = 1 if market_context_persisted else 0
        context_payload["persisted"] = market_context_persisted
        market_context = context_payload

    # Most symbols in a live run are carried only to append the next 5m candles
    # required by already-pending 24h forward outcomes. They have no new signal,
    # touch, rearm, or qualifying nearest-approach observation. Avoid building a
    # pandas frame and traversing all observation builders for these bar-only
    # rows; persist the same validated closed bars and advance cursors through the
    # existing durable/idempotent writer. This is research-only and cannot alter
    # signal generation, execution, or the observation population.
    diag = diagnostics if isinstance(diagnostics, dict) else {}
    if not requires_observation_build(signals, diag):
        if persist_bars_for_forward:
            counts["bars_1h"] = persist_market_bars(
                symbol, "1h", bars_1h, provider=provider, source=source, scan_id=scan_id, code_commit_sha=code_commit_sha
            )
            counts["bars_5m"] = persist_market_bars(
                symbol, "5m", bars_5m, provider=provider, source=source, scan_id=scan_id,
                code_commit_sha=code_commit_sha, seed_history=seed_5m_history,
            )
        return counts

    closed_5m: list[dict[str, Any]] = []
    if bars_5m:
        try:
            x5 = pd.DataFrame(bars_5m).copy()
            if not x5.empty:
                x5["timestamp"] = x5["timestamp"].map(_parse_timestamp)
                for col in ("open", "high", "low", "close", "volume"):
                    x5[col] = pd.to_numeric(x5[col], errors="coerce")
                x5 = x5.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"]).sort_values("timestamp").drop_duplicates("timestamp")
                x5 = x5.loc[(x5["open"] > 0) & (x5["high"] > 0) & (x5["low"] > 0) & (x5["close"] > 0) & (x5["volume"] >= 0)]
                x5 = x5.loc[(x5["high"] >= x5[["open", "close"]].max(axis=1)) & (x5["low"] <= x5[["open", "close"]].min(axis=1)) & (x5["high"] >= x5["low"])].copy()
                now = pd.Timestamp.now(tz="UTC")
                x5 = x5.loc[x5["timestamp"] + pd.Timedelta(minutes=5) <= now]
                closed_5m = x5.to_dict("records")
        except Exception:
            closed_5m = []

    closed_5m_df = pd.DataFrame(closed_5m) if closed_5m else pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    zones = _zone_lookup(demand, supply)
    observations: list[dict[str, Any]] = []

    # Production signals receive the richest record, including target/score/visit data.
    for signal in signals:
        signal_boundary_ts = signal.get("decision_boundary_ts") or decision_ts
        signal_account_context = _account_context_for_boundary(signal_boundary_ts)
        # In deferred mode the first pass had no account snapshot, so its immutable-looking
        # shadow dict can contain CF_CORRELATION=CONTEXT_UNAVAILABLE. If a persisted
        # decision-time account snapshot is available now, rebuild the snapshot before both
        # the observation and counterfactual journal consume it.
        if signal_account_context is not None:
            try:
                signal["shadow_experiments"] = shadow.build_entry_snapshot(
                    signal, df_5m=closed_5m_df, df_1h=df_1h,
                    account_context=signal_account_context, decision_ts=signal_boundary_ts,
                )
            except Exception as exc:
                _record_error("counterfactual_snapshot_refresh", COUNTERFACTUAL_EXPERIMENTS_PATH, exc, symbol=symbol)
        signal_context = signal.get("pre_execution_market_context") if isinstance(signal.get("pre_execution_market_context"), dict) else market_context
        observations.append(_observation_from_signal(
            signal, scan_id=scan_id, strategy_version=strategy_version,
            code_commit_sha=code_commit_sha, df_1h=df_1h, df_5m=closed_5m_df, decision_ts=signal_boundary_ts,
            provider=provider, source=source, market_context=signal_context, account_context=signal_account_context, btc_df_5m=btc_df_5m, btc_df_1h=btc_df_1h,
        ))

    # Every actual touch boundary that did NOT create a signal is retained as research data.
    for event in (diagnostics.get("touch_events") or []):
        reason = str(event.get("reason", ""))
        if reason == "signal_created":
            continue
        zone_key = str(event.get("zone_key", ""))
        zone = zones.get(zone_key)
        direction = str(event.get("direction", "")).upper()
        event_decision_ts = _event_decision_boundary_ts(event) or decision_ts
        event_account_context = _account_context_for_boundary(event_decision_ts)
        built = build_observation_from_touch_event(
            event=event, symbol=symbol, zone=zone, direction=direction, df_1h=df_1h, df_5m=closed_5m_df,
            zone_visit_id=str(event.get("visit_id") or ""), scan_id=scan_id, decision_ts=event_decision_ts,
            strategy_version=strategy_version, code_commit_sha=code_commit_sha, provider=provider, source=source, market_context=market_context, account_context=event_account_context, btc_df_5m=btc_df_5m, btc_df_1h=btc_df_1h,
        )
        if built:
            observations.append(built)

    # Rearm events are explicit research events; they do not constitute production entries.
    for event in (diagnostics.get("rearm_events") or []):
        zone_key = str(event.get("zone_key", ""))
        zone = zones.get(zone_key) or {}
        direction = str(event.get("direction", "")).upper()
        bar = {
            "timestamp": event.get("timestamp"), "open": event.get("open", event.get("close")),
            "high": event.get("high", event.get("close")), "low": event.get("low", event.get("close")),
            "close": event.get("close"), "volume": event.get("volume"),
        }
        rearm_decision_ts = _event_decision_boundary_ts(event) or decision_ts
        rearm_account_context = _account_context_for_boundary(rearm_decision_ts)
        observations.append({
            "observation_id": observation_id("REARM", symbol, direction, str(zone.get("zone_id") or zone_key), event.get("timestamp"), visit_id=str(event.get("visit_id") or "")),
            "schema_version": RESEARCH_SCHEMA_VERSION,
            "record_type": "ZONE_OBSERVATION",
            "event_type": "REARM",
            "source_event_reason": "zone_rearmed",
            "scan_id": scan_id, "strategy_version": strategy_version, "code_commit_sha": code_commit_sha,
            "provider": provider, "source": source, "market_context_id": (market_context or {}).get("context_id"), "account_context_id": (rearm_account_context or {}).get("account_context_id"),
            "symbol": symbol.upper(), "direction": direction, "observation_ts": (_event_decision_boundary_ts(event) or decision_ts), "source_event_ts": event.get("timestamp"), "counterfactual_path_start_ts": (_event_decision_boundary_ts(event) or decision_ts),
            "decision_boundary_ts": (_event_decision_boundary_ts(event) or decision_ts), "decision_boundary_kind": "CLOSED_5M_EVENT_CLOSE",
            "reference_price": event.get("close"), "zone_id": zone.get("zone_id") or zone_key,
            "zone_visit_id": event.get("visit_id"), "zone": sanitize(zone), "entry_bar": sanitize(bar),
            "features": build_research_features(symbol=symbol, direction=direction, zone=zone, bar=bar, df_1h=df_1h, df_5m=closed_5m_df, decision_ts=rearm_decision_ts, market_context=market_context, account_context=rearm_account_context, btc_df_5m=btc_df_5m, btc_df_1h=btc_df_1h),
            "research": {"source": "shadow_research_v1", "production_gate_applied": False, "outcome_class": "HYPOTHETICAL_FORWARD_OUTCOME"},
            "recorded_at": _now_iso(),
        })

    # One nearest-approach observation per active zone per scan, based only on the newly processed 5m bars.
    for zone_key, zdiag in (diagnostics.get("zones") or {}).items():
        bar = zdiag.get("closest_midpoint_bar")
        if not isinstance(bar, dict):
            continue
        distance = bar.get("distance_pct")
        if distance is None or float(distance) <= 0 or float(distance) > NEAREST_APPROACH_MAX_PCT:
            continue
        zone = zones.get(str(zone_key)) or {}
        direction = str(zdiag.get("direction", "")).upper()
        ts = bar.get("timestamp")
        zid = str(zone.get("zone_id") or zone_key)
        nearest_decision_ts = _event_decision_boundary_ts({"timestamp": ts}) or decision_ts
        nearest_account_context = _account_context_for_boundary(nearest_decision_ts)
        observations.append({
            "observation_id": observation_id("NEAREST_APPROACH", symbol, direction, zid, ts),
            "schema_version": RESEARCH_SCHEMA_VERSION,
            "record_type": "ZONE_OBSERVATION",
            "event_type": "NEAREST_APPROACH",
            "source_event_reason": "closest_midpoint_without_touch",
            "scan_id": scan_id, "strategy_version": strategy_version, "code_commit_sha": code_commit_sha,
            "provider": provider, "source": source, "market_context_id": (market_context or {}).get("context_id"), "account_context_id": (nearest_account_context or {}).get("account_context_id"),
            "symbol": symbol.upper(), "direction": direction, "observation_ts": (_event_decision_boundary_ts({"timestamp": ts}) or decision_ts), "source_event_ts": ts, "counterfactual_path_start_ts": (_event_decision_boundary_ts({"timestamp": ts}) or decision_ts),
            "decision_boundary_ts": (_event_decision_boundary_ts({"timestamp": ts}) or decision_ts), "decision_boundary_kind": "CLOSED_5M_EVENT_CLOSE",
            "reference_price": bar.get("close"), "zone_id": zid,
            "zone_visit_id": (symbol_state.get("zones", {}).get(zone_key) or {}).get("visit_id"),
            "zone": sanitize(zone), "entry_bar": sanitize(bar),
            "features": {**build_research_features(symbol=symbol, direction=direction, zone=zone, bar=bar, df_1h=df_1h, df_5m=closed_5m_df, decision_ts=nearest_decision_ts, market_context=market_context, account_context=nearest_account_context, btc_df_5m=btc_df_5m, btc_df_1h=btc_df_1h), "distance_to_midpoint_pct": distance},
            "research": {"source": "shadow_research_v1", "production_gate_applied": False, "outcome_class": "HYPOTHETICAL_FORWARD_OUTCOME"},
            "recorded_at": _now_iso(),
        })

    # Persist one immutable counterfactual snapshot per production signal.
    for signal in signals:
        try:
            signal_decision_ts = signal.get("decision_boundary_ts") or decision_ts
            signal_account_context = _account_context_for_boundary(signal_decision_ts)
            snap = signal.get("shadow_experiments")
            if signal_account_context is None or not isinstance(snap, dict):
                snap = shadow.build_entry_snapshot(
                    signal, df_5m=closed_5m_df, df_1h=df_1h,
                    account_context=signal_account_context, decision_ts=signal_decision_ts
                )
                signal["shadow_experiments"] = snap
            record_counterfactual_snapshot(
                event_id=str(signal.get("event_id", "")),
                symbol=str(symbol),
                direction=str(signal.get("type", "")),
                snapshot=snap,
                scan_id=scan_id,
                strategy_version=strategy_version,
                code_commit_sha=code_commit_sha,
                ts=signal.get("decision_boundary_ts") or decision_ts,
            )
        except Exception as exc:
            _record_error("counterfactual_snapshot_build", COUNTERFACTUAL_EXPERIMENTS_PATH, exc, symbol=symbol)

    for observation in observations:
        has_linked_context = bool(observation.get("market_context_id"))
        existing_ctx_persisted = observation.get("market_context_persisted")
        if existing_ctx_persisted is None:
            observation["market_context_persisted"] = market_context_persisted
            existing_ctx_persisted = market_context_persisted
        if observation.get("market_context_status") is None:
            if existing_ctx_persisted is True:
                observation["market_context_status"] = "PERSISTED"
            elif existing_ctx_persisted is False:
                observation["market_context_status"] = "PERSISTENCE_FAILED"
            else:
                observation["market_context_status"] = "PERSISTENCE_FAILED" if (has_linked_context or market_context) else "NOT_COLLECTED"
        linked_account_context = bool(
            account_context
            and account_context.get("account_context_id")
            and observation.get("account_context_id") == account_context.get("account_context_id")
        )
        observation["account_context_persisted"] = bool(linked_account_context and account_context.get("persisted", True))
        if linked_account_context:
            observation["account_context_status"] = "PERSISTED" if observation["account_context_persisted"] else "PERSISTENCE_FAILED"
        elif account_context:
            observation["account_context_status"] = "NOT_AVAILABLE_AT_DECISION"
            observation["account_context_id"] = None
            observation["account_context_persisted"] = False
        else:
            observation["account_context_status"] = "NOT_COLLECTED"
        if market_context:
            observation["market_context_age_ms_at_decision"] = market_context.get("context_age_ms_at_decision")
        observation_decision = _parse_timestamp(observation.get("decision_boundary_ts") or decision_ts)
        if linked_account_context and account_context_captured_at is not None and observation_decision is not None:
            observation["account_context_age_ms_at_decision"] = max(
                0.0, (observation_decision - account_context_captured_at).total_seconds() * 1000.0
            )
        else:
            observation["account_context_age_ms_at_decision"] = None

    observations_persisted = True
    try:
        # In non-batch mode, make observation persistence authoritative before
        # advancing any market-bar cursor. Batch mode buffers both and keeps the
        # same ordering at flush time.
        counts["observations"] = record_zone_observations(observations, raise_on_error=True)
    except Exception as exc:
        observations_persisted = False
        _record_error("scan_symbol_observation_batch", ZONE_OBSERVATIONS_PATH, exc, symbol=symbol)
        _bump_manifest("persistence_errors", 1)

    # Persist source bars only after observations have committed (or been safely
    # buffered). A failed observation write must not advance its source cursor.
    if observations_persisted and (observations or persist_bars_for_forward):
        counts["bars_1h"] = persist_market_bars(
            symbol, "1h", bars_1h, provider=provider, source=source, scan_id=scan_id, code_commit_sha=code_commit_sha
        )
        if closed_5m:
            counts["bars_5m"] = persist_market_bars(
                symbol, "5m", closed_5m, provider=provider, source=source, scan_id=scan_id,
                code_commit_sha=code_commit_sha, seed_history=seed_5m_history,
            )
    return counts
