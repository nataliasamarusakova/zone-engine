from __future__ import annotations

import argparse
from contextlib import nullcontext
import gzip
import hashlib
import json
import logging
import os
import tempfile
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from . import research

log = logging.getLogger("event_engine.data_retention")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Conservative operational retention. Archived rows are preserved outside the
# repository, while the working data stays small enough for routine audit work.
MARKET_5M_RETENTION_HOURS = max(24, int(os.environ.get("DATA_RETENTION_5M_HOURS", "36")))
MARKET_1H_RETENTION_HOURS = max(804, int(os.environ.get("DATA_RETENTION_1H_HOURS", "1000")))
NEAREST_APPROACH_RETENTION_HOURS = max(24, int(os.environ.get("DATA_RETENTION_NEAREST_HOURS", "36")))
RESEARCH_OUTCOME_RETENTION_HOURS = max(24, int(os.environ.get("DATA_RETENTION_OUTCOME_HOURS", "2160")))  # 90d
COUNTERFACTUAL_RETENTION_HOURS = max(24, int(os.environ.get("DATA_RETENTION_COUNTERFACTUAL_HOURS", "2160")))  # 90d
POSITION_RECONCILIATION_RETENTION_HOURS = max(24, int(os.environ.get("DATA_RETENTION_RECON_HOURS", "336")))  # 14d
MARKET_CONTEXT_RETENTION_HOURS = max(24, int(os.environ.get("DATA_RETENTION_MARKET_CONTEXT_HOURS", "2160")))  # 90d

# GitHub rejects individual Git blobs >= 100,000,000 bytes. We do not delete
# more data merely to hit this number; this value is reported as a warning so
# the operator can lower retention explicitly if necessary.
GITHUB_MAX_FILE_BYTES = 100_000_000
# Pre-commit guard: start compaction at 90 MB and aim for 80 MB so a normal
# workflow cycle has headroom before GitHub's hard 100 MB object limit.
GITHUB_SIZE_GUARD_BYTES = max(1_000_000, int(os.environ.get("DATA_RETENTION_SIZE_GUARD_BYTES", "90000000")))
GITHUB_SIZE_TARGET_BYTES = max(100_000, int(os.environ.get("DATA_RETENTION_SIZE_TARGET_BYTES", "80000000")))
GITHUB_WARNING_FILE_BYTES = GITHUB_SIZE_GUARD_BYTES
ARCHIVE_CHUNK_BYTES = 50_000_000
REPO_RETENTION_ARCHIVE_ROOT = DATA_DIR / "retention_archive"

ARCHIVE_ROOT = Path(
    os.environ.get(
        "DATA_RETENTION_ARCHIVE_DIR",
        str(PROJECT_ROOT.parent / "zone-engine-data-archive"),
    )
)

# These files are never rewritten by this migration. Their byte-for-byte hashes
# are captured before/after as a hard safety invariant.
NEVER_REWRITE_STATE_FILES = {
    "trades.jsonl",
    "active_trades.json",
    "entry_decisions.jsonl",
    "execution_ledger.jsonl",
    "account_context.jsonl",
    "failed_signals.json",
    "research_outcome_state.json",
    "research_bar_cursors.json",
    "research_manifest.json",
    "zone_visit_state.json",
    "event_execution_claims.json",
    "actions.jsonl",
    "signal_history.jsonl",
    "runtime_version.json",
    "retention_archive_state.json",
}


KeepFn = Callable[[int, dict[str, Any]], bool]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_ts(value: Any) -> datetime | None:
    if value is None:
        return None
    try:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            v = float(value)
            if abs(v) >= 1e11:
                return datetime.fromtimestamp(v / 1000.0, tz=timezone.utc)
            return datetime.fromtimestamp(v, tz=timezone.utc)
        text = str(value).strip()
        if not text:
            return None
        if text.isdigit():
            v = float(text)
            if abs(v) >= 1e11:
                v /= 1000.0
            return datetime.fromtimestamp(v, tz=timezone.utc)
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            yield line_no, row


def _count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open("rb") as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


def _file_meta(path: Path, *, rows: int | None = None) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "bytes": 0, "rows": 0, "sha256": None}
    return {
        "exists": True,
        "bytes": path.stat().st_size,
        "rows": _count_jsonl_rows(path) if rows is None else rows,
        "sha256": _sha256(path),
    }


def _write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                count += 1
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        return count
    finally:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass


def _snapshot_jsonl_locked(path: Path, snapshot_path: Path) -> dict[str, Any]:
    """Create a byte-faithful gzip snapshot of a JSONL file while holding its lock."""
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    rows = 0
    raw_bytes = 0
    fd, tmp_name = tempfile.mkstemp(
        prefix=snapshot_path.name + ".",
        suffix=".tmp",
        dir=str(snapshot_path.parent),
    )
    try:
        os.close(fd)
        with path.open("rb") as src, gzip.open(tmp_name, "wb") as gz:
            for line in src:
                gz.write(line)
                h.update(line)
                raw_bytes += len(line)
                if line.strip():
                    rows += 1
        os.replace(tmp_name, snapshot_path)
    finally:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
    return {
        "path": str(snapshot_path),
        "source_sha256": h.hexdigest(),
        "source_bytes": raw_bytes,
        "source_rows": rows,
        "compressed_bytes": snapshot_path.stat().st_size,
    }


def _snapshot_jsonl_chunked_locked(path: Path, snapshot_dir: Path) -> dict[str, Any]:
    """Create a lossless, Git-safe chunked snapshot of a JSONL file.

    Chunks contain the exact original bytes in order. Concatenating their
    decompressed streams reconstructs the source byte-for-byte. Each chunk is
    kept comfortably below GitHub's hard single-object limit.
    """
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    stem = path.name + ".before"
    h = hashlib.sha256()
    rows = 0
    raw_bytes = 0
    chunks: list[dict[str, Any]] = []
    gz = None
    part_index = 0
    part_raw_bytes = 0
    part_path: Path | None = None

    def open_part() -> None:
        nonlocal gz, part_index, part_raw_bytes, part_path
        if gz is not None:
            gz.close()
        part_index += 1
        part_raw_bytes = 0
        part_path = snapshot_dir / f"{stem}.part-{part_index:04d}.jsonl.gz"
        gz = gzip.open(part_path, "wb")

    try:
        open_part()
        with path.open("rb") as src:
            for line in src:
                if part_raw_bytes and part_raw_bytes + len(line) > ARCHIVE_CHUNK_BYTES:
                    open_part()
                assert gz is not None and part_path is not None
                gz.write(line)
                h.update(line)
                raw_bytes += len(line)
                part_raw_bytes += len(line)
                if line.strip():
                    rows += 1
        if gz is not None:
            gz.flush()
            gz.close()
            gz = None
    finally:
        if gz is not None:
            gz.close()

    for chunk in sorted(snapshot_dir.glob(f"{stem}.part-*.jsonl.gz")):
        chunks.append({
            "path": str(chunk),
            "compressed_bytes": chunk.stat().st_size,
        })
    return {
        "source_sha256": h.hexdigest(),
        "source_bytes": raw_bytes,
        "source_rows": rows,
        "chunks": chunks,
    }


def _iter_git_staged_paths() -> list[str]:
    import subprocess
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "-z"],
        cwd=str(PROJECT_ROOT),
        check=True,
        stdout=subprocess.PIPE,
    )
    return [x for x in result.stdout.decode("utf-8", "surrogateescape").split("\x00") if x]


def check_staged_size_guard(*, limit_bytes: int = GITHUB_SIZE_GUARD_BYTES) -> dict[str, Any]:
    """Fail-safe check for every staged file under data/ before a commit."""
    oversized: list[dict[str, Any]] = []
    checked: list[dict[str, Any]] = []
    import subprocess
    for rel in _iter_git_staged_paths():
        if not rel.startswith("data/") or rel.endswith("/"):
            continue
        try:
            raw_size = subprocess.check_output(
                ["git", "cat-file", "-s", f":{rel}"],
                cwd=str(PROJECT_ROOT),
                text=True,
            ).strip()
            size = int(raw_size)
        except subprocess.CalledProcessError:
            continue
        entry = {"path": rel, "bytes": size, "limit_bytes": limit_bytes}
        checked.append(entry)
        if size >= limit_bytes:
            oversized.append(entry)
    result = {"checked": checked, "oversized": oversized, "ok": not oversized}
    if oversized:
        raise RuntimeError(
            "staged data file(s) are at or above the pre-commit safety threshold "
            f"{limit_bytes} bytes: " + ", ".join(f"{x['path']}={x['bytes']}" for x in oversized)
        )
    return result


UNRESOLVED_AUDIT_REF_PROTECTION_HOURS = 2


def _protected_audit_refs(*, now: datetime | None = None) -> tuple[set[str], set[str]]:
    """Return audit refs for active trades and recent unresolved executions.

    Closed historical events remain available in the immutable retention
    archive; they must not pin every related telemetry row in the live JSONL
    forever. Active local owners are protected regardless of age. Recent
    unresolved attempts are protected for the same bounded two-hour recovery
    window used by the orphan-entry recovery path. Rows without a parseable
    timestamp are kept conservatively because their age cannot be proven.
    """
    current = now or _utc_now()
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    unresolved_cutoff = current - timedelta(hours=UNRESOLVED_AUDIT_REF_PROTECTION_HOURS)

    observation_ids: set[str] = set()
    active_refs = _active_trade_refs()
    generic_refs: set[str] = set(active_refs)

    def row_refs(row: dict[str, Any]) -> tuple[set[str], set[str]]:
        observations: set[str] = set()
        refs: set[str] = set()
        value = row.get("observation_id")
        if value not in (None, ""):
            observations.add(str(value))
        for field in (
            "event_id", "attempt_id", "decision_id", "position_id",
            "signal_id", "scan_id", "zone_visit_id",
        ):
            value = row.get(field)
            if value not in (None, ""):
                refs.add(str(value))
        for nested_name in ("signal_snapshot", "executed_signal", "signal"):
            nested = row.get(nested_name)
            if not isinstance(nested, dict):
                continue
            for field in (
                "event_id", "attempt_id", "decision_id", "position_id",
                "signal_id", "scan_id", "zone_visit_id", "observation_id", "context_id",
            ):
                value = nested.get(field)
                if value in (None, ""):
                    continue
                if field == "observation_id":
                    observations.add(str(value))
                else:
                    refs.add(str(value))
        return observations, refs

    def recent_or_unknown(row: dict[str, Any]) -> bool:
        parsed = None
        for field in ("decision_ts", "recorded_at", "opened_ts", "ts_ms", "ts", "timestamp"):
            value = row.get(field)
            if value in (None, ""):
                continue
            parsed = _parse_ts(value)
            if parsed is not None:
                break
        return parsed is None or parsed >= unresolved_cutoff

    trades_path = DATA_DIR / "trades.jsonl"
    entry_decisions_path = DATA_DIR / "entry_decisions.jsonl"
    closed_refs: set[str] = set()

    # First pass only collects terminal identity refs. Do not materialize these
    # append-only journals in memory: they are not size-guard candidates and may
    # grow for the lifetime of the engine.
    if trades_path.exists():
        with research._FileLock(trades_path):
            for _, row in _iter_jsonl(trades_path):
                record_type = str(row.get("record_type", "")).upper()
                status = str(row.get("status", "")).lower()
                result = row.get("result") if isinstance(row.get("result"), dict) else {}
                result_status = str(result.get("status", "")).lower()
                verified_rollback = record_type == "TRADE_ROLLBACK" and status == "opened_then_emergency_closed"
                verified_emergency_entry = result_status == "opened_then_emergency_closed"
                if record_type == "TRADE_CLOSE" or verified_rollback or verified_emergency_entry:
                    for field in ("event_id", "attempt_id", "position_id"):
                        value = row.get(field)
                        if value not in (None, ""):
                            closed_refs.add(str(value))

    def add_row_refs(row: dict[str, Any]) -> None:
        observations, refs = row_refs(row)
        observation_ids.update(observations)
        generic_refs.update(refs)

    def identity_refs(row: dict[str, Any]) -> set[str]:
        return {
            str(row.get(field)) for field in ("event_id", "attempt_id", "position_id")
            if row.get(field) not in (None, "")
        }

    if trades_path.exists():
        with research._FileLock(trades_path):
            for _, row in _iter_jsonl(trades_path):
                row_identity_refs = identity_refs(row)
                active_related = bool(row_identity_refs & active_refs)
                record_type = str(row.get("record_type", "")).upper()
                status = str(row.get("status", "")).lower()
                result = row.get("result") if isinstance(row.get("result"), dict) else {}
                result_status = str(result.get("status", "")).lower()
                unresolved_trade = (
                    record_type == "TRADE_OPEN" and not (row_identity_refs & closed_refs)
                ) or (
                    record_type == "TRADE_ROLLBACK"
                    and status != "opened_then_emergency_closed"
                ) or result_status in {
                    "opened_emergency_close_unverified",
                    "opened_registration_failed_close_unverified",
                    "entry_state_unverified",
                    "entry_state_unverified_protected",
                }
                if active_related or (unresolved_trade and recent_or_unknown(row) and not (row_identity_refs & closed_refs)):
                    add_row_refs(row)

    if entry_decisions_path.exists():
        with research._FileLock(entry_decisions_path):
            for _, row in _iter_jsonl(entry_decisions_path):
                row_identity_refs = identity_refs(row)
                active_related = bool(row_identity_refs & active_refs)
                resolved_by_trade = bool(row_identity_refs & closed_refs)
                unresolved_recent = row.get("terminal") is not True and recent_or_unknown(row)
                if active_related or (unresolved_recent and not resolved_by_trade):
                    add_row_refs(row)

    return observation_ids, generic_refs


def _zone_observation_refs(row: dict[str, Any]) -> set[str]:
    """Return all lifecycle identifiers carried by a zone observation."""
    refs: set[str] = set()
    for field in ("scan_id", "zone_visit_id", "event_id", "attempt_id", "decision_id", "position_id", "signal_id", "observation_id"):
        value = row.get(field)
        if value not in (None, ""):
            refs.add(str(value))
    trigger = row.get("trigger")
    if isinstance(trigger, dict):
        for field in ("event_id", "attempt_id", "decision_id", "position_id", "signal_id", "zone_visit_id"):
            value = trigger.get(field)
            if value not in (None, ""):
                refs.add(str(value))
    return refs


def _size_guard_plan(path: Path, *, now: datetime, pending_ids: set[str], pending_bar_cutoffs: dict[str, datetime], protected_observation_ids: set[str], protected_refs: set[str], replayable_observation_ids: set[str] | None = None) -> list[tuple[str, Callable[[dict[str, Any]], bool]]]:
    """Return progressively stronger *safe* size-reduction policies.

    Policies retain the preferred working windows and may compact an oversized
    market-bar journal to a bounded recent window only when every removed row is
    preserved in immutable snapshot/pruned-delta files. If no safe complete group
    fits, the workflow fails instead of silently deleting or splitting records.
    """
    name = path.name
    replayable_observation_ids = replayable_observation_ids or set()
    if name in {"market_bars_5m.jsonl", "mark_price_bars_1m.jsonl", "mark_price_bars_5m.jsonl"}:
        hours = [36, 24, 12, 6, 3, 1]

        def keep_5m(row: dict[str, Any], h: int) -> bool:
            ts = _parse_ts(row.get("timestamp"))
            if ts is None:
                # Unknown timestamps are preserved in the working file; the size
                # guard must not guess that an unparseable bar is safe to drop.
                return True
            # Do not extend the live JSONL window to the oldest pending outcome.
            # Every row removed by this size-guard pass is written losslessly to
            # an immutable *.pruned*.gz delta, which research_forward._load_bars()
            # reads on subsequent runs. The workflow verifies and uploads that
            # cumulative archive before allowing the compacted journals to commit;
            # if upload/verification fails, its rollback restores the pre-compaction
            # snapshot. Keeping all pending history in this working file caused
            # the guard to make no progress when pending observations were older
            # than the available candle window.
            cutoff = now - timedelta(hours=h)
            return ts >= cutoff

        policies: list[tuple[str, Callable[[dict[str, Any]], bool]]] = [
            (f"keep_newer_than_{h}h_archiving_older_bars", lambda row, h=h: keep_5m(row, h))
            for h in hours
        ]

        # Last-resort, lossless fallback for runtime journals whose timestamps
        # cannot be parsed or whose recent/future-dated rows alone exceed the
        # GitHub size guard. Earlier passes preserve unknown timestamps on
        # purpose; if that conservative policy cannot get below the limit, keep
        # the newest parseable rows from the most recent hour up to a bounded
        # byte budget and archive every other row. `_compact_jsonl` writes the
        # removed rows to immutable gzip deltas, and workflow commit is still
        # blocked until that cumulative archive is uploaded and verified.
        #
        # Use signatures as a multiset rather than a set so identical duplicate
        # rows are counted correctly. The selected rows are sorted by timestamp
        # only for budget selection; working-file order remains unchanged.
        fallback_budget_bytes = max(1, min(
            GITHUB_SIZE_TARGET_BYTES - 1,
            int(GITHUB_SIZE_TARGET_BYTES * 0.90),
        ))
        fallback_candidates: list[tuple[datetime, int, int, str]] = []
        for line_no, row in _iter_jsonl(path):
            ts = _parse_ts(row.get("timestamp"))
            if ts is None or ts < now - timedelta(hours=1) or ts > now + timedelta(minutes=5):
                continue
            encoded = (json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
            signature = hashlib.sha256(encoded).hexdigest()
            fallback_candidates.append((ts, line_no, len(encoded), signature))
        fallback_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        selected_signatures: Counter[str] = Counter()
        selected_bytes = 0
        for _ts, _line_no, row_bytes, signature in fallback_candidates:
            if selected_bytes + row_bytes > fallback_budget_bytes:
                continue
            selected_signatures[signature] += 1
            selected_bytes += row_bytes

        fallback_seen: Counter[str] = Counter()

        def keep_recent_5m_within_budget(row: dict[str, Any]) -> bool:
            encoded = (json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
            signature = hashlib.sha256(encoded).hexdigest()
            fallback_seen[signature] += 1
            return fallback_seen[signature] <= selected_signatures.get(signature, 0)

        policies.append((
            "keep_newest_valid_5m_rows_within_size_budget_archiving_unknown_or_excess_rows",
            keep_recent_5m_within_budget,
        ))
        return policies
    if name == "market_bars_1h.jsonl":
        # Keep at least 804 hourly candles in the working journal during normal
        # operation so two hundred complete 4H candles (including EMA200 warm-up)
        # remain independently reconstructable. If that age window alone exceeds
        # the GitHub file budget, retain the newest *complete timestamp groups*
        # that fit a bounded byte budget and archive every other row losslessly.
        # The workflow only commits this compaction after the cumulative archive
        # has been uploaded and verified; a failed upload restores the snapshot.
        hours = [1000, 900, 850, 804]
        policies: list[tuple[str, Callable[[dict[str, Any]], bool]]] = [
            (
                f"keep_newer_than_{h}h",
                lambda row, h=h: (
                    _parse_ts(row.get("timestamp")) is None
                    or _parse_ts(row.get("timestamp")) >= now - timedelta(hours=h)
                ),
            )
            for h in hours
        ]

        fallback_budget_bytes = max(
            1,
            min(GITHUB_SIZE_TARGET_BYTES - 1, int(GITHUB_SIZE_TARGET_BYTES * 0.90)),
        )
        cutoff = now - timedelta(hours=804)
        latest_allowed = now + timedelta(minutes=5)
        selection: dict[str, Any] | None = None

        def build_hourly_budget_selection() -> dict[str, Any]:
            # This second full-file pass is deliberately lazy: most guard runs
            # are resolved by the age policies above and should not pay the cost
            # of building a timestamp index unless the 804h window is still too
            # large. At this point the live file has already been reduced by all
            # earlier policies, so the index describes the exact rows to compact.
            group_signatures: dict[datetime, Counter[str]] = {}
            group_bytes: Counter[datetime] = Counter()
            for _line_no, row in _iter_jsonl(path):
                ts = _parse_ts(row.get("timestamp"))
                if ts is None or ts < cutoff or ts > latest_allowed:
                    continue
                encoded = (
                    json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
                ).encode("utf-8")
                signature = hashlib.sha256(encoded).hexdigest()
                group_signatures.setdefault(ts, Counter())[signature] += 1
                group_bytes[ts] += len(encoded)

            # Select a contiguous newest-first timestamp window. Do not skip a
            # large timestamp group and then keep older groups: doing so would
            # create holes in the shared hourly history across symbols/providers.
            selected_signatures: Counter[str] = Counter()
            selected_groups: list[datetime] = []
            selected_bytes = 0
            for ts in sorted(group_bytes, reverse=True):
                next_group_bytes = int(group_bytes[ts])
                if selected_bytes + next_group_bytes > fallback_budget_bytes:
                    break
                selected_groups.append(ts)
                selected_signatures.update(group_signatures[ts])
                selected_bytes += next_group_bytes

            if not selected_groups:
                raise RuntimeError(
                    "hourly size-budget fallback cannot retain even the newest complete timestamp group "
                    f"within {fallback_budget_bytes} bytes; refusing to empty the working history"
                )
            return {
                "timestamp_set": set(selected_groups),
                "signatures": selected_signatures,
            }

        seen_signatures: Counter[str] = Counter()

        def keep_recent_1h_groups_within_budget(row: dict[str, Any]) -> bool:
            nonlocal selection
            if selection is None:
                selection = build_hourly_budget_selection()
            ts = _parse_ts(row.get("timestamp"))
            if ts not in selection["timestamp_set"]:
                return False
            encoded = (
                json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            signature = hashlib.sha256(encoded).hexdigest()
            seen_signatures[signature] += 1
            return seen_signatures[signature] <= selection["signatures"].get(signature, 0)

        policies.append((
            "keep_newest_valid_1h_timestamp_groups_within_size_budget_archiving_other_rows",
            keep_recent_1h_groups_within_budget,
        ))
        return policies
    if name == "research_outcomes.jsonl":
        hours = [2160, 720, 336, 168, 72, 24]
        def keep_outcome(row: dict[str, Any], h: int) -> bool:
            oid = str(row.get("observation_id", ""))
            refs = {str(row.get(f, "")) for f in ("event_id", "attempt_id", "decision_id", "position_id", "signal_id") if row.get(f) not in (None, "")}
            if oid in pending_ids or oid in protected_observation_ids or refs & protected_refs:
                return True
            ts = _parse_ts(row.get("observation_ts") or row.get("data_last_ts"))
            return ts is None or ts >= now - timedelta(hours=h)
        return [(f"keep_recent_outcome_{h}h_with_link_protection", lambda row, h=h: keep_outcome(row, h)) for h in hours]
    if name == "counterfactual_experiments.jsonl":
        hours = [2160, 720, 336, 168, 72, 24]
        def keep_counterfactual(row: dict[str, Any], h: int) -> bool:
            refs = {str(row.get(f, "")) for f in ("event_id", "attempt_id", "decision_id", "position_id", "signal_id", "observation_id") if row.get(f) not in (None, "")}
            if refs & protected_refs or refs & protected_observation_ids:
                return True
            ts = _parse_ts(row.get("recorded_at") or row.get("source_event_ts"))
            return ts is None or ts >= now - timedelta(hours=h)
        return [(f"keep_recent_counterfactual_{h}h", lambda row, h=h: keep_counterfactual(row, h)) for h in hours]
    if name == "market_context.jsonl":
        hours = [2160, 720, 336, 168, 72, 24]
        def keep_context(row: dict[str, Any], h: int) -> bool:
            refs = {str(row.get(f, "")) for f in ("context_id", "event_id", "attempt_id", "decision_id", "position_id", "signal_id", "scan_id", "observation_id") if row.get(f) not in (None, "")}
            if refs & protected_refs:
                return True
            captured = _parse_ts(row.get("captured_at_ms") or row.get("captured_at") or row.get("recorded_at"))
            return captured is None or captured >= now - timedelta(hours=h)
        return [(f"keep_recent_market_context_{h}h_with_link_protection", lambda row, h=h: keep_context(row, h)) for h in hours]
    if name in {
        "pre_entry_features.jsonl",
        "execution_quality.jsonl",
        "emergency_exits.jsonl",
    }:
        # These append-only telemetry journals are part of the durable runtime
        # state bundle. Keep a recent working window, but archive older rows
        # through the same immutable pre-compaction snapshot and per-policy
        # pruned-delta path used by the research journals. A row is never pruned
        # merely because its timestamp or lifecycle links are missing/unknown.
        hours = [2160, 720, 336, 168, 72, 24]

        def keep_execution_telemetry(row: dict[str, Any], h: int) -> bool:
            refs = _zone_observation_refs(row)
            if refs & protected_refs or refs & protected_observation_ids:
                return True
            observation_id = str(row.get("observation_id") or "")
            if observation_id and observation_id in pending_ids:
                return True
            raw_ts = next(
                (row.get(field) for field in ("ts_ms", "ts", "timestamp") if row.get(field) not in (None, "")),
                None,
            )
            ts = _parse_ts(raw_ts)
            return ts is None or ts >= now - timedelta(hours=h)

        return [
            (
                f"keep_recent_execution_telemetry_{h}h_with_link_protection",
                lambda row, h=h: keep_execution_telemetry(row, h),
            )
            for h in hours
        ]
    if name == "position_reconciliation.jsonl":
        # Size-based escalation for reconciliation is handled later by retaining
        # terminal/anomaly rows and the last healthy FOUND snapshot. The generic
        # time-only policy never drops reconciliation evidence here.
        return []
    if name == "zone_observations.jsonl":
        # The full pre-compaction snapshot is the recovery source of truth. The
        # working journal only needs a bounded recent window for the engine.
        # Pending observations are replayable from research_outcome_state once
        # the v2 pending metadata is present, so they may also be archived after
        # their recent working window expires.
        hours = [72, 36, 24, 12, 6, 3, 1, 0.5, 0.25]
        def recent_policy(row: dict[str, Any], h: float) -> bool:
            # Unprocessed observations must remain in the live journal until their
            # replayable pending metadata is durable. If outcome processing fails,
            # update_outcomes cannot rebuild them from the pruning delta archives.
            oid = str(row.get("observation_id", ""))
            # Pending rows with durable replay metadata may be archived: the
            # outcome worker can reconstruct them from research_outcome_state.
            # Pending rows without that metadata must stay live because the
            # outcome worker cannot recover them from zone-observation delta files.
            if oid and oid in pending_ids and oid not in replayable_observation_ids:
                return True
            ts = _parse_ts(row.get("observation_ts") or row.get("source_event_ts"))
            return ts is None or ts >= now - timedelta(hours=h)
        return [
            (f"zone_observations_keep_recent_{str(h).replace('.', '_')}h", lambda row, h=h: recent_policy(row, h))
            for h in hours
        ]
    return []


def _compact_reconciliation_size_guard(path: Path, *, now: datetime, run_root: Path, before: dict[str, Any]) -> list[dict[str, Any]]:
    closed_positions = _closed_position_times()
    active_refs = _active_trade_refs()
    applied: list[dict[str, Any]] = []
    # Work from a conservative set of closed-position rows only. The standard
    # reconciliation rule keeps anomalies/terminal rows and last healthy FOUND.
    for cutoff_hours in (336, 168, 72, 24):
        if _file_meta(path)["bytes"] <= GITHUB_SIZE_TARGET_BYTES:
            break
        cutoff = now - timedelta(hours=cutoff_hours)
        last_healthy = _reconciliation_last_healthy_lines(
            path, active_refs=active_refs, closed_positions=closed_positions, cutoff=cutoff,
        )
        def keep(line_no: int, row: dict[str, Any], cutoff=cutoff, last_healthy=last_healthy) -> bool:
            position_id = str(row.get("position_id") or row.get("event_id") or "")
            event_id = str(row.get("event_id") or "")
            if not position_id or position_id in active_refs or event_id in active_refs:
                return True
            closed_ts = closed_positions.get(position_id) or closed_positions.get(event_id)
            if closed_ts is None or closed_ts >= cutoff:
                return True
            status = str(row.get("reconciliation_status", "")).upper()
            if status != "FOUND":
                return True
            return line_no in last_healthy
        applied.append(_compact_jsonl(
            path, keep,
            archive_root=run_root / "reconciliation" / f"cutoff_{cutoff_hours}h",
            snapshot=False, lock_held=True,
        ))
    return applied


def _restore_chunked_snapshot(path: Path, snapshot: dict[str, Any], archive_root: Path) -> None:
    """Restore one file from its just-created snapshot after a mid-policy exception."""
    chunks = snapshot.get("chunks") if isinstance(snapshot, dict) else None
    if not isinstance(chunks, list) or not chunks:
        raise RuntimeError(f"cannot roll back {path}: snapshot chunks are missing")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.rollback.", suffix=".tmp", dir=str(path.parent))
    temp_path = Path(temp_name)
    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with os.fdopen(fd, "wb") as out:
            for chunk_info in chunks:
                if not isinstance(chunk_info, dict) or not chunk_info.get("path"):
                    raise RuntimeError(f"cannot roll back {path}: malformed snapshot chunk")
                chunk_path = Path(str(chunk_info["path"]))
                if not chunk_path.is_absolute():
                    chunk_path = PROJECT_ROOT / chunk_path
                chunk_path = chunk_path.resolve()
                try:
                    chunk_path.relative_to(Path(archive_root).resolve())
                except ValueError as exc:
                    raise RuntimeError(f"snapshot chunk is outside archive root: {chunk_path}") from exc
                if not chunk_path.is_file():
                    raise RuntimeError(f"snapshot chunk is missing: {chunk_path}")
                with gzip.open(chunk_path, "rb") as src:
                    for raw_line in src:
                        out.write(raw_line)
                        digest.update(raw_line)
                        total_bytes += len(raw_line)
            out.flush()
            os.fsync(out.fileno())
        if total_bytes != int(snapshot.get("source_bytes", -1)) or digest.hexdigest() != str(snapshot.get("source_sha256", "")):
            raise RuntimeError(f"snapshot content verification failed while rolling back {path}")
        os.replace(temp_path, path)
    except Exception:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
        raise


def _apply_size_guard_to_file(path: Path, *, now: datetime, archive_root: Path, pending_ids: set[str], pending_bar_cutoffs: dict[str, datetime], protected_observation_ids: set[str], protected_refs: set[str], replayable_observation_ids: set[str] | None = None) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size < GITHUB_SIZE_GUARD_BYTES:
        return {"path": str(path.relative_to(PROJECT_ROOT)), "triggered": False, "bytes_before": path.stat().st_size if path.exists() else 0}

    rel = path.relative_to(PROJECT_ROOT)
    run_root = archive_root / path.name
    run_root.mkdir(parents=True, exist_ok=True)
    with research._FileLock(path):
        # The metadata and recovery snapshot must describe the same locked bytes.
        # Reading metadata before taking this lock races with appenders and turns a
        # harmless concurrent append into a false integrity failure.
        before = _file_meta(path)
        snapshot = _snapshot_jsonl_chunked_locked(path, run_root / "snapshot")
        if snapshot["source_sha256"] != before["sha256"] or snapshot["source_bytes"] != before["bytes"]:
            raise RuntimeError(f"size-guard snapshot verification failed: {path}")

        applied: list[dict[str, Any]] = []
        current = before
        try:
            for name, policy in _size_guard_plan(
                path, now=now, pending_ids=pending_ids, pending_bar_cutoffs=pending_bar_cutoffs,
                protected_observation_ids=protected_observation_ids, protected_refs=protected_refs,
                replayable_observation_ids=replayable_observation_ids,
            ):
                if current["bytes"] <= GITHUB_SIZE_TARGET_BYTES:
                    break
                # Each escalation pass must have its own immutable delta directory.
                # Otherwise a later pass writes the same ``*.pruned.jsonl.gz`` name
                # and overwrites the rows removed by an earlier pass in this run.
                result = _compact_jsonl(
                    path,
                    lambda _line, row, policy=policy: policy(row),
                    archive_root=run_root / "pruned" / f"policy-{len(applied) + 1:02d}-{name}",
                    snapshot=False,
                    lock_held=True,
                )
                applied.append({"policy": name, **result})
                current = _file_meta(path)
                if current["bytes"] <= GITHUB_SIZE_TARGET_BYTES:
                    break

            if path.name == "position_reconciliation.jsonl" and current["bytes"] >= GITHUB_SIZE_GUARD_BYTES:
                recon_results = _compact_reconciliation_size_guard(path, now=now, run_root=run_root, before=before)
                for item in recon_results:
                    applied.append({"policy": "reconciliation_safe_history_compaction", **item})
                    current = _file_meta(path)
                    if current["bytes"] <= GITHUB_SIZE_TARGET_BYTES:
                        break
        except Exception:
            # A file may have gone through one successful compaction policy before
            # a later policy failed. Restore this file before propagating the error.
            _restore_chunked_snapshot(path, snapshot, archive_root)
            raise

    failure_reason = None
    if current["bytes"] >= GITHUB_SIZE_GUARD_BYTES:
        attempted = ", ".join(
            f"{item.get('policy', 'unknown')}={item.get('bytes_after', '?')}B"
            for item in applied
        ) or "no compaction policy applied"
        failure_reason = (
            f"size guard could not reduce {rel} below {GITHUB_SIZE_GUARD_BYTES} bytes "
            f"(remaining={current['bytes']} bytes; target={GITHUB_SIZE_TARGET_BYTES}; "
            f"policies=[{attempted}]); refusing to risk unarchived data loss. "
            "No commit should be created."
        )
    return {
        "path": str(rel),
        "triggered": True,
        "failed": failure_reason is not None,
        "error": failure_reason,
        "bytes_before": before["bytes"],
        "bytes_after": current["bytes"],
        "rows_before": before["rows"],
        "rows_after": current["rows"],
        "snapshot": snapshot,
        "policies": applied,
        "target_bytes": GITHUB_SIZE_TARGET_BYTES,
        "guard_bytes": GITHUB_SIZE_GUARD_BYTES,
    }


def apply_size_guard(*, now: datetime | None = None, archive_root: Path | None = None) -> dict[str, Any]:
    now = now or _utc_now()
    archive_base = archive_root or REPO_RETENTION_ARCHIVE_ROOT
    archive_base.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%dT%H%M%S.%fZ")
    run_root = archive_base / f"{stamp}-{uuid.uuid4().hex[:8]}"
    run_root.mkdir(parents=True, exist_ok=False)
    state_before = _validate_state_before()
    pending = _pending_observations()
    pending_ids = {str(row["observation_id"]) for row in pending}
    replayable_observation_ids = {
        str(row["observation_id"]) for row in pending if row.get("replayable") is True
    }
    pending_bar_cutoffs = _pending_bar_cutoffs(
        five_m_cutoff=now - timedelta(hours=36), pending=pending,
    )
    protected_observation_ids, protected_refs = _protected_audit_refs(now=now)
    candidates = [
        DATA_DIR / "market_bars_5m.jsonl",
        DATA_DIR / "market_bars_1h.jsonl",
        DATA_DIR / "mark_price_bars_1m.jsonl",
        DATA_DIR / "mark_price_bars_5m.jsonl",
        DATA_DIR / "zone_observations.jsonl",
        DATA_DIR / "research_outcomes.jsonl",
        DATA_DIR / "counterfactual_experiments.jsonl",
        DATA_DIR / "position_reconciliation.jsonl",
        DATA_DIR / "market_context.jsonl",
        DATA_DIR / "pre_entry_features.jsonl",
        DATA_DIR / "execution_quality.jsonl",
        DATA_DIR / "emergency_exits.jsonl",
    ]
    results = {
        "schema_version": 1,
        "mode": "size_guard",
        "started_at": now.isoformat(),
        # Bind rollback material to one Actions run AND rerun attempt. If
        # preparation fails before this manifest is written, a previous
        # manifest must never be treated as this run's pre-compaction backup.
        "workflow_run_id": os.environ.get("GITHUB_RUN_ID") or None,
        "workflow_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT") or None,
        "files": {},
    }
    manifest_path = DATA_DIR / "data_retention_manifest.json"
    temp_manifest = manifest_path.with_name(manifest_path.name + ".tmp")

    def persist_progress() -> None:
        temp_manifest.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_manifest, manifest_path)

    # Start with an empty current-run manifest so a prior run's snapshots can
    # never be mistaken for rollback material for this run.
    persist_progress()
    failure_reason = None
    for path in candidates:
        try:
            file_result = _apply_size_guard_to_file(
                path, now=now, archive_root=run_root, pending_ids=pending_ids,
                pending_bar_cutoffs=pending_bar_cutoffs,
                protected_observation_ids=protected_observation_ids, protected_refs=protected_refs,
                replayable_observation_ids=replayable_observation_ids,
            )
        except Exception as exc:
            results["files"][path.name] = {"path": f"data/{path.name}", "triggered": False, "failed": True, "error": f"file-level compaction rolled back: {type(exc).__name__}: {exc}"}
            results["status"] = "failed"
            results["finished_at"] = _utc_now().isoformat()
            persist_progress()
            raise
        results["files"][path.name] = file_result
        persist_progress()
        if file_result.get("failed"):
            failure_reason = str(file_result.get("error") or f"size guard failed for {path.name}")
            break
    _validate_state_unchanged(state_before)
    results["protected_state"] = _validate_state_before()
    results["finished_at"] = _utc_now().isoformat()
    results["status"] = "failed" if failure_reason else "complete"
    # Persist final snapshot pointers before reporting failure, so workflow rollback
    # can restore every file already compacted in this run.
    persist_progress()
    if failure_reason:
        raise RuntimeError(failure_reason)
    return results


def _compact_jsonl(path: Path, keep_fn: KeepFn, *, archive_root: Path, snapshot: bool = True, lock_held: bool = False) -> dict[str, Any]:
    """Compact one JSONL file without loading the whole file into RAM.

    The pre-compaction snapshot is the recovery source of truth. Large snapshots
    and pruned deltas are chunked so no individual archive object approaches the
    GitHub 100 MB limit.
    """
    if not path.exists():
        return {
            "path": str(path),
            "before": 0,
            "after": 0,
            "pruned": 0,
            "archive": None,
            "snapshot": None,
            "sha256_before": None,
            "sha256_after": None,
        }

    snapshot_dir = archive_root / "snapshots_before"
    archive_root.mkdir(parents=True, exist_ok=True)
    lock_context = nullcontext() if lock_held else research._FileLock(path)

    with lock_context:
        before = _file_meta(path)
        snapshot_meta = None
        if snapshot:
            if before["bytes"] > ARCHIVE_CHUNK_BYTES:
                snapshot_meta = _snapshot_jsonl_chunked_locked(path, snapshot_dir)
            else:
                snapshot_path = snapshot_dir / (path.name + ".before.jsonl.gz")
                snapshot_meta = _snapshot_jsonl_locked(path, snapshot_path)
            if snapshot_meta["source_sha256"] != before["sha256"] or snapshot_meta["source_bytes"] != before["bytes"]:
                raise RuntimeError(f"pre-compaction snapshot verification failed: {path}")

        kept_tmp: str | None = None
        pruned_gz = None
        pruned_part_index = 0
        pruned_part_raw_bytes = 0
        pruned_current_tmp: Path | None = None
        pruned_current_final: Path | None = None
        pruned_paths: list[Path] = []
        kept_count = 0
        pruned_count = 0
        kept_bytes = 0

        def close_pruned_part() -> None:
            nonlocal pruned_gz, pruned_current_tmp, pruned_current_final
            if pruned_gz is None:
                return
            pruned_gz.flush()
            pruned_gz.close()
            pruned_gz = None
            if pruned_current_tmp is not None and pruned_current_final is not None:
                os.replace(pruned_current_tmp, pruned_current_final)
                pruned_paths.append(pruned_current_final)
            pruned_current_tmp = None
            pruned_current_final = None

        def open_pruned_part() -> None:
            nonlocal pruned_gz, pruned_part_index, pruned_part_raw_bytes
            nonlocal pruned_current_tmp, pruned_current_final
            close_pruned_part()
            pruned_part_index += 1
            if pruned_part_index == 1:
                final_name = path.name + ".pruned.jsonl.gz"
            else:
                final_name = path.name + f".pruned.part-{pruned_part_index:04d}.jsonl.gz"
            fd, tmp_name = tempfile.mkstemp(
                prefix=path.name + f".pruned.part-{pruned_part_index:04d}.",
                suffix=".tmp",
                dir=str(archive_root),
            )
            os.close(fd)
            pruned_current_tmp = Path(tmp_name)
            pruned_current_final = archive_root / final_name
            pruned_gz = gzip.open(pruned_current_tmp, "wb")
            pruned_part_raw_bytes = 0

        try:
            fd_keep, kept_tmp = tempfile.mkstemp(prefix=path.name + ".kept.", suffix=".tmp", dir=str(path.parent))
            with os.fdopen(fd_keep, "wb") as kept_fh:
                for line_no, row in _iter_jsonl(path):
                    encoded = (json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
                    if keep_fn(line_no, row):
                        kept_fh.write(encoded)
                        kept_count += 1
                        kept_bytes += len(encoded)
                    else:
                        if pruned_gz is None or (pruned_part_raw_bytes and pruned_part_raw_bytes + len(encoded) > ARCHIVE_CHUNK_BYTES):
                            open_pruned_part()
                        assert pruned_gz is not None
                        pruned_gz.write(encoded)
                        pruned_part_raw_bytes += len(encoded)
                        pruned_count += 1
                close_pruned_part()
                kept_fh.flush()
                os.fsync(kept_fh.fileno())

            archive = None
            if pruned_paths:
                paths = [str(x) for x in pruned_paths]
                archive = paths[0] if len(paths) == 1 else paths

            if pruned_count:
                os.replace(kept_tmp, path)
                kept_tmp = None
            else:
                os.unlink(kept_tmp)
                kept_tmp = None

            after = _file_meta(path, rows=kept_count if pruned_count else before["rows"])
            if pruned_count and kept_bytes != after["bytes"]:
                raise RuntimeError(f"post-compaction size accounting mismatch: {path}")
            if not pruned_count and after["sha256"] != before["sha256"]:
                raise RuntimeError(f"file changed despite zero pruning: {path}")

            return {
                "path": str(path.relative_to(PROJECT_ROOT)),
                "before": before["rows"],
                "after": after["rows"],
                "pruned": pruned_count,
                "archive": archive,
                "snapshot": snapshot_meta,
                "sha256_before": before["sha256"],
                "sha256_after": after["sha256"],
                "bytes_before": before["bytes"],
                "bytes_after": after["bytes"],
            }
        finally:
            if kept_tmp:
                try:
                    os.unlink(kept_tmp)
                except FileNotFoundError:
                    pass
            close_pruned_part()
            if pruned_current_tmp:
                try:
                    os.unlink(pruned_current_tmp)
                except FileNotFoundError:
                    pass


def _max_jsonl_timestamp(path: Path, field: str) -> datetime | None:
    latest: datetime | None = None
    if not path.exists():
        return None
    for _, row in _iter_jsonl(path):
        ts = _parse_ts(row.get(field))
        if ts is not None and (latest is None or ts > latest):
            latest = ts
    return latest


def _pending_observations() -> list[dict[str, Any]]:
    """List unprocessed observations and mark only complete v2 metadata replayable.

    Merge the metadata index with the live journal. Returning as soon as the v2
    dictionary is non-empty would overlook observations appended after the last
    successful outcome update, exactly the rows for which pruning is dangerous.
    """
    obs_path = DATA_DIR / "zone_observations.jsonl"
    state_path = DATA_DIR / "research_outcome_state.json"
    state = _read_json(state_path) if state_path.exists() else {}
    processed = {str(value) for value in (state.get("processed_observation_ids") or []) if value}
    pending_state = state.get("pending_observations_v1")
    pending_state = pending_state if isinstance(pending_state, dict) else {}
    by_id: dict[str, dict[str, Any]] = {}

    for oid_raw, meta in pending_state.items():
        oid = str(oid_raw)
        if not oid or oid in processed or not isinstance(meta, dict):
            continue
        ts = _parse_ts(meta.get("observation_ts"))
        # Keep incomplete metadata in the result as explicitly non-replayable;
        # omitting it would let the size guard discard its source row.
        by_id[oid] = {
            "observation_id": oid,
            "event_type": str(meta.get("event_type", "")),
            "observation_ts": ts.isoformat() if ts is not None else None,
            "symbol": str(meta.get("symbol", "")).upper(),
            # Mirror research_forward._pending_meta_is_replayable(): if any
            # field required to reconstruct an outcome is absent, pruning this
            # row would destroy the only usable copy of the observation.
            "replayable": bool(
                ts is not None
                and all(meta.get(key) not in (None, "") for key in (
                    # Keep this list aligned with research_forward.PENDING_REPLAY_FIELDS;
                    # both scan_id and observation_id are required by the replay worker.
                    "observation_id", "scan_id", "event_type", "symbol", "direction", "provider", "source",
                    "observation_ts", "reference_price",
                ))
            ),
        }

    if obs_path.exists():
        for _, row in _iter_jsonl(obs_path):
            oid = str(row.get("observation_id", ""))
            if not oid or oid in processed or oid in by_id:
                continue
            ts = _parse_ts(row.get("observation_ts") or row.get("source_event_ts"))
            by_id[oid] = {
                "observation_id": oid,
                "event_type": str(row.get("event_type", "")),
                "observation_ts": ts.isoformat() if ts is not None else None,
                "symbol": str(row.get("symbol", "")).upper(),
                # Live journal row without durable v2 metadata cannot be replayed
                # after pruning: research_forward reads neither the delta archive
                # nor the pre-compaction snapshot for zone observations.
                "replayable": False,
            }
    return list(by_id.values())

def _pending_summary(pending: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(row.get("event_type", "UNKNOWN")) for row in pending)
    timestamps = sorted(str(row.get("observation_ts", "")) for row in pending if row.get("observation_ts"))
    return {
        "count": len(pending),
        "by_event_type": dict(counts),
        "oldest_observation_ts": timestamps[0] if timestamps else None,
        "sample": pending[:5],
    }


def _pending_bar_cutoffs(*, five_m_cutoff: datetime, pending: list[dict[str, Any]]) -> dict[str, datetime]:
    """Return extra per-symbol 5m retention needed for unprocessed observations."""
    out: dict[str, datetime] = {}
    for row in pending:
        ts = _parse_ts(row.get("observation_ts"))
        symbol = str(row.get("symbol", "")).upper()
        if ts is None or not symbol:
            continue
        if ts < five_m_cutoff:
            current = out.get(symbol)
            if current is None or ts < current:
                out[symbol] = ts
    return out


def _active_trade_refs() -> set[str]:
    path = DATA_DIR / "active_trades.json"
    if not path.exists():
        return set()
    with research._FileLock(path):
        payload = _read_json(path)
    refs: set[str] = set()
    if isinstance(payload, dict):
        for key, trade in payload.items():
            refs.add(str(key))
            if isinstance(trade, dict):
                for field in ("event_id", "position_id", "attempt_id"):
                    value = trade.get(field)
                    if value not in (None, ""):
                        refs.add(str(value))
    elif isinstance(payload, list):
        for trade in payload:
            if not isinstance(trade, dict):
                continue
            for field in ("event_id", "position_id", "attempt_id"):
                value = trade.get(field)
                if value not in (None, ""):
                    refs.add(str(value))
    return refs


def _closed_position_times() -> dict[str, datetime]:
    path = DATA_DIR / "trades.jsonl"
    out: dict[str, datetime] = {}
    if not path.exists():
        return out
    with research._FileLock(path):
        rows = list(_iter_jsonl(path))
    for _, row in rows:
        if str(row.get("record_type", "")).upper() != "TRADE_CLOSE":
            continue
        ts = _parse_ts(row.get("closed_ts") or row.get("close_ts") or row.get("timestamp"))
        if ts is None:
            continue
        refs = []
        for field in ("position_id", "event_id", "attempt_id"):
            value = row.get(field)
            if value not in (None, ""):
                refs.append(str(value))
        for ref in refs:
            previous = out.get(ref)
            if previous is None or ts > previous:
                out[ref] = ts
    return out


def _reconciliation_last_healthy_lines(
    path: Path,
    *,
    active_refs: set[str],
    closed_positions: dict[str, datetime],
    cutoff: datetime,
) -> set[int]:
    """Keep the final healthy FOUND snapshot for old closed positions."""
    if not path.exists():
        return set()
    last_line_by_position: dict[str, int] = {}
    for line_no, row in _iter_jsonl(path):
        position_id = str(row.get("position_id") or row.get("event_id") or "")
        if not position_id or position_id in active_refs:
            continue
        closed_ts = closed_positions.get(position_id) or closed_positions.get(str(row.get("event_id") or ""))
        if closed_ts is None or closed_ts >= cutoff:
            continue
        if str(row.get("reconciliation_status", "")).upper() != "FOUND":
            continue
        last_line_by_position[position_id] = line_no
    return set(last_line_by_position.values())


def _validate_state_before() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for name in NEVER_REWRITE_STATE_FILES:
        path = DATA_DIR / name
        if not path.exists():
            checks[name] = {"exists": False}
            continue
        payload = None
        if path.suffix == ".json":
            try:
                payload = _read_json(path)
            except Exception:
                payload = None
        checks[name] = {
            "exists": True,
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
            "entries": len(payload) if isinstance(payload, (dict, list)) else None,
        }
    return checks


def _validate_state_unchanged(before: dict[str, Any]) -> None:
    after = _validate_state_before()
    for name, snapshot in before.items():
        if not snapshot.get("exists"):
            continue
        if after.get(name, {}).get("sha256") != snapshot.get("sha256"):
            raise RuntimeError(f"protected state changed during migration: {name}")


def _safe_archive_dir(now: datetime, archive_base: Path | None = None) -> Path:
    """Create a non-overwriting archive generation for this compaction pass."""
    base = archive_base or ARCHIVE_ROOT
    stamp = now.strftime("%Y%m%dT%H%M%S.%fZ")
    target = base / f"{stamp}-{uuid.uuid4().hex[:8]}"
    target.mkdir(parents=True, exist_ok=False)
    return target


def _size_status(bytes_value: int) -> dict[str, Any]:
    return {
        "bytes": bytes_value,
        "github_limit_bytes": GITHUB_MAX_FILE_BYTES,
        "github_warning_bytes": GITHUB_WARNING_FILE_BYTES,
        "over_github_limit": bytes_value >= GITHUB_MAX_FILE_BYTES,
        "near_github_limit": bytes_value >= GITHUB_WARNING_FILE_BYTES,
    }


def compact_data(*, apply: bool = False, archive_dir: Path | None = None, now: datetime | None = None) -> dict[str, Any]:
    now = now or _utc_now()
    archive_root = _safe_archive_dir(now, archive_dir)

    # One migration process at a time. Each JSONL target additionally uses the
    # same per-file lock as its normal writer, so the migration cannot race an
    # append to any file it compacts.
    with research._FileLock(DATA_DIR / "data_retention.lock"):
        return _compact_data_locked(apply=apply, archive_root=archive_root, now=now)


def _compact_data_locked(*, apply: bool, archive_root: Path, now: datetime) -> dict[str, Any]:
    state_before = _validate_state_before()
    pending = _pending_observations()
    active_refs = _active_trade_refs()
    closed_positions = _closed_position_times()

    if not apply:
        return {
            "mode": "dry_run",
            "archive_dir": str(archive_root),
            "retention_hours": {
                "market_5m": MARKET_5M_RETENTION_HOURS,
                "market_1h": MARKET_1H_RETENTION_HOURS,
                "nearest_approach": NEAREST_APPROACH_RETENTION_HOURS,
                "research_outcomes": RESEARCH_OUTCOME_RETENTION_HOURS,
                "counterfactual_experiments": COUNTERFACTUAL_RETENTION_HOURS,
                "position_reconciliation": POSITION_RECONCILIATION_RETENTION_HOURS,
                "market_context": MARKET_CONTEXT_RETENTION_HOURS,
            },
            "protected_state": state_before,
            "active_trade_refs": len(active_refs),
            "closed_position_refs": len(closed_positions),
            "pending_observations": _pending_summary(pending),
        }

    five_m_cutoff = now - timedelta(hours=MARKET_5M_RETENTION_HOURS)
    one_h_cutoff = now - timedelta(hours=MARKET_1H_RETENTION_HOURS)
    nearest_cutoff = now - timedelta(hours=NEAREST_APPROACH_RETENTION_HOURS)
    outcome_cutoff = now - timedelta(hours=RESEARCH_OUTCOME_RETENTION_HOURS)
    recon_cutoff = now - timedelta(hours=POSITION_RECONCILIATION_RETENTION_HOURS)
    market_context_cutoff = now - timedelta(hours=MARKET_CONTEXT_RETENTION_HOURS)

    pending = _pending_observations()
    pending_bar_cutoffs = _pending_bar_cutoffs(five_m_cutoff=five_m_cutoff, pending=pending)
    pending_ids = {str(row["observation_id"]) for row in pending}

    latest_5m = _max_jsonl_timestamp(DATA_DIR / "market_bars_5m.jsonl", "timestamp")
    if latest_5m is not None and latest_5m < five_m_cutoff:
        raise RuntimeError(
            f"market_bars_5m.jsonl newest timestamp {latest_5m.isoformat()} is "
            f"older than retention cutoff {five_m_cutoff.isoformat()}; refusing destructive compaction"
        )

    recon_path = DATA_DIR / "position_reconciliation.jsonl"
    last_healthy_recon_lines = _reconciliation_last_healthy_lines(
        recon_path,
        active_refs=active_refs,
        closed_positions=closed_positions,
        cutoff=recon_cutoff,
    )

    results: dict[str, Any] = {
        "schema_version": 2,
        "mode": "apply",
        "started_at": now.isoformat(),
        "retention_hours": {
            "market_5m": MARKET_5M_RETENTION_HOURS,
            "market_1h": MARKET_1H_RETENTION_HOURS,
            "nearest_approach": NEAREST_APPROACH_RETENTION_HOURS,
            "research_outcomes": RESEARCH_OUTCOME_RETENTION_HOURS,
            "counterfactual_experiments": COUNTERFACTUAL_RETENTION_HOURS,
            "position_reconciliation": POSITION_RECONCILIATION_RETENTION_HOURS,
        },
        "pending_observations": _pending_summary(pending),
        "active_trade_refs": len(active_refs),
        "closed_position_refs": len(closed_positions),
        "files": {},
    }

    def keep_5m(_: int, row: dict[str, Any]) -> bool:
        ts = _parse_ts(row.get("timestamp"))
        if ts is None:
            return True
        symbol = str(row.get("symbol", "")).upper()
        symbol_cutoff = pending_bar_cutoffs.get(symbol)
        if symbol_cutoff is not None:
            return ts >= symbol_cutoff
        return ts >= five_m_cutoff

    def keep_1h(_: int, row: dict[str, Any]) -> bool:
        ts = _parse_ts(row.get("timestamp"))
        return ts is None or ts >= one_h_cutoff

    def keep_observation(_: int, row: dict[str, Any]) -> bool:
        oid = str(row.get("observation_id", ""))
        if oid in pending_ids:
            return True
        if str(row.get("event_type", "")).upper() != "NEAREST_APPROACH":
            return True
        ts = _parse_ts(row.get("observation_ts"))
        return ts is None or ts >= nearest_cutoff

    def keep_outcome(_: int, row: dict[str, Any]) -> bool:
        oid = str(row.get("observation_id", ""))
        event_id = str(row.get("event_id", ""))
        if oid in pending_ids or event_id in active_refs:
            return True
        ts = _parse_ts(row.get("observation_ts") or row.get("data_last_ts"))
        return ts is None or ts >= outcome_cutoff

    def keep_counterfactual(_: int, row: dict[str, Any]) -> bool:
        refs = {str(row.get(f, "")) for f in ("event_id", "attempt_id", "decision_id", "position_id", "signal_id", "observation_id") if row.get(f) not in (None, "")}
        if refs & active_refs:
            return True
        ts = _parse_ts(row.get("recorded_at") or row.get("source_event_ts"))
        return ts is None or ts >= now - timedelta(hours=COUNTERFACTUAL_RETENTION_HOURS)

    def keep_market_context(_: int, row: dict[str, Any]) -> bool:
        refs = {str(row.get(f, "")) for f in ("context_id", "event_id", "attempt_id", "decision_id", "position_id", "signal_id", "scan_id", "observation_id") if row.get(f) not in (None, "")}
        if refs & active_refs:
            return True
        ts = _parse_ts(row.get("captured_at_ms") or row.get("captured_at") or row.get("recorded_at"))
        return ts is None or ts >= market_context_cutoff

    def keep_reconciliation(line_no: int, row: dict[str, Any]) -> bool:
        position_id = str(row.get("position_id") or row.get("event_id") or "")
        event_id = str(row.get("event_id") or "")
        if not position_id:
            return True
        if position_id in active_refs or event_id in active_refs:
            return True
        closed_ts = closed_positions.get(position_id) or closed_positions.get(event_id)
        if closed_ts is None:
            return True
        if closed_ts >= recon_cutoff:
            return True
        # For old closed positions, preserve every anomaly/terminal event and
        # retain the last healthy FOUND snapshot so the terminal state is still
        # directly visible in the working journal. All original rows remain in
        # the pre-compaction snapshot for exact recovery.
        status = str(row.get("reconciliation_status", "")).upper()
        if status != "FOUND":
            return True
        return line_no in last_healthy_recon_lines

    results["files"]["market_bars_5m.jsonl"] = _compact_jsonl(
        DATA_DIR / "market_bars_5m.jsonl", keep_5m, archive_root=archive_root
    )
    results["files"]["market_bars_1h.jsonl"] = _compact_jsonl(
        DATA_DIR / "market_bars_1h.jsonl", keep_1h, archive_root=archive_root
    )
    for mark_name in ("mark_price_bars_1m.jsonl", "mark_price_bars_5m.jsonl"):
        results["files"][mark_name] = _compact_jsonl(
            DATA_DIR / mark_name, lambda _line_no, row: (
                _parse_ts(row.get("timestamp")) is None
                or _parse_ts(row.get("timestamp")) >= now - timedelta(hours=36)
            ), archive_root=archive_root,
        )
    results["files"]["zone_observations.jsonl"] = _compact_jsonl(
        DATA_DIR / "zone_observations.jsonl", keep_observation, archive_root=archive_root
    )
    results["files"]["research_outcomes.jsonl"] = _compact_jsonl(
        DATA_DIR / "research_outcomes.jsonl", keep_outcome, archive_root=archive_root
    )
    results["files"]["counterfactual_experiments.jsonl"] = _compact_jsonl(
        DATA_DIR / "counterfactual_experiments.jsonl", keep_counterfactual, archive_root=archive_root
    )
    results["files"]["position_reconciliation.jsonl"] = _compact_jsonl(
        DATA_DIR / "position_reconciliation.jsonl", keep_reconciliation, archive_root=archive_root
    )

    results["files"]["market_context.jsonl"] = _compact_jsonl(
        DATA_DIR / "market_context.jsonl", keep_market_context, archive_root=archive_root
    )

    _validate_state_unchanged(state_before)

    results["protected_state"] = _validate_state_before()
    results["finished_at"] = _utc_now().isoformat()
    results["git_size_status"] = {
        name: _size_status(meta.get("bytes_after", 0))
        for name, meta in results["files"].items()
        if meta.get("bytes_after") is not None
    }

    manifest_path = DATA_DIR / "data_retention_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results



_SIZE_GUARD_RESTORE_ALLOWLIST = {
    "market_bars_5m.jsonl",
    "market_bars_1h.jsonl",
    "mark_price_bars_1m.jsonl",
    "mark_price_bars_5m.jsonl",
    "zone_observations.jsonl",
    "research_outcomes.jsonl",
    "counterfactual_experiments.jsonl",
    "position_reconciliation.jsonl",
    "market_context.jsonl",
    "pre_entry_features.jsonl",
    "execution_quality.jsonl",
    "emergency_exits.jsonl",
}


def restore_pre_compaction_snapshots(
    *,
    manifest_path: Path | None = None,
    archive_dir: Path | None = None,
    github_output: Path | None = None,
    expected_workflow_run_id: str | None = None,
    expected_workflow_run_attempt: str | None = None,
) -> dict[str, Any]:
    """Restore all size-guarded JSONL files from verified pre-compaction snapshots.

    All snapshots are fully validated and streamed to temporary files before any
    target is replaced. This avoids a partial rollback caused by a late checksum
    failure in one of the snapshots.
    """
    manifest_path = manifest_path or (DATA_DIR / "data_retention_manifest.json")
    archive_dir = archive_dir or REPO_RETENTION_ARCHIVE_ROOT
    manifest_path = manifest_path if manifest_path.is_absolute() else PROJECT_ROOT / manifest_path
    archive_dir = archive_dir if archive_dir.is_absolute() else PROJECT_ROOT / archive_dir
    manifest_path = manifest_path.resolve()
    archive_root = archive_dir.resolve()
    result: dict[str, Any] = {
        "status": "not_needed",
        "restored_any": False,
        "restored_files": [],
        "restored_bytes": 0,
        "manifest": str(manifest_path),
    }
    temp_paths: list[Path] = []
    validated: list[dict[str, Any]] = []

    def resolve_snapshot_chunk(value: Any) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("snapshot chunk path is missing or invalid")
        supplied = Path(value)
        resolved = supplied.resolve() if supplied.is_absolute() else (PROJECT_ROOT / supplied).resolve()
        try:
            resolved.relative_to(archive_root)
        except ValueError as exc:
            raise ValueError(f"snapshot chunk is outside retention archive directory: {value}") from exc
        if not resolved.is_file():
            raise ValueError(f"snapshot chunk is missing: {value}")
        return resolved

    try:
        if not manifest_path.is_file():
            result.update(status="manifest_missing", error="size-guard manifest does not exist")
            raise RuntimeError(result["error"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("mode") != "size_guard":
            result.update(status="manifest_invalid", error="manifest is not a size_guard result")
            raise RuntimeError(result["error"])
        expected_run_id = str(expected_workflow_run_id or "").strip()
        expected_run_attempt = str(expected_workflow_run_attempt or "").strip()
        if expected_run_id:
            manifest_run_id = str(manifest.get("workflow_run_id") or "").strip()
            if manifest_run_id != expected_run_id:
                result.update(
                    status="manifest_run_mismatch",
                    error=(
                        "size-guard manifest does not belong to the current GitHub Actions run "
                        f"(expected run_id={expected_run_id}, found={manifest_run_id or 'missing'})"
                    ),
                )
                raise RuntimeError(result["error"])
            if expected_run_attempt:
                manifest_run_attempt = str(manifest.get("workflow_run_attempt") or "").strip()
                if manifest_run_attempt != expected_run_attempt:
                    result.update(
                        status="manifest_attempt_mismatch",
                        error=(
                            "size-guard manifest does not belong to the current GitHub Actions run attempt "
                            f"(expected attempt={expected_run_attempt}, found={manifest_run_attempt or 'missing'})"
                        ),
                    )
                    raise RuntimeError(result["error"])
        files = manifest.get("files")
        if not isinstance(files, dict):
            result.update(status="manifest_invalid", error="size_guard manifest has no files map")
            raise RuntimeError(result["error"])

        entries: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        for file_name, meta in files.items():
            if not isinstance(meta, dict) or not meta.get("triggered"):
                continue
            if file_name not in _SIZE_GUARD_RESTORE_ALLOWLIST:
                raise ValueError(f"refusing to restore unexpected size-guard file: {file_name}")
            expected_rel = f"data/{file_name}"
            if meta.get("path") != expected_rel:
                raise ValueError(f"manifest path mismatch for {file_name}: {meta.get('path')!r}")
            snapshot = meta.get("snapshot")
            if not isinstance(snapshot, dict):
                raise ValueError(f"pre-compaction snapshot metadata missing for {file_name}")
            chunks = snapshot.get("chunks")
            if not isinstance(chunks, list) or not chunks:
                raise ValueError(f"pre-compaction snapshot chunks missing for {file_name}")
            for key in ("source_sha256", "source_bytes", "source_rows"):
                if key not in snapshot:
                    raise ValueError(f"pre-compaction snapshot metadata {key} missing for {file_name}")
            try:
                expected_bytes = int(snapshot["source_bytes"])
                expected_rows = int(snapshot["source_rows"])
                expected_sha = str(snapshot["source_sha256"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"pre-compaction snapshot metadata invalid for {file_name}") from exc
            if expected_bytes < 0 or expected_rows < 0 or len(expected_sha) != 64:
                raise ValueError(f"pre-compaction snapshot metadata out of range for {file_name}")
            entries.append((file_name, meta, snapshot))

        if not entries:
            result.update(status="no_compacted_files", restored_any=False)
            if github_output:
                with github_output.open("a", encoding="utf-8") as out:
                    out.write("restored_any=false\n")
                    out.write("restored_files=\n")
                    out.write("restored_bytes=0\n")
            return result

        # Validate and stage every full snapshot before replacing any live file.
        for file_name, _meta, snapshot in entries:
            target = (DATA_DIR / file_name).resolve()
            try:
                target.relative_to(DATA_DIR.resolve())
            except ValueError as exc:
                raise ValueError(f"restore target is outside data directory: {file_name}") from exc
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix=f".{file_name}.restore.", suffix=".tmp", dir=str(target.parent))
            temp_path = Path(temp_name)
            temp_paths.append(temp_path)
            digest = hashlib.sha256()
            raw_bytes = 0
            rows = 0
            try:
                with os.fdopen(fd, "wb") as out:
                    for chunk_info in snapshot["chunks"]:
                        if not isinstance(chunk_info, dict):
                            raise ValueError(f"invalid chunk metadata in snapshot for {file_name}")
                        chunk_path = resolve_snapshot_chunk(chunk_info.get("path"))
                        try:
                            expected_compressed_bytes = int(chunk_info["compressed_bytes"])
                        except (KeyError, TypeError, ValueError) as exc:
                            raise ValueError(f"compressed size missing for snapshot chunk {chunk_path}") from exc
                        actual_compressed_bytes = chunk_path.stat().st_size
                        if actual_compressed_bytes != expected_compressed_bytes:
                            raise ValueError(
                                f"compressed snapshot size mismatch for {chunk_path}: "
                                f"expected {expected_compressed_bytes}, got {actual_compressed_bytes}"
                            )
                        with gzip.open(chunk_path, "rb") as stream:
                            for raw_line in stream:
                                out.write(raw_line)
                                digest.update(raw_line)
                                raw_bytes += len(raw_line)
                                if raw_line.strip():
                                    rows += 1
                    out.flush()
                    os.fsync(out.fileno())
            except Exception:
                try:
                    temp_path.unlink()
                except FileNotFoundError:
                    pass
                raise
            if raw_bytes != int(snapshot["source_bytes"]):
                raise ValueError(
                    f"restored byte count mismatch for {file_name}: "
                    f"expected {snapshot['source_bytes']}, got {raw_bytes}"
                )
            if rows != int(snapshot["source_rows"]):
                raise ValueError(
                    f"restored row count mismatch for {file_name}: "
                    f"expected {snapshot['source_rows']}, got {rows}"
                )
            if digest.hexdigest() != snapshot["source_sha256"]:
                raise ValueError(f"restored SHA-256 mismatch for {file_name}")
            validated.append({
                "name": file_name,
                "target": target,
                "temp": temp_path,
                "sha256": digest.hexdigest(),
                "bytes": raw_bytes,
                "rows": rows,
            })

        # All backups are now proven complete. Replace targets atomically one by one.
        # If replacement fails partway through, the workflow must block the commit.
        for item in validated:
            os.replace(item["temp"], item["target"])
            try:
                dir_fd = os.open(item["target"].parent, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                # Some hosted filesystems do not support directory fsync; file data
                # and atomic rename have still completed.
                pass

        result.update(
            status="restored",
            restored_any=True,
            restored_files=[{key: item[key] for key in ("name", "sha256", "bytes", "rows")} for item in validated],
            restored_bytes=sum(item["bytes"] for item in validated),
        )
        # Leave an explicit audit record in the manifest so operators can tell
        # that the working journals were rolled back after an archive upload failure.
        manifest["pre_compaction_rollback"] = {
            "status": "restored",
            "restored_at": _utc_now().isoformat(),
            "reason": "retention archive was not durably uploaded",
            "restored_files": result["restored_files"],
            "restored_bytes": result["restored_bytes"],
        }
        fd, manifest_tmp = tempfile.mkstemp(prefix=manifest_path.name + ".", suffix=".tmp", dir=str(manifest_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump(manifest, out, ensure_ascii=False, indent=2)
                out.write("\n")
                out.flush()
                os.fsync(out.fileno())
            os.replace(manifest_tmp, manifest_path)
        finally:
            try:
                os.unlink(manifest_tmp)
            except FileNotFoundError:
                pass
        if github_output:
            with github_output.open("a", encoding="utf-8") as out:
                out.write("restored_any=true\n")
                out.write("restored_files=" + ",".join(item["name"] for item in validated) + "\n")
                out.write(f"restored_bytes={result['restored_bytes']}\n")
        return result
    except Exception as exc:
        result.update(status="restore_failed", restored_any=False, error=str(exc))
        if github_output:
            with github_output.open("a", encoding="utf-8") as out:
                out.write("restored_any=false\n")
                out.write("restored_files=\n")
                out.write("restored_bytes=0\n")
        raise
    finally:
        for path in temp_paths:
            try:
                path.unlink()
            except FileNotFoundError:
                pass

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safe one-time compaction and GitHub pre-commit data size guard")
    parser.add_argument("--apply", action="store_true", help="apply standard retention compaction")
    parser.add_argument("--size-guard", action="store_true", help="compact files that reach 90 MB before they can be staged")
    parser.add_argument("--check-staged", action="store_true", help="fail if any staged data file is at or above the selected byte limit")
    parser.add_argument("--limit-bytes", type=int, default=GITHUB_SIZE_GUARD_BYTES, help="staged-file limit in bytes (must be positive)")
    parser.add_argument("--restore-pre-compaction-snapshots", action="store_true", help="restore full size-guarded JSONL files from validated pre-compaction snapshots")
    parser.add_argument("--manifest", type=Path, default=None, help="retention manifest path")
    parser.add_argument("--github-output", type=Path, default=None, help="append step outputs to this GitHub Actions output file")
    parser.add_argument("--archive-dir", type=Path, default=None, help="archive root")
    args = parser.parse_args(argv)
    if args.limit_bytes <= 0:
        parser.error("--limit-bytes must be positive")
    if args.restore_pre_compaction_snapshots:
        result = restore_pre_compaction_snapshots(
            manifest_path=args.manifest, archive_dir=args.archive_dir, github_output=args.github_output,
            expected_workflow_run_id=os.environ.get("GITHUB_RUN_ID"),
            expected_workflow_run_attempt=os.environ.get("GITHUB_RUN_ATTEMPT"),
        )
    elif args.check_staged:
        result = check_staged_size_guard(limit_bytes=args.limit_bytes)
    elif args.size_guard:
        result = apply_size_guard(now=_utc_now(), archive_root=args.archive_dir)
    else:
        result = compact_data(apply=args.apply, archive_dir=args.archive_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
