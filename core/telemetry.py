from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Iterator

from muthu.core.schemas import TelemetryRecord, TurnPacket


def get_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB."""
    # Fast path on Linux via /proc/self/statm (page size in pages)
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            parts = f.read().strip().split()
            if len(parts) >= 2:
                rss_pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return (rss_pages * page_size) / (1024.0 * 1024.0)
    except OSError:
        pass

    # Fallback via resource module
    try:
        import resource

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(rss_kb) / 1024.0
    except Exception:
        return 0.0


def read_cpu_steal_ticks() -> tuple[int, int]:
    """
    Read (steal_ticks, total_ticks) from /proc/stat on Linux.
    Returns (0, 0) on non-Linux or if unavailable.
    """
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
        if not first_line.startswith("cpu "):
            return (0, 0)
        fields = [int(x) for x in first_line.split()[1:]]
        total = sum(fields)
        steal = fields[7] if len(fields) > 7 else 0
        return (steal, total)
    except OSError:
        return (0, 0)


def compute_steal_pct(
    before: tuple[int, int], after: tuple[int, int]
) -> float:
    """Compute steal percentage between two /proc/stat snapshots."""
    steal_delta = after[0] - before[0]
    total_delta = after[1] - before[1]
    if total_delta <= 0 or steal_delta <= 0:
        return 0.0
    return round((steal_delta / total_delta) * 100.0, 4)


class SQLiteRingBuffer:
    """
    Bounded SQLite store keeping the most recent `max_rows` telemetry records.
    Thread-safe via a lock; auto-trims oldest rows on insert.
    """

    def __init__(self, db_path: str | Path = ":memory:", max_rows: int = 10_000) -> None:
        if max_rows < 1:
            raise ValueError("max_rows must be >= 1")
        self.db_path = str(db_path)
        self.max_rows = int(max_rows)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    turn_id TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    rss_delta_mb REAL NOT NULL,
                    cpu_steal_pct REAL NOT NULL,
                    extra_json TEXT NOT NULL,
                    timestamp_unix REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_telemetry_stage_mode ON telemetry(stage, mode)"
            )

    def append(self, record: TelemetryRecord) -> None:
        payload = asdict(record)
        extra_str = json.dumps(payload.pop("extra", {}), separators=(",", ":"))
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO telemetry (
                        turn_id, phase, stage, mode, duration_ms,
                        rss_delta_mb, cpu_steal_pct, extra_json, timestamp_unix
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload["turn_id"],
                        payload["phase"],
                        payload["stage"],
                        payload["mode"],
                        payload["duration_ms"],
                        payload["rss_delta_mb"],
                        payload["cpu_steal_pct"],
                        extra_str,
                        payload["timestamp_unix"],
                    ),
                )
                # Ring-buffer trim: keep only the newest `max_rows` records
                self._conn.execute(
                    """
                    DELETE FROM telemetry
                    WHERE id NOT IN (
                        SELECT id FROM telemetry ORDER BY id DESC LIMIT ?
                    )
                    """,
                    (self.max_rows,),
                )

    def count(self) -> int:
        with self._lock:
            cur = self._conn.execute("SELECT COUNT(*) FROM telemetry")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT turn_id, phase, stage, mode, duration_ms,
                       rss_delta_mb, cpu_steal_pct, extra_json, timestamp_unix
                FROM telemetry
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            cols = [
                "turn_id",
                "phase",
                "stage",
                "mode",
                "duration_ms",
                "rss_delta_mb",
                "cpu_steal_pct",
                "extra",
                "timestamp_unix",
            ]
            out: list[dict[str, Any]] = []
            for row in cur.fetchall():
                item = dict(zip(cols, row))
                item["extra"] = json.loads(item["extra"])
                out.append(item)
            return out

    def percentile_ms(self, stage: str, mode: str | None = None, pct: float = 50.0) -> float | None:
        """Compute exact percentile (e.g. 50.0 for p50, 95.0 for p95) for a stage."""
        if not (0.0 <= pct <= 100.0):
            raise ValueError("pct must be between 0.0 and 100.0")
        with self._lock:
            if mode is not None:
                cur = self._conn.execute(
                    "SELECT duration_ms FROM telemetry WHERE stage = ? AND mode = ? ORDER BY duration_ms ASC",
                    (stage, mode),
                )
            else:
                cur = self._conn.execute(
                    "SELECT duration_ms FROM telemetry WHERE stage = ? ORDER BY duration_ms ASC",
                    (stage,),
                )
            vals = [float(r[0]) for r in cur.fetchall()]
        if not vals:
            return None
        idx = int(round((pct / 100.0) * (len(vals) - 1)))
        idx = max(0, min(len(vals) - 1, idx))
        return vals[idx]

    def stage_names(self) -> list[str]:
        """Return every distinct stage currently stored, sorted by name."""
        with self._lock:
            cur = self._conn.execute("SELECT DISTINCT stage FROM telemetry ORDER BY stage ASC")
            return [str(r[0]) for r in cur.fetchall()]

    def modes(self) -> list[str]:
        """Return every distinct mode currently stored, sorted by name."""
        with self._lock:
            cur = self._conn.execute("SELECT DISTINCT mode FROM telemetry ORDER BY mode ASC")
            return [str(r[0]) for r in cur.fetchall()]

    def stage_stats(self, stage: str, mode: str | None = None) -> dict[str, float] | None:
        """
        Full latency summary for one stage (optionally filtered by mode).
        Returns None when the stage has no samples.
        """
        with self._lock:
            if mode is not None:
                cur = self._conn.execute(
                    "SELECT duration_ms FROM telemetry WHERE stage = ? AND mode = ?",
                    (stage, mode),
                )
            else:
                cur = self._conn.execute(
                    "SELECT duration_ms FROM telemetry WHERE stage = ?",
                    (stage,),
                )
            vals = sorted(float(r[0]) for r in cur.fetchall())
        if not vals:
            return None

        n = len(vals)

        def _pct(pct: float) -> float:
            idx = int(round((pct / 100.0) * (n - 1)))
            return vals[max(0, min(n - 1, idx))]

        return {
            "count": float(n),
            "p50": _pct(50.0),
            "p95": _pct(95.0),
            "mean": sum(vals) / n,
            "min": vals[0],
            "max": vals[-1],
        }

    def marker_for_turn(self, turn_id: str, stage: str) -> float | None:
        """Return this turn's latest point-in-time marker (TTFS/total), if recorded."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT duration_ms FROM telemetry WHERE turn_id = ? AND stage = ? ORDER BY id DESC LIMIT 1",
                (turn_id, stage),
            )
            row = cur.fetchone()
        return round(float(row[0]), 4) if row is not None else None

    def max_steal_pct(self, mode: str | None = None) -> float:
        """Highest CPU steal sample recorded for a mode (0.0 when absent)."""
        with self._lock:
            if mode is not None:
                cur = self._conn.execute(
                    "SELECT MAX(cpu_steal_pct) FROM telemetry WHERE mode = ?", (mode,)
                )
            else:
                cur = self._conn.execute("SELECT MAX(cpu_steal_pct) FROM telemetry")
            row = cur.fetchone()
        return float(row[0]) if row and row[0] is not None else 0.0

    def close(self) -> None:
        with self._lock:
            self._conn.close()


@contextmanager
def stage_timer(
    packet: TurnPacket,
    stage: str,
    buffer: SQLiteRingBuffer | None = None,
    extra: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """
    Measure stage wall-clock ms, RSS delta MiB, and CPU steal %.
    Updates `packet.record_timing(...)` and optionally appends a TelemetryRecord.
    """
    meta: dict[str, Any] = dict(extra) if extra else {}
    rss_before = get_rss_mb()
    steal_before = read_cpu_steal_ticks()
    t0 = time.perf_counter()
    try:
        yield meta
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rss_after = get_rss_mb()
        steal_after = read_cpu_steal_ticks()
        steal_pct = compute_steal_pct(steal_before, steal_after)

        packet.record_timing(stage, elapsed_ms)

        if buffer is not None:
            rec = TelemetryRecord(
                turn_id=packet.turn_id,
                phase=packet.current_phase.value,
                stage=stage,
                mode=packet.plan.mode.value,
                duration_ms=round(elapsed_ms, 4),
                rss_delta_mb=round(rss_after - rss_before, 4),
                cpu_steal_pct=steal_pct,
                extra=meta,
            )
            buffer.append(rec)


def record_marker(
    packet: TurnPacket,
    stage: str,
    duration_ms: float,
    buffer: SQLiteRingBuffer | None = None,
    extra: dict[str, Any] | None = None,
    update_packet: bool = False,
) -> None:
    """
    Append a point-in-time measurement that is not a `with` block, e.g.
    time-to-first-sentence (TTFS) or total turn wall-clock.
    """
    elapsed_ms = max(0.0, float(duration_ms))
    if update_packet:
        packet.record_timing(stage, elapsed_ms)
    if buffer is None:
        return
    buffer.append(
        TelemetryRecord(
            turn_id=packet.turn_id,
            phase=packet.current_phase.value,
            stage=stage,
            mode=packet.plan.mode.value,
            duration_ms=round(elapsed_ms, 4),
            rss_delta_mb=0.0,
            cpu_steal_pct=0.0,
            extra=dict(extra) if extra else {},
        )
    )
