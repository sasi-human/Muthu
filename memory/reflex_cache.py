from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
import numpy as np

from muthu.core.schemas import ConceptTensor, ConstraintLedger, TurnPacket


def compute_constraint_signature(ledger: ConstraintLedger) -> str:
    """
    Canonical signature over active constraints in the ledger.
    An empty ledger yields a deterministic empty-ledger signature.
    """
    if ledger.is_empty:
        return "empty_ledger"
    canonical = sorted(
        (
            item.constraint_id,
            item.kind,
            item.description,
            bool(item.satisfied),
            json.dumps(item.payload, sort_keys=True, default=str),
        )
        for item in ledger.items
    )
    raw = json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return -1.0
    return max(-1.0, min(1.0, float(np.dot(va, vb) / denom)))


@dataclass
class ReflexCacheEntry:
    """Stored verified concept-to-output record for L1 Mode 0 reflex lookup."""

    entry_id: str
    input_key_256: np.ndarray
    input_concept_1024: ConceptTensor
    output_concept_1024: ConceptTensor
    output_text: str
    constraint_signature: str
    dopamine: float
    cortisol: float
    verifier_energy: float
    model_generation: int = 0
    created_at_unix: float = field(default_factory=time.time)
    ttl_seconds: float = 3600.0
    hit_count: int = 0

    def is_expired(self, now_unix: float | None = None) -> bool:
        now = time.time() if now_unix is None else now_unix
        return (now - self.created_at_unix) > self.ttl_seconds


@dataclass
class ReflexCacheConfig:
    cosine_threshold: float = 0.95
    max_verifier_energy: float = 0.15
    max_cortisol: float = 0.45
    max_surprise_for_lookup: float = 0.35
    default_ttl_seconds: float = 3600.0
    max_entries: int = 32_768


class ReflexConceptCache:
    """
    L1 Mode 0 Semantic Concept Cache backed by SQLite + NumPy cosine search.
    Guards against stale/poisoned hits via constraint signatures, somatic tags,
    verifier energy thresholds, TTLs, and rollback/generation epochs.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config: ReflexCacheConfig | None = None,
    ) -> None:
        self.config = config if config is not None else ReflexCacheConfig()
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._model_generation: int = 0
        self._lookups: int = 0
        self._hits: int = 0
        self._wrong_reuse: int = 0
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reflex_entries (
                    entry_id TEXT PRIMARY KEY,
                    key_256_blob BLOB NOT NULL,
                    in_1024_blob BLOB NOT NULL,
                    out_1024_blob BLOB NOT NULL,
                    output_text TEXT NOT NULL,
                    constraint_signature TEXT NOT NULL,
                    dopamine REAL NOT NULL,
                    cortisol REAL NOT NULL,
                    verifier_energy REAL NOT NULL,
                    model_generation INTEGER NOT NULL,
                    created_at_unix REAL NOT NULL,
                    ttl_seconds REAL NOT NULL,
                    hit_count INTEGER NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_reflex_sig_gen ON reflex_entries(constraint_signature, model_generation)"
            )

    @property
    def hit_rate(self) -> float:
        with self._lock:
            if self._lookups == 0:
                return 0.0
            return round(self._hits / self._lookups, 4)

    @property
    def model_generation(self) -> int:
        with self._lock:
            return self._model_generation

    @property
    def wrong_reuse_count(self) -> int:
        """P4 metric 11a: hits served under a mismatching constraint signature."""
        with self._lock:
            return self._wrong_reuse

    @property
    def wrong_reuse_rate(self) -> float:
        """P4 gate: must be 0.0 on the constraint-bearing replay subset."""
        with self._lock:
            if self._hits == 0:
                return 0.0
            return round(self._wrong_reuse / self._hits, 4)

    def bump_generation_and_invalidate(self) -> int:
        """
        Invalidate all prior entries on b_self rollback or Regression Gate rollback
        by advancing the active model_generation epoch and purging older entries.
        """
        with self._lock:
            self._model_generation += 1
            gen = self._model_generation
            with self._conn:
                self._conn.execute("DELETE FROM reflex_entries WHERE model_generation < ?", (gen,))
            return gen

    def purge_expired(self, now_unix: float | None = None) -> int:
        now = time.time() if now_unix is None else now_unix
        with self._lock:
            with self._conn:
                cur = self._conn.execute(
                    "DELETE FROM reflex_entries WHERE (? - created_at_unix) > ttl_seconds",
                    (now,),
                )
                return int(cur.rowcount or 0)

    def count(self) -> int:
        with self._lock:
            cur = self._conn.execute("SELECT COUNT(*) FROM reflex_entries")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def is_eligible_to_store(
        self,
        packet: TurnPacket,
        verifier_energy: float,
        cortisol: float,
    ) -> bool:
        cfg = self.config
        if packet.ledger.violation_count > 0:
            return False
        if verifier_energy > cfg.max_verifier_energy:
            return False
        if cortisol > cfg.max_cortisol:
            return False
        return packet.input_concept is not None and packet.final_concept is not None

    def put_verified_episode(
        self,
        entry_id: str,
        input_concept: ConceptTensor,
        output_concept: ConceptTensor,
        output_text: str,
        constraint_signature: str,
        dopamine: float,
        cortisol: float,
        verifier_energy: float,
        ttl_seconds: float | None = None,
    ) -> None:
        cfg = self.config
        ttl = cfg.default_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        key_256 = np.asarray(input_concept.matryoshka_256, dtype=np.float32).tobytes()
        in_1024 = np.asarray(input_concept.full, dtype=np.float32).tobytes()
        out_1024 = np.asarray(output_concept.full, dtype=np.float32).tobytes()
        now = time.time()

        with self._lock:
            gen = self._model_generation
            with self._conn:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO reflex_entries (
                        entry_id, key_256_blob, in_1024_blob, out_1024_blob,
                        output_text, constraint_signature, dopamine, cortisol,
                        verifier_energy, model_generation, created_at_unix,
                        ttl_seconds, hit_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        entry_id,
                        key_256,
                        in_1024,
                        out_1024,
                        output_text,
                        constraint_signature,
                        float(dopamine),
                        float(cortisol),
                        float(verifier_energy),
                        gen,
                        now,
                        ttl,
                    ),
                )
                # Evict oldest entries if over max_entries cap
                self._conn.execute(
                    """
                    DELETE FROM reflex_entries
                    WHERE entry_id NOT IN (
                        SELECT entry_id FROM reflex_entries
                        ORDER BY created_at_unix DESC LIMIT ?
                    )
                    """,
                    (cfg.max_entries,),
                )

    def lookup(
        self,
        packet: TurnPacket,
        cortisol: float | None = None,
        cosine_threshold: float | None = None,
    ) -> tuple[ReflexCacheEntry | None, float]:
        """
        Look up a matching verified reflex entry for `packet`.
        Returns (matched_entry_or_None, best_similarity).
        Never serves when ConstraintLedger is non-empty or surprise is high.
        """
        cfg = self.config
        thresh = cfg.cosine_threshold if cosine_threshold is None else float(cosine_threshold)
        cur_cortisol = packet.vitals.get(1) if cortisol is None else float(cortisol)

        with self._lock:
            self._lookups += 1
            gen = self._model_generation

        # Hard safety guards from L1 blueprint
        if packet.input_concept is None:
            return (None, -1.0)
        if not packet.ledger.is_empty:
            return (None, -1.0)
        if packet.surprise > cfg.max_surprise_for_lookup:
            return (None, -1.0)
        if cur_cortisol > cfg.max_cortisol:
            return (None, -1.0)

        sig = compute_constraint_signature(packet.ledger)
        query_256 = np.asarray(packet.input_concept.matryoshka_256, dtype=np.float32)
        now = time.time()

        with self._lock:
            cur = self._conn.execute(
                """
                SELECT entry_id, key_256_blob, in_1024_blob, out_1024_blob,
                       output_text, constraint_signature, dopamine, cortisol,
                       verifier_energy, model_generation, created_at_unix,
                       ttl_seconds, hit_count
                FROM reflex_entries
                WHERE constraint_signature = ? AND model_generation = ?
                """,
                (sig, gen),
            )
            rows = cur.fetchall()

        best_entry: ReflexCacheEntry | None = None
        best_sim: float = -1.0
        expired_ids: list[str] = []

        for row in rows:
            (
                entry_id,
                key_256_blob,
                in_1024_blob,
                out_1024_blob,
                output_text,
                constraint_signature,
                dopamine,
                entry_cortisol,
                verifier_energy,
                model_generation,
                created_at_unix,
                ttl_seconds,
                hit_count,
            ) = row

            if (now - float(created_at_unix)) > float(ttl_seconds):
                expired_ids.append(str(entry_id))
                continue

            if float(verifier_energy) > cfg.max_verifier_energy:
                continue
            if float(entry_cortisol) > cfg.max_cortisol:
                continue

            key_arr = np.frombuffer(key_256_blob, dtype=np.float32).copy()
            sim = _cosine_similarity(query_256, key_arr)
            if sim > best_sim:
                best_sim = sim
                if sim >= thresh:
                    in_arr = np.frombuffer(in_1024_blob, dtype=np.float32).copy()
                    out_arr = np.frombuffer(out_1024_blob, dtype=np.float32).copy()
                    best_entry = ReflexCacheEntry(
                        entry_id=str(entry_id),
                        input_key_256=key_arr,
                        input_concept_1024=ConceptTensor(full=in_arr),
                        output_concept_1024=ConceptTensor(full=out_arr),
                        output_text=str(output_text),
                        constraint_signature=str(constraint_signature),
                        dopamine=float(dopamine),
                        cortisol=float(entry_cortisol),
                        verifier_energy=float(verifier_energy),
                        model_generation=int(model_generation),
                        created_at_unix=float(created_at_unix),
                        ttl_seconds=float(ttl_seconds),
                        hit_count=int(hit_count) + 1,
                    )

        if expired_ids:
            with self._lock:
                with self._conn:
                    placeholders = ",".join("?" for _ in expired_ids)
                    self._conn.execute(
                        f"DELETE FROM reflex_entries WHERE entry_id IN ({placeholders})",
                        expired_ids,
                    )

        if best_entry is not None:
            # P4 gate guard: never serve an entry stored under a different
            # constraint signature. This should be unreachable (the SQL filter
            # matches on signature); it exists so wrong-reuse is counted and
            # rejected rather than silently served.
            if best_entry.constraint_signature != sig:
                with self._lock:
                    self._wrong_reuse += 1
                return (None, round(best_sim, 6))
            with self._lock:
                self._hits += 1
                with self._conn:
                    self._conn.execute(
                        "UPDATE reflex_entries SET hit_count = hit_count + 1 WHERE entry_id = ?",
                        (best_entry.entry_id,),
                    )

        return (best_entry, round(best_sim, 6))

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class TemplatedRealizer:
    """
    L11 deterministic realizer for rule-shaped replies (status reports, ledger
    confirmations, errors, and vital snapshots) without free-text generation.
    """

    def __init__(self) -> None:
        self._templates: dict[str, str] = {
            "ledger_confirmed": "Constraints verified ({satisfied_count}/{total_count} satisfied; 0 active violations).",
            "ledger_violation": "Constraint check flagged {violation_count} active violation(s): {violation_ids}.",
            "vitals_status": "Vitals snapshot — patience={patience:.2f}, latency_debt={latency_debt:.2f}, cortisol={cortisol:.2f}.",
            "cache_invalidated": "Reflex cache rolled forward to generation {generation}; prior entries cleared.",
            "error_generic": "Request could not be completed ({error_code}): {detail}",
        }

    def register_template(self, template_id: str, pattern: str) -> None:
        self._templates[template_id] = pattern

    def supported_types(self) -> list[str]:
        return sorted(self._templates.keys())

    def render(self, template_id: str, slots: dict[str, Any] | None = None) -> str:
        if template_id not in self._templates:
            raise KeyError(f"Unknown template_id: {template_id}")
        ctx = dict(slots) if slots else {}
        return self._templates[template_id].format(**ctx)
