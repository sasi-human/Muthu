from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any

from muthu.core.core_bus import CoreBus, _unit_concept_from_text
from muthu.core.governor import RuntimeGovernor
from muthu.core.schemas import (
    ConstraintLedger,
    ExecutionMode,
    RevisionReason,
    TurnPacket,
)
from muthu.core.telemetry import SQLiteRingBuffer, record_marker, stage_timer
from muthu.lobes.lobes_v0 import LobesV0, _cosine_surprise
from muthu.memory.reflex_cache import (
    ReflexConceptCache,
    TemplatedRealizer,
    compute_constraint_signature,
)
from muthu.runtime_v0 import LobesTurnHooks
from muthu.symbolic.ledger import SymbolicLedgerEngine, build_default_ledger_engine

try:  # Optional real-model backends; absent -> placeholder paths stay live.
    from muthu.models.concept_encoder import ConceptEncoder
except ImportError:  # pragma: no cover - packaging fallback
    ConceptEncoder = None  # type: ignore[assignment, misc]


@dataclass
class ChatRequest:
    """Payload contract for /v1/chat."""

    user_text: str
    session_id: str = "default_session"
    refine: bool = True
    mode: str | None = None  # e.g., "reflex", "system1", "system2", "symbolic"
    max_words: int | None = None
    budget_ms: float = 4000.0


@dataclass
class ChatResponse:
    """Structured response including HTTP status, SSE event frames, and final payload."""

    status_code: int
    turn_id: str | None
    mode_used: str
    final_text: str | None
    events: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_sse_frames(self) -> list[str]:
        frames: list[str] = []
        for ev in self.events:
            event_name = str(ev.get("event", "message"))
            data_str = json.dumps(ev.get("data", {}), separators=(",", ":"), default=str)
            frames.append(f"event: {event_name}\ndata: {data_str}\n\n")
        return frames


class MuthuApiService:
    """
    Framework-free API/SSE & vitals service layer for muthu v0.
    Can be wrapped directly by FastAPI, Starlette, or standard HTTP handlers.
    """

    def __init__(
        self,
        bus: CoreBus | None = None,
        hooks: LobesTurnHooks | None = None,
        reflex_cache: ReflexConceptCache | None = None,
        realizer: TemplatedRealizer | None = None,
        telemetry_buffer: SQLiteRingBuffer | None = None,
        worker_rtt_ms: float | None = None,
        governor: RuntimeGovernor | None = None,
        encoder: "ConceptEncoder | None" = None,
    ) -> None:
        self.telemetry = telemetry_buffer if telemetry_buffer is not None else SQLiteRingBuffer(db_path=":memory:")
        self.reflex_cache = reflex_cache if reflex_cache is not None else ReflexConceptCache(db_path=":memory:")
        self.realizer = realizer if realizer is not None else TemplatedRealizer()
        self.hooks = hooks if hooks is not None else LobesTurnHooks(
            lobes=LobesV0(),
            ledger_engine=build_default_ledger_engine(),
            encoder=encoder,
        )
        self.encoder = encoder
        self.governor = governor if governor is not None else (bus.governor if bus is not None else RuntimeGovernor())
        self.bus = bus if bus is not None else CoreBus(
            hooks=self.hooks,
            telemetry_buffer=self.telemetry,
            governor=self.governor,
        )
        self._worker_rtt_ms = worker_rtt_ms

        self._total_turns: int = 0
        self._revision_turns: int = 0
        self._revision_wins: int = 0
        self._deliberate_turns: int = 0
        self._latest_patience: float = self.hooks.lobes.config.patience_default
        self._latest_latency_debt: float = 0.0
        self._latest_cortisol: float = self.hooks.lobes.config.cortisol_setpoint

    def _parse_requested_mode(self, raw_mode: str | None) -> ExecutionMode | None:
        if raw_mode is None:
            return None
        key = raw_mode.strip().lower()
        mapping = {
            "system1": ExecutionMode.MODE_1_SYSTEM1,
            "system_1": ExecutionMode.MODE_1_SYSTEM1,
            "system2": ExecutionMode.MODE_2_SYSTEM2,
            "system_2": ExecutionMode.MODE_2_SYSTEM2,
            "symbolic": ExecutionMode.MODE_3_SYMBOLIC,
            "multimodal": ExecutionMode.MODE_4_MULTIMODAL,
        }
        return mapping.get(key)

    def handle_chat(self, req: ChatRequest) -> ChatResponse:
        raw_mode = (req.mode or "").strip().lower()

        # Mode 0 reflex cache lookup: cache-only, 204 No Content on miss
        if raw_mode == "reflex":
            probe = TurnPacket(
                session_id=req.session_id,
                user_text=req.user_text,
                refine=False,
            )
            probe.plan.mode = ExecutionMode.MODE_0_REFLEX
            record_marker(probe, "queue_wait", 0.0, buffer=self.telemetry)
            with stage_timer(probe, "encode", buffer=self.telemetry):
                if self.encoder is not None:
                    probe.input_concept = self.encoder.encode(req.user_text or "empty")
                else:
                    probe.input_concept = _unit_concept_from_text(req.user_text or "empty")
            # Cache-only probe: no default-rule sync (those are engine-internal, not user
            # constraints, and would make the ledger non-empty), and surprise is computed
            # read-only so a probe never mutates the session's last-concept state.
            prev = self.hooks.lobes._last_concept_by_session.get(req.session_id)
            probe.surprise = 0.0 if prev is None else _cosine_surprise(prev, probe.input_concept)
            with stage_timer(probe, "cache_lookup", buffer=self.telemetry):
                entry, sim = self.reflex_cache.lookup(probe, cortisol=self._latest_cortisol)

            if entry is None:
                record_marker(
                    probe,
                    "total_ms",
                    (time.perf_counter() - probe.started_at_perf) * 1000.0,
                    buffer=self.telemetry,
                )
                return ChatResponse(
                    status_code=204,
                    turn_id=probe.turn_id,
                    mode_used="reflex",
                    final_text=None,
                    events=[],
                    metadata={"cache_miss": True, "best_similarity": sim},
                )

            record_marker(
                probe,
                "ttfs_final",
                (time.perf_counter() - probe.started_at_perf) * 1000.0,
                buffer=self.telemetry,
            )
            record_marker(
                probe,
                "total_ms",
                (time.perf_counter() - probe.started_at_perf) * 1000.0,
                buffer=self.telemetry,
            )

            self._total_turns += 1
            self._latest_patience = probe.vitals.patience
            self._latest_latency_debt = probe.vitals.latency_debt
            events = [
                {
                    "event": "final",
                    "data": {
                        "turn_id": probe.turn_id,
                        "text": entry.output_text,
                        "provisional": False,
                        "mode": "reflex",
                        "cache_hit": True,
                        "similarity": sim,
                    },
                }
            ]
            return ChatResponse(
                status_code=200,
                turn_id=probe.turn_id,
                mode_used="reflex",
                final_text=entry.output_text,
                events=events,
                metadata={"cache_hit": True, "similarity": sim},
            )

        requested_mode = self._parse_requested_mode(req.mode)
        pkt = TurnPacket(
            session_id=req.session_id,
            user_text=req.user_text,
            refine=bool(req.refine),
            requested_mode=requested_mode,
        )
        if requested_mode is not None:
            # Tag PERCEIVE-stage telemetry with the requested mode; Lobe 4 may
            # refine it during APPRAISE.
            pkt.plan.mode = requested_mode

        if req.max_words is not None:
            pkt.ledger.items.append(
                self.hooks.ledger_engine._rules["hard_max_words"].__class__(
                    rule_id="req_max_words",
                    kind="hard",
                    description=f"Output must be <= {req.max_words} words",
                    predicate=lambda ctx, mw=req.max_words: len(str(ctx.get("output_text", "")).split()) <= mw,
                ).__dict__
                and __import__("muthu.core.schemas", fromlist=["ConstraintItem"]).ConstraintItem(
                    constraint_id="req_max_words",
                    kind="hard",
                    description=f"Output must be <= {req.max_words} words",
                    satisfied=len(req.user_text.split()) <= req.max_words,
                    payload={"max_words": req.max_words},
                )
            )

        t0 = time.perf_counter()
        self.bus.run_turn(pkt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self._total_turns += 1
        self._latest_patience = pkt.vitals.patience
        self._latest_latency_debt = pkt.vitals.latency_debt
        self._latest_cortisol = pkt.vitals.get(1)

        events: list[dict[str, Any]] = []

        # Emit provisional draft event only when refine=True and a draft was produced
        if req.refine and pkt.draft is not None:
            events.append(
                {
                    "event": "draft",
                    "data": {
                        "turn_id": pkt.turn_id,
                        "text": pkt.draft.text,
                        "provisional": True,
                        "verifier_energy": pkt.draft.verifier_energy,
                    },
                }
            )

        # Revision vs draft confirmation handling
        if pkt.revision is not None:
            self._revision_turns += 1
            self._revision_wins += 1
            reason_val = (
                pkt.revision.reason.value
                if isinstance(pkt.revision.reason, RevisionReason)
                else str(pkt.revision.reason)
            )
            events.append(
                {
                    "event": "revision",
                    "data": {
                        "turn_id": pkt.turn_id,
                        "reason": reason_val,
                        "text": pkt.revision.revised_text,
                        "provisional": False,
                        "energy_before": pkt.revision.energy_before,
                        "energy_after": pkt.revision.energy_after,
                    },
                }
            )
        elif req.refine and pkt.draft is not None and pkt.draft_confirmed:
            events.append(
                {
                    "event": "draft_confirmed",
                    "data": {
                        "turn_id": pkt.turn_id,
                        "text": pkt.final_text or pkt.draft.text,
                        "provisional": False,
                    },
                }
            )

        if pkt.plan.mode == ExecutionMode.MODE_2_SYSTEM2:
            self._deliberate_turns += 1

        ttfs_draft_ms = self.telemetry.marker_for_turn(pkt.turn_id, "ttfs_draft")
        ttfs_final_ms = self.telemetry.marker_for_turn(pkt.turn_id, "ttfs_final")

        final_text = pkt.final_text or ""
        events.append(
            {
                "event": "final",
                "data": {
                    "turn_id": pkt.turn_id,
                    "text": final_text,
                    "provisional": False,
                    "mode": pkt.plan.mode.value,
                    "violations": pkt.ledger.violation_count,
                    "ttfs_draft_ms": ttfs_draft_ms,
                    "ttfs_final_ms": ttfs_final_ms,
                },
            }
        )

        # Store verified episode in L1 cache when eligible
        # Only user-imposed constraints count toward reflex eligibility/signature; the
        # engine's built-in default rules are present on every turn.
        engine_ids = set(self.hooks.ledger_engine._rules.keys())
        user_ledger = ConstraintLedger(
            items=[i for i in pkt.ledger.items if i.constraint_id not in engine_ids]
        )
        if (
            user_ledger.is_empty
            and pkt.final_concept is not None
            and self.reflex_cache.is_eligible_to_store(
                pkt,
                verifier_energy=pkt.verifier_energy,
                cortisol=self._latest_cortisol,
            )
        ):
            sig = compute_constraint_signature(user_ledger)
            self.reflex_cache.put_verified_episode(
                entry_id=pkt.turn_id,
                input_concept=pkt.input_concept,
                output_concept=pkt.final_concept,
                output_text=final_text,
                constraint_signature=sig,
                dopamine=pkt.vitals.get(2),
                cortisol=self._latest_cortisol,
                verifier_energy=pkt.verifier_energy,
            )

        return ChatResponse(
            status_code=200,
            turn_id=pkt.turn_id,
            mode_used=pkt.plan.mode.value,
            final_text=final_text,
            events=events,
            metadata={
                "elapsed_ms": round(elapsed_ms, 3),
                "violations": pkt.ledger.violation_count,
                "patience": round(self._latest_patience, 4),
                "latency_debt": round(self._latest_latency_debt, 4),
                "ttfs_draft_ms": ttfs_draft_ms,
                "ttfs_final_ms": ttfs_final_ms,
            },
        )

    def get_vitals(self) -> dict[str, Any]:
        """Snapshot contract for /v1/vitals."""
        revision_rate = (
            round(self._revision_turns / self._total_turns, 4)
            if self._total_turns > 0
            else 0.0
        )
        revision_win_rate = (
            round(self._revision_wins / self._revision_turns, 4)
            if self._revision_turns > 0
            else 0.0
        )
        return {
            "patience": round(self._latest_patience, 4),
            "latency_debt": round(self._latest_latency_debt, 4),
            "cache_hit_rate": self.reflex_cache.hit_rate,
            "cache_entries": self.reflex_cache.count(),
            "cache_generation": self.reflex_cache.model_generation,
            "revision_rate": revision_rate,
            "revision_win_rate": revision_win_rate,
            "deliberate_turns": self._deliberate_turns,
            "revision_turns": self._revision_turns,
            "total_turns": self._total_turns,
            "worker_rtt_ms": self._worker_rtt_ms,
        }

    def close(self) -> None:
        self.reflex_cache.close()
        self.telemetry.close()
