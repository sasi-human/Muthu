from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol
import time
import numpy as np

from muthu.core.schemas import (
    CandidatePlan,
    ConceptTensor,
    DraftOutput,
    ExecutionMode,
    RevisionEvent,
    RevisionReason,
    TurnPacket,
    TurnPhase,
)
from muthu.core.governor import RuntimeGovernor
from muthu.core.quiescence import BackgroundWorkQueue
from muthu.core.telemetry import SQLiteRingBuffer, record_marker, stage_timer

StageFn = Callable[[TurnPacket], None]


class TurnHooks(Protocol):
    """Pluggable stage callbacks for each phase of the turn lifecycle."""

    def perceive(self, packet: TurnPacket) -> None: ...
    def appraise(self, packet: TurnPacket) -> None: ...
    def answer_now(self, packet: TurnPacket) -> None: ...
    def deliberate(self, packet: TurnPacket) -> None: ...
    def gate(self, packet: TurnPacket) -> None: ...
    def realize(self, packet: TurnPacket) -> None: ...
    def revise(self, packet: TurnPacket) -> None: ...
    def consolidate(self, packet: TurnPacket) -> None: ...


def _unit_concept_from_text(text: str, seed_offset: int = 0) -> ConceptTensor:
    """Deterministic unit-norm 1024-d dummy concept for skeleton testing."""
    raw_seed = sum((i + 1) * ord(ch) for i, ch in enumerate(text[:256])) + seed_offset
    rng = np.random.default_rng(abs(raw_seed) % (2**32))
    vec = rng.standard_normal(1024).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return ConceptTensor(full=vec, normed=True)


@dataclass
class MockTurnHooks:
    """
    Lightweight stub hooks representing the v3.2 turn flow with zero heavy models.
    Useful for wiring tests, P0 telemetry checks, and API contract validation.
    """

    default_mode: ExecutionMode = ExecutionMode.MODE_2_SYSTEM2
    revision_energy_gain: float = 0.15

    def perceive(self, packet: TurnPacket) -> None:
        if packet.input_concept is None:
            packet.input_concept = _unit_concept_from_text(packet.user_text or "empty")
        if packet.requested_mode is not None:
            packet.plan.mode = packet.requested_mode
        else:
            packet.plan.mode = self.default_mode

    def appraise(self, packet: TurnPacket) -> None:
        if packet.plan.mode == ExecutionMode.MODE_2_SYSTEM2:
            packet.plan.num_candidates_k = max(1, packet.plan.num_candidates_k)
            packet.plan.horizon_h = max(1, packet.plan.horizon_h)
            packet.plan.ode_steps = max(1, min(6, packet.plan.ode_steps))
        else:
            packet.plan.num_candidates_k = 1
            packet.plan.ode_steps = 1

    def answer_now(self, packet: TurnPacket) -> None:
        if packet.plan.mode == ExecutionMode.MODE_2_SYSTEM2 and packet.plan.allow_draft:
            base_energy = float(np.clip(0.35 - 0.05 * packet.vitals.patience, 0.05, 0.95))
            packet.draft = DraftOutput(
                text=f"[draft] {packet.user_text}".strip(),
                concept=packet.input_concept,
                provisional=True,
                verifier_energy=base_energy,
            )

    def deliberate(self, packet: TurnPacket) -> None:
        k = packet.plan.num_candidates_k
        draft_e = packet.draft.verifier_energy if packet.draft is not None else 0.35
        candidates: list[CandidatePlan] = []
        for idx in range(k):
            cand_vec = _unit_concept_from_text(packet.user_text or "stub", seed_offset=idx + 1)
            energy = max(0.02, (draft_e - 0.20) + 0.04 * idx)
            score = max(0.0, 0.90 - 0.05 * idx)
            candidates.append(
                CandidatePlan(
                    candidate_id=f"cand_{idx}",
                    concept=cand_vec,
                    refined_concept=cand_vec,
                    critic_score=score,
                    verifier_energy=energy,
                    violation_count=len(packet.ledger.active_violations),
                    predicted_wall_ms=120.0 + 25.0 * idx,
                    predicted_revision_prob=0.15 if idx == 0 else 0.05,
                )
            )
        packet.candidates = candidates
        best = max(candidates, key=lambda c: c.critic_score)
        packet.selected_target_concept = best.refined_concept or best.concept
        packet.verifier_energy = best.verifier_energy

    def gate(self, packet: TurnPacket) -> None:
        if packet.draft is None:
            setattr(packet, "_should_revise", False)
            return
        gain = packet.draft.verifier_energy - packet.verifier_energy
        fixes_violations = packet.ledger.violation_count == 0 and len(packet.ledger.items) > 0
        threshold = max(packet.plan.revision_delta, self.revision_energy_gain)
        should_revise = gain >= threshold or fixes_violations
        setattr(packet, "_should_revise", should_revise)

    def realize(self, packet: TurnPacket) -> None:
        target = packet.selected_target_concept or packet.input_concept or _unit_concept_from_text("realize")
        packet.final_concept = target
        packet.final_text = f"[final:{packet.plan.mode.value}] {packet.user_text}".strip()

    def revise(self, packet: TurnPacket) -> None:
        should_revise = bool(getattr(packet, "_should_revise", False))
        if packet.draft is not None and should_revise and packet.final_text is not None:
            reason = (
                RevisionReason.VIOLATION_FIXED
                if packet.ledger.violation_count == 0 and len(packet.ledger.items) > 0
                else RevisionReason.ENERGY_GAIN
            )
            packet.revision = RevisionEvent(
                turn_id=packet.turn_id,
                reason=reason,
                revised_text=packet.final_text,
                energy_before=packet.draft.verifier_energy,
                energy_after=packet.verifier_energy,
                violations_fixed=0,
            )
            packet.draft_confirmed = False
        elif packet.draft is not None:
            packet.draft_confirmed = True
            if packet.final_text is None:
                packet.final_text = packet.draft.text

    def consolidate(self, packet: TurnPacket) -> None:
        return


class CoreBus:
    """
    Executes the 7-phase turn lifecycle on a TurnPacket while recording
    per-phase and per-stage telemetry.
    """

    def __init__(
        self,
        hooks: TurnHooks | None = None,
        telemetry_buffer: SQLiteRingBuffer | None = None,
        governor: RuntimeGovernor | None = None,
        background_queue: BackgroundWorkQueue | None = None,
    ) -> None:
        self.hooks: TurnHooks = hooks if hooks is not None else MockTurnHooks()
        self.telemetry_buffer = telemetry_buffer
        self.governor = governor
        self.background_queue = background_queue if background_queue is not None else BackgroundWorkQueue()
        # Let real hooks emit fine-grained P0 stages into the same ring buffer.
        if telemetry_buffer is not None and hasattr(self.hooks, "telemetry_buffer"):
            if getattr(self.hooks, "telemetry_buffer") is None:
                setattr(self.hooks, "telemetry_buffer", telemetry_buffer)

    def defer_background_task(
        self,
        name: str,
        fn: Callable[..., None],
        *args: object,
        **kwargs: object,
    ) -> bool:
        """
        L8: defer REST work (consolidation, commit flush, malloc_trim) while the
        turn is active. Returns False when no Governor is configured or the turn
        is not active, so callers can run the work immediately instead.
        """
        if self.governor is None or not self.governor.turn_active:
            return False
        if not self.governor.defer_background_task(name):
            return False
        return self.background_queue.submit(name, fn, *args, **kwargs)

    def _run_phase(self, packet: TurnPacket, phase: TurnPhase, fn: StageFn) -> None:
        packet.current_phase = phase
        with stage_timer(packet, stage=f"phase:{phase.value.lower()}", buffer=self.telemetry_buffer):
            fn(packet)

    def run_turn(self, packet: TurnPacket) -> TurnPacket:
        if self.governor is not None:
            self.governor.begin_turn()

        try:
            # Sequential execution never queues: kept so the P0 table always has
            # the stage. L7's pipelined runner overwrites it with real waits.
            record_marker(packet, "queue_wait", 0.0, buffer=self.telemetry_buffer)

            self._run_phase(packet, TurnPhase.PERCEIVE, self.hooks.perceive)
            self._run_phase(packet, TurnPhase.APPRAISE, self.hooks.appraise)
            self._run_phase(packet, TurnPhase.ANSWER_NOW, self.hooks.answer_now)
            if packet.draft is not None:
                record_marker(
                    packet,
                    "ttfs_draft",
                    (time.perf_counter() - packet.started_at_perf) * 1000.0,
                    buffer=self.telemetry_buffer,
                )
            self._run_phase(packet, TurnPhase.DELIBERATE, self.hooks.deliberate)
            self._run_phase(packet, TurnPhase.GATE, self.hooks.gate)
            self._run_phase(packet, TurnPhase.REALIZE, self.hooks.realize)
            if packet.final_text is not None:
                record_marker(
                    packet,
                    "ttfs_final",
                    (time.perf_counter() - packet.started_at_perf) * 1000.0,
                    buffer=self.telemetry_buffer,
                )
            self._run_phase(packet, TurnPhase.REVISE, self.hooks.revise)
            self._run_phase(packet, TurnPhase.CONSOLIDATE, self.hooks.consolidate)

            record_marker(
                packet,
                "total_ms",
                (time.perf_counter() - packet.started_at_perf) * 1000.0,
                buffer=self.telemetry_buffer,
            )
        finally:
            # L8 REST phase: run maintenance only after the answer is complete,
            # and always leave TURN_ACTIVE even if a phase raised.
            if self.governor is not None:
                self.governor.end_turn_and_drain()
                with stage_timer(packet, "rest_drain", buffer=self.telemetry_buffer):
                    self.background_queue.drain()
        return packet
