from __future__ import annotations

from dataclasses import dataclass, field
import time
import re
import numpy as np

from muthu.core.core_bus import CoreBus, _unit_concept_from_text
from muthu.core.schemas import (
    CandidatePlan,
    ConceptTensor,
    DraftOutput,
    ExecutionMode,
    RevisionEvent,
    RevisionReason,
    TurnPacket,
)
from muthu.core.telemetry import SQLiteRingBuffer, stage_timer
from muthu.core.warm_ode import WarmStartedAdaptiveODE
from muthu.lobes.lobes_v0 import LobesV0
from muthu.symbolic.ledger import SymbolicLedgerEngine, build_default_ledger_engine

try:  # Optional real-model backends; absent -> placeholder paths stay live.
    from muthu.models.concept_encoder import ConceptEncoder
except ImportError:  # pragma: no cover - packaging fallback
    ConceptEncoder = None  # type: ignore[assignment, misc]


@dataclass
class LobesTurnHooks:
    """
    Connects LobesV0 and SymbolicLedgerEngine into CoreBus while keeping
    lightweight placeholder realization until real models are attached.

    Every expensive sub-stage emits a P0 telemetry row (encode, route, lobes,
    wm, trm, ode_step, decode, tts) so `p0_harness.py` can report p50/p95.
    """

    lobes: LobesV0 = field(default_factory=LobesV0)
    ledger_engine: SymbolicLedgerEngine = field(default_factory=build_default_ledger_engine)
    revision_energy_gain: float = 0.12
    telemetry_buffer: SQLiteRingBuffer | None = None
    warm_ode: WarmStartedAdaptiveODE = field(default_factory=WarmStartedAdaptiveODE)
    # Roster item 1: real SONAR bridge when provided; None keeps the
    # deterministic hash placeholder (R2 fallback rule).
    encoder: "ConceptEncoder | None" = None

    def _stage(self, packet: TurnPacket, stage: str, **extra):
        return stage_timer(
            packet,
            stage=stage,
            buffer=self.telemetry_buffer,
            extra=extra if extra else None,
        )

    @staticmethod
    def _route_hint(packet: TurnPacket) -> None:
        """Cheap deterministic stand-in for the 64-schema router (P0 stage `route`)."""
        if packet.matched_schema is not None:
            return
        text = (packet.user_text or "").lower()
        if re.search(r"\bselect\b.+\bfrom\b", text) or re.search(r"\binsert\s+into\b", text):
            packet.matched_schema = "sql_select_filter"
        elif re.search(r"\bsolve\s+for\b", text) or re.search(r"\bequation\b", text):
            packet.matched_schema = "sympy_solve_linear"

    @staticmethod
    def _ode_step(concept: ConceptTensor) -> ConceptTensor:
        """One placeholder warm-ODE step; replaced by L3/L4 sampler when attached."""
        vec = np.asarray(concept.full, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        return ConceptTensor(full=vec, normed=True)

    def perceive(self, packet: TurnPacket) -> None:
        with self._stage(packet, "encode"):
            if packet.input_concept is None:
                if self.encoder is not None:
                    packet.input_concept = self.encoder.encode(packet.user_text or "empty")
                else:
                    packet.input_concept = _unit_concept_from_text(packet.user_text or "empty")
        with self._stage(packet, "route"):
            self._route_hint(packet)
        self.ledger_engine.sync_ledger(
            packet.ledger,
            context={
                "is_draft": False,
                "wants_action": False,
                "elapsed_ms": 0.0,
                "output_text": packet.user_text,
            },
        )

    def appraise(self, packet: TurnPacket) -> None:
        with self._stage(packet, "lobes"):
            self.lobes.appraise_turn(packet)
            self.ledger_engine.sync_ledger(
                packet.ledger,
                context={
                    "is_draft": packet.plan.allow_draft,
                    "wants_action": packet.plan.mode == ExecutionMode.MODE_3_SYMBOLIC,
                    "elapsed_ms": sum(packet.stage_timings_ms.values()),
                    "output_text": packet.user_text,
                },
            )

    def answer_now(self, packet: TurnPacket) -> None:
        with self._stage(packet, "draft"):
            if packet.plan.allow_draft:
                draft_energy = float(np.clip(0.18 - 0.02 * packet.vitals.patience, 0.05, 0.95))
                packet.draft = DraftOutput(
                    text=f"[draft] {packet.user_text}".strip(),
                    concept=packet.input_concept,
                    provisional=True,
                    verifier_energy=draft_energy,
                )

    def deliberate(self, packet: TurnPacket) -> None:
        k = max(1, packet.plan.num_candidates_k)
        draft_e = packet.draft.verifier_energy if packet.draft is not None else 0.20
        candidates: list[CandidatePlan] = []
        with self._stage(packet, "wm", k=k):
            # Placeholder improvement scales with surprise so most drafts are
            # confirmed and high-surprise turns still exercise the revise path.
            improvement = 0.08 + 0.05 * float(packet.surprise)
            for idx in range(k):
                vec = _unit_concept_from_text(packet.user_text or "stub", seed_offset=idx + 1)
                energy = max(0.02, (draft_e - improvement) + 0.015 * idx)

                score = max(0.0, 0.92 - 0.04 * idx)
                candidates.append(
                    CandidatePlan(
                        candidate_id=f"cand_{idx}",
                        concept=vec,
                        refined_concept=vec,
                        critic_score=score,
                        verifier_energy=energy,
                        violation_count=packet.ledger.violation_count,
                        predicted_wall_ms=90.0 + 20.0 * idx,
                        predicted_revision_prob=0.15 if idx == 0 else 0.05,
                    )
                )

        with self._stage(packet, "trm", candidates=len(candidates)):
            packet.candidates = candidates
            best = max(candidates, key=lambda c: c.critic_score)
            packet.selected_target_concept = best.refined_concept or best.concept
            packet.verifier_energy = best.verifier_energy

    def gate(self, packet: TurnPacket) -> None:
        if packet.draft is None:
            setattr(packet, "_should_revise", False)
            return
        gain = packet.draft.verifier_energy - packet.verifier_energy
        threshold = max(packet.plan.revision_delta, self.revision_energy_gain)
        should_revise = gain >= threshold
        setattr(packet, "_should_revise", should_revise)

    def realize(self, packet: TurnPacket) -> None:
        target = packet.selected_target_concept or packet.input_concept or _unit_concept_from_text("realize")
        steps = max(1, int(packet.plan.ode_steps))
        concept = target

        if packet.plan.mode == ExecutionMode.MODE_2_SYSTEM2:
            latency_pressure = float(np.clip(packet.vitals.latency_debt + (1.0 - packet.vitals.patience), 0.0, 1.0))
            warm = self.warm_ode.run(
                target,
                surprise=packet.surprise,
                constraint_count=packet.ledger.violation_count,
                latency_pressure=latency_pressure,
                seed=abs(sum(ord(ch) for ch in packet.turn_id)) % (2**32),
            )
            concept = warm.z
            packet.plan.ode_steps = warm.steps
            packet.fallback_used = "warm_start" if warm.early_stopped else None
        else:
            for step_idx in range(steps):
                with self._stage(packet, "ode_step", step=step_idx, steps=steps):
                    concept = self._ode_step(concept)

        with self._stage(packet, "decode"):
            packet.final_concept = concept
            packet.final_text = f"[{packet.plan.mode.value} | steps={packet.plan.ode_steps}] {packet.user_text}".strip()

        if packet.plan.mode == ExecutionMode.MODE_4_MULTIMODAL:
            with self._stage(packet, "tts"):
                _ = packet.final_text

        self.ledger_engine.sync_ledger(
            packet.ledger,
            context={
                "is_draft": False,
                "wants_action": packet.plan.mode == ExecutionMode.MODE_3_SYMBOLIC,
                "elapsed_ms": sum(packet.stage_timings_ms.values()),
                "output_text": packet.final_text,
            },
        )


    def revise(self, packet: TurnPacket) -> None:
        should_revise = bool(getattr(packet, "_should_revise", False))
        if packet.draft is not None and should_revise and packet.final_text is not None:
            packet.revision = RevisionEvent(
                turn_id=packet.turn_id,
                reason=RevisionReason.ENERGY_GAIN,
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
        self.lobes.lobe_7_consolidation_pressure(packet)


def run_smoke_batch(turns: int = 6) -> SQLiteRingBuffer:
    buf = SQLiteRingBuffer(db_path=":memory:", max_rows=5_000)
    hooks = LobesTurnHooks()
    bus = CoreBus(hooks=hooks, telemetry_buffer=buf)

    prompts = [
        "Hi",
        "Analyze how energy homeostasis and constraint ledgers interact across multi-step reasoning turns",
        "Quick summary of cache hit rules",
        None,
    ]
    prompts[-1] = "Solve constraint satisfaction under strict latency budget and verify candidate revisions"

    for i in range(turns):
        pkt = TurnPacket(session_id="smoke_session", user_text=prompts[i % len(prompts)])
        t0 = time.perf_counter()
        bus.run_turn(pkt)
        total_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"Turn {i+1}: mode={pkt.plan.mode.value:8s} K={pkt.plan.num_candidates_k} "
            f"steps={pkt.plan.ode_steps} patience={pkt.vitals.patience:.2f} "
            f"debt={pkt.vitals.latency_debt:.2f} total={total_ms:.2f}ms"
        )

    print("\nStage p50 / p95 (ms):")
    for stage in (
        "phase:perceive",
        "phase:appraise",
        "phase:answer_now",
        "phase:deliberate",
        "phase:gate",
        "phase:realize",
        "phase:revise",
        "phase:consolidate",
    ):
        p50 = buf.percentile_ms(stage, pct=50.0)
        p95 = buf.percentile_ms(stage, pct=95.0)
        print(f"  {stage:20s} p50={p50:.3f}  p95={p95:.3f}")

    return buf


if __name__ == "__main__":
    buffer = run_smoke_batch(turns=8)
    buffer.close()
