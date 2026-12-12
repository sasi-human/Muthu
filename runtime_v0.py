from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np

from muthu.core.core_bus import CoreBus, _unit_concept_from_text
from muthu.core.schemas import (
    CandidatePlan,
    DraftOutput,
    ExecutionMode,
    RevisionEvent,
    RevisionReason,
    TurnPacket,
)
from muthu.core.telemetry import SQLiteRingBuffer
from muthu.lobes.lobes_v0 import LobesV0
from muthu.symbolic.ledger import SymbolicLedgerEngine, build_default_ledger_engine


@dataclass
class LobesTurnHooks:
    """
    Connects LobesV0 and SymbolicLedgerEngine into CoreBus while keeping
    lightweight placeholder realization until real models are attached.
    """

    lobes: LobesV0 = field(default_factory=LobesV0)
    ledger_engine: SymbolicLedgerEngine = field(default_factory=build_default_ledger_engine)
    revision_energy_gain: float = 0.12

    def perceive(self, packet: TurnPacket) -> None:
        if packet.input_concept is None:
            packet.input_concept = _unit_concept_from_text(packet.user_text or "empty")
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
        if packet.plan.allow_draft:
            draft_energy = float(np.clip(0.38 - 0.08 * packet.vitals.patience, 0.05, 0.95))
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
        for idx in range(k):
            vec = _unit_concept_from_text(packet.user_text or "stub", seed_offset=idx + 1)
            energy = max(0.02, (draft_e - 0.22) + 0.015 * idx)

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
        packet.final_concept = target
        packet.final_text = f"[{packet.plan.mode.value} | steps={packet.plan.ode_steps}] {packet.user_text}".strip()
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
