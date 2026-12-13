from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from muthu.core.core_bus import CoreBus, _unit_concept_from_text
from muthu.core.governor import RuntimeGovernor
from muthu.core.pipeline import TwoStagePipeline, PipelineStats
from muthu.core.schemas import (
    ConstraintLedger,
    ExecutionMode,
    RevisionReason,
    TurnPacket,
    TurnPhase,
)
from muthu.core.telemetry import SQLiteRingBuffer, stage_timer
from muthu.lobes.lobes_v0 import LobesV0, _cosine_surprise
from muthu.symbolic.ledger import SymbolicLedgerEngine, build_default_ledger_engine

try:  # Optional real-model backends; absent -> placeholder paths stay live.
    from muthu.models.concept_encoder import ConceptEncoder
except ImportError:  # pragma: no cover - packaging fallback
    ConceptEncoder = None  # type: ignore[assignment, misc]


@dataclass
class LobesTurnHooksV1:
    """P1-P2 hooks with L7 pipeline integration."""

    lobes: LobesV0 = field(default_factory=LobesV0)
    ledger_engine: SymbolicLedgerEngine = field(default_factory=build_default_ledger_engine)
    telemetry_buffer: SQLiteRingBuffer | None = None
    warm_ode: Any = field(default_factory=lambda: None)  # Will be set later
    pipeline: TwoStagePipeline | None = field(default_factory=lambda: None)
    governor: RuntimeGovernor | None = field(default_factory=lambda: None)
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

    def perceive(self, packet: TurnPacket) -> None:
        with self._stage(packet, "encode"):
            if packet.input_concept is None:
                if self.encoder is not None:
                    packet.input_concept = self.encoder.encode(packet.user_text or "empty")
                else:
                    packet.input_concept = _unit_concept_from_text(packet.user_text or "empty")
        with self._stage(packet, "route"):
            self._route_hint(packet)

    def appraise(self, packet: TurnPacket) -> None:
        with self._stage(packet, "lobes"):
            self.lobes.appraise_turn(packet)
            packet.ledger = packet.ledger
        with self._stage(packet, "wm"):
            if packet.input_concept is not None:
                packet.working_memory = packet.input_concept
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
                from muthu.core.schemas import DraftOutput
                draft_energy = float(np.clip(0.18 - 0.02 * packet.vitals.patience, 0.05, 0.95))
                packet.draft = DraftOutput(
                    text=f"[draft] {packet.user_text}".strip(),
                    concept=packet.input_concept,
                    provisional=True,
                    verifier_energy=draft_energy,
                )

    def deliberate(self, packet: TurnPacket) -> None:
        with self._stage(packet, "trm"):
            k = max(1, packet.plan.num_candidates_k)
            candidates = [packet.input_concept] * k
            if candidates:
                packet.selected_target_concept = candidates[0]
        if packet.draft is not None:
            packet.draft_confirmed = True
            if packet.final_text is None:
                packet.final_text = packet.draft.text

    def gate(self, packet: TurnPacket) -> None:
        if packet.draft is None:
            setattr(packet, "_should_revise", False)
            return
        gain = packet.draft.verifier_energy - packet.verifier_energy
        threshold = max(packet.plan.revision_delta, 0.12)
        should_revise = gain >= threshold
        setattr(packet, "_should_revise", should_revise)

    def realize(self, packet: TurnPacket) -> None:
        target = packet.selected_target_concept or packet.input_concept or _unit_concept_from_text("realize")
        steps = max(1, int(packet.plan.ode_steps))
        concept = target

        if packet.plan.mode == ExecutionMode.MODE_2_SYSTEM2:
            latency_pressure = float(np.clip(packet.vitals.latency_debt + (1.0 - packet.vitals.patience), 0.0, 1.0))
            if self.warm_ode is not None:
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
        else:
            for step_idx in range(steps):
                with self._stage(packet, "ode_step", step=step_idx, steps=steps):
                    concept = self._ode_step(concept)

        # Use L7 pipeline for decode stage if available
        if self.pipeline is not None and self.governor is not None:
            try:
                # Define generate and decode functions for the pipeline
                def generate_concept(_) -> Any:
                    return concept
                
                def decode_to_text(concept: Any) -> str:
                    return f"[{packet.plan.mode.value} | steps={packet.plan.ode_steps}] {packet.user_text}".strip()
                
                # Run through pipeline
                results, stats = self.pipeline.run(
                    [concept],  # Single item pipeline
                    generate_concept,
                    decode_to_text,
                    governor=self.governor,
                    steal_pct=self.governor.get_current_steal_pct(),
                )
                
                packet.final_concept = concept
                packet.final_text = results[0]
                
                # Record pipeline stats
                if hasattr(packet, 'pipeline_stats'):
                    packet.pipeline_stats = stats.to_dict()
                    
            except Exception:
                # Fallback to direct decode if pipeline fails
                with self._stage(packet, "decode"):
                    packet.final_concept = concept
                    packet.final_text = f"[{packet.plan.mode.value} | steps={packet.plan.ode_steps}] {packet.user_text}".strip()
        else:
            with self._stage(packet, "decode"):
                packet.final_concept = concept
                packet.final_text = f"[{packet.plan.mode.value} | steps={packet.plan.ode_steps}] {packet.user_text}".strip()

        if packet.plan.mode == ExecutionMode.MODE_4_MULTIMODAL:
            with self._stage(packet, "tts"):
                # Placeholder TTS stage; real audio rendering replaces this body.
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
        if getattr(packet, "_should_revise", False):
            with self._stage(packet, "ode_step", step=0, steps=1):
                packet.draft = self.lobes.revise(
                    packet.draft,
                    packet.ledger,
                    reason=RevisionReason.ENERGY,
                )
            packet.draft_confirmed = True
            packet.final_text = packet.draft.text

    def consolidate(self, packet: TurnPacket) -> None:
        self.lobes.lobe_7_consolidation_pressure(packet)

    def _ode_step(self, concept: Any) -> Any:
        """Placeholder ODE step - replace with real model when attached."""
        return concept


def run_smoke_batch(turns: int = 6) -> SQLiteRingBuffer:
    buf = SQLiteRingBuffer(db_path=":memory:", max_rows=5_000)
    hooks = LobesTurnHooksV1()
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
            f"Turn {i}: mode={pkt.plan.mode.value}, "
            f"draft={'yes' if pkt.draft else 'no'}, "
            f"final='{pkt.final_text}', "
            f"total={total_ms:.1f}ms"
        )

    return buf


if __name__ == "__main__":
    run_smoke_batch(turns=3)