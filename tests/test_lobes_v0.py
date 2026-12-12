import unittest
import numpy as np

from muthu.core.schemas import (
    ConceptTensor,
    ConstraintItem,
    ExecutionMode,
    TurnPacket,
)
from muthu.lobes.lobes_v0 import LobesV0, LobesV0Config


def _concept_from_seed(seed: int) -> ConceptTensor:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(1024).astype(np.float32)
    vec /= float(np.linalg.norm(vec))
    return ConceptTensor(full=vec, normed=True)


class TestLobesV0(unittest.TestCase):
    def test_surprise_and_mode_selection(self) -> None:
        lobes = LobesV0()

        # First turn establishes baseline concept; long prompt triggers System-2
        pkt1 = TurnPacket(
            session_id="s1",
            user_text="Compare two sorting algorithms and explain their time and space complexity trade-offs",
            input_concept=_concept_from_seed(1),
        )
        lobes.appraise_turn(pkt1)
        self.assertEqual(pkt1.plan.mode, ExecutionMode.MODE_2_SYSTEM2)
        self.assertEqual(pkt1.plan.num_candidates_k, 8)
        self.assertTrue(pkt1.plan.allow_draft)

        # Identical concept + short prompt stays low surprise and routes to System-1
        pkt2 = TurnPacket(
            session_id="s1",
            user_text="Explain",
            input_concept=_concept_from_seed(1),
        )
        lobes.appraise_turn(pkt2)
        self.assertEqual(pkt2.plan.mode, ExecutionMode.MODE_1_SYSTEM1)
        self.assertEqual(pkt2.plan.num_candidates_k, 1)
        self.assertFalse(pkt2.plan.allow_draft)

        # Completely orthogonal/different concept spikes surprise
        pkt3 = TurnPacket(
            session_id="s1",
            user_text="Now switch to a completely new topic with many words to analyze deeply",
            input_concept=_concept_from_seed(999),
        )
        lobes.appraise_turn(pkt3)
        self.assertGreater(pkt3.surprise, 0.4)
        self.assertEqual(pkt3.plan.mode, ExecutionMode.MODE_2_SYSTEM2)

    def test_latency_vitals_and_pressure_bias(self) -> None:
        cfg = LobesV0Config(latency_debt_budget_ms=1000.0, latency_debt_ema_alpha=0.8)
        lobes = LobesV0(config=cfg)

        # Simulate a slow prior turn recorded by Lobe 7
        slow_pkt = TurnPacket(session_id="s_lat", user_text="Slow turn", input_concept=_concept_from_seed(10))
        slow_pkt.stage_timings_ms["total"] = 4500.0
        lobes.lobe_7_consolidation_pressure(slow_pkt)

        # Next turn should inherit elevated latency_debt (slot 16) and lower patience (slot 15)
        pkt = TurnPacket(
            session_id="s_lat",
            user_text="Give me a quick detailed breakdown of this multi-step reasoning task",
            input_concept=_concept_from_seed(20),
        )
        lobes.appraise_turn(pkt)
        self.assertGreater(pkt.vitals.latency_debt, 0.5)
        self.assertLess(pkt.vitals.patience, 0.5)
        # High latency pressure shrinks K and ODE steps relative to defaults
        self.assertLess(pkt.plan.num_candidates_k, 8)
        self.assertLess(pkt.plan.ode_steps, 6)

    def test_constraints_and_remote_worker_gating(self) -> None:
        cfg = LobesV0Config(
            remote_worker_available=True,
            remote_worker_p95_rtt_ms=120.0,
            remote_worker_max_rtt_ms=300.0,
        )
        lobes = LobesV0(config=cfg)

        pkt = TurnPacket(
            session_id="s_rem",
            user_text="Solve this constrained multi-step problem thoroughly",
            input_concept=_concept_from_seed(5),
        )
        pkt.ledger.items.append(
            ConstraintItem(
                constraint_id="c1",
                kind="hard",
                description="Must satisfy constraint",
                satisfied=False,
            )
        )

        summary = lobes.appraise_turn(pkt)
        self.assertGreater(summary["constraint_urgency"], 0.0)
        self.assertGreater(pkt.vitals.get(1), cfg.cortisol_setpoint)
        self.assertTrue(pkt.plan.use_remote_worker)

        # If RTT exceeds budget, remote worker should be disabled
        cfg.remote_worker_p95_rtt_ms = 550.0
        pkt2 = TurnPacket(
            session_id="s_rem",
            user_text="Another long multi-step question for deliberation",
            input_concept=_concept_from_seed(6),
        )
        lobes.appraise_turn(pkt2)
        self.assertFalse(pkt2.plan.use_remote_worker)


if __name__ == "__main__":
    unittest.main()
