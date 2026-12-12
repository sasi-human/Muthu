import unittest
import numpy as np

from muthu.core.schemas import (
    CandidatePlan,
    ConceptTensor,
    ConstraintItem,
    ConstraintLedger,
    DeliberationPlan,
    DraftOutput,
    ExecutionMode,
    RevisionEvent,
    RevisionReason,
    TelemetryRecord,
    TurnPacket,
    TurnPhase,
    VitalsState,
)


class TestSchemas(unittest.TestCase):
    def test_vitals_default_and_reserved_slots(self) -> None:
        vitals = VitalsState()
        self.assertEqual(vitals.values.shape, (32,))
        self.assertEqual(vitals.values.dtype, np.float32)
        self.assertTrue(np.all(vitals.values == 0.0))

        vitals.patience = 0.75
        vitals.latency_debt = 0.25
        vitals.set(2, 0.9)
        self.assertAlmostEqual(vitals.get(15), 0.75, places=5)
        self.assertAlmostEqual(vitals.get(16), 0.25, places=5)
        self.assertAlmostEqual(vitals.get(2), 0.9, places=5)

        # Reserved slots 17..31 must reject writes and stay zero-padded
        with self.assertRaises(ValueError):
            vitals.set(17, 1.0)
        with self.assertRaises(ValueError):
            vitals.set(31, 0.5)
        self.assertTrue(np.all(vitals.values[17:] == 0.0))

        # Initializing with non-zero reserved slots should zero them out
        dirty = np.ones(32, dtype=np.float32)
        clean = VitalsState(values=dirty)
        self.assertTrue(np.all(clean.values[17:] == 0.0))

        # Copy should not alias underlying memory
        copied = clean.copy()
        copied.patience = 0.1
        self.assertNotAlmostEqual(clean.patience, copied.patience, places=5)

    def test_vitals_invalid_shape(self) -> None:
        with self.assertRaises(ValueError):
            VitalsState(values=np.zeros(16, dtype=np.float32))

    def test_concept_tensor_shapes_and_matryoshka(self) -> None:
        vec = np.arange(1024, dtype=np.float32)
        concept = ConceptTensor(full=vec)
        self.assertEqual(concept.full.shape, (1024,))
        self.assertEqual(concept.matryoshka_256.shape, (256,))
        np.testing.assert_allclose(concept.matryoshka_256, vec[:256])

        # Mutating source array shouldn't silently corrupt slice if copied
        custom_256 = np.linspace(0, 1, 256, dtype=np.float32)
        c2 = ConceptTensor(full=vec, matryoshka_256=custom_256, normed=True)
        self.assertTrue(c2.normed)
        np.testing.assert_allclose(c2.matryoshka_256, custom_256)

        with self.assertRaises(ValueError):
            ConceptTensor(full=np.zeros(512, dtype=np.float32))
        with self.assertRaises(ValueError):
            ConceptTensor(full=vec, matryoshka_256=np.zeros(128, dtype=np.float32))

    def test_constraint_ledger_violations(self) -> None:
        ledger = ConstraintLedger()
        self.assertTrue(ledger.is_empty)
        self.assertEqual(ledger.violation_count, 0)

        ledger.items.append(
            ConstraintItem(
                constraint_id="c1",
                kind="hard",
                description="Must stay under 50 words",
                satisfied=False,
            )
        )
        ledger.items.append(
            ConstraintItem(
                constraint_id="c2",
                kind="safety",
                description="No unsafe instructions",
                satisfied=True,
            )
        )
        self.assertFalse(ledger.is_empty)
        self.assertEqual(ledger.violation_count, 1)
        self.assertEqual(len(ledger.active_violations), 1)
        self.assertEqual(ledger.active_violations[0].constraint_id, "c1")

    def test_turn_packet_lifecycle_and_timings(self) -> None:
        pkt = TurnPacket(
            user_text="Compare two sorting algorithms",
            refine=True,
            requested_mode=ExecutionMode.MODE_2_SYSTEM2,
        )
        self.assertEqual(pkt.current_phase, TurnPhase.PERCEIVE)
        self.assertTrue(pkt.turn_id)

        pkt.record_timing("sonar_encode", 64.5)
        pkt.record_timing("sonar_encode", 10.5)
        self.assertAlmostEqual(pkt.stage_timings_ms["sonar_encode"], 75.0, places=5)

        c_base = ConceptTensor(full=np.ones(1024, dtype=np.float32))
        cand = CandidatePlan(
            candidate_id="cand_0",
            concept=c_base,
            critic_score=0.88,
            verifier_energy=0.12,
            violation_count=0,
            predicted_wall_ms=420.0,
            predicted_revision_prob=0.15,
        )
        pkt.candidates.append(cand)
        pkt.selected_target_concept = c_base
        pkt.plan = DeliberationPlan(mode=ExecutionMode.MODE_2_SYSTEM2, num_candidates_k=8, ode_steps=3)

        pkt.current_phase = TurnPhase.ANSWER_NOW
        pkt.draft = DraftOutput(text="Quick overview...", concept=c_base, provisional=True, verifier_energy=0.25)

        pkt.current_phase = TurnPhase.REVISE
        pkt.revision = RevisionEvent(
            turn_id=pkt.turn_id,
            reason=RevisionReason.ENERGY_GAIN,
            revised_text="Detailed comparison...",
            energy_before=0.25,
            energy_after=0.04,
            violations_fixed=0,
        )
        pkt.final_text = pkt.revision.revised_text
        pkt.verifier_energy = pkt.revision.energy_after

        pkt.current_phase = TurnPhase.CONSOLIDATE
        rec = TelemetryRecord(
            turn_id=pkt.turn_id,
            phase=pkt.current_phase.value,
            stage="realize",
            mode=pkt.plan.mode.value,
            duration_ms=180.2,
            rss_delta_mb=4.5,
        )
        self.assertEqual(rec.turn_id, pkt.turn_id)
        self.assertEqual(pkt.final_text, "Detailed comparison...")


if __name__ == "__main__":
    unittest.main()
