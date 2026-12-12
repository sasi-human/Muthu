import unittest

from muthu.core.core_bus import CoreBus, MockTurnHooks, _unit_concept_from_text
from muthu.core.schemas import (
    ConstraintItem,
    ExecutionMode,
    RevisionReason,
    TurnPacket,
    TurnPhase,
)
from muthu.core.telemetry import SQLiteRingBuffer


class TestCoreBus(unittest.TestCase):
    def test_unit_concept_deterministic_and_normalized(self) -> None:
        c1 = _unit_concept_from_text("hello world")
        c2 = _unit_concept_from_text("hello world")
        c3 = _unit_concept_from_text("hello world", seed_offset=1)

        self.assertEqual(c1.full.shape, (1024,))
        self.assertAlmostEqual(float(sum(c1.full**2)), 1.0, places=4)
        self.assertTrue((c1.full == c2.full).all())
        self.assertFalse((c1.full == c3.full).all())

    def test_full_turn_revision_path_and_telemetry(self) -> None:
        buf = SQLiteRingBuffer(db_path=":memory:", max_rows=100)
        try:
            bus = CoreBus(
                hooks=MockTurnHooks(
                    default_mode=ExecutionMode.MODE_2_SYSTEM2,
                    revision_energy_gain=0.10,
                ),
                telemetry_buffer=buf,
            )
            pkt = TurnPacket(user_text="Design a 2D biological loop")
            pkt.plan.num_candidates_k = 4
            pkt.plan.ode_steps = 3
            pkt.plan.revision_delta = 0.05


            bus.run_turn(pkt)

            self.assertEqual(pkt.current_phase, TurnPhase.CONSOLIDATE)
            self.assertIsNotNone(pkt.input_concept)
            self.assertEqual(len(pkt.candidates), 4)
            self.assertIsNotNone(pkt.selected_target_concept)
            self.assertIsNotNone(pkt.draft)
            self.assertIsNotNone(pkt.revision)
            self.assertEqual(pkt.revision.reason, RevisionReason.ENERGY_GAIN)
            self.assertFalse(pkt.draft_confirmed)
            self.assertEqual(pkt.final_text, "[final:system2] Design a 2D biological loop")

            # All 8 phase stages plus the P0 turn markers should be recorded.
            expected_stages = [
                "phase:perceive",
                "phase:appraise",
                "phase:answer_now",
                "phase:deliberate",
                "phase:gate",
                "phase:realize",
                "phase:revise",
                "phase:consolidate",
            ]
            for stg in expected_stages:
                self.assertIn(stg, pkt.stage_timings_ms)
            self.assertEqual(buf.count(), len(expected_stages) + 4)  # queue_wait + ttfs_draft + ttfs_final + total_ms
        finally:
            buf.close()

    def test_draft_confirmed_when_energy_gain_below_threshold(self) -> None:
        bus = CoreBus(
            hooks=MockTurnHooks(
                default_mode=ExecutionMode.MODE_2_SYSTEM2,
                revision_energy_gain=0.90,
            )
        )
        pkt = TurnPacket(user_text="Quick check")
        bus.run_turn(pkt)

        self.assertIsNone(pkt.revision)
        self.assertTrue(pkt.draft_confirmed)
        self.assertEqual(pkt.final_text, "[final:system2] Quick check")

    def test_violation_fixed_triggers_revision(self) -> None:
        bus = CoreBus(
            hooks=MockTurnHooks(
                default_mode=ExecutionMode.MODE_2_SYSTEM2,
                revision_energy_gain=0.95,
            )
        )
        pkt = TurnPacket(user_text="Constrained prompt")
        pkt.ledger.items.append(
            ConstraintItem(
                constraint_id="c_hard",
                kind="hard",
                description="Satisfied constraint",
                satisfied=True,
            )
        )
        bus.run_turn(pkt)

        self.assertIsNotNone(pkt.revision)
        self.assertEqual(pkt.revision.reason, RevisionReason.VIOLATION_FIXED)
        self.assertFalse(pkt.draft_confirmed)


if __name__ == "__main__":
    unittest.main()
