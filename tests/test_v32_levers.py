import unittest
import numpy as np

from muthu.core.governor import GovernorConfig, PrefetchEntry, RuntimeGovernor
from muthu.core.schemas import ConceptTensor
from muthu.symbolic.schema_fill import SchemaFillEngine, SchemaTemplate, SlotValue


def _unit(seed: int) -> ConceptTensor:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(1024).astype(np.float32)
    v /= float(np.linalg.norm(v))
    return ConceptTensor(full=v, normed=True)


class TestV32Levers(unittest.TestCase):
    def test_schema_fill_hit_and_fallbacks(self) -> None:
        engine = SchemaFillEngine()
        res = engine.fill(
            "sql_select_filter",
            {
                "table": SlotValue("turns", 0.95),
                "columns": SlotValue("turn_id, elapsed_ms", 0.90),
                "predicate": SlotValue("elapsed_ms < 500", 0.88),
            },
        )
        self.assertTrue(res.hit)
        self.assertEqual(res.rendered_payload, "SELECT turn_id, elapsed_ms FROM turns WHERE elapsed_ms < 500;")

        # Missing required slot falls back to sidecar
        miss_slot = engine.fill(
            "sql_select_filter",
            {"table": SlotValue("turns", 0.95), "columns": SlotValue("*", 0.95)},
        )
        self.assertFalse(miss_slot.hit)
        self.assertEqual(miss_slot.fallback_reason, "missing_required_slots")
        self.assertIn("predicate", miss_slot.missing_slots)

        # Low confidence slot falls back to sidecar
        low_conf = engine.fill(
            "sql_select_filter",
            {
                "table": SlotValue("turns", 0.40),
                "columns": SlotValue("*", 0.95),
                "predicate": SlotValue("1=1", 0.95),
            },
        )
        self.assertFalse(low_conf.hit)
        self.assertEqual(low_conf.fallback_reason, "low_slot_confidence")

        # Validator failure falls back to sidecar
        engine.register_schema(
            SchemaTemplate(
                schema_id="strict_check",
                domain="z3",
                required_slots=("expr",),
                template="{expr}",
                validator=lambda payload, _ctx: "unsafe" not in payload,
            )
        )
        bad = engine.fill("strict_check", {"expr": SlotValue("unsafe_op()", 0.99)})
        self.assertFalse(bad.hit)
        self.assertEqual(bad.fallback_reason, "validation_failed")

    def test_governor_quiescence_pipeline_prefetch_state_and_relay(self) -> None:
        gov = RuntimeGovernor(GovernorConfig(max_steal_pct_for_pipeline=5.0, prefetch_max_cosine_drift=0.05))

        # L8 quiescence
        gov.begin_turn()
        self.assertTrue(gov.defer_background_task("lobe7_consolidation"))
        self.assertTrue(gov.defer_background_task("commit_flush"))
        self.assertEqual(gov.end_turn_and_drain(), ["lobe7_consolidation", "commit_flush"])
        self.assertFalse(gov.turn_active)

        # L7 pipeline steal-time check
        self.assertTrue(gov.should_pipeline_stages(1.5))
        self.assertFalse(gov.should_pipeline_stages(12.0))

        # L9 prefetch drift discard vs accept
        c1 = _unit(10)
        gov.set_prefetch(PrefetchEntry(draft_text="Draft A", concept=c1, prewarmed_sidecar=True))
        accepted = gov.consume_prefetch_if_valid(ConceptTensor(full=c1.full.copy(), normed=True))
        self.assertIsNotNone(accepted)
        self.assertEqual(accepted.draft_text, "Draft A")

        gov.set_prefetch(PrefetchEntry(draft_text="Draft B", concept=_unit(10)))
        discarded = gov.consume_prefetch_if_valid(_unit(999))
        self.assertIsNone(discarded)

        # L10 stateful context reset
        gov.append_stateful_concept(c1)
        self.assertEqual(gov.stateful_concept_count, 1)
        epoch = gov.reset_stateful_context("rollback")
        self.assertEqual(epoch, 1)
        self.assertEqual(gov.stateful_concept_count, 0)

        # L12 burst relay budget gate
        self.assertTrue(gov.can_dispatch_remote_refinement(True, p95_rtt_ms=180.0, remaining_budget_ms=1000.0))
        self.assertFalse(gov.can_dispatch_remote_refinement(True, p95_rtt_ms=900.0, remaining_budget_ms=1000.0))
        self.assertFalse(gov.can_dispatch_remote_refinement(False, p95_rtt_ms=120.0, remaining_budget_ms=1000.0))


if __name__ == "__main__":
    unittest.main()
