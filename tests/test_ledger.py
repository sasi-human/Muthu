import unittest

from muthu.core.schemas import ConstraintItem, ConstraintLedger
from muthu.symbolic.ledger import (
    ConstraintRule,
    SymbolicLedgerEngine,
    build_default_ledger_engine,
)


class TestSymbolicLedger(unittest.TestCase):
    def test_register_sync_and_unregister_rules(self) -> None:
        engine = SymbolicLedgerEngine()
        rule = ConstraintRule(
            rule_id="min_confidence",
            kind="hard",
            description="Confidence must be at least 0.8",
            predicate=lambda ctx: float(ctx.get("confidence", 0.0)) >= 0.8,
            payload={"source": "verifier"},
        )
        engine.register_rule(rule)
        self.assertTrue(engine.has_rule("min_confidence"))

        ledger = ConstraintLedger()
        engine.sync_ledger(ledger, context={"confidence": 0.5})
        self.assertEqual(ledger.violation_count, 1)
        self.assertEqual(ledger.active_violations[0].constraint_id, "min_confidence")
        self.assertEqual(ledger.active_violations[0].payload["source"], "verifier")
        self.assertEqual(ledger.active_violations[0].payload["confidence"], 0.5)

        # Re-syncing with higher confidence clears the violation
        engine.sync_ledger(ledger, context={"confidence": 0.95})
        self.assertEqual(ledger.violation_count, 0)
        self.assertTrue(ledger.items[0].satisfied)

        engine.unregister_rule("min_confidence")
        self.assertFalse(engine.has_rule("min_confidence"))

    def test_preserves_manual_items_and_groups_violations(self) -> None:
        engine = SymbolicLedgerEngine()
        engine.register_rule(
            ConstraintRule(
                rule_id="soft_tone",
                kind="soft",
                description="Keep tone concise",
                predicate=lambda ctx: bool(ctx.get("concise", False)),
            )
        )
        engine.register_rule(
            ConstraintRule(
                rule_id="hard_budget",
                kind="hard",
                description="Stay under token limit",
                predicate=lambda ctx: int(ctx.get("tokens", 0)) <= int(ctx.get("max_tokens", 100)),
            )
        )

        ledger = ConstraintLedger(
            items=[
                ConstraintItem(
                    constraint_id="manual_safety",
                    kind="safety",
                    description="Manual safety failure",
                    satisfied=False,
                )
            ]
        )

        engine.sync_ledger(ledger, context={"concise": False, "tokens": 250, "max_tokens": 100})
        self.assertEqual(len(ledger.items), 3)
        self.assertEqual(ledger.violation_count, 3)
        self.assertTrue(engine.has_blocking_violation(ledger))

        grouped = engine.violations_by_kind(ledger)
        self.assertEqual(len(grouped["hard"]), 1)
        self.assertEqual(len(grouped["soft"]), 1)
        self.assertEqual(len(grouped["safety"]), 1)

        # Ignoring soft constraints still leaves blocking violations
        self.assertTrue(
            engine.has_blocking_violation(ledger, blocking_kinds=("hard", "safety", "resource"))
        )
        # Only checking resource kind finds no blocking violation
        self.assertFalse(engine.has_blocking_violation(ledger, blocking_kinds=("resource",)))

    def test_default_ledger_engine_rules(self) -> None:
        engine = build_default_ledger_engine()
        ledger = ConstraintLedger()

        # Draft trying to trigger an action + over word count + over latency budget
        engine.sync_ledger(
            ledger,
            context={
                "is_draft": True,
                "wants_action": True,
                "elapsed_ms": 12_000.0,
                "budget_ms": 10_000.0,
                "output_text": "one two three four five six",
                "max_words": 3,
            },
        )
        self.assertEqual(ledger.violation_count, 3)

        # Verified final output within word & latency limits
        engine.sync_ledger(
            ledger,
            context={
                "is_draft": False,
                "wants_action": True,
                "elapsed_ms": 4_200.0,
                "budget_ms": 10_000.0,
                "output_text": "one two",
                "max_words": 3,
            },
        )
        self.assertEqual(ledger.violation_count, 0)


if __name__ == "__main__":
    unittest.main()
