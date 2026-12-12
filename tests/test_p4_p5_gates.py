import unittest

import numpy as np

from muthu.core.governor import GovernorConfig, RuntimeGovernor
from muthu.core.relay import BurstRelayPolicy
from muthu.core.schemas import ConceptTensor, ConstraintItem, ConstraintLedger, TurnPacket
from muthu.memory.reflex_cache import (
    ReflexConceptCache,
    compute_constraint_signature,
)
from muthu.symbolic.schema_fill import SchemaFillEngine, SlotValue


def unit_concept(seed: int) -> ConceptTensor:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(1024).astype(np.float32)
    v /= np.linalg.norm(v)
    return ConceptTensor(full=v, normed=True)


class TestP4WrongReuseGate(unittest.TestCase):
    def test_zero_wrong_reuse_on_constraint_bearing_replay(self) -> None:
        cache = ReflexConceptCache(db_path=":memory:")
        try:
            prompt_concept = unit_concept(7)
            out_concept = unit_concept(8)

            # Store a verified episode under the EMPTY-ledger signature.
            empty_ledger = ConstraintLedger()
            cache.put_verified_episode(
                entry_id="ep-1",
                input_concept=prompt_concept,
                output_concept=out_concept,
                output_text="cached answer",
                constraint_signature=compute_constraint_signature(empty_ledger),
                dopamine=0.6,
                cortisol=0.1,
                verifier_energy=0.05,
            )
            self.assertEqual(cache.count(), 1)

            # Replay subset A: empty-ledger probes similar to the stored input
            # must hit, and the served signature must equal the probe's.
            probe_a = TurnPacket(user_text="replay hit", refine=False)
            probe_a.input_concept = prompt_concept
            probe_a.ledger = ConstraintLedger()
            entry, sim = cache.lookup(probe_a)
            self.assertIsNotNone(entry)
            self.assertGreaterEqual(sim, 0.95)
            self.assertEqual(entry.constraint_signature, compute_constraint_signature(probe_a.ledger))
            self.assertEqual(cache.wrong_reuse_count, 0)

            # Replay subset B: constraint-bearing probes must NEVER be served
            # from cache, regardless of cosine similarity. This is the
            # blueprint's "wrong-reuse rate must be 0 on the constraint-bearing
            # subset" gate.
            for constraint in (
                ConstraintItem(
                    constraint_id="hard_words",
                    kind="hard",
                    description="max 40 words",
                    satisfied=False,
                ),
                ConstraintItem(
                    constraint_id="safety_topic",
                    kind="safety",
                    description="no medical advice",
                    satisfied=True,
                ),
            ):
                ledger_b = ConstraintLedger(items=[constraint])
                probe_b = TurnPacket(user_text="constrained replay", refine=False)
                probe_b.input_concept = prompt_concept
                probe_b.ledger = ledger_b
                entry_b, sim_b = cache.lookup(probe_b)
                self.assertIsNone(entry_b)
                self.assertEqual(cache.wrong_reuse_count, 0)
                # The lookup must not mutate the constrained ledger.
                self.assertEqual(probe_b.ledger.items, [constraint])

            self.assertEqual(cache.wrong_reuse_rate, 0.0)
        finally:
            cache.close()


class TestP4SchemaFillExactMatchGate(unittest.TestCase):
    def test_exact_match_rate_on_hit_set(self) -> None:
        engine = SchemaFillEngine()
        replay = [
            (
                "sql_select_filter",
                {
                    "table": "episodes",
                    "columns": "concept, text",
                    "predicate": "cortisol < 0.45",
                },
                "SELECT concept, text FROM episodes WHERE cortisol < 0.45;",
            ),
            (
                "sympy_solve_linear",
                {"expr": "2*x + 3", "symbol": "x"},
                "solve(Eq(2*x + 3, 0), Symbol('x'))",
            ),
            # Expected fallback: unknown schema id.
            ("no_such_schema", {"a": 1}, None),
            # Expected fallback: missing required slot.
            ("sql_select_filter", {"table": "t"}, None),
            # Expected fallback: slot confidence below threshold.
            (
                "sympy_solve_linear",
                {"expr": ("x + 1", 0.40), "symbol": "x"},
                None,
            ),
        ]
        stats = engine.evaluate_replay(replay)
        self.assertEqual(stats["total"], 5)
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["expected_misses"], 3)
        self.assertEqual(stats["exact_matches"], 5)
        self.assertEqual(stats["exact_match_rate"], 1.0)
        self.assertEqual(stats["mismatch_count"], 0)


def _concept(seed: int) -> ConceptTensor:
    return unit_concept(seed)


class TestP5RelayFallback(unittest.TestCase):
    def test_forced_disconnect_falls_back_local_and_draft_completes(self) -> None:
        relay = BurstRelayPolicy(governor=RuntimeGovernor())
        relay.connect_worker()
        relay.note_rtt_ms(80.0)
        relay.note_rtt_ms(90.0)

        concept = _concept(11)
        self.assertTrue(relay.decide(concept, remaining_budget_ms=1000.0).dispatch_remote)

        decision = relay.disconnect_worker("worker_socket_closed")
        self.assertFalse(decision.dispatch_remote)
        self.assertEqual(decision.kind, "local_worker_disconnected")

        # After a forced disconnect every refinement stays local.
        for _ in range(3):
            d = relay.decide(concept, remaining_budget_ms=10_000.0)
            self.assertFalse(d.dispatch_remote)
            self.assertEqual(d.kind, "local_worker_disconnected")
        self.assertEqual(relay.stats.local_fallbacks, 3)
        self.assertEqual(relay.stats.disconnects, 1)

        # Reconnect restores remote dispatch (within budget).
        relay.reconnect_worker()
        self.assertTrue(relay.decide(concept, remaining_budget_ms=1000.0).dispatch_remote)

    def test_rtt_p95_over_budget_falls_back_local(self) -> None:
        relay = BurstRelayPolicy(
            governor=RuntimeGovernor(GovernorConfig(max_remote_rtt_p95_ms=450.0))
        )
        relay.connect_worker()
        for rtt in (100.0, 120.0, 110.0, 130.0, 900.0):
            relay.note_rtt_ms(rtt)
        self.assertGreater(relay.p95_rtt_ms, 450.0)

        decision = relay.decide(_concept(12), remaining_budget_ms=5000.0)
        self.assertFalse(decision.dispatch_remote)
        self.assertEqual(decision.kind, "local_rtt_over_budget")

    def test_rtt_within_budget_dispatches_remote(self) -> None:
        relay = BurstRelayPolicy(
            governor=RuntimeGovernor(GovernorConfig(max_remote_rtt_p95_ms=450.0))
        )
        relay.connect_worker()
        for rtt in (100.0, 120.0, 110.0, 130.0, 150.0):
            relay.note_rtt_ms(rtt)

        concept = _concept(13)
        decision = relay.decide(concept, remaining_budget_ms=200.0)
        self.assertTrue(decision.dispatch_remote)
        # Payload leaving the Space is the concept tensor only (4 KB fp32).
        self.assertEqual(relay.payload_size_estimate_bytes(concept), 1024 * 4)

    def test_zero_or_negative_budget_stays_local(self) -> None:
        relay = BurstRelayPolicy(governor=RuntimeGovernor())
        relay.connect_worker()
        relay.note_rtt_ms(50.0)
        decision = relay.decide(_concept(14), remaining_budget_ms=0.0)
        self.assertFalse(decision.dispatch_remote)
        self.assertEqual(decision.kind, "local_no_budget")


if __name__ == "__main__":
    unittest.main()
