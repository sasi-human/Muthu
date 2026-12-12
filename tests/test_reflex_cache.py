import time
import unittest
import numpy as np

from muthu.core.schemas import ConceptTensor, ConstraintItem, TurnPacket
from muthu.memory.reflex_cache import (
    ReflexCacheConfig,
    ReflexConceptCache,
    TemplatedRealizer,
    compute_constraint_signature,
)


def _norm_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(1024).astype(np.float32)
    vec /= float(np.linalg.norm(vec))
    return vec


class TestReflexCacheAndRealizer(unittest.TestCase):
    def test_constraint_signature_sensitivity(self) -> None:
        pkt1 = TurnPacket(user_text="hello")
        pkt2 = TurnPacket(user_text="hello")
        self.assertEqual(compute_constraint_signature(pkt1.ledger), compute_constraint_signature(pkt2.ledger))

        pkt2.ledger.items.append(
            ConstraintItem(
                constraint_id="c1",
                kind="hard",
                description="Max 20 words",
                satisfied=True,
            )
        )
        self.assertNotEqual(compute_constraint_signature(pkt1.ledger), compute_constraint_signature(pkt2.ledger))

    def test_put_lookup_hit_and_guards(self) -> None:
        cache = ReflexConceptCache(db_path=":memory:", config=ReflexCacheConfig(cosine_threshold=0.95))
        try:
            in_vec = _norm_vec(42)
            out_vec = _norm_vec(99)
            in_concept = ConceptTensor(full=in_vec, normed=True)
            out_concept = ConceptTensor(full=out_vec, normed=True)

            store_pkt = TurnPacket(user_text="Explain caching", input_concept=in_concept)
            store_pkt.final_concept = out_concept
            self.assertTrue(cache.is_eligible_to_store(store_pkt, verifier_energy=0.05, cortisol=0.10))

            sig = compute_constraint_signature(store_pkt.ledger)
            cache.put_verified_episode(
                entry_id="ep_1",
                input_concept=in_concept,
                output_concept=out_concept,
                output_text="Cached reflex answer.",
                constraint_signature=sig,
                dopamine=0.7,
                cortisol=0.1,
                verifier_energy=0.05,
            )
            self.assertEqual(cache.count(), 1)

            # Exact concept match should hit
            q_pkt = TurnPacket(user_text="Explain caching", input_concept=ConceptTensor(full=in_vec.copy(), normed=True))
            q_pkt.surprise = 0.05
            q_pkt.vitals.set(1, 0.1)
            entry, sim = cache.lookup(q_pkt, cortisol=0.1)
            self.assertIsNotNone(entry)
            self.assertGreaterEqual(sim, 0.999)
            self.assertEqual(entry.output_text, "Cached reflex answer.")
            self.assertGreater(cache.hit_rate, 0.0)

            # Non-empty ledger must never serve from cache
            constrained_pkt = TurnPacket(
                user_text="Explain caching",
                input_concept=ConceptTensor(full=in_vec.copy(), normed=True),
            )
            constrained_pkt.ledger.items.append(
                ConstraintItem(constraint_id="c_req", kind="hard", description="Strict rule", satisfied=True)
            )
            miss_entry, _ = cache.lookup(constrained_pkt, cortisol=0.1)
            self.assertIsNone(miss_entry)

            # High surprise must block cache hit
            high_surprise_pkt = TurnPacket(
                user_text="Explain caching",
                input_concept=ConceptTensor(full=in_vec.copy(), normed=True),
                surprise=0.80,
            )
            miss_surprise, _ = cache.lookup(high_surprise_pkt, cortisol=0.1)
            self.assertIsNone(miss_surprise)
        finally:
            cache.close()

    def test_ttl_and_generation_rollback_invalidation(self) -> None:
        cache = ReflexConceptCache(db_path=":memory:", config=ReflexCacheConfig(cosine_threshold=0.95))
        try:
            in_concept = ConceptTensor(full=_norm_vec(7), normed=True)
            out_concept = ConceptTensor(full=_norm_vec(8), normed=True)
            pkt = TurnPacket(user_text="Test TTL", input_concept=in_concept)
            pkt.final_concept = out_concept
            sig = compute_constraint_signature(pkt.ledger)

            # Short TTL entry
            cache.put_verified_episode(
                entry_id="ep_short",
                input_concept=in_concept,
                output_concept=out_concept,
                output_text="Short lived",
                constraint_signature=sig,
                dopamine=0.6,
                cortisol=0.1,
                verifier_energy=0.04,
                ttl_seconds=0.01,
            )
            time.sleep(0.02)
            purged = cache.purge_expired()
            self.assertEqual(purged, 1)
            self.assertEqual(cache.count(), 0)

            # Generation bump invalidates existing entries
            cache.put_verified_episode(
                entry_id="ep_gen0",
                input_concept=in_concept,
                output_concept=out_concept,
                output_text="Gen 0 entry",
                constraint_signature=sig,
                dopamine=0.6,
                cortisol=0.1,
                verifier_energy=0.04,
            )
            self.assertEqual(cache.count(), 1)
            new_gen = cache.bump_generation_and_invalidate()
            self.assertEqual(new_gen, 1)
            self.assertEqual(cache.count(), 0)
        finally:
            cache.close()

    def test_templated_realizer(self) -> None:
        realizer = TemplatedRealizer()
        self.assertIn("vitals_status", realizer.supported_types())
        msg = realizer.render(
            "vitals_status",
            {"patience": 0.65, "latency_debt": 0.12, "cortisol": 0.20},
        )
        self.assertIn("patience=0.65", msg)
        self.assertIn("latency_debt=0.12", msg)

        with self.assertRaises(KeyError):
            realizer.render("unknown_template", {})


if __name__ == "__main__":
    unittest.main()
