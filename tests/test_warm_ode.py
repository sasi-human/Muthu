import unittest
import numpy as np

from muthu.core.schemas import ConceptTensor
from muthu.core.warm_ode import WarmStartedAdaptiveODE


def concept(seed: int) -> ConceptTensor:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(1024).astype(np.float32)
    v /= np.linalg.norm(v)
    return ConceptTensor(full=v, normed=True)


class TestWarmStartedAdaptiveODE(unittest.TestCase):
    def setUp(self) -> None:
        self.ode = WarmStartedAdaptiveODE()

    def test_step_count_tracks_surprise_constraints_and_latency(self) -> None:
        low = self.ode.choose_steps(0.1, 0, 0.0)
        constrained = self.ode.choose_steps(0.8, 2, 0.0)
        pressured = self.ode.choose_steps(0.8, 2, 1.0)
        self.assertGreater(constrained, low)
        self.assertGreaterEqual(low, 1)
        self.assertLessEqual(pressured, constrained)

    def test_warm_start_is_near_target_and_early_stops(self) -> None:
        target = concept(42)
        sample = self.ode.run(
            target,
            surprise=0.2,
            constraint_count=1,
            latency_pressure=0.0,
            seed=123,
            cold_reference=target,
        )
        cos = self.ode.cosine(sample.z.full, target.full)
        self.assertGreater(cos, 0.98)
        self.assertLessEqual(sample.steps, 6)
        self.assertGreater(sample.noise_level, 0.0)

    def test_cosine_gate_mean_and_p5(self) -> None:
        passed, stats = self.ode.quality_gate([0.99] * 20)
        self.assertTrue(passed)
        self.assertGreaterEqual(stats["mean"], 0.98)

        failed, stats = self.ode.quality_gate([0.99] * 19 + [0.90])
        self.assertFalse(failed)
        self.assertLess(stats["p5"], 0.95)

    def test_noise_level_is_tuned_for_each_step_count(self) -> None:
        levels = [self.ode.noise_level(i) for i in range(1, 7)]
        self.assertEqual(levels, [0.08, 0.12, 0.18, 0.25, 0.32, 0.40])


if __name__ == "__main__":
    unittest.main()
