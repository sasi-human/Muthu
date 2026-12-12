from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from muthu.core.schemas import ConceptTensor


@dataclass
class WarmODESample:
    z: ConceptTensor
    steps: int
    noise_level: float
    early_stopped: bool
    cosine_to_ref: float | None = None


class WarmStartedAdaptiveODE:
    """
    P2 runtime implementation for L2/L3.

    This is checkpoint-independent: it can warm-start and adapt a concept
    field until a real 2.5B ODE checkpoint is attached. It does not replace the
    4-6-step teacher, which remains the cold fallback.
    """

    def __init__(
        self,
        min_steps: int = 1,
        max_steps: int = 6,
        cosine_threshold_mean: float = 0.98,
        cosine_threshold_p5: float = 0.95,
        energy_epsilon: float = 0.05,
    ) -> None:
        self.min_steps = max(1, int(min_steps))
        self.max_steps = max(self.min_steps, min(6, int(max_steps)))
        self.cosine_threshold_mean = float(cosine_threshold_mean)
        self.cosine_threshold_p5 = float(cosine_threshold_p5)
        self.energy_epsilon = float(energy_epsilon)

    @staticmethod
    def _unit(a: np.ndarray) -> np.ndarray:
        v = np.asarray(a, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        return v.copy() if n <= 1e-12 else v / n

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        va = WarmStartedAdaptiveODE._unit(a)
        vb = WarmStartedAdaptiveODE._unit(b)
        if np.linalg.norm(va) <= 1e-12 or np.linalg.norm(vb) <= 1e-12:
            return -1.0
        return float(np.clip(np.dot(va, vb), -1.0, 1.0))

    def choose_steps(self, surprise: float, constraint_count: int, latency_pressure: float = 0.0) -> int:
        """Fixed Lobe-4 rule: more surprise/constraints => more steps."""
        s = float(max(0.0, min(1.0, surprise)))
        c = max(0, int(constraint_count))
        p = float(max(0.0, min(1.0, latency_pressure)))

        steps = 1 + int(round(2.0 * s)) + min(2, c)
        steps = int(round(steps - 2.0 * p))
        steps = max(self.min_steps, min(self.max_steps, steps))
        return steps

    def noise_level(self, steps: int) -> float:
        """L3 tuned constant: shorter runs start with less retained noise."""
        k = max(self.min_steps, min(self.max_steps, int(steps)))
        table = {1: 0.08, 2: 0.12, 3: 0.18, 4: 0.25, 5: 0.32, 6: 0.40}
        return table[k]

    def _sdedit_start(self, z_star: np.ndarray, noise_level: float, rng: np.random.Generator) -> np.ndarray:
        z = self._unit(z_star)
        noise = rng.standard_normal(z.shape).astype(np.float32)
        noise = self._unit(noise)
        warm = (1.0 - noise_level) * z + noise_level * noise
        return self._unit(warm)

    def _single_field_step(self, z: np.ndarray, z_star: np.ndarray, step_idx: int, steps: int) -> np.ndarray:
        """Light deterministic field while a real checkpoint is absent."""
        blend = 1.0 / max(1.0, float(steps - step_idx))
        residual = z_star - z
        return self._unit(z + blend * residual)

    def verifier_energy(self, z: np.ndarray, z_star: np.ndarray) -> float:
        return float(max(0.0, 1.0 - self.cosine(z, z_star)))

    def run(
        self,
        z_star: ConceptTensor,
        surprise: float,
        constraint_count: int,
        latency_pressure: float = 0.0,
        seed: int = 0,
        verifier_fn=None,
        cold_reference: ConceptTensor | None = None,
    ) -> WarmODESample:
        steps = self.choose_steps(surprise, constraint_count, latency_pressure)
        rng = np.random.default_rng(seed)
        z_star_v = self._unit(z_star.full)
        z = self._sdedit_start(z_star_v, self.noise_level(steps), rng)

        early = False
        last_energy = 1.0
        for i in range(steps):
            z = self._single_field_step(z, z_star_v, i, steps)
            last_energy = float(verifier_fn(z, z_star_v)) if verifier_fn is not None else self.verifier_energy(z, z_star_v)
            if last_energy <= self.energy_epsilon:
                early = True
                break

        cos_ref = None
        if cold_reference is not None:
            cos_ref = self.cosine(z, cold_reference.full)

        return WarmODESample(
            z=ConceptTensor(full=z, normed=True),
            steps=i + 1 if early else steps,
            noise_level=self.noise_level(steps),
            early_stopped=early,
            cosine_to_ref=cos_ref,
        )

    def quality_gate(self, cosine_samples: list[float]) -> tuple[bool, dict[str, float]]:
        """L3 gate: mean >= 0.98 and 5th percentile >= 0.95."""
        if not cosine_samples:
            return False, {"mean": -1.0, "p5": -1.0}
        vals = sorted(float(x) for x in cosine_samples)
        n = len(vals)
        p5_index = max(0, int(math.ceil(0.05 * n)) - 1)
        mean = sum(vals) / n
        p5 = vals[p5_index]
        passed = mean >= self.cosine_threshold_mean and p5 >= self.cosine_threshold_p5
        return passed, {"mean": mean, "p5": p5}
