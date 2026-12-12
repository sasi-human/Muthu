from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from muthu.core.schemas import ConceptTensor


@dataclass
class GovernorConfig:
    max_steal_pct_for_pipeline: float = 5.0
    max_deferred_background_items: int = 64
    prefetch_max_cosine_drift: float = 0.08
    max_remote_rtt_p95_ms: float = 450.0


@dataclass
class PrefetchEntry:
    draft_text: str
    concept: ConceptTensor
    prewarmed_sidecar: bool = False


class RuntimeGovernor:
    """
    Coordinates L8 TURN_ACTIVE quiescence, L7 pipeline steal-time fallback,
    L9 prefetch drift checks, L10 stateful context resets, and L12 remote
    relay budget gating.
    """

    def __init__(self, config: GovernorConfig | None = None) -> None:
        self.config = config if config is not None else GovernorConfig()
        self.turn_active: bool = False
        self._deferred_tasks: list[str] = []
        self._stateful_context_epoch: int = 0
        self._stateful_concepts: list[ConceptTensor] = []
        self._prefetch: PrefetchEntry | None = None

    def begin_turn(self) -> None:
        """L8: Enter TURN_ACTIVE and defer background consolidation/flush tasks."""
        self.turn_active = True

    def defer_background_task(self, task_name: str) -> bool:
        """
        Queue background work while TURN_ACTIVE is set (capped to avoid
        starving critical persistence). Returns True if deferred.
        """
        if not self.turn_active:
            return False
        if len(self._deferred_tasks) < self.config.max_deferred_background_items:
            self._deferred_tasks.append(task_name)
        return True

    def end_turn_and_drain(self) -> list[str]:
        """L8: Exit TURN_ACTIVE and return deferred tasks to run in REST/CONSOLIDATE."""
        self.turn_active = False
        drained = list(self._deferred_tasks)
        self._deferred_tasks.clear()
        return drained

    def should_pipeline_stages(self, cpu_steal_pct: float) -> bool:
        """L7: Revert to sequential execution when CPU steal time is elevated."""
        return float(cpu_steal_pct) <= self.config.max_steal_pct_for_pipeline

    def set_prefetch(self, entry: PrefetchEntry) -> None:
        """L9: Store speculative perception/prewarm state while user types."""
        self._prefetch = entry

    def consume_prefetch_if_valid(
        self,
        final_concept: ConceptTensor,
        max_drift: float | None = None,
    ) -> PrefetchEntry | None:
        """
        L9: Return prefetched state only if cosine drift from final input concept
        is within threshold; discard otherwise.
        """
        if self._prefetch is None:
            return None
        drift_limit = (
            self.config.prefetch_max_cosine_drift if max_drift is None else float(max_drift)
        )
        a = np.asarray(self._prefetch.concept.full, dtype=np.float32).reshape(-1)
        b = np.asarray(final_concept.full, dtype=np.float32).reshape(-1)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-12:
            self._prefetch = None
            return None
        cos_sim = max(-1.0, min(1.0, float(np.dot(a, b) / denom)))
        drift = 1.0 - cos_sim
        entry = self._prefetch
        self._prefetch = None
        if drift > drift_limit:
            return None
        return entry

    @property
    def stateful_context_epoch(self) -> int:
        return self._stateful_context_epoch

    @property
    def stateful_concept_count(self) -> int:
        return len(self._stateful_concepts)

    def append_stateful_concept(self, concept: ConceptTensor) -> int:
        """L10: Append verified concept to stateful context cache."""
        self._stateful_concepts.append(concept)
        return len(self._stateful_concepts)

    def reset_stateful_context(self, reason: str = "rollback_or_edit") -> int:
        """L10: Reset stateful KV/concept history on context edit or rollback."""
        self._stateful_concepts.clear()
        self._stateful_context_epoch += 1
        return self._stateful_context_epoch

    def can_dispatch_remote_refinement(
        self,
        worker_connected: bool,
        p95_rtt_ms: float,
        remaining_budget_ms: float,
    ) -> bool:
        """
        L12: Dispatch remote refinement only when an authenticated worker is
        connected and estimated p95 RTT fits within both budget and cap.
        """
        if not worker_connected:
            return False
        if p95_rtt_ms < 0.0 or remaining_budget_ms <= 0.0:
            return False
        if p95_rtt_ms > self.config.max_remote_rtt_p95_ms:
            return False
        return p95_rtt_ms <= remaining_budget_ms
