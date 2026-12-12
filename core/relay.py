from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

from muthu.core.governor import GovernorConfig, RuntimeGovernor
from muthu.core.schemas import ConceptTensor


RelayDecisionKind = Literal["remote", "local_worker_disconnected", "local_rtt_over_budget", "local_no_budget"]


@dataclass
class RelayDecision:
    kind: RelayDecisionKind
    dispatch_remote: bool
    reason: str
    p95_rtt_ms: float


@dataclass
class RelayStats:
    remote_dispatches: int = 0
    local_fallbacks: int = 0
    disconnects: int = 0


class BurstRelayPolicy:
    """
    P5 / L12: draft local, refine remote.

    Tracks worker RTT samples, computes p95, and only dispatches Mode 2-4
    refinement to the authenticated worker when the governor budget gate
    passes. A forced disconnect pins every decision to the local path until
    `reconnect()` is called, which is the blueprint's fallback-correctness
    requirement: the local draft must always complete.
    """

    def __init__(
        self,
        governor: RuntimeGovernor | None = None,
        config: GovernorConfig | None = None,
        max_rtt_samples: int = 64,
    ) -> None:
        self.governor = governor if governor is not None else RuntimeGovernor(config)
        self.max_rtt_samples = max(1, int(max_rtt_samples))
        self._rtt_samples_ms: list[float] = []
        self._worker_connected: bool = False
        self.stats = RelayStats()

    # --- worker lifecycle -------------------------------------------------

    def connect_worker(self) -> None:
        self._worker_connected = True

    def disconnect_worker(self, reason: str = "forced_disconnect") -> RelayDecision:
        """Forced disconnect: pin every refinement to the local path."""
        self._worker_connected = False
        self.stats.disconnects += 1
        return RelayDecision(
            kind="local_worker_disconnected",
            dispatch_remote=False,
            reason=reason,
            p95_rtt_ms=self.p95_rtt_ms,
        )

    def reconnect_worker(self) -> None:
        self._worker_connected = True

    @property
    def worker_connected(self) -> bool:
        return self._worker_connected

    # --- RTT tracking (World Model 3) -------------------------------------

    def note_rtt_ms(self, rtt_ms: float) -> float:
        """Record a worker RTT observation; returns the current p95 estimate."""
        sample = max(0.0, float(rtt_ms))
        self._rtt_samples_ms.append(sample)
        if len(self._rtt_samples_ms) > self.max_rtt_samples:
            self._rtt_samples_ms = self._rtt_samples_ms[-self.max_rtt_samples:]
        return self.p95_rtt_ms

    @property
    def p95_rtt_ms(self) -> float:
        if not self._rtt_samples_ms:
            return 0.0
        vals = sorted(self._rtt_samples_ms)
        idx = min(len(vals) - 1, int(round(0.95 * (len(vals) - 1))))
        return float(vals[idx])

    # --- dispatch decision -------------------------------------------------

    def decide(
        self,
        concept: ConceptTensor,
        remaining_budget_ms: float,
    ) -> RelayDecision:
        """
        Decide whether Mode 2-4 refinement for `concept` goes to the worker or
        stays local. Concepts (never raw user text) are the only payload that
        may leave the Space, per the L12 guard.
        """
        if not self._worker_connected:
            self.stats.local_fallbacks += 1
            return RelayDecision(
                kind="local_worker_disconnected",
                dispatch_remote=False,
                reason="worker_not_connected",
                p95_rtt_ms=self.p95_rtt_ms,
            )

        p95 = self.p95_rtt_ms
        if not self.governor.can_dispatch_remote_refinement(
            worker_connected=True,
            p95_rtt_ms=p95,
            remaining_budget_ms=remaining_budget_ms,
        ):
            if remaining_budget_ms <= 0.0:
                kind: RelayDecisionKind = "local_no_budget"
            elif p95 > self.governor.config.max_remote_rtt_p95_ms or p95 > remaining_budget_ms:
                kind = "local_rtt_over_budget"
            else:
                kind = "local_no_budget"
            self.stats.local_fallbacks += 1
            return RelayDecision(
                kind=kind,
                dispatch_remote=False,
                reason=f"budget_gate_rejected p95={p95:.1f}ms budget={remaining_budget_ms:.1f}ms",
                p95_rtt_ms=p95,
            )

        self.stats.remote_dispatches += 1
        return RelayDecision(
            kind="remote",
            dispatch_remote=True,
            reason="worker_connected_and_within_budget",
            p95_rtt_ms=p95,
        )

    def payload_size_estimate_bytes(self, concept: ConceptTensor) -> int:
        """Concept tensors only: a few KB per the blueprint, never raw text."""
        return int(np.asarray(concept.full, dtype=np.float32).nbytes)
