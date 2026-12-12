from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from muthu.core.schemas import (
    ConceptTensor,
    DeliberationPlan,
    ExecutionMode,
    TurnPacket,
    VitalsState,
)


def _cosine_surprise(prev: ConceptTensor | None, curr: ConceptTensor | None) -> float:
    """Compute surprise in [0.0, 1.0] from cosine distance between consecutive concepts."""
    if prev is None or curr is None:
        return 0.5
    a = prev.full
    b = curr.full
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.5
    cos_sim = float(np.dot(a, b) / denom)
    cos_sim = max(-1.0, min(1.0, cos_sim))
    # Map cosine similarity [-1, 1] -> surprise [1.0, 0.0]
    return round(0.5 * (1.0 - cos_sim), 6)


@dataclass
class LobesV0Config:
    """Fixed setpoints and heuristic thresholds (never learned via critic)."""

    # Fixed homeostatic setpoints (slots 0..2 examples + latency vitals 15..16)
    energy_setpoint: float = 0.80
    cortisol_setpoint: float = 0.20
    dopamine_setpoint: float = 0.50
    patience_default: float = 0.65
    latency_debt_ema_alpha: float = 0.30
    latency_debt_budget_ms: float = 4000.0

    # Routing & deliberation defaults
    default_k: int = 8
    min_k: int = 2
    default_h: int = 12
    min_h: int = 4
    default_ode_steps: int = 4
    remote_worker_available: bool = False
    remote_worker_p95_rtt_ms: float = 150.0
    remote_worker_max_rtt_ms: float = 400.0


class LobesV0:
    """
    Deterministic, rule-first v0 implementation of Lobes 1-7.
    - Lobe 1: Surprise & novelty estimation from concept shift
    - Lobe 2: Somatic / homeostatic vital updates (including patience & latency_debt)
    - Lobe 3: Somatic episode tagger (dopamine / cortisol markers)
    - Lobe 4: Executive controller (mode, K, H, ODE steps, draft & remote flags)
    - Lobe 5: Constraint & violation urgency appraiser
    - Lobe 6: Meta-critic calibration & draft trustworthiness score
    - Lobe 7: Consolidation / rest-pressure drive updater
    """

    def __init__(self, config: LobesV0Config | None = None) -> None:
        self.config = config if config is not None else LobesV0Config()
        self._last_concept_by_session: dict[str, ConceptTensor] = {}
        self._last_turn_ms_by_session: dict[str, float] = {}
        self._sleep_pressure_by_session: dict[str, float] = {}

    def lobe_1_surprise(self, packet: TurnPacket) -> float:
        prev = self._last_concept_by_session.get(packet.session_id)
        curr = packet.input_concept
        surprise = _cosine_surprise(prev, curr)
        words = len(packet.user_text.strip().split())
        if words <= 2 and surprise < 0.25:
            surprise = min(1.0, surprise + 0.15)
        packet.surprise = surprise
        if curr is not None:
            self._last_concept_by_session[packet.session_id] = curr
        return surprise

    def lobe_2_vitals(self, packet: TurnPacket) -> VitalsState:
        cfg = self.config
        v = packet.vitals

        patience = cfg.patience_default
        lower_txt = packet.user_text.lower()
        if any(tok in lower_txt for tok in ("quick", "tldr", "tl;dr", "fast", "brief")):
            patience -= 0.25
        if packet.is_partial_input:
            patience -= 0.10
        v.patience = float(np.clip(patience, 0.05, 1.0))

        prev_ms = self._last_turn_ms_by_session.get(packet.session_id, cfg.latency_debt_budget_ms)
        overage_ratio = max(0.0, (prev_ms - cfg.latency_debt_budget_ms) / cfg.latency_debt_budget_ms)
        instant_debt = float(np.clip(overage_ratio, 0.0, 1.0))
        new_debt = (
            cfg.latency_debt_ema_alpha * instant_debt
            + (1.0 - cfg.latency_debt_ema_alpha) * v.latency_debt
        )
        v.latency_debt = float(np.clip(new_debt, 0.0, 1.0))

        energy = float(np.clip(cfg.energy_setpoint - 0.15 * v.latency_debt, 0.1, 1.0))
        cortisol = float(
            np.clip(
                cfg.cortisol_setpoint
                + 0.25 * packet.ledger.violation_count
                + 0.15 * packet.surprise,
                0.0,
                1.0,
            )
        )
        dopamine = float(
            np.clip(cfg.dopamine_setpoint + 0.20 * (1.0 - packet.surprise), 0.0, 1.0)
        )
        v.set(0, energy)
        v.set(1, cortisol)
        v.set(2, dopamine)
        return v

    def lobe_3_somatic_tags(self, packet: TurnPacket) -> dict[str, float]:
        cortisol = float(
            np.clip(
                packet.vitals.get(1) + 0.20 * packet.ledger.violation_count,
                0.0,
                1.0,
            )
        )
        dopamine = float(
            np.clip(
                packet.vitals.get(2) * (1.0 - 0.5 * cortisol),
                0.0,
                1.0,
            )
        )
        tags = {"dopamine": round(dopamine, 4), "cortisol": round(cortisol, 4)}
        packet.plan.energy_epsilon = 0.05 if cortisol < 0.4 else 0.03
        return tags

    def lobe_4_executive_plan(self, packet: TurnPacket) -> DeliberationPlan:
        cfg = self.config
        plan = packet.plan
        v = packet.vitals

        if packet.requested_mode is not None:
            mode = packet.requested_mode
        elif packet.matched_schema is not None:
            mode = ExecutionMode.MODE_3_SYMBOLIC
        elif (
            packet.surprise >= 0.45
            or packet.ledger.violation_count > 0
            or len(packet.user_text.split()) >= 12
        ):
            mode = ExecutionMode.MODE_2_SYSTEM2
        else:
            mode = ExecutionMode.MODE_1_SYSTEM1

        plan.mode = mode

        latency_pressure = float(
            np.clip(0.6 * v.latency_debt + 0.4 * (1.0 - v.patience), 0.0, 1.0)
        )

        if mode == ExecutionMode.MODE_2_SYSTEM2:
            if latency_pressure <= 0.15:
                plan.num_candidates_k = cfg.default_k
                plan.horizon_h = cfg.default_h
            else:
                plan.num_candidates_k = max(
                    cfg.min_k,
                    int(round(cfg.default_k * (1.0 - 0.5 * latency_pressure))),
                )
                plan.horizon_h = max(
                    cfg.min_h,
                    int(round(cfg.default_h * (1.0 - 0.4 * latency_pressure))),
                )
            steps = int(round(6.0 - 3.0 * latency_pressure + 1.0 * packet.surprise))
            plan.ode_steps = max(1, min(6, steps))
            plan.allow_draft = bool(packet.refine)
        else:
            plan.num_candidates_k = 1
            plan.horizon_h = max(1, cfg.min_h // 2)
            plan.ode_steps = max(1, min(cfg.default_ode_steps, 2 if latency_pressure > 0.6 else 3))
            plan.allow_draft = False

        plan.use_remote_worker = bool(
            cfg.remote_worker_available
            and cfg.remote_worker_p95_rtt_ms <= cfg.remote_worker_max_rtt_ms
            and mode
            in (
                ExecutionMode.MODE_2_SYSTEM2,
                ExecutionMode.MODE_3_SYMBOLIC,
                ExecutionMode.MODE_4_MULTIMODAL,
            )
        )

        return plan

    def lobe_5_constraint_urgency(self, packet: TurnPacket) -> float:
        total = len(packet.ledger.items)
        if total == 0:
            return 0.0
        unmet = packet.ledger.violation_count
        return round(min(1.0, unmet / max(1, total) + 0.25 * unmet), 4)

    def lobe_6_meta_critic_trust(self, packet: TurnPacket) -> float:
        urgency = self.lobe_5_constraint_urgency(packet)
        trust = 0.85 - 0.35 * packet.surprise - 0.40 * urgency - 0.15 * packet.vitals.latency_debt
        return round(float(np.clip(trust, 0.05, 0.99)), 4)

    def lobe_7_consolidation_pressure(self, packet: TurnPacket) -> float:
        elapsed_ms = sum(packet.stage_timings_ms.values())
        if elapsed_ms > 0.0:
            self._last_turn_ms_by_session[packet.session_id] = elapsed_ms

        prev_pressure = self._sleep_pressure_by_session.get(packet.session_id, 0.10)
        delta = 0.05 + (0.10 if packet.plan.mode == ExecutionMode.MODE_2_SYSTEM2 else 0.02)
        pressure = float(np.clip(prev_pressure + delta, 0.0, 1.0))
        self._sleep_pressure_by_session[packet.session_id] = pressure
        packet.vitals.set(3, pressure)
        return round(pressure, 4)

    def appraise_turn(self, packet: TurnPacket) -> dict[str, float]:
        surprise = self.lobe_1_surprise(packet)
        self.lobe_2_vitals(packet)
        urgency = self.lobe_5_constraint_urgency(packet)
        trust = self.lobe_6_meta_critic_trust(packet)
        tags = self.lobe_3_somatic_tags(packet)
        self.lobe_4_executive_plan(packet)
        return {
            "surprise": surprise,
            "constraint_urgency": urgency,
            "draft_trust": trust,
            "dopamine": tags["dopamine"],
            "cortisol": tags["cortisol"],
        }
