from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal
import time
import uuid
import numpy as np


# --- Turn Lifecycle & Modes ---

class TurnPhase(str, Enum):
    PERCEIVE = "PERCEIVE"
    APPRAISE = "APPRAISE"
    ANSWER_NOW = "ANSWER_NOW"
    DELIBERATE = "DELIBERATE"
    GATE = "GATE"
    REALIZE = "REALIZE"
    REVISE = "REVISE"
    CONSOLIDATE = "CONSOLIDATE"


class ExecutionMode(str, Enum):
    MODE_0_REFLEX = "reflex"
    MODE_1_SYSTEM1 = "system1"
    MODE_2_SYSTEM2 = "system2"
    MODE_3_SYMBOLIC = "symbolic"
    MODE_4_MULTIMODAL = "multimodal"


class RevisionReason(str, Enum):
    ENERGY_GAIN = "energy_gain"
    VIOLATION_FIXED = "violation_fixed"


# --- Vitals & Homeostasis (32 Slots; Slots 15-16 = Latency Vitals) ---

VITAL_SLOTS: dict[int, str] = {
    15: "patience",
    16: "latency_debt",
}
# Slots 0..14: core homeostatic vitals (e.g., energy, cortisol, dopamine, etc.)
# Slots 17..31: reserved / zero-padded


@dataclass
class VitalsState:
    """Fixed 32-slot float32 homeostatic state vector."""
    values: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=np.float32))

    def __post_init__(self) -> None:
        arr = np.asarray(self.values, dtype=np.float32)
        if arr.shape != (32,):
            raise ValueError(f"VitalsState expects shape (32,), got {arr.shape}")
        # Keep slots 17..31 zero-padded
        arr[17:] = 0.0
        self.values = arr

    def get(self, slot: int) -> float:
        return float(self.values[slot])

    def set(self, slot: int, val: float) -> None:
        if 17 <= slot <= 31:
            raise ValueError(f"Slot {slot} is reserved and must stay zero-padded.")
        self.values[slot] = float(val)

    @property
    def patience(self) -> float:
        return float(self.values[15])

    @patience.setter
    def patience(self, val: float) -> None:
        self.values[15] = float(val)

    @property
    def latency_debt(self) -> float:
        return float(self.values[16])

    @latency_debt.setter
    def latency_debt(self, val: float) -> None:
        self.values[16] = float(val)

    def copy(self) -> VitalsState:
        return VitalsState(values=self.values.copy())


# --- Concept Tensors & World-Model Rollouts ---

@dataclass
class ConceptTensor:
    """
    Concept representation in SONAR / LCM space.
    - full: 1024-d representation (fp16/fp32)
    - matryoshka_256: optional 256-d prefix key used for fast USearch lookup
    """
    full: np.ndarray
    matryoshka_256: np.ndarray | None = None
    normed: bool = False

    def __post_init__(self) -> None:
        self.full = np.asarray(self.full, dtype=np.float32)
        if self.full.ndim != 1 or self.full.shape[0] != 1024:
            raise ValueError(f"Expected 1024-d concept vector, got shape {self.full.shape}")
        if self.matryoshka_256 is None:
            self.matryoshka_256 = self.full[:256].copy()
        else:
            self.matryoshka_256 = np.asarray(self.matryoshka_256, dtype=np.float32)
            if self.matryoshka_256.shape != (256,):
                raise ValueError(
                    f"Expected 256-d Matryoshka slice, got shape {self.matryoshka_256.shape}"
                )


@dataclass
class CandidatePlan:
    """A candidate concept trajectory proposed by base-LCM and scored during DELIBERATE."""
    candidate_id: str
    concept: ConceptTensor
    refined_concept: ConceptTensor | None = None
    critic_score: float = 0.0
    verifier_energy: float = 1.0
    violation_count: int = 0
    predicted_wall_ms: float | None = None      # World Model 3 output
    predicted_revision_prob: float | None = None  # World Model 3 output
    schema_match: str | None = None
    symbolic_payload: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# --- Constraints, Routing & Budgets ---

@dataclass
class ConstraintItem:
    constraint_id: str
    kind: Literal["hard", "soft", "safety", "resource"]
    description: str
    satisfied: bool = False
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConstraintLedger:
    """Tracks active constraints and violations for the current turn."""
    items: list[ConstraintItem] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return len(self.items) == 0

    @property
    def active_violations(self) -> list[ConstraintItem]:
        return [c for c in self.items if not c.satisfied]

    @property
    def violation_count(self) -> int:
        return len(self.active_violations)


@dataclass
class DeliberationPlan:
    """Produced by Lobe 4 during APPRAISE to govern DELIBERATE and REALIZE."""
    mode: ExecutionMode = ExecutionMode.MODE_1_SYSTEM1
    num_candidates_k: int = 8
    horizon_h: int = 12
    ode_steps: int = 4
    use_remote_worker: bool = False
    allow_draft: bool = True
    energy_epsilon: float = 0.05
    revision_delta: float = 0.10


# --- Drafts, Revisions & API Events ---

@dataclass
class DraftOutput:
    text: str
    concept: ConceptTensor | None = None
    provisional: bool = True
    verifier_energy: float = 1.0
    created_at_ms: float = field(default_factory=lambda: time.perf_counter() * 1000.0)


@dataclass
class RevisionEvent:
    turn_id: str
    reason: RevisionReason
    revised_text: str
    energy_before: float
    energy_after: float
    violations_fixed: int = 0


# --- Master Turn State ---

@dataclass
class TurnPacket:
    """Mutable state passed through the 7-phase loop in core_bus.py."""
    turn_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str = "default"
    user_text: str = ""
    is_partial_input: bool = False
    refine: bool = True
    requested_mode: ExecutionMode | None = None

    # Perception & appraisal outputs
    input_concept: ConceptTensor | None = None
    extracted_slots: dict[str, Any] = field(default_factory=dict)
    matched_schema: str | None = None
    surprise: float = 0.0
    vitals: VitalsState = field(default_factory=VitalsState)
    ledger: ConstraintLedger = field(default_factory=ConstraintLedger)
    plan: DeliberationPlan = field(default_factory=DeliberationPlan)

    # Deliberation, drafting & realization outputs
    candidates: list[CandidatePlan] = field(default_factory=list)
    selected_target_concept: ConceptTensor | None = None  # z* after TRM refinement
    draft: DraftOutput | None = None
    final_text: str | None = None
    final_concept: ConceptTensor | None = None
    verifier_energy: float = 1.0
    revision: RevisionEvent | None = None
    draft_confirmed: bool = False
    cache_hit: bool = False
    fallback_used: str | None = None

    # Timing & telemetry
    current_phase: TurnPhase = TurnPhase.PERCEIVE
    started_at_perf: float = field(default_factory=time.perf_counter)
    stage_timings_ms: dict[str, float] = field(default_factory=dict)

    def record_timing(self, stage: str, elapsed_ms: float) -> None:
        self.stage_timings_ms[stage] = self.stage_timings_ms.get(stage, 0.0) + elapsed_ms


@dataclass
class TelemetryRecord:
    """Single entry written to the P0 SQLite ring buffer."""
    turn_id: str
    phase: str
    stage: str
    mode: str
    duration_ms: float
    rss_delta_mb: float = 0.0
    cpu_steal_pct: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
    timestamp_unix: float = field(default_factory=time.time)
