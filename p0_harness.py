"""
P0 profiling harness for MUTHU v3.2 (Blueprint Section 8, Phase P0).

Runs 50+ turns per execution mode through the real CoreBus, records every
blueprint stage into the SQLite ring buffer, and reports p50/p95 per stage.

Stages traced (P0 contract):
    encode, route, lobes, wm, trm, ode_step, decode, tts, queue_wait
plus:
    cache_lookup (Mode 0), ttfs_draft, ttfs_final, total_ms

Usage:
    python p0_harness.py --turns 60
    python p0_harness.py --turns 60 --modes system1 system2 --out-dir artifacts
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import time
from typing import Any

# Allow `python p0_harness.py` from the repo root even though the checkout
# directory is capitalised (`Muthu`) while imports use `muthu`.
try:  # pragma: no cover - import bootstrap only
    import muthu  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import types

    _pkg = types.ModuleType("muthu")
    _pkg.__path__ = [str(Path(__file__).resolve().parent)]
    sys.modules["muthu"] = _pkg

from muthu.api.server import ChatRequest, MuthuApiService
from muthu.core.core_bus import CoreBus, _unit_concept_from_text
from muthu.core.schemas import ExecutionMode, TurnPacket
from muthu.core.telemetry import SQLiteRingBuffer
from muthu.runtime_v0 import LobesTurnHooks

P0_STAGES: tuple[str, ...] = (
    "encode",
    "route",
    "lobes",
    "wm",
    "trm",
    "ode_step",
    "decode",
    "tts",
    "queue_wait",
)
P0_MARKERS: tuple[str, ...] = ("ttfs_draft", "ttfs_final", "total_ms", "cache_lookup")
REPORT_STAGES: tuple[str, ...] = P0_STAGES + P0_MARKERS

PROMPTS: dict[ExecutionMode, tuple[str, ...]] = {
    ExecutionMode.MODE_1_SYSTEM1: (
        "Quick status of the reflex cache",
        "Summarize the last turn briefly",
        "Give me a fast one-line answer",
        "What mode is the runtime in",
        "TLDR the latency budget",
    ),
    ExecutionMode.MODE_2_SYSTEM2: (
        "Compare how energy homeostasis, constraint ledgers and multi-step deliberation interact across turns",
        "Explain why the critic and verifier must stay separate from the generator in this architecture",
        "Analyze the trade-off between ODE step count, verifier energy and perceived latency",
        "Reason through the rollback rules for the reflex cache after a regression gate failure",
        "Break down how world model three predicts wall clock and revision probability",
    ),
    ExecutionMode.MODE_3_SYMBOLIC: (
        "SELECT turn_id, elapsed_ms FROM turns WHERE elapsed_ms < 500",
        "solve for x in equation 3*x + 2 = 11",
        "SELECT stage, p95 FROM telemetry WHERE mode = 'system2'",
        "solve for x in equation x/4 + 7 = 12",
        "SELECT COUNT(*) FROM reflex_entries WHERE model_generation = 1",
    ),
    ExecutionMode.MODE_4_MULTIMODAL: (
        "Transcribe and describe this voice note about latency budgets",
        "Read this screenshot of the vitals panel aloud",
        "Describe the audio clip explaining the reflex cache",
        "Transcribe the spoken constraint ledger summary",
        "Narrate the chart showing p50 and p95 by stage",
    ),
}


@dataclass
class ModeReport:
    mode: str
    turns: int
    stages: dict[str, dict[str, float] | None]
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "turns": self.turns,
            "stages": self.stages,
            "metrics": self.metrics,
        }


@dataclass
class ProfileReport:
    turns_per_mode: int
    modes: list[ModeReport]
    generated_at_unix: float = field(default_factory=time.time)
    db_path: str = ":memory:"

    def to_dict(self) -> dict[str, Any]:
        return {
            "turns_per_mode": self.turns_per_mode,
            "generated_at_unix": self.generated_at_unix,
            "db_path": self.db_path,
            "modes": [m.to_dict() for m in self.modes],
        }

    def to_markdown(self) -> str:
        lines: list[str] = []
        lines.append("# MUTHU v3.2 - Phase P0 latency profile")
        lines.append("")
        lines.append(
            f"Turns per mode: **{self.turns_per_mode}** | "
            f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.generated_at_unix))}"
        )
        lines.append("")
        lines.append(
            "> v0 skeleton measurements: stage bodies are placeholders until the real "
            "SONAR/LCM/ODE models are attached. The harness records the real wall-clock "
            "cost of whatever code occupies each stage."
        )
        lines.append("")

        for report in self.modes:
            lines.append(f"## Mode: `{report.mode}` ({report.turns} turns)")
            lines.append("")
            lines.append("| stage | n | p50 ms | p95 ms | mean ms | max ms |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for stage in REPORT_STAGES:
                stats = report.stages.get(stage)
                if stats is None:
                    continue
                lines.append(
                    f"| {stage} | {int(stats['count'])} | {stats['p50']:.3f} | "
                    f"{stats['p95']:.3f} | {stats['mean']:.3f} | {stats['max']:.3f} |"
                )
            lines.append("")
            if report.metrics:
                lines.append("Metrics:")
                lines.append("")
                for key, value in report.metrics.items():
                    lines.append(f"- **{key}**: {value:.4f}")
                lines.append("")

        lines.append("## Gate")
        lines.append("")
        lines.append(
            "P0 gate: p50/p95 recorded for every stage above, 50+ turns per mode. "
            "These numbers replace the Section 6 projections once real models are attached."
        )
        lines.append("")
        return "\n".join(lines)

    def write(self, out_dir: str | Path) -> tuple[Path, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / "p0_profile.json"
        md_path = out / "p0_profile.md"
        json_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path


def _tagged_prompt(mode: ExecutionMode, turn_index: int) -> str:
    prompts = PROMPTS.get(mode)
    if not prompts:
        return f"P0 profiling turn {turn_index}"
    return f"{prompts[turn_index % len(prompts)]} [p0-{turn_index}]"


def _collect_stage_stats(
    buffer: SQLiteRingBuffer,
    mode: str,
) -> dict[str, dict[str, float] | None]:
    return {stage: buffer.stage_stats(stage, mode=mode) for stage in REPORT_STAGES}


def _run_bus_mode(
    mode: ExecutionMode,
    turns: int,
    buffer: SQLiteRingBuffer,
) -> tuple[list[TurnPacket], dict[str, float]]:
    hooks = LobesTurnHooks(telemetry_buffer=buffer)
    bus = CoreBus(hooks=hooks, telemetry_buffer=buffer)
    packets: list[TurnPacket] = []

    for i in range(turns):
        packet = TurnPacket(
            session_id=f"p0-{mode.value}",
            user_text=_tagged_prompt(mode, i),
            requested_mode=mode,
            refine=True,
        )
        # Tag PERCEIVE-stage rows correctly; Lobe 4 keeps the requested mode.
        packet.plan.mode = mode
        bus.run_turn(packet)
        packets.append(packet)

    revisions = sum(1 for p in packets if p.revision is not None)
    confirmed = sum(1 for p in packets if p.draft_confirmed)
    drafted = sum(1 for p in packets if p.draft is not None)
    avg_k = sum(p.plan.num_candidates_k for p in packets) / max(1, len(packets))
    avg_steps = sum(max(1, p.plan.ode_steps) for p in packets) / max(1, len(packets))
    metrics = {
        "avg_k": avg_k,
        "avg_ode_steps": avg_steps,
        "drafted_turns": float(drafted),
        "revision_turns": float(revisions),
        "revision_rate": revisions / max(1, len(packets)),
        "draft_confirmed_turns": float(confirmed),
        "cache_hits": float(sum(1 for p in packets if p.cache_hit)),
        "max_steal_pct": buffer.max_steal_pct(mode=mode.value),
    }
    return packets, metrics


def _run_reflex_mode(
    turns: int,
    buffer: SQLiteRingBuffer,
) -> tuple[MuthuApiService, dict[str, float]]:
    service = MuthuApiService(telemetry_buffer=buffer)
    prompts = [f"Reflex probe {i} [p0-{i}]" for i in range(turns)]

    # Seed verified episodes so the measured turns exercise the L1 hit path.
    for i, text in enumerate(prompts):
        in_concept = _unit_concept_from_text(text)
        out_concept = _unit_concept_from_text(text, seed_offset=7)
        service.reflex_cache.put_verified_episode(
            entry_id=f"p0-seed-{i}",
            input_concept=in_concept,
            output_concept=out_concept,
            output_text=f"[reflex] {text}",
            constraint_signature="empty_ledger",
            dopamine=0.7,
            cortisol=0.10,
            verifier_energy=0.05,
        )

    hits = 0
    for i, text in enumerate(prompts):
        response = service.handle_chat(
            ChatRequest(
                user_text=text,
                session_id=f"p0-reflex-{i}",
                mode="reflex",
            )
        )
        hits += int(response.status_code == 200)

    metrics = {
        "cache_hits": float(hits),
        "cache_hit_rate": hits / max(1, turns),
        "max_steal_pct": buffer.max_steal_pct(mode=ExecutionMode.MODE_0_REFLEX.value),
    }
    return service, metrics


def run_p0_profile(
    turns_per_mode: int = 60,
    modes: list[ExecutionMode] | None = None,
    db_path: str = ":memory:",
    max_rows: int = 200_000,
) -> ProfileReport:
    """
    Execute the P0 study: `turns_per_mode` turns for every requested mode,
    all telemetry landed in one bounded SQLite ring buffer.
    """
    if turns_per_mode < 1:
        raise ValueError("turns_per_mode must be >= 1")

    selected = modes if modes is not None else [
        ExecutionMode.MODE_0_REFLEX,
        ExecutionMode.MODE_1_SYSTEM1,
        ExecutionMode.MODE_2_SYSTEM2,
        ExecutionMode.MODE_3_SYMBOLIC,
        ExecutionMode.MODE_4_MULTIMODAL,
    ]

    buffer = SQLiteRingBuffer(db_path=db_path, max_rows=max_rows)
    mode_reports: list[ModeReport] = []
    reflex_service: MuthuApiService | None = None

    try:
        for mode in selected:
            if mode == ExecutionMode.MODE_0_REFLEX:
                reflex_service, metrics = _run_reflex_mode(turns_per_mode, buffer)
            else:
                _, metrics = _run_bus_mode(mode, turns_per_mode, buffer)

            mode_reports.append(
                ModeReport(
                    mode=mode.value,
                    turns=turns_per_mode,
                    stages=_collect_stage_stats(buffer, mode.value),
                    metrics=metrics,
                )
            )
    finally:
        if reflex_service is not None:
            # Service shares the buffer with the report; stats are already copied.
            reflex_service.close()
        else:
            buffer.close()

    return ProfileReport(
        turns_per_mode=turns_per_mode,
        modes=mode_reports,
        db_path=db_path,
    )


def _parse_modes(raw: list[str] | None) -> list[ExecutionMode] | None:
    if not raw:
        return None
    mapping = {
        "reflex": ExecutionMode.MODE_0_REFLEX,
        "system1": ExecutionMode.MODE_1_SYSTEM1,
        "system2": ExecutionMode.MODE_2_SYSTEM2,
        "symbolic": ExecutionMode.MODE_3_SYMBOLIC,
        "multimodal": ExecutionMode.MODE_4_MULTIMODAL,
    }
    out: list[ExecutionMode] = []
    for item in raw:
        key = item.lower()
        if key not in mapping:
            raise SystemExit(f"Unknown mode {item!r}; choose from {sorted(mapping)}")
        out.append(mapping[key])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MUTHU v3.2 P0 latency profile")
    parser.add_argument("--turns", type=int, default=60, help="turns per mode (P0 gate: 50+)")
    parser.add_argument("--modes", nargs="+", default=None, help="subset of modes to profile")
    parser.add_argument("--out-dir", type=str, default="artifacts")
    parser.add_argument("--db-path", type=str, default="artifacts/p0_telemetry.db")
    args = parser.parse_args()

    Path(args.db_path).parent.mkdir(parents=True, exist_ok=True)
    db_file = Path(args.db_path)
    if db_file.exists():
        db_file.unlink()

    report = run_p0_profile(
        turns_per_mode=args.turns,
        modes=_parse_modes(args.modes),
        db_path=str(db_file),
    )
    json_path, md_path = report.write(args.out_dir)
    print(report.to_markdown())
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
