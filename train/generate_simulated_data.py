"""Generate synthetic Stage-3 causal transitions for pipeline smoke tests.

This is an abstract bounded homeostasis simulator, NOT physiological or medical
data. Every output is tagged synthetic and should not be mixed into real-world
quality evaluation. Its purpose is to validate the state/action/next-state
schema and get a tiny Stage-3 training smoke set ready before GPU work.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

ACTIONS = ("rest", "hydrate", "replenish_energy", "breathe", "exercise")
TARGET = {"glucose": 0.62, "oxygen": 0.78, "water": 0.72}


def clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def transition(state: dict[str, float], action: str, rng: random.Random) -> tuple[dict[str, float], float]:
    """One abstract transition; seeded jitter avoids a purely lookup-table task."""
    delta = {"glucose": 0.0, "oxygen": 0.0, "water": 0.0}
    if action == "rest":
        delta = {"glucose": -0.025, "oxygen": 0.025, "water": -0.005}
    elif action == "hydrate":
        delta = {"glucose": 0.0, "oxygen": 0.0, "water": 0.12}
    elif action == "replenish_energy":
        delta = {"glucose": 0.10, "oxygen": 0.0, "water": -0.015}
    elif action == "breathe":
        delta = {"glucose": 0.0, "oxygen": 0.09, "water": 0.0}
    elif action == "exercise":
        delta = {"glucose": -0.075, "oxygen": -0.045, "water": -0.04}
    else:
        raise ValueError(f"unknown action: {action}")

    next_state = {
        key: clamp(state[key] + delta[key] + rng.uniform(-0.006, 0.006))
        for key in TARGET
    }
    before = sum((state[k] - TARGET[k]) ** 2 for k in TARGET)
    after = sum((next_state[k] - TARGET[k]) ** 2 for k in TARGET)
    reward = round(before - after, 6)
    return next_state, reward


def generate(output: Path, episodes: int = 256, steps: int = 32, seed: int = 42) -> int:
    if episodes < 1 or steps < 1:
        raise ValueError("episodes and steps must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as f:
        for episode in range(episodes):
            rng = random.Random(seed + episode)
            state = {key: rng.uniform(0.2, 0.9) for key in TARGET}
            for step in range(steps):
                # A simple stabilizing policy generates useful transitions,
                # while a small random-action fraction provides coverage.
                if rng.random() < 0.2:
                    action = rng.choice(ACTIONS)
                else:
                    key = max(TARGET, key=lambda k: abs(state[k] - TARGET[k]))
                    if key == "water":
                        action = "hydrate" if state[key] < TARGET[key] else "rest"
                    elif key == "oxygen":
                        action = "breathe" if state[key] < TARGET[key] else "rest"
                    else:
                        action = "replenish_energy" if state[key] < TARGET[key] else "rest"
                next_state, reward = transition(state, action, rng)
                row = {
                    "id": f"synthetic-homeostasis-{episode:06d}-{step:04d}",
                    "episode_id": f"synthetic-homeostasis-{episode:06d}",
                    "step": step,
                    "state": ", ".join(f"{key}={state[key]:.4f}" for key in TARGET),
                    "action": action,
                    "next_state": ", ".join(f"{key}={next_state[key]:.4f}" for key in TARGET),
                    "reward": reward,
                    "vitals": next_state,
                    "language": "eng_Latn",
                    "synthetic": True,
                    "simulator": "abstract_homeostasis_v1",
                }
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
                count += 1
                state = next_state
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/simulated_transitions.jsonl"))
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    count = generate(args.output, args.episodes, args.steps, args.seed)
    print(f"wrote {count} explicitly synthetic transitions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
