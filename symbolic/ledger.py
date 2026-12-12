from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from muthu.core.schemas import ConstraintItem, ConstraintLedger

ConstraintPredicate = Callable[[dict[str, Any]], bool]


@dataclass
class ConstraintRule:
    """Deterministic rule registered by name so constraints can be re-evaluated."""

    rule_id: str
    kind: str  # "hard" | "soft" | "safety" | "resource"
    description: str
    predicate: ConstraintPredicate
    payload: dict[str, Any] = field(default_factory=dict)


class SymbolicLedgerEngine:
    """
    Deterministic constraint & violation evaluator for R5 safety and turn rules.
    Evaluates registered rules and existing ledger items against a context dict.
    """

    def __init__(self) -> None:
        self._rules: dict[str, ConstraintRule] = {}

    def register_rule(self, rule: ConstraintRule) -> None:
        self._rules[rule.rule_id] = rule

    def unregister_rule(self, rule_id: str) -> None:
        self._rules.pop(rule_id, None)

    def has_rule(self, rule_id: str) -> bool:
        return rule_id in self._rules

    def sync_ledger(
        self,
        ledger: ConstraintLedger,
        context: dict[str, Any] | None = None,
        rule_ids: list[str] | None = None,
    ) -> ConstraintLedger:
        """
        Evaluate registered rules (or a subset `rule_ids`) into `ledger`, updating
        `satisfied` states without wiping out manually added items not in `_rules`.
        """
        ctx = context if context is not None else {}
        target_ids = rule_ids if rule_ids is not None else list(self._rules.keys())
        existing_by_id = {item.constraint_id: item for item in ledger.items}

        for cid in target_ids:
            rule = self._rules.get(cid)
            if rule is None:
                continue
            satisfied = bool(rule.predicate(ctx))
            merged_payload = dict(rule.payload)
            merged_payload.update(ctx)
            if cid in existing_by_id:
                item = existing_by_id[cid]
                item.kind = rule.kind  # type: ignore[assignment]
                item.description = rule.description
                item.satisfied = satisfied
                item.payload = merged_payload
            else:
                ledger.items.append(
                    ConstraintItem(
                        constraint_id=rule.rule_id,
                        kind=rule.kind,  # type: ignore[arg-type]
                        description=rule.description,
                        satisfied=satisfied,
                        payload=merged_payload,
                    )
                )

        return ledger

    @staticmethod
    def violations_by_kind(ledger: ConstraintLedger) -> dict[str, list[ConstraintItem]]:
        """Group unsatisfied constraints by kind."""
        grouped: dict[str, list[ConstraintItem]] = {}
        for item in ledger.active_violations:
            grouped.setdefault(item.kind, []).append(item)
        return grouped

    @staticmethod
    def has_blocking_violation(
        ledger: ConstraintLedger,
        blocking_kinds: tuple[str, ...] = ("hard", "safety", "resource"),
    ) -> bool:
        """Return True if any active violation falls in a blocking category."""
        return any(
            not item.satisfied and item.kind in blocking_kinds for item in ledger.items
        )


def build_default_ledger_engine() -> SymbolicLedgerEngine:
    """
    Create a starter engine with basic safety, latency, and output-length rules.
    All checks are deterministic and context-driven.
    """
    engine = SymbolicLedgerEngine()

    engine.register_rule(
        ConstraintRule(
            rule_id="safety_no_exec_unverified_draft",
            kind="safety",
            description="Do not execute actions or code from an unverified provisional draft.",
            predicate=lambda ctx: not (
                bool(ctx.get("is_draft", False)) and bool(ctx.get("wants_action", False))
            ),
        )
    )

    engine.register_rule(
        ConstraintRule(
            rule_id="resource_latency_budget",
            kind="resource",
            description="Keep elapsed turn duration within target latency budget.",
            predicate=lambda ctx: (
                float(ctx.get("elapsed_ms", 0.0)) <= float(ctx.get("budget_ms", 10_000.0))
            ),
        )
    )

    engine.register_rule(
        ConstraintRule(
            rule_id="hard_max_words",
            kind="hard",
            description="Respect optional max_words cap when provided in context.",
            predicate=lambda ctx: (
                ctx.get("max_words") is None
                or len(str(ctx.get("output_text", "")).split()) <= int(ctx["max_words"])
            ),
        )
    )

    return engine
