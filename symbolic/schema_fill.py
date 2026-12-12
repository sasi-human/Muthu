from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class SlotValue:
    value: Any
    confidence: float = 1.0


@dataclass
class SchemaTemplate:
    schema_id: str
    domain: str  # e.g., "sympy", "z3", "cpsat", "sql"
    required_slots: tuple[str, ...]
    template: str
    min_slot_confidence: float = 0.75
    validator: Callable[[str, dict[str, Any]], bool] | None = None


@dataclass
class SchemaFillResult:
    hit: bool
    schema_id: str | None
    domain: str | None
    rendered_payload: str | None = None
    missing_slots: list[str] = field(default_factory=list)
    low_confidence_slots: list[str] = field(default_factory=list)
    fallback_reason: str | None = None


class SchemaFillEngine:
    """
    L6 deterministic schema-fill fast path for non-LLM structured payloads.
    Falls back to the sidecar whenever no schema matches, required slots are
    missing, confidence is below threshold, or validation fails.
    """

    def __init__(self, schemas: list[SchemaTemplate] | None = None) -> None:
        self._schemas: dict[str, SchemaTemplate] = {}
        for item in schemas or self._default_schemas():
            self.register_schema(item)

    @staticmethod
    def _default_schemas() -> list[SchemaTemplate]:
        return [
            SchemaTemplate(
                schema_id="sql_select_filter",
                domain="sql",
                required_slots=("table", "columns", "predicate"),
                template="SELECT {columns} FROM {table} WHERE {predicate};",
                min_slot_confidence=0.75,
            ),
            SchemaTemplate(
                schema_id="sympy_solve_linear",
                domain="sympy",
                required_slots=("expr", "symbol"),
                template="solve(Eq({expr}, 0), Symbol('{symbol}'))",
                min_slot_confidence=0.75,
            ),
        ]

    def register_schema(self, schema: SchemaTemplate) -> None:
        self._schemas[schema.schema_id] = schema

    def unregister_schema(self, schema_id: str) -> None:
        self._schemas.pop(schema_id, None)

    def schema_ids(self) -> list[str]:
        return sorted(self._schemas.keys())

    def fill(
        self,
        schema_id: str | None,
        slots: dict[str, SlotValue | tuple[Any, float] | Any],
    ) -> SchemaFillResult:
        if not schema_id or schema_id not in self._schemas:
            return SchemaFillResult(
                hit=False,
                schema_id=schema_id,
                domain=None,
                fallback_reason="schema_not_matched",
            )

        spec = self._schemas[schema_id]
        normalized: dict[str, SlotValue] = {}
        for k, v in slots.items():
            if isinstance(v, SlotValue):
                normalized[k] = v
            elif isinstance(v, tuple) and len(v) == 2:
                normalized[k] = SlotValue(value=v[0], confidence=float(v[1]))
            else:
                normalized[k] = SlotValue(value=v, confidence=1.0)

        missing: list[str] = []
        low_conf: list[str] = []
        render_ctx: dict[str, Any] = {}

        for req_slot in spec.required_slots:
            sv = normalized.get(req_slot)
            if sv is None or sv.value is None or str(sv.value).strip() == "":
                missing.append(req_slot)
                continue
            if sv.confidence < spec.min_slot_confidence:
                low_conf.append(req_slot)
            render_ctx[req_slot] = sv.value

        # Include optional extra slots if present and confident
        for k, sv in normalized.items():
            if k not in render_ctx and sv.value is not None and sv.confidence >= spec.min_slot_confidence:
                render_ctx[k] = sv.value

        if missing:
            return SchemaFillResult(
                hit=False,
                schema_id=spec.schema_id,
                domain=spec.domain,
                missing_slots=missing,
                low_confidence_slots=low_conf,
                fallback_reason="missing_required_slots",
            )

        if low_conf:
            return SchemaFillResult(
                hit=False,
                schema_id=spec.schema_id,
                domain=spec.domain,
                missing_slots=missing,
                low_confidence_slots=low_conf,
                fallback_reason="low_slot_confidence",
            )

        try:
            rendered = spec.template.format(**render_ctx)
        except KeyError as exc:
            return SchemaFillResult(
                hit=False,
                schema_id=spec.schema_id,
                domain=spec.domain,
                fallback_reason=f"template_missing_key:{exc}",
            )

        if spec.validator is not None and not spec.validator(rendered, render_ctx):
            return SchemaFillResult(
                hit=False,
                schema_id=spec.schema_id,
                domain=spec.domain,
                rendered_payload=rendered,
                fallback_reason="validation_failed",
            )

        return SchemaFillResult(
            hit=True,
            schema_id=spec.schema_id,
            domain=spec.domain,
            rendered_payload=rendered,
        )

    def evaluate_replay(
        self,
        replay: list[tuple[str | None, dict[str, SlotValue | tuple[Any, float] | Any], str | None]],
    ) -> dict[str, float | int]:
        """
        P4 metric 11b: exact-match evaluation of schema fills against the
        sidecar reference on a replay set.

        Each item is (schema_id, slots, expected_payload). `expected_payload`
        is the sidecar/reference output for schema hits, or None when the
        correct behaviour is a fallback (miss).
        """
        hits = 0
        expected_misses = 0
        exact_matches = 0
        mismatches: list[str] = []

        for schema_id, slots, expected in replay:
            result = self.fill(schema_id, slots)
            if expected is None:
                expected_misses += 1
                if not result.hit:
                    exact_matches += 1
                else:
                    mismatches.append(f"{schema_id}: expected fallback, got hit")
                continue
            if not result.hit:
                mismatches.append(f"{schema_id}: expected hit, fell back ({result.fallback_reason})")
                continue
            hits += 1
            if result.rendered_payload == expected:
                exact_matches += 1
            else:
                mismatches.append(f"{schema_id}: payload mismatch")

        total = len(replay)
        return {
            "total": total,
            "hits": hits,
            "expected_misses": expected_misses,
            "exact_matches": exact_matches,
            "exact_match_rate": round(exact_matches / total, 4) if total else 0.0,
            "mismatch_count": len(mismatches),
            "mismatches": mismatches,  # type: ignore[dict-item]
        }
