from __future__ import annotations

from dataclasses import dataclass
import os
import queue
import threading
import time
from typing import Any, Callable, Sequence


@dataclass
class PipelineStats:
    items: int
    used_pipeline: bool
    wall_ms: float
    stage_time_ms: float
    fallback_reason: str | None = None

    @property
    def overlap_ms(self) -> float:
        return max(0.0, self.stage_time_ms - self.wall_ms)

    @property
    def speedup(self) -> float:
        if self.wall_ms <= 1e-9:
            return 1.0
        return self.stage_time_ms / self.wall_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "used_pipeline": self.used_pipeline,
            "wall_ms": round(self.wall_ms, 4),
            "stage_time_ms": round(self.stage_time_ms, 4),
            "overlap_ms": round(self.overlap_ms, 4),
            "speedup": round(self.speedup, 4),
            "fallback_reason": self.fallback_reason,
        }


def _pin_current_thread_to_cpu(index: int) -> int | None:
    """Best-effort L7 core pinning; returns the chosen CPU id when pinned."""
    if not hasattr(os, "sched_setaffinity") or not hasattr(os, "sched_getaffinity"):
        return None
    try:
        allowed = sorted(os.sched_getaffinity(0))
        if len(allowed) < 2:
            return None
        cpu = allowed[index % len(allowed)]
        os.sched_setaffinity(0, {cpu})
        return cpu
    except (OSError, AttributeError):
        return None


class TwoStagePipeline:
    """
    L7 bounded two-stage pipeline: concept generation on one vCPU overlaps
    SONAR decode / TTS on the other. Stage threads are pinned one-per-core when
    the OS allows it, and the Governor falls back to sequential execution when
    CPU steal time is elevated.
    """

    def __init__(self, max_queue: int = 4, pin_cores: bool = True) -> None:
        if max_queue < 1:
            raise ValueError("max_queue must be >= 1")
        self.max_queue = int(max_queue)
        self.pin_cores = bool(pin_cores)

    def run(
        self,
        items: Sequence[Any],
        generate_fn: Callable[[Any], Any],
        decode_fn: Callable[[Any], Any],
        governor: Any | None = None,
        steal_pct: float = 0.0,
    ) -> tuple[list[Any], PipelineStats]:
        """
        Process `items` through generate -> decode, overlapping consecutive
        items. Returns results in input order plus overlap statistics.
        """
        n = len(items)
        if n == 0:
            return ([], PipelineStats(items=0, used_pipeline=False, wall_ms=0.0, stage_time_ms=0.0))

        if governor is not None and not governor.should_pipeline_stages(steal_pct):
            return self._run_sequential(items, generate_fn, decode_fn, reason="steal_time_high")

        generated: queue.Queue[Any] = queue.Queue(maxsize=self.max_queue)
        stop = threading.Event()
        results: list[Any] = [None] * n
        gen_ms = [0.0] * n
        dec_ms = [0.0] * n
        failures: list[BaseException] = []

        def _put(message: Any) -> bool:
            while not stop.is_set():
                try:
                    generated.put(message, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def producer() -> None:
            if self.pin_cores:
                _pin_current_thread_to_cpu(0)
            for idx, item in enumerate(items):
                if stop.is_set():
                    break
                t0 = time.perf_counter()
                try:
                    concept = generate_fn(item)
                except BaseException as exc:  # noqa: BLE001 - forwarded to caller
                    failures.append(exc)
                    try:
                        generated.put(("error", idx, exc), timeout=1.0)
                    except queue.Full:
                        pass
                    stop.set()
                    return
                gen_ms[idx] = (time.perf_counter() - t0) * 1000.0
                if not _put(("item", idx, concept)):
                    return
            _put(None)

        def consumer() -> None:
            if self.pin_cores:
                _pin_current_thread_to_cpu(1)
            while True:
                message = generated.get()
                try:
                    if message is None:
                        return
                    kind = message[0]
                    if kind == "error":
                        return
                    _, idx, concept = message
                    t0 = time.perf_counter()
                    try:
                        output = decode_fn(concept)
                    except BaseException as exc:  # noqa: BLE001 - forwarded to caller
                        failures.append(exc)
                        stop.set()
                        return
                    dec_ms[idx] = (time.perf_counter() - t0) * 1000.0
                    results[idx] = output
                finally:
                    generated.task_done()

        wall_start = time.perf_counter()
        gen_thread = threading.Thread(target=producer, name="muthu-l7-generate", daemon=True)
        dec_thread = threading.Thread(target=consumer, name="muthu-l7-decode", daemon=True)
        gen_thread.start()
        dec_thread.start()
        gen_thread.join()
        dec_thread.join()
        wall_ms = (time.perf_counter() - wall_start) * 1000.0

        if failures:
            raise RuntimeError(f"L7 pipeline stage failed: {failures[0]}") from failures[0]

        if any(value is None for value in results):
            raise RuntimeError("L7 pipeline completed with missing results")

        stats = PipelineStats(
            items=n,
            used_pipeline=True,
            wall_ms=wall_ms,
            stage_time_ms=sum(gen_ms) + sum(dec_ms),
        )
        return (results, stats)

    @staticmethod
    def _run_sequential(
        items: Sequence[Any],
        generate_fn: Callable[[Any], Any],
        decode_fn: Callable[[Any], Any],
        reason: str,
    ) -> tuple[list[Any], PipelineStats]:
        results: list[Any] = []
        stage_ms = 0.0
        wall_start = time.perf_counter()
        for item in items:
            t0 = time.perf_counter()
            concept = generate_fn(item)
            t1 = time.perf_counter()
            results.append(decode_fn(concept))
            t2 = time.perf_counter()
            stage_ms += (t1 - t0) * 1000.0 + (t2 - t1) * 1000.0
        wall_ms = (time.perf_counter() - wall_start) * 1000.0
        return (
            results,
            PipelineStats(
                items=len(items),
                used_pipeline=False,
                wall_ms=wall_ms,
                stage_time_ms=stage_ms,
                fallback_reason=reason,
            ),
        )
