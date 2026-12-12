from __future__ import annotations

from dataclasses import dataclass, field
import os
import threading
import time
from typing import Any, Callable


@dataclass
class _Task:
    name: str
    fn: Callable[..., Any]
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    submitted_at_unix: float = field(default_factory=time.time)


class BackgroundWorkQueue:
    """
    L8 REST-phase work queue.

    While a turn is TURN_ACTIVE, maintenance work (reading loop, consolidation
    flush, CommitScheduler, malloc_trim) is deferred. The queue is drained only
    after the turn, in the REST phase, and failed tasks never break the turn.
    """

    def __init__(self, max_deferred: int = 64) -> None:
        if max_deferred < 1:
            raise ValueError("max_deferred must be >= 1")
        self.max_deferred = int(max_deferred)
        self._lock = threading.Lock()
        self._tasks: list[_Task] = []
        self._dropped: int = 0
        self._executed: int = 0
        self._failures: int = 0
        self._last_error: str | None = None

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._tasks)

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    @property
    def executed(self) -> int:
        with self._lock:
            return self._executed

    @property
    def failures(self) -> int:
        with self._lock:
            return self._failures

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def submit(self, name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
        """Queue work. Returns False when the queue is full (task is dropped)."""
        with self._lock:
            if len(self._tasks) >= self.max_deferred:
                self._dropped += 1
                return False
            self._tasks.append(_Task(name=name, fn=fn, args=args, kwargs=kwargs))
            return True

    def drain(self, max_nice: bool = True) -> list[str]:
        """
        Run every deferred task in submission order and return their names.
        Call only when TURN_ACTIVE is false (REST phase).

        Tasks run on a short-lived REST thread so lowering its priority cannot
        leave the main turn thread reniced (unprivileged processes cannot raise
        priority back on Linux).
        """
        with self._lock:
            tasks = self._tasks
            self._tasks = []

        if not tasks:
            return []

        names: list[str] = []

        def _run() -> None:
            if max_nice:
                _lower_thread_priority(19)
            for task in tasks:
                names.append(task.name)
                try:
                    task.fn(*task.args, **task.kwargs)
                except Exception as exc:  # noqa: BLE001 - REST work must not break a turn
                    with self._lock:
                        self._failures += 1
                        self._last_error = f"{task.name}: {exc}"
                finally:
                    with self._lock:
                        self._executed += 1

        if max_nice:
            worker = threading.Thread(target=_run, name="muthu-rest-drain", daemon=True)
            worker.start()
            worker.join()
        else:
            _run()
        return names

    def clear(self) -> None:
        with self._lock:
            self._tasks.clear()


def _lower_thread_priority(nice_value: int) -> bool:
    """Best-effort per-thread nice +19 on Linux; the worker thread is short-lived."""
    if not hasattr(os, "setpriority") or not hasattr(os, "PRIO_PROCESS"):
        return False
    try:
        tid = threading.get_native_id()
        os.setpriority(os.PRIO_PROCESS, tid, nice_value)
        return True
    except (OSError, PermissionError):
        return False
