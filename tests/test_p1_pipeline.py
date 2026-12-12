import time
import unittest

from muthu.core.core_bus import CoreBus, MockTurnHooks
from muthu.core.governor import GovernorConfig, RuntimeGovernor
from muthu.core.pipeline import TwoStagePipeline
from muthu.core.quiescence import BackgroundWorkQueue
from muthu.core.schemas import TurnPacket


class TestL8Quiescence(unittest.TestCase):
    def test_deferred_work_runs_only_in_rest_phase(self) -> None:
        governor = RuntimeGovernor()
        queue = BackgroundWorkQueue()
        bus = CoreBus(hooks=MockTurnHooks(), governor=governor, background_queue=queue)

        ran: list[str] = []
        accepted: list[bool] = []

        class DeferringHooks(MockTurnHooks):
            def consolidate(self, packet: TurnPacket) -> None:
                accepted.append(bus.defer_background_task("commit_flush", ran.append, "flush"))
                # The deferred task must not execute inside TURN_ACTIVE.
                self_ran_inside = list(ran)
                assert self_ran_inside == []
                super().consolidate(packet)

        bus.hooks = DeferringHooks()
        packet = TurnPacket(user_text="defer this maintenance")
        bus.run_turn(packet)

        self.assertEqual(accepted, [True])
        self.assertEqual(ran, ["flush"])
        self.assertFalse(governor.turn_active)
        self.assertIn("rest_drain", packet.stage_timings_ms)
        self.assertEqual(queue.executed, 1)

        # Outside a turn there is no TURN_ACTIVE, so deferral is refused.
        self.assertFalse(bus.defer_background_task("malloc_trim", lambda: None))

    def test_failed_rest_task_does_not_break_turn(self) -> None:
        governor = RuntimeGovernor()
        queue = BackgroundWorkQueue()
        bus = CoreBus(hooks=MockTurnHooks(), governor=governor, background_queue=queue)

        class FailingHooks(MockTurnHooks):
            def consolidate(self, packet: TurnPacket) -> None:
                bus.defer_background_task("broken_flush", lambda: (_ for _ in ()).throw(RuntimeError("disk")))
                super().consolidate(packet)

        bus.hooks = FailingHooks()
        packet = TurnPacket(user_text="still answer")
        bus.run_turn(packet)

        self.assertIn("still answer", packet.final_text or "")
        self.assertEqual(queue.failures, 1)
        self.assertIn("broken_flush", queue.last_error or "")

    def test_queue_cap_and_priority_restore(self) -> None:
        queue = BackgroundWorkQueue(max_deferred=1)
        self.assertTrue(queue.submit("one", lambda: None))
        self.assertFalse(queue.submit("two", lambda: None))
        self.assertEqual(queue.dropped, 1)
        self.assertEqual(queue.drain(), ["one"])

    def test_turn_active_cleared_when_phase_raises(self) -> None:
        governor = RuntimeGovernor()
        bus = CoreBus(hooks=MockTurnHooks(), governor=governor)

        class RaisingHooks(MockTurnHooks):
            def gate(self, packet: TurnPacket) -> None:
                raise RuntimeError("phase failure")

        bus.hooks = RaisingHooks()
        with self.assertRaises(RuntimeError):
            bus.run_turn(TurnPacket(user_text="fail"))
        self.assertFalse(governor.turn_active)


class TestL7Pipeline(unittest.TestCase):
    def test_overlap_preserves_order(self) -> None:
        pipeline = TwoStagePipeline(max_queue=2, pin_cores=False)
        events: list[tuple[str, int]] = []

        def generate(item: int) -> int:
            time.sleep(0.02)
            events.append(("generate", item))
            return item * 2

        def decode(concept: int) -> int:
            time.sleep(0.02)
            events.append(("decode", concept))
            return concept + 1

        results, stats = pipeline.run(list(range(6)), generate, decode)

        self.assertEqual(results, [1, 3, 5, 7, 9, 11])
        self.assertTrue(stats.used_pipeline)
        self.assertLess(stats.wall_ms, stats.stage_time_ms)
        self.assertGreater(stats.overlap_ms, 0.0)

        first_decode = next(i for i, (kind, _) in enumerate(events) if kind == "decode")
        last_generate = max(i for i, (kind, _) in enumerate(events) if kind == "generate")
        self.assertLess(first_decode, last_generate)

    def test_governor_falls_back_to_sequential_on_steal(self) -> None:
        pipeline = TwoStagePipeline(max_queue=2, pin_cores=False)
        governor = RuntimeGovernor(GovernorConfig(max_steal_pct_for_pipeline=5.0))

        results, stats = pipeline.run(
            [1, 2, 3],
            generate_fn=lambda x: x + 10,
            decode_fn=lambda x: x * 2,
            governor=governor,
            steal_pct=12.0,
        )

        self.assertEqual(results, [22, 24, 26])
        self.assertFalse(stats.used_pipeline)
        self.assertEqual(stats.fallback_reason, "steal_time_high")

    def test_pipeline_propagates_stage_failure_without_hanging(self) -> None:
        pipeline = TwoStagePipeline(max_queue=1, pin_cores=False)

        def generate(item: int) -> int:
            if item == 3:
                raise ValueError("bad concept")
            return item

        with self.assertRaises(RuntimeError):
            pipeline.run(list(range(6)), generate, lambda x: x)

    def test_empty_input(self) -> None:
        pipeline = TwoStagePipeline(pin_cores=False)
        results, stats = pipeline.run([], lambda x: x, lambda x: x)
        self.assertEqual(results, [])
        self.assertEqual(stats.items, 0)


if __name__ == "__main__":
    unittest.main()
