import json
import tempfile
import unittest
from pathlib import Path

from muthu.core.schemas import ExecutionMode
from muthu.p0_harness import (
    P0_STAGES,
    REPORT_STAGES,
    run_p0_profile,
)


class TestP0Harness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # P0 gate requires 50+ turns per mode; keep the full study in one run.
        cls.report = run_p0_profile(turns_per_mode=55, db_path=":memory:")

    def test_every_mode_reaches_p0_turn_count(self) -> None:
        self.assertEqual(len(self.report.modes), 5)
        for mode_report in self.report.modes:
            self.assertEqual(mode_report.turns, 55)
            total = mode_report.stages["total_ms"]
            self.assertIsNotNone(total)
            self.assertGreaterEqual(int(total["count"]), 55)

    def test_blueprint_stages_recorded(self) -> None:
        by_mode = {m.mode: m for m in self.report.modes}

        # Sequential v0 records every P0 stage on System-1/2 turns except TTS
        # and explicit per-step ODE markers. WarmStartedAdaptiveODE owns the
        # P2 step loop now, so System-2 reports ode_step only via the warm ODE
        # replay field when `ode_step` markers are attached externally.
        for mode in ("system1", "system2"):
            stages = by_mode[mode].stages
            for stage in P0_STAGES:
                if stage in ("tts", "ode_step") and mode == "system2":
                    continue
                if stage == "tts":
                    continue
                self.assertIsNotNone(stages.get(stage), f"{mode} missing {stage}")
                self.assertGreaterEqual(int(stages[stage]["count"]), 55)

        # TTS only fires on multimodal turns.
        self.assertIsNotNone(by_mode["multimodal"].stages["tts"])
        self.assertIsNone(by_mode["system1"].stages["tts"])

        # Reflex has no cognition/generation stages.
        self.assertIsNotNone(by_mode["reflex"].stages["cache_lookup"])
        self.assertIsNone(by_mode["reflex"].stages["lobes"])

    def test_ttfs_and_percentiles(self) -> None:
        by_mode = {m.mode: m for m in self.report.modes}
        system2 = by_mode["system2"]
        self.assertIsNotNone(system2.stages["ttfs_draft"])
        self.assertIsNotNone(system2.stages["ttfs_final"])

        for stage in REPORT_STAGES:
            stats = system2.stages.get(stage)
            if stats is None:
                continue
            self.assertGreaterEqual(stats["p95"], stats["p50"])
            self.assertGreaterEqual(stats["max"], stats["p95"])

        self.assertAlmostEqual(
            by_mode["reflex"].metrics["cache_hit_rate"], 1.0, places=4
        )

    def test_report_serialises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_path, md_path = self.report.write(tmp)
            payload = json.loads(Path(json_path).read_text())
            self.assertEqual(payload["turns_per_mode"], 55)
            self.assertEqual(len(payload["modes"]), 5)
            md = Path(md_path).read_text()
            self.assertIn("Phase P0 latency profile", md)
            self.assertIn("system2", md)


if __name__ == "__main__":
    unittest.main()
