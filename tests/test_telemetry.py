import tempfile
import unittest
from pathlib import Path
import numpy as np

from muthu.core.schemas import (
    ExecutionMode,
    TelemetryRecord,
    TurnPacket,
    TurnPhase,
)
from muthu.core.telemetry import (
    SQLiteRingBuffer,
    compute_steal_pct,
    record_marker,
    get_rss_mb,
    read_cpu_steal_ticks,
    stage_timer,
)


class TestTelemetry(unittest.TestCase):
    def test_rss_and_steal_helpers(self) -> None:
        rss = get_rss_mb()
        self.assertGreater(rss, 0.0)

        steal_before = read_cpu_steal_ticks()
        steal_after = (steal_before[0] + 5, steal_before[1] + 100)
        self.assertAlmostEqual(compute_steal_pct(steal_before, steal_after), 5.0, places=4)

        # Zero or negative deltas should safely return 0.0
        self.assertEqual(compute_steal_pct((10, 100), (10, 100)), 0.0)
        self.assertEqual(compute_steal_pct((20, 100), (10, 120)), 0.0)

    def test_ring_buffer_trimming_and_percentiles(self) -> None:
        buf = SQLiteRingBuffer(db_path=":memory:", max_rows=5)
        try:
            durations = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
            for idx, dur in enumerate(durations):
                rec = TelemetryRecord(
                    turn_id=f"turn-{idx}",
                    phase=TurnPhase.DELIBERATE.value,
                    stage="world_model",
                    mode=ExecutionMode.MODE_2_SYSTEM2.value,
                    duration_ms=dur,
                    rss_delta_mb=0.5,
                    cpu_steal_pct=0.0,
                    extra={"step": idx},
                )
                buf.append(rec)

            # Should keep only the newest 5 records (durations 30..70)
            self.assertEqual(buf.count(), 5)
            latest = buf.recent(limit=2)
            self.assertEqual(len(latest), 2)
            self.assertEqual(latest[0]["turn_id"], "turn-6")
            self.assertEqual(latest[0]["extra"]["step"], 6)

            p50 = buf.percentile_ms("world_model", mode="system2", pct=50.0)
            p95 = buf.percentile_ms("world_model", mode="system2", pct=95.0)
            self.assertIsNotNone(p50)
            self.assertIsNotNone(p95)
            self.assertGreaterEqual(p95, p50)
            self.assertIsNone(buf.percentile_ms("nonexistent_stage"))

            with self.assertRaises(ValueError):
                buf.percentile_ms("world_model", pct=150.0)
        finally:
            buf.close()

    def test_marker_for_turn(self) -> None:
        packet = TurnPacket(user_text="turn marker")
        buf = SQLiteRingBuffer(db_path=":memory:", max_rows=100)
        try:
            record_marker(packet, "ttfs_draft", 12.3456, buffer=buf)
            record_marker(packet, "ttfs_final", 45.6789, buffer=buf)
            self.assertEqual(buf.marker_for_turn(packet.turn_id, "ttfs_draft"), 12.3456)
            self.assertEqual(buf.marker_for_turn(packet.turn_id, "ttfs_final"), 45.6789)
            self.assertIsNone(buf.marker_for_turn("missing", "ttfs_draft"))
        finally:
            buf.close()

    def test_stage_timer_records_packet_and_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "telemetry.db"
            buf = SQLiteRingBuffer(db_path=db_file, max_rows=100)
            try:
                pkt = TurnPacket(user_text="hello")
                pkt.current_phase = TurnPhase.PERCEIVE
                pkt.plan.mode = ExecutionMode.MODE_1_SYSTEM1

                with stage_timer(pkt, "sonar_encode", buffer=buf, extra={"cached": False}) as meta:
                    _ = np.ones((256, 256), dtype=np.float32) @ np.ones((256, 256), dtype=np.float32)
                    meta["tokens"] = 12

                self.assertIn("sonar_encode", pkt.stage_timings_ms)
                self.assertGreaterEqual(pkt.stage_timings_ms["sonar_encode"], 0.0)
                self.assertEqual(buf.count(), 1)

                rows = buf.recent(limit=1)
                self.assertEqual(rows[0]["stage"], "sonar_encode")
                self.assertEqual(rows[0]["extra"]["cached"], False)
                self.assertEqual(rows[0]["extra"]["tokens"], 12)
            finally:
                buf.close()

    def test_invalid_ring_buffer_max_rows(self) -> None:
        with self.assertRaises(ValueError):
            SQLiteRingBuffer(max_rows=0)


if __name__ == "__main__":
    unittest.main()
