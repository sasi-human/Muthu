import unittest
import os
import sqlite3
from phase0_tracer import Phase0Tracer

class TestPhase0Tracer(unittest.TestCase):
    def setUp(self):
        self.db_name = "test_tracer.db"
        # Use a large max_size by default to avoid eviction during math tests
        self.tracer = Phase0Tracer(db_path=self.db_name, max_size=100)

    def tearDown(self):
        self.tracer.close()
        if os.path.exists(self.db_name):
            os.remove(self.db_name)

    def test_ring_buffer_eviction(self):
        # Create a new tracer with small max_size for this specific test
        small_tracer = Phase0Tracer(db_path=self.db_name, max_size=5)
        for i in range(10):
            small_tracer.record({"encode": float(i), "total_ms": float(i)})
        
        with sqlite3.connect(self.db_name) as conn:
            count = conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]
            self.assertEqual(count, 5)
            
            rows = conn.execute("SELECT encode FROM traces ORDER BY rowid ASC").fetchall()
            values = [r[0] for r in rows]
            self.assertEqual(values, [5.0, 6.0, 7.0, 8.0, 9.0])
        small_tracer.close()

    def test_p50_p95_math(self):
        # Insert 10 values: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
        for i in range(1, 11):
            self.tracer.record({"encode": float(i), "total_ms": float(i)})
        
        summary = self.tracer.get_summary()
        # n=10
        # p50 index = int(10 * 0.5) = 5 -> values[5] = 6.0
        # p95 index = int(10 * 0.95) = 9 -> values[9] = 10.0
        self.assertEqual(summary["encode"]["p50"], 6.0)
        self.assertEqual(summary["encode"]["p95"], 10.0)

    def test_stage_recording(self):
        stages = {
            "encode": 1.0, "route": 2.0, "lobes": 3.0, "wm": 4.0, 
            "trm": 5.0, "ode_step": 6.0, "decode": 7.0, "tts": 8.0, 
            "queue_wait": 9.0, "steal_time": 10.0, "total_ms": 11.0
        }
        self.tracer.record(stages)
        summary = self.tracer.get_summary()
        for stage, val in stages.items():
            self.assertEqual(summary[stage]["p50"], val)

if __name__ == "__main__":
    unittest.main()
