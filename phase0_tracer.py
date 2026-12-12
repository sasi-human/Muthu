import sqlite3
import statistics
import time

class Phase0Tracer:
    def __init__(self, db_path=":memory:", max_size=500):
        self.db_path = db_path
        self.max_size = max_size
        self.stages = [
            "encode", "route", "lobes", "wm", "trm", 
            "ode_step", "decode", "tts", "queue_wait", 
            "steal_time", "total_ms"
        ]
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_db()

    def _init_db(self):
        with self.conn:
            self.conn.execute("DROP TABLE IF EXISTS traces")
            cols = ", ".join([f"{s} REAL" for s in self.stages])
            self.conn.execute(f"CREATE TABLE traces ({cols})")

    def record(self, stages_dict):
        row = []
        for stage in self.stages:
            row.append(stages_dict.get(stage, None))
            
        cols = ", ".join(self.stages)
        placeholders = ", ".join(["?"] * len(self.stages))
        
        with self.conn:
            self.conn.execute(f"INSERT INTO traces ({cols}) VALUES ({placeholders})", row)
            # Corrected the string concatenation and f-string syntax
            eviction_query = f"DELETE FROM traces WHERE rowid IN (SELECT rowid FROM traces ORDER BY rowid DESC LIMIT -1 OFFSET {self.max_size})"
            self.conn.execute(eviction_query)

    def get_summary(self):
        summary = {}
        cursor = self.conn.cursor()
        for stage in self.stages:
            cursor.execute(f"SELECT {stage} FROM traces")
            values = [row[0] for row in cursor.fetchall() if row[0] is not None]
            if not values:
                summary[stage] = {"p50": 0.0, "p95": 0.0}
                continue
            
            values.sort()
            n = len(values)
            p50 = values[int(n * 0.5)]
            p95 = values[int(n * 0.95) if n > 1 else 0]
            summary[stage] = {"p50": float(p50), "p95": float(p95)}
        return summary

    def close(self):
        self.conn.close()

if __name__ == "__main__":
    tracer = Phase0Tracer(max_size=10)
    print("Running self-test...")
    try:
        for i in range(15):
            tracer.record({
                "encode": i * 1.0,
                "route": i * 0.5,
                "lobes": i * 2.0,
                "wm": i * 0.1,
                "trm": i * 0.2,
                "ode_step": i * 0.3,
                "decode": i * 0.4,
                "tts": i * 0.5,
                "queue_wait": i * 0.6,
                "steal_time": i * 0.7,
                "total_ms": i * 5.0
            })
        summary = tracer.get_summary()
        print("Summary (should show max 10 entries worth of data):")
        for stage, stats in summary.items():
            print(f"{stage}: p50={stats['p50']:.2f}, p95={stats['p95']:.2f}")
        cursor = tracer.conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM traces")
        count = cursor.fetchone()[0]
        print(f"Count: {count} (Expected: 10)")
        assert count == 10
        print("Self-test passed!")
    finally:
        tracer.close()
