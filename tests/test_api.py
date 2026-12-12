import json
import unittest

from muthu.api.server import ChatRequest, MuthuApiService


class TestMuthuApiService(unittest.TestCase):
    def test_reflex_miss_204_then_hit_200(self) -> None:
        svc = MuthuApiService(worker_rtt_ms=145.0)
        try:
            prompt = "Summarize constraint satisfaction in two sentences"

            # Cache is cold: reflex mode must return 204 No Content
            miss_resp = svc.handle_chat(ChatRequest(user_text=prompt, mode="reflex"))
            self.assertEqual(miss_resp.status_code, 204)
            self.assertIsNone(miss_resp.final_text)
            self.assertEqual(miss_resp.events, [])

            # Run a standard turn so an eligible episode is stored in L1 cache
            run_resp = svc.handle_chat(
                ChatRequest(
                    user_text=prompt,
                    session_id="api_sess",
                    refine=True,
                )
            )
            self.assertEqual(run_resp.status_code, 200)
            self.assertGreater(svc.reflex_cache.count(), 0)

            # Now reflex lookup on the same prompt should hit and return 200
            hit_resp = svc.handle_chat(ChatRequest(user_text=prompt, mode="reflex"))
            self.assertEqual(hit_resp.status_code, 200)
            self.assertEqual(hit_resp.mode_used, "reflex")
            self.assertIsNotNone(hit_resp.final_text)
            self.assertTrue(hit_resp.metadata.get("cache_hit"))
            self.assertEqual(hit_resp.events[-1]["data"]["provisional"], False)
        finally:
            svc.close()

    def test_refine_flag_and_sse_events(self) -> None:
        svc = MuthuApiService()
        try:
            long_prompt = (
                "Compare how homeostatic energy, constraint ledgers, and multi-step "
                "deliberation interact across turns in a modular runtime"
            )

            # refine=True emits draft + revision/confirmation + final
            resp_refine = svc.handle_chat(
                ChatRequest(user_text=long_prompt, session_id="s_refine", refine=True)
            )
            self.assertEqual(resp_refine.status_code, 200)
            event_names = [ev["event"] for ev in resp_refine.events]
            self.assertIn("draft", event_names)
            self.assertEqual(event_names[-1], "final")

            draft_ev = next(ev for ev in resp_refine.events if ev["event"] == "draft")
            self.assertTrue(draft_ev["data"]["provisional"])

            names = [ev["event"] for ev in resp_refine.events]
            self.assertLess(names.index("draft") if "draft" in names else -1, names.index("final"))
            if "revision" in names:
                self.assertEqual(names[names.index("revision") + 1], "final")
            elif "draft_confirmed" in names:
                self.assertEqual(names[names.index("draft_confirmed") + 1], "final")

            final_ev = resp_refine.events[-1]
            self.assertFalse(final_ev["data"]["provisional"])
            self.assertIn("ttfs_draft_ms", final_ev["data"])
            self.assertIn("ttfs_final_ms", final_ev["data"])

            frames = resp_refine.to_sse_frames()
            self.assertEqual(len(frames), len(resp_refine.events))
            parsed_first = json.loads(frames[0].split("data: ", 1)[1].strip())
            self.assertTrue(parsed_first["provisional"])

            # refine=False suppresses provisional draft event
            resp_no_refine = svc.handle_chat(
                ChatRequest(user_text=long_prompt, session_id="s_no_refine", refine=False)
            )
            no_refine_names = [ev["event"] for ev in resp_no_refine.events]
            self.assertNotIn("draft", no_refine_names)
            self.assertEqual(no_refine_names[-1], "final")
        finally:
            svc.close()

    def test_vitals_endpoint_snapshot(self) -> None:
        svc = MuthuApiService(worker_rtt_ms=210.5)
        try:
            svc.handle_chat(ChatRequest(user_text="Quick status check", session_id="v_sess"))
            vitals = svc.get_vitals()
            for key in (
                "patience",
                "latency_debt",
                "cache_hit_rate",
                "revision_rate",
                "revision_win_rate",
                "deliberate_turns",
                "revision_turns",
                "worker_rtt_ms",
            ):
                self.assertIn(key, vitals)
            self.assertEqual(vitals["worker_rtt_ms"], 210.5)
            self.assertGreaterEqual(vitals["total_turns"], 1)
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
