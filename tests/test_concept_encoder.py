import unittest

import numpy as np

from muthu.models.concept_encoder import (
    DEFAULT_BRIDGE_URL,
    FallbackAwareEncoder,
    HashConceptEncoder,
    SonarBridgeEncoder,
    timed_encode,
)


class TestHashFallback(unittest.TestCase):
    def test_contract_1024_unit_vector(self) -> None:
        enc = HashConceptEncoder()
        c = enc.encode("hello world")
        self.assertEqual(c.full.shape, (1024,))
        self.assertAlmostEqual(float(np.linalg.norm(c.full)), 1.0, places=5)
        self.assertEqual(c.matryoshka_256.shape, (256,))

    def test_deterministic_per_text_and_language(self) -> None:
        enc = HashConceptEncoder()
        a = enc.encode("same text").full
        b = enc.encode("same text").full
        c = enc.encode("same text", source_lang="tam_Taml").full
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_distinct_texts_differ(self) -> None:
        enc = HashConceptEncoder()
        cos = float(
            enc.encode("alpha").full @ enc.encode("beta").full
        )
        self.assertLess(abs(cos), 0.5)


class TestFallbackAware(unittest.TestCase):
    def test_dead_bridge_degrades_sticky_to_hash(self) -> None:
        # Port 9 (discard) is unroutable locally -> immediate connection error.
        enc = FallbackAwareEncoder(
            base_url="http://127.0.0.1:9", timeout_s=0.3, probe_on_init=True
        )
        self.assertTrue(enc.using_fallback)
        c = enc.encode("fallback text")
        self.assertEqual(c.full.shape, (1024,))
        # Sticky: further calls keep using hash without re-probing the dead URL.
        _, ms = timed_encode(enc, "second")
        self.assertLess(ms, 5.0)
        self.assertTrue(enc.using_fallback)

    def test_timed_encode_returns_ms(self) -> None:
        enc = HashConceptEncoder()
        c, ms = timed_encode(enc, "timing")
        self.assertEqual(c.full.shape, (1024,))
        self.assertGreaterEqual(ms, 0.0)


class TestSonarBridgeOptional(unittest.TestCase):
    """Live-bridge tests: auto-skip when models/sonar_server.py is not running."""

    def setUp(self) -> None:
        self.sonar = SonarBridgeEncoder(base_url=DEFAULT_BRIDGE_URL, timeout_s=2.0)
        if not self.sonar.is_available():
            self.skipTest("sonar bridge not running (start models/sonar_server.py)")

    def test_encode_returns_sonar_dim(self) -> None:
        c = self.sonar.encode("bridge contract check")
        self.assertEqual(c.full.shape, (1024,))
        self.assertAlmostEqual(float(np.linalg.norm(c.full)), 1.0, places=5)

    def test_multilingual_texts_differ_but_align(self) -> None:
        en = self.sonar.encode("Good morning").full
        ta = self.sonar.encode("காலை வணக்கம்").full
        self.assertFalse(np.array_equal(en, ta))
        cos = float(en @ ta)
        self.assertGreater(cos, 0.3)


if __name__ == "__main__":
    unittest.main()
