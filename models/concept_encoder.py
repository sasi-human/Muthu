"""
Concept encoder front-end for MUTHU (roster item 1: SONAR bridge).

Two backends behind one interface:

- `SonarBridgeEncoder`  — real Meta SONAR (text_sonar_basic_encoder, 1024-d)
  served by `models/sonar_server.py` inside the `sonar` conda env
  (fairseq2 requires <= py3.12; the runtime is py3.14, hence the bridge).
- `HashConceptEncoder`  — deterministic offline placeholder, identical
  contract (1024-d unit vector + matryoshka_256). Blueprint rule R2: every
  fast path has a fallback, so the runtime never hard-fails when the bridge
  is down.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from typing import Protocol

import numpy as np

from muthu.core.schemas import ConceptTensor

DEFAULT_BRIDGE_URL = "http://127.0.0.1:8771"
CONCEPT_DIM = 1024


class ConceptEncoder(Protocol):
    """Everything MUTHU needs from a concept encoder."""

    backend: str

    def encode(self, text: str, source_lang: str = "eng_Latn") -> ConceptTensor: ...


def _normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


class SonarBridgeEncoder:
    """Real SONAR via the local bridge; degrades to a raised error only here,
    so callers can catch and switch to the fallback encoder themselves."""

    def __init__(self, base_url: str = DEFAULT_BRIDGE_URL, timeout_s: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.backend = "sonar"
        self._health: dict | None = None

    def is_available(self) -> bool:
        try:
            with urllib.request.urlopen(
                f"{self.base_url}/health", timeout=self.timeout_s
            ) as resp:
                self._health = json.loads(resp.read().decode("utf-8"))
                return bool(self._health.get("ok"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return False

    def encode(self, text: str, source_lang: str = "eng_Latn") -> ConceptTensor:
        payload = json.dumps(
            {"texts": [text], "source_lang": source_lang}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/encode",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        if "embeddings" not in out:
            raise RuntimeError(f"sonar bridge error: {out.get('error', out)}")
        vec = _normalize(out["embeddings"][0])
        if vec.shape[0] != CONCEPT_DIM:
            raise RuntimeError(f"sonar bridge dim mismatch: {vec.shape[0]}")
        return ConceptTensor(full=vec, normed=True)


class HashConceptEncoder:
    """Offline deterministic placeholder (the previous `_unit_concept_from_text`
    behaviour, promoted to a first-class fallback backend)."""

    def __init__(self) -> None:
        self.backend = "hash_fallback"

    def is_available(self) -> bool:
        return True

    def encode(self, text: str, source_lang: str = "eng_Latn") -> ConceptTensor:
        digest = hashlib.sha256((f"{source_lang}::{text}").encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(CONCEPT_DIM).astype(np.float32)
        return ConceptTensor(full=_normalize(vec), normed=True)


class FallbackAwareEncoder:
    """Prefers the SONAR bridge; on any failure switches to the hash encoder
    for the rest of the process (sticky), so a dead bridge cannot add a
    per-turn timeout to the latency budget."""

    def __init__(
        self,
        base_url: str = DEFAULT_BRIDGE_URL,
        timeout_s: float = 5.0,
        probe_on_init: bool = True,
    ) -> None:
        self.sonar = SonarBridgeEncoder(base_url=base_url, timeout_s=timeout_s)
        self.fallback = HashConceptEncoder()
        self.backend = "sonar"
        self._sticky_fallback = not (probe_on_init and self.sonar.is_available())

    @property
    def using_fallback(self) -> bool:
        return self._sticky_fallback

    def encode(self, text: str, source_lang: str = "eng_Latn") -> ConceptTensor:
        if not self._sticky_fallback:
            try:
                return self.sonar.encode(text, source_lang=source_lang)
            except (urllib.error.URLError, TimeoutError, OSError, RuntimeError, ValueError):
                self._sticky_fallback = True
        return self.fallback.encode(text, source_lang=source_lang)


def build_concept_encoder(
    bridge_url: str = DEFAULT_BRIDGE_URL,
    timeout_s: float = 5.0,
) -> ConceptEncoder:
    """Factory used by the runtime: SONAR when reachable, hash otherwise."""
    return FallbackAwareEncoder(base_url=bridge_url, timeout_s=timeout_s)


def timed_encode(encoder: ConceptEncoder, text: str) -> tuple[ConceptTensor, float]:
    t0 = time.perf_counter()
    concept = encoder.encode(text)
    return concept, (time.perf_counter() - t0) * 1000.0
