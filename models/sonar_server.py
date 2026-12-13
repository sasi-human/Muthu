"""
SONAR bridge server (runs inside the `sonar` conda env, Python 3.12).

The main MUTHU runtime is Python 3.14; fairseq2 wheels top out at 3.12.
This persistent HTTP server keeps the SONAR text encoder warm so the runtime
pays only per-call encode latency, and it is exactly the shape the HF Space
deployment needs (one process owns the model, clients stay thin).

Usage (sonar env):
    python models/sonar_server.py --port 8771

Endpoints:
    GET  /health -> {"ok": true, "dim": 1024}
    POST /encode {"texts": [...], "source_lang": "eng_Latn"}
              -> {"embeddings": [[1024 floats], ...], "ms": <float>}
"""
from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline

DEFAULT_PORT = 8771
MAX_BATCH = 64
MAX_TEXT_CHARS = 2048

_ENCODER_NAME = "text_sonar_basic_encoder"
_TOKENIZER_NAME = "text_sonar_basic_encoder"

_state: dict[str, object] = {}


def _load_pipeline() -> TextToEmbeddingModelPipeline:
    t0 = time.perf_counter()
    pipe = TextToEmbeddingModelPipeline(
        encoder=_ENCODER_NAME,
        tokenizer=_TOKENIZER_NAME,
    )
    # Warmup: first real call also JITs fairseq2 batching paths.
    pipe.predict(["warmup"], source_lang="eng_Latn")
    _state["dim"] = int(pipe.predict(["dim"], source_lang="eng_Latn").shape[1])
    _state["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return pipe


class SonarHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:  # quiet by default
        pass

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib API
        if self.path == "/health":
            self._send_json(
                200,
                {"ok": True, "dim": _state.get("dim"), "encoder": _ENCODER_NAME},
            )
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - stdlib API
        if self.path != "/encode":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": "invalid json"})
            return

        texts = req.get("texts")
        if not isinstance(texts, list) or not texts or len(texts) > MAX_BATCH:
            self._send_json(400, {"error": f"texts must be 1..{MAX_BATCH} strings"})
            return
        clean = [str(t)[:MAX_TEXT_CHARS] for t in texts]
        source_lang = str(req.get("source_lang", "eng_Latn"))

        pipe: TextToEmbeddingModelPipeline = _state["pipe"]  # type: ignore[assignment]
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                vec = pipe.predict(clean, source_lang=source_lang)
        except Exception as exc:  # noqa: BLE001 - report, never crash the bridge
            self._send_json(500, {"error": f"encode failed: {exc}"})
            return
        ms = round((time.perf_counter() - t0) * 1000.0, 3)

        emb = np.asarray(vec, dtype=np.float32)
        self._send_json(
            200,
            {
                "embeddings": emb.tolist(),
                "dim": int(emb.shape[1]),
                "norms": np.linalg.norm(emb, axis=1).round(6).tolist(),
                "ms": ms,
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="MUTHU SONAR bridge server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    print("loading SONAR text encoder...", flush=True)
    _state["pipe"] = _load_pipeline()
    print(
        f"SONAR ready: dim={_state.get('dim')} "
        f"load_ms={_state.get('load_ms')} on {args.host}:{args.port}",
        flush=True,
    )

    server = ThreadingHTTPServer((args.host, args.port), SonarHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
