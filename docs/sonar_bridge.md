# SONAR Bridge (Roster Item 1) — Operations

Real Meta SONAR `text_sonar_basic_encoder` (1024-d concept space, English +
Tamil via the 200-language tokenizer) attached to the MUTHU runtime.

## Why a side-env bridge

- Runtime: Python 3.14. `fairseq2` (SONAR's engine): wheels stop at 3.12.
- Bridge: `sonar` conda env (`python=3.12`) + `sonar-space==0.5.0` +
  `fairseq2==0.8.1` + conda-forge `libsndfile`.
- The runtime stays 3.14; the model owns one warm process.

## Run

```bash
# one-time (already done on this studio)
conda create -n sonar python=3.12 -y
conda activate sonar && pip install 'sonar-space==0.5.0'
conda install -c conda-forge libsndfile -y

# serve (checkpoint auto-downloads to ~/.cache/fairseq2 on first start)
conda activate sonar
python models/sonar_server.py --port 8771
```

Runtime side (no conda needed):

```python
from muthu.models.concept_encoder import build_concept_encoder

encoder = build_concept_encoder()          # SONAR if reachable, hash fallback
hooks = LobesTurnHooks(encoder=encoder)    # or MuthuApiService(encoder=encoder)
```

If the bridge dies mid-run, `FallbackAwareEncoder` degrades **sticky** to the
deterministic hash encoder on the first failed call — no per-turn timeout tax
(R2: every fast path has a fallback).

## Measured (this studio, shared vCPUs, batch=1)

| Path | p50 | p95 | Note |
|---|---:|---:|---|
| SONAR bridge (warm) | 435 ms | 838 ms | fp32 CPU, py3.12 process |
| Hash fallback | 0.03 ms | — | offline dev only |
| Full turn w/ SONAR | — | — | TTFS final 506 ms, encode 492 ms |

Blueprint projection was 60–110 ms on the target Space CPU. Gap is real and
expected to narrow with the roster's "ONNX INT8 quantized" step:

1. Export `text_sonar_basic_encoder` to ONNX (fairseq2 → torch.onnx).
2. INT8 dynamic quantization; `onnxruntime` with `PERFORMANCE_HINT=LATENCY`,
   `NUM_STREAMS=1`, intra-op threads 1 (Section 3.3 checklist).
3. Re-run `p0_harness.py --turns 60` and compare the `encode` row.

## First real-embedding results

- cos(en "Hello, how are you?", ta "வணக்கம்...") = 0.6505 — cross-lingual
  alignment present, embeddings not degenerate.
- L1 reflex cache **hit on a real SONAR concept** in the API e2e check:
  turn 1 verified + stored, turn 2 Mode 0 probe → 200 with `cache_hit`.
  P4 replay-set gates can now run against true embeddings.
- SONAR outputs are not unit-norm (≈0.20); the client normalizes to satisfy
  the `ConceptTensor`/cosine-surprise contract.

## What still needs the HF token

- LCM backbone checkpoints (roster item 2) — gated Meta download.
- `Qwen2.5-Coder-0.5B` sidecar (roster item 6).
- `hf auth login` then re-run the attachment plan.
