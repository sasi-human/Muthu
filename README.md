# MUTHU v3.2 - Latency-Calibrated Cognitive Runtime

Implementation workspace for the MUTHU blueprint (v3.2 delta to v3.1).
Design principle: **think small, speak big** - the cognitive modules reason,
the expensive generator only realizes the result.

## Layout

| Path | Purpose |
|---|---|
| `core/` | turn bus, schemas, telemetry ring buffer, runtime governor |
| `lobes/` | deterministic Lobes 1-7 (vitals, surprise, executive plan) |
| `symbolic/` | constraint ledger and L6 schema-fill fast path |
| `memory/` | L1 reflex concept cache, L11 templated realizer |
| `api/` | framework-free chat/SSE/vitals service layer |
| `train/` | L4 distillation + public-corpus prep, SONAR raw/unit shards, Meta LCM Parquet export, Kaggle bundle |
| `data/` | Training curriculum, empty source manifest, and data/provenance instructions |
| `models/` | SONAR bridge server + concept-encoder front-end (real 1024-d embeddings, hash fallback) |
| `p0_harness.py` | Phase P0 per-stage latency profile |
| `phase0_tracer.py` | standalone stdlib tracer used for the first P0 pass |
| `docs/runtime_tuning.md` | P1 runtime tuning checklist, L7/L8 operating notes |
| `docs/kaggle_mimir_finetune.md` | Mimir-1.6B-Instruct Kaggle fine-tuning plan and model-size accounting |

## Phase P0 - latency profile

The blueprint's first gate: per-stage tracing (`encode`, `route`, `lobes`,
`wm`, `trm`, `ode_step`, `decode`, `tts`, `queue_wait`) logged to the SQLite
ring buffer, **50+ turns per mode**, p50/p95 recorded.

```bash
cd Muthu

# Full study: 60 turns in each of the 5 modes
python p0_harness.py --turns 60

# Fast subset while iterating
python p0_harness.py --turns 5 --modes system1 system2

# Outputs
#   artifacts/p0_telemetry.db
#   artifacts/p0_profile.json
#   artifacts/p0_profile.md
```

The report also includes TTFS for the provisional draft and the final answer
(metric 9), cache hit rate (Mode 0), revision rate (metric 10), average K and
average ODE step count.

> P0 numbers from the current v0 skeleton are placeholder-module timings. When
> the SONAR/LCM/ODE models are attached, the same harness records their real
> wall-clock cost without changing the report contract.

## Tests

```bash
python run_tests.py
```

The helper aliases the `Muthu` checkout directory to the `muthu` package, so
tests work on case-sensitive filesystems without installing. Alternatively:

```bash
pip install -e .
python -m unittest discover -s tests
```

## Status against the v3.2 build order

| Phase | Deliverable | Status |
|---|---|---|
| P0 | per-stage tracing harness, 50+ turns/mode, p50/p95 | harness + full 60-turn study complete |
| P1 | L8 quiescence, L7 pipeline, runtime tuning checklist | L8 wired into CoreBus; L7 `TwoStagePipeline` with governor fallback; checklist written. Decoder attach point remains |
| P2 | L3 warm-started adaptive ODE, L2 deliberation-first | implemented with `WarmStartedAdaptiveODE`, System-2 latency reduced to p50=24.12ms, avg 1 ODE step |
| P3 | L5 anytime protocol, revision metrics, API events | draft/revision/draft-confirmed/final SSE implemented; TTFS turn markers + revision win-rate vitals added |
| P4 | L1 reflex cache, L11 realizer, L6 schema fill | implemented; P4 gates added: `wrong_reuse_rate` (0 on constraint-bearing replay) + `SchemaFillEngine.evaluate_replay` exact-match 1.0 |
| P5 | L9 incremental perception, L10 stateful context, L12 relay | governor primitives + `BurstRelayPolicy` (core/relay.py): RTT p95 tracking, forced-disconnect/local-fallback tests pass |
| P6 | L4 few-step distillation | training script + exported 1-step checkpoint present |
