# P1 Runtime Tuning Checklist (v3.2 Section 3.3)

Verify every row on the target Space (HF CPU Basic, 2 vCPUs) and record the
result in the P0 report. Do not copy the "value to try" column into production
without a p50/p95 measurement.

| Setting | Value to try | Note |
|---|---|---|
| OpenVINO `PERFORMANCE_HINT` | `LATENCY`, `NUM_STREAMS=1` | Throughput hints add queueing on 2 vCPUs |
| OpenVINO CPU pinning | `ENABLE_CPU_PINNING=YES` | With L7, one pinned stage per core |
| Graph shapes | Static shapes only | Already required by v3.1; keep concept batch fixed |
| Stateful KV / activations | u8 KV cache where supported | Check cosine against the Phase 0 gate |
| ONNX Runtime SONAR sessions | Intra-op threads `1` per stage, graph optimizations on | Avoid oversubscription with L7 |
| Decoder length | Keep the 48-token cap; add early EOS on sentence end | Greedy only |

## L7 - two-stage pipeline

Implementation: `core/pipeline.py::TwoStagePipeline`.

- One producer thread generates concept N+1 while one consumer thread decodes
  sentence N.
- The inter-stage queue is bounded (`max_queue`, default 4) so a slow decoder
  cannot balloon RAM.
- Each worker is best-effort pinned to a different allowed CPU
  (`sched_setaffinity`). On a 1-vCPU box pinning is skipped.
- `RuntimeGovernor.should_pipeline_stages(steal_pct)` gates the fast path. If
  `/proc/stat` steal time exceeds `max_steal_pct_for_pipeline` (default 5%),
  `TwoStagePipeline` runs sequentially instead and sets
  `PipelineStats.fallback_reason = "steal_time_high"`.
- Telemetry: `PipelineStats.to_dict()` carries `wall_ms`, `stage_time_ms`,
  `overlap_ms`, `speedup` and `used_pipeline` so the P0 harness can log real
  queue waits once the decoder is attached.

## L8 - TURN_ACTIVE quiescence

Implementation: `core/quiescence.py::BackgroundWorkQueue` wired into
`core/core_bus.py`.

- `RuntimeGovernor.begin_turn()` sets `TURN_ACTIVE` for the duration of the
  eight-phase turn.
- Reading loop, Lobe 7 consolidation, CommitScheduler flush and `malloc_trim`
  call `CoreBus.defer_background_task(...)`; the call returns `False` outside a
  turn so callers can run the work immediately.
- Deferred work runs in a synchronous REST drain after the final answer, which
  keeps the P0 `total_ms` free of maintenance work. A failing REST task is
  recorded (`BackgroundWorkQueue.failures`, `.last_error`) and never breaks the
  answer.
- REST tasks are executed at nice +19 on Linux when the OS permits it, then the
  prior priority is restored.
- Deferred work is capped (`GovernorConfig.max_deferred_background_items`,
  default 64) so persistence cannot starve.

## P1 gate

- p95 latency improves or stays flat with the pipeline enabled.
- No OOM under the existing `Semaphore(1)` turn gate.
- Frozen metrics 1-8 regress by at most 1%.
- On elevated steal time, the Governor reverts to sequential execution.
