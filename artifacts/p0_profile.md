# MUTHU v3.2 - Phase P0 latency profile

Turns per mode: **60** | Generated: 2026-12-12 18:37:51

> v0 skeleton measurements: stage bodies are placeholders until the real SONAR/LCM/ODE models are attached. The harness records the real wall-clock cost of whatever code occupies each stage.

## Mode: `reflex` (60 turns)

| stage | n | p50 ms | p95 ms | mean ms | max ms |
|---|---:|---:|---:|---:|---:|
| encode | 60 | 0.138 | 0.194 | 0.158 | 1.042 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 3.534 | 6.939 | 3.950 | 9.004 |
| total_ms | 60 | 4.071 | 7.163 | 4.402 | 9.239 |
| cache_lookup | 60 | 1.258 | 2.861 | 1.534 | 5.821 |

Metrics:

- **cache_hits**: 60.0000
- **cache_hit_rate**: 1.0000
- **max_steal_pct**: 0.0000

## Mode: `system1` (60 turns)

| stage | n | p50 ms | p95 ms | mean ms | max ms |
|---|---:|---:|---:|---:|---:|
| encode | 60 | 0.131 | 0.260 | 0.161 | 0.729 |
| route | 60 | 0.019 | 0.038 | 0.024 | 0.274 |
| lobes | 60 | 0.164 | 0.232 | 0.179 | 1.201 |
| wm | 60 | 0.145 | 0.231 | 0.155 | 0.367 |
| trm | 60 | 0.004 | 0.005 | 0.004 | 0.008 |
| ode_step | 180 | 0.033 | 0.054 | 0.037 | 0.182 |
| decode | 60 | 0.005 | 0.006 | 0.005 | 0.017 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 14.048 | 22.685 | 14.867 | 29.565 |
| total_ms | 60 | 16.245 | 25.790 | 17.029 | 32.302 |

Metrics:

- **avg_k**: 1.0000
- **avg_ode_steps**: 3.0000
- **drafted_turns**: 0.0000
- **revision_turns**: 0.0000
- **revision_rate**: 0.0000
- **draft_confirmed_turns**: 0.0000
- **cache_hits**: 0.0000
- **max_steal_pct**: 0.0000

## Mode: `system2` (60 turns)

| stage | n | p50 ms | p95 ms | mean ms | max ms |
|---|---:|---:|---:|---:|---:|
| encode | 60 | 0.131 | 0.199 | 0.139 | 0.315 |
| route | 60 | 0.025 | 0.029 | 0.024 | 0.051 |
| lobes | 60 | 0.148 | 0.213 | 0.153 | 0.256 |
| wm | 60 | 0.636 | 0.929 | 0.667 | 1.016 |
| trm | 60 | 0.005 | 0.006 | 0.005 | 0.007 |
| decode | 60 | 0.004 | 0.005 | 0.004 | 0.006 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_draft | 60 | 9.976 | 13.102 | 9.944 | 16.350 |
| ttfs_final | 60 | 19.224 | 23.733 | 19.105 | 28.768 |
| total_ms | 60 | 22.743 | 27.901 | 22.653 | 33.650 |

Metrics:

- **avg_k**: 8.0000
- **avg_ode_steps**: 1.0000
- **drafted_turns**: 60.0000
- **revision_turns**: 0.0000
- **revision_rate**: 0.0000
- **draft_confirmed_turns**: 60.0000
- **cache_hits**: 0.0000
- **max_steal_pct**: 0.0000

## Mode: `symbolic` (60 turns)

| stage | n | p50 ms | p95 ms | mean ms | max ms |
|---|---:|---:|---:|---:|---:|
| encode | 60 | 0.186 | 0.265 | 0.193 | 0.297 |
| route | 60 | 0.018 | 0.023 | 0.019 | 0.043 |
| lobes | 60 | 0.157 | 0.240 | 0.170 | 0.295 |
| wm | 60 | 0.181 | 0.252 | 0.189 | 0.262 |
| trm | 60 | 0.005 | 0.006 | 0.005 | 0.021 |
| ode_step | 180 | 0.043 | 0.078 | 0.046 | 0.109 |
| decode | 60 | 0.005 | 0.007 | 0.006 | 0.016 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 30.570 | 48.975 | 33.386 | 73.178 |
| total_ms | 60 | 35.856 | 57.948 | 39.132 | 81.449 |

Metrics:

- **avg_k**: 1.0000
- **avg_ode_steps**: 3.0000
- **drafted_turns**: 0.0000
- **revision_turns**: 0.0000
- **revision_rate**: 0.0000
- **draft_confirmed_turns**: 0.0000
- **cache_hits**: 0.0000
- **max_steal_pct**: 0.0000

## Mode: `multimodal` (60 turns)

| stage | n | p50 ms | p95 ms | mean ms | max ms |
|---|---:|---:|---:|---:|---:|
| encode | 60 | 0.172 | 0.216 | 0.179 | 0.253 |
| route | 60 | 0.021 | 0.026 | 0.021 | 0.035 |
| lobes | 60 | 0.157 | 0.235 | 0.170 | 0.277 |
| wm | 60 | 0.180 | 0.235 | 0.184 | 0.257 |
| trm | 60 | 0.005 | 0.006 | 0.005 | 0.007 |
| ode_step | 180 | 0.043 | 0.072 | 0.045 | 0.101 |
| decode | 60 | 0.005 | 0.007 | 0.006 | 0.021 |
| tts | 60 | 0.001 | 0.002 | 0.001 | 0.002 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 43.968 | 55.141 | 43.963 | 64.565 |
| total_ms | 60 | 51.071 | 64.684 | 51.181 | 72.173 |

Metrics:

- **avg_k**: 1.0000
- **avg_ode_steps**: 3.0000
- **drafted_turns**: 0.0000
- **revision_turns**: 0.0000
- **revision_rate**: 0.0000
- **draft_confirmed_turns**: 0.0000
- **cache_hits**: 0.0000
- **max_steal_pct**: 0.0000

## Gate

P0 gate: p50/p95 recorded for every stage above, 50+ turns per mode. These numbers replace the Section 6 projections once real models are attached.
