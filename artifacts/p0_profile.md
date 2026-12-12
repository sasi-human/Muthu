# MUTHU v3.2 - Phase P0 latency profile

Turns per mode: **60** | Generated: 2026-12-12 19:46:53

> v0 skeleton measurements: stage bodies are placeholders until the real SONAR/LCM/ODE models are attached. The harness records the real wall-clock cost of whatever code occupies each stage.

## Mode: `reflex` (60 turns)

| stage | n | p50 ms | p95 ms | mean ms | max ms |
|---|---:|---:|---:|---:|---:|
| encode | 60 | 0.106 | 0.136 | 0.104 | 0.142 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 1.836 | 2.696 | 2.029 | 3.494 |
| total_ms | 60 | 2.032 | 2.923 | 2.209 | 3.684 |
| cache_lookup | 60 | 0.743 | 1.258 | 0.884 | 1.820 |

Metrics:

- **cache_hits**: 60.0000
- **cache_hit_rate**: 1.0000
- **max_steal_pct**: 0.0000

## Mode: `system1` (60 turns)

| stage | n | p50 ms | p95 ms | mean ms | max ms |
|---|---:|---:|---:|---:|---:|
| encode | 60 | 0.137 | 0.198 | 0.145 | 0.218 |
| route | 60 | 0.016 | 0.038 | 0.023 | 0.292 |
| lobes | 60 | 0.135 | 0.204 | 0.145 | 0.255 |
| wm | 60 | 0.136 | 0.196 | 0.143 | 0.223 |
| trm | 60 | 0.004 | 0.005 | 0.004 | 0.014 |
| ode_step | 180 | 0.030 | 0.056 | 0.033 | 0.108 |
| decode | 60 | 0.004 | 0.006 | 0.004 | 0.030 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 10.630 | 17.602 | 11.055 | 21.590 |
| total_ms | 60 | 12.279 | 18.894 | 12.739 | 24.473 |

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
| encode | 60 | 0.134 | 0.204 | 0.146 | 0.238 |
| route | 60 | 0.021 | 0.034 | 0.024 | 0.065 |
| lobes | 60 | 0.160 | 0.219 | 0.162 | 0.225 |
| wm | 60 | 0.623 | 0.941 | 0.679 | 1.180 |
| trm | 60 | 0.004 | 0.006 | 0.005 | 0.013 |
| decode | 60 | 0.004 | 0.006 | 0.005 | 0.025 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_draft | 60 | 8.786 | 14.366 | 9.892 | 16.457 |
| ttfs_final | 60 | 16.517 | 27.510 | 19.264 | 32.471 |
| total_ms | 60 | 19.365 | 33.667 | 22.883 | 38.523 |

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
| encode | 60 | 0.172 | 0.248 | 0.188 | 0.291 |
| route | 60 | 0.018 | 0.023 | 0.018 | 0.045 |
| lobes | 60 | 0.153 | 0.269 | 0.211 | 2.308 |
| wm | 60 | 0.198 | 0.275 | 0.209 | 0.682 |
| trm | 60 | 0.005 | 0.008 | 0.005 | 0.016 |
| ode_step | 180 | 0.044 | 0.076 | 0.047 | 0.094 |
| decode | 60 | 0.005 | 0.007 | 0.005 | 0.027 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 30.365 | 43.613 | 33.232 | 81.445 |
| total_ms | 60 | 36.686 | 51.864 | 38.911 | 87.487 |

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
| encode | 60 | 0.178 | 0.234 | 0.182 | 0.256 |
| route | 60 | 0.019 | 0.031 | 0.022 | 0.074 |
| lobes | 60 | 0.156 | 0.245 | 0.168 | 0.353 |
| wm | 60 | 0.194 | 0.260 | 0.194 | 0.293 |
| trm | 60 | 0.005 | 0.006 | 0.005 | 0.019 |
| ode_step | 180 | 0.043 | 0.079 | 0.047 | 0.102 |
| decode | 60 | 0.005 | 0.009 | 0.005 | 0.015 |
| tts | 60 | 0.001 | 0.001 | 0.001 | 0.002 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 40.492 | 64.348 | 43.103 | 75.241 |
| total_ms | 60 | 47.075 | 74.555 | 50.345 | 84.451 |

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
