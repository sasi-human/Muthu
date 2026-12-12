# MUTHU v3.2 - Phase P0 latency profile

Turns per mode: **60** | Generated: 2026-12-12 19:16:11

> v0 skeleton measurements: stage bodies are placeholders until the real SONAR/LCM/ODE models are attached. The harness records the real wall-clock cost of whatever code occupies each stage.

## Mode: `reflex` (60 turns)

| stage | n | p50 ms | p95 ms | mean ms | max ms |
|---|---:|---:|---:|---:|---:|
| encode | 60 | 0.106 | 0.152 | 0.108 | 0.159 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 2.057 | 2.681 | 2.083 | 3.404 |
| total_ms | 60 | 2.305 | 2.925 | 2.312 | 3.655 |
| cache_lookup | 60 | 0.738 | 1.276 | 0.818 | 1.701 |

Metrics:

- **cache_hits**: 60.0000
- **cache_hit_rate**: 1.0000
- **max_steal_pct**: 0.0000

## Mode: `system1` (60 turns)

| stage | n | p50 ms | p95 ms | mean ms | max ms |
|---|---:|---:|---:|---:|---:|
| encode | 60 | 0.146 | 0.210 | 0.154 | 0.236 |
| route | 60 | 0.019 | 0.022 | 0.023 | 0.254 |
| lobes | 60 | 0.164 | 0.229 | 0.167 | 0.293 |
| wm | 60 | 0.150 | 0.222 | 0.166 | 0.731 |
| trm | 60 | 0.005 | 0.006 | 0.005 | 0.014 |
| ode_step | 180 | 0.034 | 0.052 | 0.036 | 0.085 |
| decode | 60 | 0.005 | 0.007 | 0.006 | 0.022 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 12.709 | 19.805 | 13.031 | 23.381 |
| total_ms | 60 | 14.649 | 22.695 | 15.015 | 25.974 |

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
| encode | 60 | 0.144 | 0.210 | 0.147 | 0.218 |
| route | 60 | 0.025 | 0.034 | 0.025 | 0.055 |
| lobes | 60 | 0.148 | 0.201 | 0.156 | 0.223 |
| wm | 60 | 0.652 | 0.903 | 0.684 | 1.001 |
| trm | 60 | 0.005 | 0.006 | 0.005 | 0.011 |
| decode | 60 | 0.004 | 0.005 | 0.004 | 0.006 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_draft | 60 | 9.688 | 12.756 | 9.605 | 15.516 |
| ttfs_final | 60 | 18.703 | 23.587 | 18.609 | 25.252 |
| total_ms | 60 | 22.280 | 28.210 | 22.028 | 31.379 |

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
| encode | 60 | 0.196 | 0.255 | 0.200 | 0.372 |
| route | 60 | 0.018 | 0.024 | 0.018 | 0.031 |
| lobes | 60 | 0.185 | 0.270 | 0.189 | 0.324 |
| wm | 60 | 0.199 | 0.260 | 0.205 | 0.276 |
| trm | 60 | 0.005 | 0.006 | 0.005 | 0.020 |
| ode_step | 180 | 0.044 | 0.079 | 0.063 | 2.885 |
| decode | 60 | 0.006 | 0.008 | 0.007 | 0.097 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 31.314 | 61.942 | 34.968 | 69.089 |
| total_ms | 60 | 36.965 | 67.574 | 41.104 | 79.826 |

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
| encode | 60 | 0.187 | 0.240 | 0.192 | 0.252 |
| route | 60 | 0.022 | 0.040 | 0.023 | 0.043 |
| lobes | 60 | 0.170 | 0.218 | 0.177 | 0.241 |
| wm | 60 | 0.197 | 0.258 | 0.203 | 0.269 |
| trm | 60 | 0.005 | 0.006 | 0.005 | 0.011 |
| ode_step | 180 | 0.047 | 0.084 | 0.052 | 0.115 |
| decode | 60 | 0.006 | 0.007 | 0.006 | 0.011 |
| tts | 60 | 0.001 | 0.002 | 0.001 | 0.002 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 43.114 | 54.808 | 44.231 | 73.761 |
| total_ms | 60 | 50.119 | 61.853 | 51.679 | 85.510 |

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
