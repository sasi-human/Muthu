# MUTHU v3.2 - Phase P0 latency profile

Turns per mode: **60** | Generated: 2026-12-12 18:14:14

> v0 skeleton measurements: stage bodies are placeholders until the real SONAR/LCM/ODE models are attached. The harness records the real wall-clock cost of whatever code occupies each stage.

## Mode: `reflex` (60 turns)

| stage | n | p50 ms | p95 ms | mean ms | max ms |
|---|---:|---:|---:|---:|---:|
| encode | 60 | 0.135 | 0.157 | 0.138 | 0.202 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 2.792 | 2.979 | 2.818 | 5.341 |
| total_ms | 60 | 3.034 | 3.284 | 3.084 | 6.141 |
| cache_lookup | 60 | 1.288 | 1.440 | 1.290 | 1.733 |

Metrics:

- **cache_hits**: 60.0000
- **cache_hit_rate**: 1.0000
- **max_steal_pct**: 0.0000

## Mode: `system1` (60 turns)

| stage | n | p50 ms | p95 ms | mean ms | max ms |
|---|---:|---:|---:|---:|---:|
| encode | 60 | 0.129 | 0.198 | 0.139 | 0.314 |
| route | 60 | 0.019 | 0.021 | 0.024 | 0.327 |
| lobes | 60 | 0.153 | 0.209 | 0.156 | 0.275 |
| wm | 60 | 0.136 | 0.207 | 0.141 | 0.267 |
| trm | 60 | 0.004 | 0.005 | 0.004 | 0.006 |
| ode_step | 180 | 0.032 | 0.052 | 0.033 | 0.065 |
| decode | 60 | 0.005 | 0.006 | 0.005 | 0.024 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 11.536 | 20.773 | 13.297 | 32.901 |
| total_ms | 60 | 13.203 | 23.635 | 15.318 | 35.929 |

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
| encode | 60 | 0.158 | 0.227 | 0.180 | 1.023 |
| route | 60 | 0.026 | 0.035 | 0.033 | 0.444 |
| lobes | 60 | 0.169 | 0.227 | 0.172 | 0.344 |
| wm | 60 | 0.686 | 1.019 | 0.784 | 3.449 |
| trm | 60 | 0.005 | 0.006 | 0.005 | 0.017 |
| decode | 60 | 0.004 | 0.007 | 0.005 | 0.016 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_draft | 60 | 10.736 | 14.752 | 10.914 | 16.891 |
| ttfs_final | 60 | 20.445 | 30.411 | 21.175 | 36.059 |
| total_ms | 60 | 24.124 | 35.223 | 25.108 | 45.437 |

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
| encode | 60 | 0.168 | 0.221 | 0.175 | 0.232 |
| route | 60 | 0.018 | 0.023 | 0.018 | 0.024 |
| lobes | 60 | 0.149 | 0.211 | 0.161 | 0.233 |
| wm | 60 | 0.181 | 0.236 | 0.185 | 0.247 |
| trm | 60 | 0.005 | 0.006 | 0.005 | 0.006 |
| ode_step | 180 | 0.040 | 0.076 | 0.044 | 0.168 |
| decode | 60 | 0.005 | 0.007 | 0.006 | 0.069 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 29.815 | 37.683 | 30.459 | 39.039 |
| total_ms | 60 | 34.579 | 43.466 | 35.539 | 44.989 |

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
| encode | 60 | 0.201 | 0.235 | 0.198 | 0.384 |
| route | 60 | 0.023 | 0.026 | 0.023 | 0.046 |
| lobes | 60 | 0.190 | 0.254 | 0.194 | 0.572 |
| wm | 60 | 0.203 | 0.268 | 0.229 | 1.548 |
| trm | 60 | 0.005 | 0.007 | 0.005 | 0.014 |
| ode_step | 180 | 0.048 | 0.081 | 0.052 | 0.097 |
| decode | 60 | 0.005 | 0.008 | 0.006 | 0.024 |
| tts | 60 | 0.001 | 0.002 | 0.001 | 0.002 |
| queue_wait | 60 | 0.000 | 0.000 | 0.000 | 0.000 |
| ttfs_final | 60 | 48.844 | 64.731 | 49.754 | 93.546 |
| total_ms | 60 | 57.151 | 75.011 | 57.953 | 104.813 |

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
