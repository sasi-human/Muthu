# P2 - L2/L3 warm-started adaptive ODE

This implementation adds a checkpoint-independent P2 runtime layer in
`core/warm_ode.py`. A real 2.5B conditional ODE remains the Sampler
backend; the class below warms and gates concept realization while that
backend is attached.

## Deliberation-first flow (L2)

1. K candidates are proposed by the 1.6B/system modules.
2. WM, critic, Ledger and TRM select one target concept `z*`.
3. Variance disagreement is checked by the Arbiter.
4. `WarmStartedAdaptiveODE.run(z*)` runs once as REALIZE.
5. Strong disagreement falls back to the cold 4-6-step teacher path.

## Warm-start (L3)

- `choose_steps(surprise, constraint_count, latency_pressure)` uses a fixed
  Lobe-4 rule and always stays in 1..6.
- `noise_level(steps)` implements the tuned SDEdit-style constants.
- `_sdedit_start` initializes from a noised z*.
- `_single_field_step` is currently a placeholder field. The real
  2.5B/two-tower field replaces it verbatim; no cognition modules are removed.
- `verifier_energy` and `energy_epsilon` enable early stop.
- `cold_reference` can evaluate cosine against the 6-step reference.

## P2 gate

`quality_gate(cosine_samples)` passes only when:

- mean cosine >= 0.98
- 5th percentile cosine >= 0.95
- Metrics 3-4 do not regress (Constraint Ledger and multi-step reasoning).
- No more 2.5B calls are made per turn.

In a real deployment, build cosine samples over 50+ replay turns before
allowing warm ODE by default. Keep the 4-6-step sampler as the fallback.
