# Tinker pricing and cost model

Source: https://thinkingmachines.ai/tinker/pricing/ (page dated 2026-10-19, may be stale) and
https://tinker-docs.thinkingmachines.ai/tinker/models/. USD per 1M tokens. Verify against balance deltas.

| Model | Context | Prefill | Sample | Train |
|---|---|---|---|---|
| Qwen3.5-4B | 64K | 0.33 | 1.005 | 0.737 |
| Qwen3.5-9B | 64K | 0.30 | 0.807 | 1.463 |
| Qwen3.6-35B-A3B (MoE, 3B active) | 64K | 0.45 | 1.335 | 1.177 |
| Qwen3.8-27B | 64K | 0.6975 | 5.595 | 4.103 |
| Inkling 2 Mini (MoE, 5.4B active) | 64K | 0.15 | 0.50 | 0.75 |
| Inkling 2 Mini `:free` | 64K | 0 | 0 | 0 |

Free tier: model id `thinkingmachines/Inkling-2-Mini:peft:65536:free`. 64K context limit, rate limited
(may be throttled), needs a positive prepaid balance. No expiry stated on the pages.
Checkpoint storage: $0.10/GB-month (free plan: 100 GB). MoE models are priced by active parameters.

## Rough cost model (estimates, to be replaced by measured numbers)

Observed per rollout (2 turns, ~4k prompt tokens + ~3.5k generated): about $0.005 (4B) to $0.0065 (35B-A3B).
Measured total for ~190k probe tokens: $0.13.

One GRPO step = 16 groups x 8 attempts = 128 rollouts, ~7.5k tokens each (~1M tokens):

| Model | Approx $/step | 90 steps |
|---|---|---|
| Qwen3.5-4B | ~1.3 | ~120 |
| Qwen3.6-35B-A3B | ~2.0 | ~180 |
| Inkling 2 Mini (paid) | ~1.0 | ~90 |
| Inkling 2 Mini (free) | 0 (rate limited) | 0 |

Longer transcripts or more turns scale these linearly. Eval runs add sampling cost.
