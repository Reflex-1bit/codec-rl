# Day 01 — 2026-11-30

**Hours:** 
**Spend today:** $0.00 (running total: $0.00 / $500)

## Goal for today
Set up the project, choose a capability, and ask for feedback on the plan.

## What I did
- Read the pilot instructions. Requirements: 20+ Harbor-format environments (10+ train, 10+ eval), a reproducible public MIT repo, a daily logbook, and a 15-section report.
- Chose a candidate capability: agentic lossless compression. The agent writes a compressor and decompressor in a sandbox. Reward is exact round-trip plus compression ratio against zstd/xz baselines.
- Created this repository with the logbook, report outline and spend tracker.

## Results / numbers
None yet.

## Problems / surprises
- GPU-kernel tasks were considered first but dropped: Harbor tasks are containerized and a GPU grader with noisy timing is a poor fit.

## Decisions and why
- Compression: deterministic, CPU-only, cheap to verify, continuous reward for RL.
- Planned to include genomic-style data for part of the task set (biology bonus in the pilot criteria).

## Plan for tomorrow
- Get one Harbor toy task running end to end with a grader.
- Run a baseline of the small model on a few tasks to check the score is in a usable range (roughly 20-50%).
- Ask which training service the budget covers.

## Update: build progress
- Built `codecrl/`: deterministic data generators for 7 families (text, logs, json, csv, dna, fastq, binary), task specs with disjoint train/eval seed ranges (28 train, 14 eval tasks), a hardened grader, and a baseline harness.
- Grader: hidden files generated at grading time from a secret salt; decoder runs in a fresh directory with only `decompress.py`, `assets/` and the blob; decoder size is charged; per-step timeouts. Reward = min(1, 0.5 x best-stdlib-size / (blob + decoder)), 0 if the round trip is not byte-exact.
- 12 tests pass, including exploit attempts (side-channel file, padded decoder, network access, timeout).
- Reference results on the 14 eval tasks (1 rollout, deterministic agents): identity 0.00, zlib 0.38, lzma 0.46. These agents have no variance, so the spread statistic only becomes meaningful with an LLM agent.
- Note: the runner shim is not a security boundary. Real evaluation needs the Harbor container with no network.

## Update: Tinker working, first real-model run
- Billing unblocked after adding a $27 prepaid balance (logged in docs/spend.md). Tinker lists Qwen3.5-4B/9B, Qwen3.6-35B-A3B, Inkling-2-Mini/Small, gpt-oss and others.
- Built `codecrl/agent.py`: the model writes compress.py/decompress.py, gets test feedback on the visible sample, revises for up to N turns; final files graded on hidden data. Backends: FakeBackend (tests) and TinkerBackend (sampling API). 15 tests pass.
- First tiny run, Qwen3.5-4B, 2 eval tasks x 1 rollout x 2 turns: both scored 0.0 (one never produced valid files within 3000 tokens/turn, one crashed in decompress). 17.2k tokens total (7.5k in, 9.7k out). Prices not yet known, so cost per rollout is unmeasured.
- Takeaway: 4B baseline is near zero, which is plenty of headroom but may give no reward spread for GRPO. Next: try 9B / 35B-A3B for a few rollouts, check prices, and fix prompt/format failures that are not about compression skill.

## Update: baseline probing (3 eval tasks x 2 rollouts, 2 turns, 3000 max tokens/turn)
- From-scratch prompt: all models scored 0 (4B/9B ramble past the token cap; 35B writes buggy code).
- Changed the prompt: give a working lzma starter (~0.45), tell the model to improve it, no explanations.
- With starter: Qwen3.5-4B 1/6 rollouts nonzero (0.44); Qwen3.6-35B-A3B 2/6 nonzero (0.28, 0.38, both below the lzma floor); 9B run timed out after 1 rollout. Most failures are crashes or round-trip mismatches, not weak compression.
- Reading: there is a mix of 0 and positive rewards (the spread GRPO needs) and large headroom (reference lzma 0.46, no model above it yet). Token use ~45k per 6 rollouts per model; Tinker prices still needed to convert to dollars.
- Windows note: set PYTHONIOENCODING=utf-8 when running scripts that print model output.

## Update: pricing
- Pulled Tinker's price table into docs/pricing.md (page dated 2026-10-19, verify against balance). Probe spend so far: $0.13 for ~190k tokens.
- Inkling 2 Mini has a free tier (`thinkingmachines/Inkling-2-Mini:peft:65536:free`): 64K context, rate limited, needs positive balance. If usable it makes the baseline and possibly training free.
- Thinking Machines models do not expose a tokenizer through the SDK; the SDK points to the `tml-renderers` package for prompt formatting. Not yet installed.

## Update: 98-rollout baseline, Qwen3.6-35B-A3B (14 eval tasks x 7 rollouts, 2 turns, starter-lzma prompt)
- Mean reward 0.0385; 10.2% of rollouts nonzero; 0% beat the lzma reference (0.46); best 0.433. Only 4/14 tasks showed any spread (text and binary families); logs/json/csv/dna/fastq were 0 in every rollout.
- Failure mix on the 88 zero-reward rollouts: 38 crashes, 27 missing files (no parsable code before the token cap), 10 round-trip mismatches, 4 client exceptions, 1 timeout, 8 other. So ~75% of zeros are format/reliability failures, not weak compression ideas.
- Estimated sampling cost $0.69 for 793k tokens (418k in, 375k out); verify against balance.
- Reading: huge headroom, but sparse signal. First RL gain is likely reliability (valid files, no crashes) toward ~0.4; beating lzma needs real structure-aware modelling and is the actual research question. Report these two effects separately.

## Reliability pass (baseline v1 -> v3, Qwen3.6-35B-A3B, 14 eval tasks x 7 rollouts, 2 turns)
| Version | Change | Mean reward | Nonzero | Beats lzma (>0.46) | Tasks with spread | Est. cost |
|---|---|---|---|---|---|---|
| v1 | starter-lzma prompt | 0.039 | 10.2% | 0% | 4/14 | $0.69 |
| v2 | forced reply prefix, lenient parser (accepts truncated last block), specific feedback | 0.033 | 9.2% | 1% | 4/14 | $0.69 |
| v3 | v2 + "no comments, <40 lines per file" | 0.050 | 12.2% | 5.1% | 7/14 | $0.48 |

Finding: the model reasons inside code comments and hits the 3000-token cap before finishing decompress.py. Forbidding comments halved output tokens
and raised spread. Still 88% zeros: compress timeouts (pure-Python loops, 9), round-trip mismatches (8), missing files (11).
Next: GRPO needs spread, so the remaining zeros are the first thing RL should fix; consider easier curriculum tasks.
