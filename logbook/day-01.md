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
