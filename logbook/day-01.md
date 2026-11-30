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
