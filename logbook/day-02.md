# Day 2 (2026-12-02)

## Built the GRPO environment and ran the smoke test
- `codecrl/rl_env.py`: `CompressionEnv` (one episode = write compress.py + decompress.py once, reward = grader score on HIDDEN files),
  group builder, dataset and dataset builder for tinker-cookbook's `rl.train`.
- `scripts/train_grpo.py`: Qwen3.6-35B-A3B, LoRA rank 32, lr 2e-5, max_tokens 2500, constant-reward groups removed.
- Smoke test (2 steps, 4 groups x 4 samples, text/binary/dna/fastq): plumbing works end to end (rollouts, grading, loss, optimizer step, checkpoint saved).
  Step 0 mean reward 0.096 (25% valid), step 1 mean reward 0 (0% valid). Two steps of 16 samples say nothing about learning.
- Step time 15 s to 145 s; the slow part is the grader waiting on timeouts in slow pure-Python compressors (up to 60 s per hidden file).
- lr from `get_lr` is 5e-4, which looked too high for RL, so I used 2e-5 (cookbook's GSM8K example uses 4e-5).

## Pilot 1: 20 GRPO steps, 8 groups x 8 samples, Qwen3.6-35B-A3B, families text/binary/dna/fastq (train tasks)
| Steps | Mean reward | Valid (round trip OK) | Above lzma (0.46) | Tokens per reply |
|---|---|---|---|---|
| 0-4 | 0.068 | 18% | 1.4% | ~1090 |
| 15-19 | 0.289 | 64% | 44% | ~490 |
Reward rose from 0.077 (step 0) to 0.34 (step 19). Caveats: this is TRAIN-task reward, not held-out; replies got much shorter (1151 -> 311 tokens),
so the model may be converging on the lzma starter (~0.45) instead of real structure-aware compression. Next: evaluate the final checkpoint on the 14 held-out eval tasks and read its code.
