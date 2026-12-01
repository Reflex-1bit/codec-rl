# GRPO training plan (draft v1, 2026-12-01)

## Starting point
Qwen3.6-35B-A3B, baseline v3 on 14 held-out eval tasks (98 rollouts): mean 0.050, 12.2% nonzero, 5.1% above lzma (0.46).
Zeros are mostly timeouts, round-trip mismatches and truncated replies, which RL can fix. Beating lzma consistently is the research part.

## Setup
- Library: tinker-cookbook 0.5.9 `rl.train` (Env / EnvGroupBuilder / RLDataset), loss `importance_sampling`, LoRA rank 32.
- Env `CompressionEnv`: observation = system prompt + sample description; action = the model reply; reward = codecrl.grader.grade on
  HIDDEN files (never shown to the model). Pass 1 is single-turn (no sample feedback); a 2-turn version comes later.
- Data: train = tasks/train.json (28 tasks, seeds disjoint from eval); eval = tasks/eval.json (14 tasks, never trained on).
- Group size 8; `remove_constant_reward_groups=True` so all-zero groups cost nothing in the update.
- Curriculum: start with families that already show signal (text, binary, dna, fastq), add logs/json/csv at step ~15.
- max_tokens 2500, temperature 1.0, KL penalty 0 at first, LR ~2e-5 (verify with hyperparam_utils), 20 steps then review.

## Stages and cost (estimates, per-rollout ~$0.008 = sampling + prefill + training tokens)
| Stage | What | Rollouts | Est. cost |
|---|---|---|---|
| A smoke | 2 steps, 4 groups x 4, check loss/reward plumbing | 32 | ~$0.25 |
| B pilot | 20 steps, 8 groups x 8 | 1280 | ~$10 |
| C full | ~60 steps, 16 groups x 8 | 7680 | ~$60 (needs top-up) |
| Evals | 14 tasks x 16 rollouts before and after | 2 x 224 | ~$2 |
Current balance about $24 to 26, enough for A + B + evals. C needs a top-up and a go-ahead.

## Success criteria
- Primary: held-out eval mean reward up >5% absolute over the baseline, with a bootstrap 95% CI over tasks and p < 0.05.
- Report separately: reliability gain (fewer zeros) and compression gain (fraction above lzma 0.46).

## Risks
- Model collapses to the starter solution (~0.44): watch the fraction above lzma, and consider a reward that is stricter than 0.5*ref/total.
- Reward hacking: grader tests exist; add a held-out salt for the final eval run.
- Sparse reward: if >70% of groups are constant after 5 steps, add easier tasks or partial credit.
