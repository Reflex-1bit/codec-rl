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

## Held-out evaluation of pilot 1 (14 eval tasks x 8 rollouts, single turn, 2500 max tokens)
| Policy | Mean reward (task-level) | 95% bootstrap CI over tasks | Nonzero | Above 0.46 |
|---|---|---|---|---|
| Base Qwen3.6-35B-A3B | 0.016 | [0.000, 0.040] | 4.5% | 0% |
| After 20 GRPO steps | 0.372 | [0.332, 0.408] | 82% | 45.5% |
| Just copying the starter from the prompt (no model) | 0.462 | n/a (deterministic) | 100% | |

Important finding: the trained model is far better than the base model, but that gain is reliability only. A policy that simply copies the lzma
starter in the prompt scores 0.462, which is HIGHER than the trained model, and 0 of 112 trained replies beat the starter on their task
(36 of 112 are exactly the starter). On dna the trained model (0.25) is well below the starter (0.50), so it still breaks things it tries to improve.
The "base vs trained" gain is real but not the capability we want to claim; the honest target is beating the starter (structure-aware compression).

Environment-design problem: the prompt gives away a solution that already scores ~0.46, and a single-turn episode punishes any failed experiment with 0,
so GRPO's best move is copy-the-starter. Fix under consideration: multi-turn episodes where the model tests ideas on the visible sample and the final submission is the
best visible attempt (floor ~0.46, upside for real improvements), and/or reward relative to the starter.

## Pilot 2: 2-turn env + technique hints, trained from the BASE model (20 steps)
Held-out (14 tasks x 8, 2 turns): base 0.069 [0.025, 0.125] -> 0.222 [0.146, 0.300]; nonzero 17% -> 50%; above 0.46: 5% -> 24%.
Better than base, but worse than pilot 1 (0.372) and the starter-copy policy (0.462). Cause: starting from a 17%-valid base, 20 steps is not enough
to learn reliability AND improvement at once; risky transform attempts in turn 1 fail. Training reward was still rising (0.13 -> 0.31).
Decision: stage the curriculum. Stage 1 = reliability (pilot 1, 82% valid). Stage 2 = warm-start from pilot 1 weights, 2-turn env, all 7 families, hints in prompt.

## Stage 2: warm start from pilot 1, 2-turn env, hints, all 7 families (25 steps)
Training reward plateaued at ~0.45 with 100% valid. Held-out (14 tasks x 8, 2 turns): 0.4596 [0.4315, 0.4841], nonzero 99%, above 0.46: 64%.
Base (same protocol): 0.069. Starter-copy policy: 0.4621. Mean difference vs starter -0.0025; only 1/112 replies beat its starter (max +0.017).
=> Reliability is solved (0.07 -> 0.46, CIs far apart) but the policy collapsed onto the starter: no compression gain yet.

Headroom check (no model, handwritten transforms + lzma on the visible samples): csv transpose 4-14% smaller than lzma, fastq 4-6%,
dna 2-bit pack -4..+12%, logs field transpose 21%, json column split 14-26%. So there IS real room above the starter (a 20% size cut moves the score ~0.50 -> ~0.62).
The model is not finding it because the reward gap is tiny (0.02-0.1) next to the 0.46 plateau.

Fix: stage 3 reward = clip(10 * (score - starter_score_of_that_task), -2, 3). Copying the starter = 0, real improvements get a strong positive signal.
Note: Tinker billing API (get_billing_usage) returns token counts only and looked incomplete; rely on the billing page for real spend.

## Stage 3 (amplified reward, 10 x (score - starter), warm start from stage 2) - stopped at step 17 by Tinker 402 (balance exhausted)
Training-task metrics before the crash (mean reward / raw score / fraction beating own starter by >0.01):
steps 0-3: 0.01-0.05 / 0.42-0.46 / 0-4%; steps 6-9: 0.26-0.63 / 0.47-0.50 / 39-83%; steps 12-16: 0.07-0.54 / 0.49-0.50 / 33-75%.
The amplified reward works: the policy went from copying the starter to beating its own starter on most train tasks (raw 0.44 -> ~0.495).
NOT yet shown on held-out tasks. No checkpoint was saved (save_every was 0), so the run must be repeated. Fixed: save_every=5.
Spend lesson: my token-based estimates (~$17) undercounted; the whole $27 is gone. Real cost per 20-step 2-turn run is likely $5-8.
Blocked on a Tinker top-up.

## Stage 3 (re-run): amplified reward, warm start from stage 2, 20 steps - COMPLETED, held-out evaluated
Training (8 groups x 8): fraction beating own starter 2% (step 0) -> 50-75% (steps 12-19); raw score 0.44 -> ~0.495; 100% valid.
Held-out (14 eval tasks x 8 rollouts, 2 turns, 2000 max tokens), task-level bootstrap 95% CIs:
| Policy | Mean reward |
|---|---|
| Base Qwen3.6-35B-A3B | 0.069 [0.025, 0.125] |
| Starter-copy (no model, prompt solution) | 0.4621 |
| Stage 2 (reliability only) | 0.4596 [0.4315, 0.4841] |
| Stage 3 | 0.4962 [0.4949, 0.4975] |
Stage 3 vs base: +0.427 [0.375, 0.471], 14/14 tasks improved. vs starter-copy: +0.034 [0.0135, 0.0565] (+7.4% relative), 14/14 tasks not worse, 56/112 rollouts beat their starter. vs stage 2: +0.037 [0.013, 0.065].
Per task: gains are on text (+0.12), logs (+0.07), json (+0.01 / +0.06), fastq (+0.015). csv, dna, binary: ~0 gain (starter already ~0.497-0.499).
Interpretation (be honest in the report): stage 3 scores ~0.495-0.50 on EVERY task. The score cap for matching the reference (best of zlib/bz2/lzma) is 0.5.
The model learned to pick the best stdlib codec per data type (e.g. bz2 for text), which closes the gap to the reference but does not exceed it.
Beating the reference (>0.5, structure-aware transforms, which hand-written tests show are worth 5-26%) has NOT been achieved yet.

## Harbor environments: 42 tasks exported (28 train, 14 eval)
`scripts/export_harbor.py` turns every task spec into a Harbor-format directory under `harbor/` (task.toml, instruction.md, environment/Dockerfile + sample,
tests/ with hidden files and a stdlib-only verifier, solution/solve.sh). `scripts/validate_harbor.py` checks all 42 without Docker:
reference solution scores 0.478-0.500 (mean ~0.49) and equals the in-repo grader to 1e-5; an empty /app and an identity (no compression) submission both score 0.
Notable: the reference solution "best of zlib/bz2/lzma" scores ~0.49, essentially the same as the trained stage-3 policy (0.496), which supports the reading that stage 3 learned to pick the best stdlib codec.
NOT yet tested in a real Docker/Harbor run (no Docker on this machine); the verifier logic is tested locally via grade.py.

## Stage 4 plan: push above the reference (0.49)
Pushed 9 commits to GitHub (741b28c..429f5e0). Stage 3 == the best-of-stdlib reference (0.496 vs 0.49), so more of the same cannot show compression skill.
Changes: starter in the prompt is now the best-of-zlib/bz2/lzma solution (~0.49, "resending it earns nothing extra"); per-task reward baseline is that same solution
(mean 0.4916 over 42 tasks); reward = clip(20 * (score - baseline), -2, 3), so only beating the best standard codec on a task is rewarded.
Warm start: stage 3 final weights, 20 steps, 8 groups x 8, all 7 families, checkpoints every 5 steps.

## Stage 4 interrupted at step 10 by Tinker's free checkpoint storage limit
Tinker closed the training client: "Free checkpoint storage limit reached" (20 checkpoints, 83 GB of 100 GB; each training-weights checkpoint is 6.7 GB, each sampler checkpoint 2.2 GB).
A checkpoint at step 10 was saved (resume point). Steps 0-9 on train tasks: raw score 0.485 -> 0.496, gain vs the best-of-three reference only +0.003 to +0.004 on average,
0-17% of groups beating the reference. So far no sign that the model finds structure-aware transforms; 10 steps may simply be too few given how rare successful transforms are.
Lesson: save fewer checkpoints (save_every=10) and delete throwaway ones; each full save is 9 GB.

## Stage 4 result (25 steps total: 10 + resumed 15; warm start from stage 3; reward = 20*(score - best-of-3 reference))
Held-out (14 tasks x 8, 2 turns): stage 4 = 0.4963 [0.4948, 0.4976]; best-of-3 reference = 0.4920; stage 3 = 0.4962. Stage 4 vs reference: +0.0042 [0.0033, 0.0053], 14/14 tasks up (but 0/112 attempts beat the reference by more than 0.01).
Stage 4 vs stage 3: +0.0000 [-0.0001, 0.0002] (no difference).
What it learned (read the replies): the shortest valid program, e.g. compress = lzma.compress(d), decompress = lzma.decompress(b). That drops the codec-tag byte and the zlib/bz2 branches,
saving ~100 bytes of decoder (the grader charges decoder size). It is a legitimate but trivial effect (+0.4%); NO structure-aware transform (transpose, delta, stream split) was discovered,
even though handwritten transforms get 5-26% smaller than lzma. Stored in the report as the "decoder-size minimisation" finding.
Why RL did not find transforms: a correct transform takes ~20-40 lines the model almost never writes bug-free in one shot, so within a group of 8 no sample has a positive advantage to reinforce.
Next idea: expert warm start (SFT on a few validated hand-written transform solutions per family), then GRPO to refine. Needs ~$ for SFT + another RL run.

## Expert warm start (SFT) - what the hand-written experts achieve and what the model learned
`codecrl/experts.py`: short validated solutions per family. Hidden-file scores vs the best-of-3 reference over all 42 tasks (`scripts/check_experts.py`):
binary +0.135 (byte-position split by record size, tries 11 sizes), dna +0.073 (drop line wrapping), csv +0.024 (column transpose), logs +0.004, json +0.003, text +0.003, fastq +0.002. Overall +0.035.
On the 14 held-out eval tasks the experts average 0.5102 vs reference 0.4920 (+0.018): the ceiling for pure distillation of this library.
SFT data (`scripts/build_sft_data.py`): 88 (prompt, expert reply) pairs kept after validation: 28 train tasks + extra synthetic tasks with new dialect seeds; eval tasks never used.
SFT (`scripts/sft.py`): 3 epochs, lr 1e-4 linearly decayed, batch 8, from stage-3 weights; train NLL 0.002.
Held-out result of SFT model (14 tasks x 8): mean 0.4302 [0.3715, 0.4798], 86% valid, vs reference 0.4920: -0.062 [-0.119, -0.013]. Worse than the reference overall:
it reproduces the expert code with small bugs (json 3/8 valid, fastq-d3 5/8), but where it copies cleanly it matches the experts (binary-d3 0.574 vs expert 0.585; dna-d3 0.532; csv-d3 0.504).
Plan: GRPO from the SFT weights (reward 20*(score-ref), clip [-2,3]) to remove the bugs. Evaluate vs reference and expert ceiling.

## Stage 5: GRPO (15 steps, reward 20*(score-ref)) from the SFT weights - held-out result
Held-out (14 tasks x 8, 2 turns): stage 5 = 0.4533 [0.4014, 0.4984], 89% valid. Best-of-3 reference 0.4920; expert ceiling 0.5102; stage 4 (plain lzma) 0.4963.
Stage 5 vs reference -0.039 [-0.090, +0.005] (not significant either way); vs stage 4 -0.043; vs expert ceiling -0.057 [-0.107, -0.014].
Per task: where it writes the expert code correctly it beats the reference (binary-d1 0.527 = expert; dna-d1 0.530; 28/112 attempts beat the reference by >0.01, max 0.585 on binary-d3),
but csv fails (4/8 valid, 0.25 on both csv tasks) and logs-d1 (6/8): the model improvises its own, buggy variant of the csv column-transpose code instead of copying the template, so compress.py crashes or the round trip fails.
Net: transforms ARE being used and do pay off when correct, but 15 RL steps did not remove the bugs; the held-out mean is still below the reference. Not yet a claimable gain over the reference.
Options: (a) 20+ more GRPO steps from stage 5 (more steps on csv/logs/dna/binary only), (b) a larger and more diverse SFT set (more csv/logs examples), (c) stop and write up: base 0.069 -> 0.496 (reliability), with the expert-distillation attempt as the negative-result deep dive.

## Stage 6: 20 more GRPO steps from stage 5 (same reward) - held-out result
Held-out (14 x 8): 0.4283 [0.3516, 0.4918], 87% valid; vs reference 0.4920: -0.064 [-0.139, +0.001]; vs stage 5: -0.025 (not significant). 45/112 attempts beat the reference by >0.01 (up from 28).
Per task: csv fixed (8/8 valid, 0.493/0.507), dna 0.566/0.538 (matches/exceeds expert), binary-d3 0.585 (= expert), logs-d1 0.488 -- but text (6/8, 7/8 valid) and json (3/8, 2/8) BROKE (json 0.18/0.11).
Training reward dipped hard in steps 2-11 (raw 0.18-0.39, valid 34-78%) before recovering to ~0.45; batches of 8 random tasks had few text/json tasks so the policy over-applied
column/packing transforms to families they do not suit (negative transfer), and the clipped -2 penalties made updates large.
Fix prepared (not yet run): family-balanced batches (every batch has one task from each family) in CompressionDataset; consider lr 1e-5 and scale 10.
Checkpoint storage is again near the free limit (10 checkpoint pairs); needs cleanup before another run.

## Correction: the real headroom is much larger than my first expert library suggested (build: experts v2)
Earlier I wrote that the expert ceiling was ~0.51 and that 0.6 was unrealistic. That was wrong: it rested on weak hand-written experts (transpose / byte-position split only).
Measured offline, delta coding + zigzag + varint + lzma on the numeric families is far stronger (`codecrl/experts_v2.py`, verified per column with raw-text fallback, fuzz-tested):
csv: 0.716 mean vs reference 0.4945 (6 tasks, every task 0.69-0.75), binary (second-order delta on int16 fields + 32-bit counter, record size chosen by trial): 0.898 mean vs 0.4978 (three tasks hit the 1.0 cap).
Expert ceiling on the 14 held-out eval tasks: 0.5855 (was 0.510) vs reference 0.4920, i.e. +0.094 absolute (+19% relative), driven by csv and binary (dna +0.07, others ~+0.003).
So a held-out mean near 0.6 is the expert-library ceiling, and the model-vs-reference question is now a much bigger effect than +0.004.
Headroom by family: binary and csv large (smooth numeric signals), dna medium (line-wrapping), text/json/logs/fastq small (categorical or near-random content; the generator limits what any model can gain).
Next: rebuild SFT data with the v2 experts, SFT from stage 3/7 weights, GRPO with family-balanced batches; then final held-out evaluation.

## Stage 7 (family-balanced GRPO, lr 1e-5, reward 10*(score-ref), 20 steps from stage 6) - HELD-OUT RESULT
Held-out (14 tasks x 8, 2 turns, 2000 max tokens): mean 0.5120 [0.4979, 0.5294], 100% valid (112/112).
vs best-of-3 reference (0.4920): +0.0200 [0.0069, 0.0355], 14/14 tasks up; +4.1% relative. 32/112 attempts beat their task's reference by >0.01.
vs stage 6: +0.084 [0.026, 0.157]; vs stage 4: +0.016 [0.003, 0.032]. vs expert-v2 ceiling (0.5855): -0.073 [-0.154, -0.010].
Per task: dna-d1/d3 0.5656/0.5437 = exactly the v1 expert (line-unwrap transform), binary 0.527/0.585 (byte-position split by record size), text/json/logs/fastq +0.003-0.007 (shorter decoder),
csv 0.497/0.497 (still plain; the v2 delta expert, worth ~0.70-0.75, is not in the SFT data this model saw).
First statistically significant gain over the best standard codec. It is distillation of my expert library followed by RL; the transform code comes from SFT, RL removed the bugs (family balance + lower LR fixed the text/json collapse of stage 6).
Training dynamics: raw score dipped in steps 7-8 (0.46) and spiked on csv/binary tasks (0.86 at step 12); valid output stayed >=0.88.
Next: SFT v2 with the delta-coding csv and binary experts (dataset rebuilt, 105 examples, csv +0.23 / binary +0.42 mean gain vs reference), then balanced GRPO. Ceiling 0.5855.

## Pushed stage 7 and SFT v2 (delta-coding csv and binary experts) - held-out result
Pushed to GitHub (429f5e0..f5a91c3). SFT v2: 105 validated examples, 3 epochs, lr 5e-5, batch 8, from stage-7 weights; train NLL ~0.002.
Held-out (14 x 8): sft2 = 0.4582 [0.4229, 0.4888], 88% valid. vs reference -0.034 [-0.068, -0.005]; vs stage 7 -0.054 [-0.086, -0.026]; vs expert ceiling (0.5855) -0.127.
Same shape as SFT v1: the model reproduces the long expert programs with bugs (binary-d1 4/8 valid, csv-d3 7/8, logs-d1 5/8, fastq-d3 7/8),
but when it copies correctly it matches the expert exactly: binary-d1 best attempt 1.0000 (expert 1.0), binary-d3 0.718 (expert 0.718); dna 0.539/0.538 (expert 0.566/0.544).
csv delta expert (0.70-0.75) was NOT reproduced in any attempt (csv max 0.497): it is the longest program (~40 lines), so it is the hardest to memorise from ~16 examples.
Next: balanced GRPO from sft2 so RL removes the bugs; needs checkpoint cleanup first (Tinker free tier is limited to 20 checkpoints; 20 are stored).

## Stage 8 (balanced GRPO, lr 1e-5, reward 10*(score-ref), 20 steps from SFT v2) - held-out result
Held-out (14 x 8, 2 turns): mean 0.5065 [0.4813, 0.5469], 95.5% valid. vs base +0.4375 [0.395, 0.472] (14/14 tasks up); vs best-of-3 reference +0.0145 [-0.011, +0.055] (not significant; 12/14 tasks up);
vs stage 7 -0.0056 [-0.040, +0.038] (no difference); vs expert-v2 ceiling (0.5855) -0.079 [-0.138, -0.027].
Per task: the delta-coding binary code is now in the policy: binary-d1 mean 0.75 with a best attempt of 1.0000 (= expert; 6/8 valid), binary-d3 0.449 (5/8 valid, best 0.718 = expert).
11/112 attempts beat the reference by >0.2 (all on binary). But dna fell back to plain (0.494/0.496 vs 0.566/0.544 for stage 7), csv still ~0.496 (the csv delta expert was never reproduced), text/json/fastq at ~reference.
Reading: SFT v2 + GRPO traded the dna transform for the binary delta transform (the model keeps only a few long programs at once; each GRPO batch contains 1 binary and 1 dna task).
Net: stage 7 (0.512, significant vs reference) remains the best held-out result; stage 8 shows the higher ceiling (a binary attempt at 1.0) but with 5-6/8 validity.
Possible next steps: more GRPO steps from stage 8 weighted toward binary/csv/dna (valid rate is the main loss), a mixed SFT set that keeps the v1 dna example, or stop and write up with stage 7 as the headline.
