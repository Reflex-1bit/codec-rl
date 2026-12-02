# Teaching an LLM to Write Lossless Compressors: GRPO on Agentic Compression Environments

Aditya Sharma, solo author. DRAFT: items marked **[VERIFY]** or **[ASSUMPTION]** must be checked or replaced before submission.

## 1. Abstract

We build 42 Harbor-format RL environments in which a model writes `compress.py` and `decompress.py` for a family of files
(csv, logs, text, json, dna, fastq, binary records) and is rewarded by a hardened grader on **hidden** files from the same generator.
The reward is `min(1, 0.5 * ref / (blob + decoder))`, with `ref` the best of zlib-9, bz2-9 and lzma-9e, so matching the best
standard codec scores about 0.5 and beating it scores more. We post-train Qwen3.6-35B-A3B (LoRA rank 32) on Tinker with GRPO.

Results on 14 held-out tasks x 8 attempts (task-level bootstrap 95% CIs):

| Policy | Mean reward | Note |
|---|---|---|
| Base model (2 turns) | 0.069 [0.025, 0.125] | mostly invalid or truncated output |
| Best-of-3 stdlib reference | 0.492 | the bar to beat |
| Starter-copy (resend the prompt's starter) | 0.462 | what "reliability only" earns |
| **Stage 7 (SFT warm start, then GRPO)** | **0.512 [0.498, 0.529]** | 100% valid; +0.020 [0.007, 0.036] over the reference |
| Expert ceiling (my hand-written solutions) | 0.5855 | upper bound for this task design |

Honest reading: (a) the large base -> 0.50 jump (+0.44) is mostly **reliability** (valid, round-tripping output). (b) The
capability result is smaller: stage 7 significantly beats the best standard codec (+0.020), via transforms (undoing DNA line
wrapping, byte-position splitting of binary records) that the policy learned from expert demonstrations followed by RL.
(c) That is expert distillation plus RL, not discovery of new techniques by RL alone. We report the negative results too.

## 2. Chosen capability and model

**Capability:** agentic, verifiable code synthesis for lossless compression: inspect a sample, hypothesise structure, write an
encoder/decoder pair, test it, revise, and submit something that generalises to unseen files. It is hard to game (a broken round
trip scores 0, decoder bytes are charged, evaluation is on hidden files) and the reward is dense in quality (a continuous
compression ratio, not pass/fail).

**Model:** Qwen3.6-35B-A3B (MoE) with a LoRA adapter (rank 32), thinking disabled in the chat template, chosen for cost per token
on Tinker and strong code ability. We use a prefill (`` ```python\n# FILE: compress.py\n ``) because the model otherwise spends
the whole budget reasoning in comments (see Section 10).

## 3. Related academic and commercial work **[VERIFY all citations; written from memory]**

- GRPO: Shao et al., DeepSeekMath (2024), group-relative advantages without a critic. This is the algorithm used here.
- Compression as prediction: Delétang et al., "Language Modeling Is Compression" (2023); LLMZip (Valmeekam et al., 2023). These use
  an LLM as the probability model. Our setting differs: the LLM writes a *program*, and the model weights are not part of the
  decoder (decoder size is charged).
- Hutter Prize / Large Text Compression Benchmark: the standard "size of archive + decompressor" accounting, which our grader mirrors.
- Agentic environments: Terminal-Bench and Harbor (task format used here), tinker-cookbook's `harbor_rl` recipe.
- Commercial: general-purpose codecs (zstd, brotli, lzma) and domain codecs (e.g. FASTQ/CRAM tools). None writes a bespoke
  codec per dataset from a sample; that is the niche.

## 4. TAM / SAM / SOM for an API selling this capability **[ASSUMPTION: no sourced statistics]**

I do not have sourced market figures, so this is a structure for the estimate, not numbers.

- **TAM**: spend on storage and transfer of structured/semi-structured data where a 5-30% size reduction has dollar value
  (logs, telemetry, genomics, columnar exports, sensor streams).
- **SAM**: the subset where data is *recurring and format-stable* (the same generator emits many files), so a one-off synthesised codec
  amortises, and where teams currently use only a generic codec because bespoke engineering is too expensive.
- **SOM**: early adopters with large, homogeneous archives and an engineer willing to review generated code. Verified lossless
  round trip on held-out files is the product's trust mechanism.
- Honest limit: our measured gain over the best standard codec is +0.020 mean reward overall; the economic case rests on the
  structured families (binary, csv), where expert-level programs reach +0.2 to +0.4 (Section 8), not on text.

## 5. Eval task design and justification

- 14 held-out tasks (2 per family x 7 families), disjoint generator seeds from training. Hidden files are never shown.
- Each attempt: 2 turns. Turn 1 writes both files; the model sees its score on the *visible* sample; turn 2 may revise.
  The best **visible** submission is graded on **hidden** files (so the model cannot see the final number it is graded on).
- 8 attempts per task, 112 attempts per policy, max_tokens 2000. Statistics: task-level bootstrap (resample tasks, then
  attempts) to respect that attempts within a task are correlated.
- Baselines reported: base model, starter-copy, best-of-3 reference, expert ceiling.
- Why it measures the capability: success requires correct round trip on unseen files, small decoder, and a transform that
  generalises beyond the sample (overfitting the sample loses on hidden files).
- Grader hardening: subprocess in a fresh directory, per-step timeout, failure on crash/mismatch/no compression, decoder and assets
  size charged, hidden files read only after the agent finishes.

## 6. Training task design and justification

- 28 training tasks (disjoint seeds from eval), balanced across 7 families and 4 difficulty levels.
- Each GRPO batch is **family-balanced** (one task per family, cycling) because random batches caused negative transfer (stage 6).
- Reward: raw hidden score, or `clip(10 * (score - starter), -2, 3)` ("reward amplification") where `starter` is that task's
  best-of-3 score, so the signal is *improvement over the free baseline*, not just validity.
- Groups with constant reward are dropped (no advantage signal). 2-turn episodes mirror evaluation.
- Training/eval independence: different seeds, different task ids, eval never used for model selection except to report each stage once
  (see caveats in Section 10).

## 7. Task production process

Families and generators (deterministic by seed): csv (numeric/decimal columns), logs (line-structured text), text, json, dna
(line-wrapped sequence), fastq, binary (little-endian records `<I` + int16 channels). Each task spec fixes a family, difficulty, visible
sample size, and hidden-file count (2). `scripts/export_harbor.py` emits, per task: `task.toml`, `instruction.md`, `environment/Dockerfile`
(+ sample), `tests/test.sh` + grader + hidden files, `solution/solve.sh`. Validation (`scripts/validate_harbor.py`, no Docker):
oracle reward equals the in-repo grader; empty and identity submissions score 0. All 42 pass (oracle 0.478 to 0.500). **Not yet
run under real Docker/Harbor.** The public export uses a dev salt; the final evaluation should re-export with a private `CODECRL_SALT`.

## 8. Final checkpoint performance delta and RL setup

**Setup.** Tinker, LoRA r=32, importance-sampling policy gradient (GRPO-style group advantages), 8 groups/batch x group size 8 (see
`scripts/train_grpo.py` for exact per-stage flags), LR 1e-5 to 2e-5, reward scale 10, max_tokens 2000, qwen3_5_disable_thinking
renderer, constant-reward groups removed, checkpoint every 10 steps. Stage 7 started from the SFT-v1 checkpoint. SFT: 105 validated
expert examples (kept only if the expert beat the reference), loss on completion tokens only.

**Held-out results (112 attempts each).**

| Stage | What changed | Mean [95% CI] | Valid |
|---|---|---|---|
| Base | none | 0.069 [0.025, 0.125] | low |
| Pilot 1 | GRPO from base, single turn | 0.372 [0.332, 0.408] | |
| Pilot 2 | GRPO from base, 2-turn | 0.222 [0.146, 0.300] | |
| Stage 2 | reliability stage | 0.460 [0.432, 0.484] | |
| Stage 3 | best-of-stdlib learned | 0.496 [0.495, 0.498] | ~100% |
| Stage 4 | minimal decoder learned | 0.496 [0.495, 0.498] | ~100% |
| SFT v1 | expert distillation only | 0.430 | |
| Stage 5 | RL, unbalanced | 0.453 [0.401, 0.498] | |
| Stage 6 | RL, random batches | 0.428 | |
| **Stage 7** | **SFT v1 + balanced RL, scale 10, lr 1e-5** | **0.512 [0.498, 0.529]** | 100% |
| SFT v2 | v2 experts (delta coding) | 0.458 | 88% |
| Stage 8 | RL from SFT v2 | 0.507 [0.481, 0.547] | 95.5% |

**Significance.** Stage 7 vs reference (0.492): +0.020, bootstrap CI [0.007, 0.036] (excludes 0); 14/14 tasks up; 32/112 attempts beat
the reference by >0.01. Stage 7 vs base: +0.443. Stage 7 is 0.073 below the expert ceiling (0.5855). Stage 8 vs reference: +0.0145
[-0.011, +0.055], **not significant**; vs stage 7: -0.006 (not distinguishable). The pilot target ">5% significant gain" is met
against the base model and against the starter-copy (+0.034 [0.014, 0.057] for stage 3), but the gain over the *best standard codec*
is 4%, and it is the harder, more meaningful comparison. State this plainly in any claim.

**What each stage learned.** Stage 3: reliability and best-of-three. Stage 4: smaller decoder (+0.004). Stage 7: DNA line-unwrapping and
byte-position split of binary records (first real capability). Stage 8: binary delta coding (best attempts hit 1.0 and 0.718, equal
to the expert), but it dropped the DNA transform. CSV delta coding (expert about 0.70 to 0.75) was never reproduced by any policy.

**Reproducibility.** Repo (MIT), `tasks/*.json` manifests, seeds, scripts, and `runs/eval_*.jsonl` per-attempt results are committed.
Exact checkpoint paths are in the logbook. **[TODO]** publish final weights/sampler link and re-run final eval with a private salt, 16 attempts/task.

## 9. Deep dive on one training task: `train-binary-d1-1000026`

**Task.** Binary family, difficulty 1: a 65,536-byte sample of little-endian records (`<I` counter + int16 channels, c in 3..8 unknown).
Write a compressor/decompressor that works on 2 hidden files of the same kind.

**Grading.** Per hidden file: round trip must be exact; `reward = min(1, 0.5 * ref / (blob + decoder))`; reference `ref` = best of
zlib-9/bz2-9/lzma-9e (here 43,112 and 43,628 bytes). Final reward = mean of the 2 files. Best-of-3 starter earns 0.498.

**Task data and tools.** (1) `/app/data/sample.bin` (the only data the agent sees); (2) Python stdlib; (3) shell in `/app` to test on the
sample; (4) hidden files in `tests/hidden/` appear only at grading; (5) `tests/grade.py` writes `/logs/verifier/reward.txt` and a
per-file `details.json`. In our lightweight in-loop environment the "tool" is a submit-and-test call on the sample.

**Golden trajectory** (human-written and verified by `scripts/deepdive.py`; every step checked):
1. Observe: hex of the first 96 bytes shows a 4-byte slowly increasing field followed by small 16-bit values.
2. Hypothesis: records are `<I` + c x int16, with smooth channels, so 2nd-order deltas are tiny.
3. Encode: for c in 3..8, split into columns, take second differences `e = v - 2a + b`, zigzag, varint, lzma-9e; keep the smallest.
4. Decode: inverse recurrence; trailing partial record kept raw.
5. Verified: both hidden files round-trip (SHA-256 match). Blobs 18,457 and 18,425 bytes, decoder 601 bytes (628 as charged).
6. Reward: min(1, 0.5 * 43,112 / 19,085) = 1.0 and 1.0, so **1.000** (reference 0.498). Full code is in `docs/deepdive/train-binary-d1-1000026.json`.

**Policy rollouts, stage 8 checkpoint, 8 samples:** rewards `1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0`. Four reproduce the golden compression exactly (blob 18,457
and 18,425); the others fail with crashes. A **repair** example (rollout 0): turn 1 had a decoder bug (`f.pack(n, *r)` added a stray argument; the
sample test returned the traceback), and turn 2 fixed it and scored 1.0, which is the value of the 2-turn loop.

**Annotated failure** (rollout 1, reward 0.0). Turn 1 compress.py calls `f.iterpack(...)`, which does not exist (the method is
`iter_unpack`), giving `AttributeError`. The delta formula is also wrong (`e = v - (a + b)`, first-order-like with `e * 2 ^ (e >> 31)` zigzag, which is
inconsistent with the decoder's recurrence). Two independent defects: an API hallucination and an encoder/decoder mismatch. Rewards
are all-or-nothing on correctness, so a near-correct program scores 0 and the group-relative advantage pushes toward the exact
recurrence. Other failures (rollouts 5, 6) are the same class: a plausible but inconsistent transform pair (`e * 2 - (e < 128)`;
mismatched zigzag in decoder).

**Rubric breakdown (this task, stage 8 policy).** Valid on 4/8; when valid, score 1.0 (compression at or above the cap); mean 0.50 versus
0.498 starter-copy and 1.0 golden. Variance across samples (all-or-nothing) is the signal GRPO uses on this family.

## 10. Reflection

**What worked.** Staging: reliability first, then improvement. Family-balanced batches and reward amplification (scale on score minus
starter) fixed the stage 5/6 regressions. Prefill plus "no comments, under 40 lines" fixed truncation (the base model's failure was
spending its budget reasoning inside comments). Warm start by SFT on validated expert solutions was essential: pure RL from base
(pilots 1, 2) stalled or regressed.

**What did not.** RL from base found only best-of-stdlib. RL did not discover delta coding for csv. Stage 8 learned binary delta but
lost the DNA transform: a capacity/interference trade-off in a rank-32 adapter, or too few steps.

**Caveats (read these).**
- The gain over the best standard codec is small (+0.020) and mostly comes from two families.
- The technique knowledge was supplied by me (hint list in the prompt, expert SFT). This is distillation plus RL refinement.
- Eval was reused across stages for reporting; I did not tune on it, but multiple looks at 14 tasks inflate optimism. A fresh eval
  set with a private salt and 16 attempts/task is still to do.
- Billing was under-counted by my estimates (token counts only); see Section 11.
- Harbor tasks were validated locally, not yet in real Docker/Harbor.

**With the same budget, I would:** build a mixed SFT set that keeps the DNA example and adds csv delta; ablate reward design and SFT-vs-RL-only;
train more steps from stage 8 with a rehearsal term for stage-7 skills; add harder families; run the final eval on a fresh private-salt split.

## 11. Spend analysis

**[TODO: replace with the real Tinker billing page figures; my token-count estimate undercounted.]** Known: the initial $27 balance
and a $30 top-up were consumed across pilots, 8 RL stages, 2 SFT runs and evaluation (about 112 attempts x 12 policies, plus
deep-dive sampling). Line items to fill from the billing page: sampling, training, evaluation, SFT. See `docs/spend.md`; its
estimated table is stale. Local compute (RTX 5060 laptop) was used only for grading and validation.

## 12. External resources

Tinker SDK and tinker-cookbook (RL loop, `harbor_rl` recipe, renderers); Harbor task format; Qwen3.6-35B-A3B base model; Python stdlib
codecs (zlib, bz2, lzma) as the reference. The papers in Section 3 (once verified) informed framing only.

## 13. Tools, services, libraries

Tinker (training and sampling), tinker-cookbook, `chz`, Python 3.12 stdlib, pytest (18 agent tests plus grader tests), git/GitHub,
Claude Code as a coding assistant (disclosed per the repo's LLM policy). **[VERIFY]** that this disclosure matches the pilot's policy.

## 14. System diagram

```
 generators (seeded) --> tasks/{train,eval}.json --> export_harbor.py --> harbor/<task>/ (Dockerfile, tests, hidden, solve.sh)
                                   |
        SFT data (experts, validated) --> sft.py --> checkpoint
                                   |                       |
   train_grpo.py: batch(1 task/family) -> sample 8 x 2-turn episodes -> hidden-file grader -> reward (scaled) -> GRPO update (LoRA)
                                   |
   eval_heldout.py: 14 tasks x 8 attempts -> runs/eval_<stage>.jsonl -> bootstrap CI vs baselines
```

## 15. Appendix

- Repo: **[TODO: public MIT GitHub URL]**; Harbor tasks: `harbor/` (42 tasks, `dataset.json`).
- Sample task data: `harbor/train/train-binary-d1-1000026/environment/data/sample.bin`; deep-dive trace: `docs/deepdive/train-binary-d1-1000026.json`.
- Model snapshot: stage 7 final (sampler weights) **[TODO: link]**.
- Logbook: `logbook/day-01.md`, `logbook/day-02.md` **[TODO: PDF export and later days]**.
