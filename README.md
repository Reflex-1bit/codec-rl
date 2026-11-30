# codec-rl

RL environments for **agentic lossless compression**: an agent writes a compressor and decompressor inside a sandbox for a given data type, and is graded on exact round-trip plus compression ratio against standard baselines (zstd / xz).

Target: post-train a small LLM (e.g. Qwen3.5-4B) with GRPO and measure a statistically significant gain on held-out tasks.

## Status

Work in progress. See [`logbook/`](logbook/) for the daily log.

## Layout

| Path | Contents |
|---|---|
| `envs/train/` | Training environments (Harbor format) |
| `envs/eval/` | Held-out evaluation environments (Harbor format) |
| `scripts/` | Task generators, grading, training and eval drivers |
| `logbook/` | Daily logbook (markdown, exported to PDF) |
| `docs/` | Report outline, design notes, spend tracker |

## Reproducing

To be filled in as the pipeline is built. The goal is that this repository alone reproduces the tasks, training run and evaluation.

## License

MIT, see [LICENSE](LICENSE).
