# Harbor-format tasks (codec-rl)

42 tasks: 28 train (`train/`) and 14 held-out eval (`eval/`), 7 data families (text, logs, json, csv, dna, fastq, binary) x difficulty 0-3.
Each task follows the Harbor layout: `task.toml`, `instruction.md`, `environment/Dockerfile`, `tests/test.sh`, `solution/solve.sh`.

- The agent sees only `environment/` (a Dockerfile and `data/sample.bin`).
- `tests/` (hidden files + stdlib-only grader) is uploaded after the agent finishes; the verifier writes `/logs/verifier/reward.txt`.
- Reference solution (`solution/solve.sh`): best of zlib/bz2/lzma per file, scores about 0.48-0.50. Beating that needs structure-aware modelling.
- The public export uses the repo's dev salt for the hidden files. Re-export with a private `CODECRL_SALT` for real evaluation:
  `CODECRL_SALT=... python scripts/export_harbor.py`.

Regenerate: `python scripts/export_harbor.py`. Validate without Docker: `python scripts/validate_harbor.py`
(checks the reference solution, an empty submission and an identity submission on every task, and that the verifier matches `codecrl.grader`).
