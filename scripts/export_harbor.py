"""Export every task in tasks/train.json and tasks/eval.json as a Harbor-format task directory.

    python scripts/export_harbor.py [out_dir]          (default: harbor/)

Layout per task (Harbor convention, see tinker_cookbook/recipes/harbor_rl):
    task.toml, instruction.md
    environment/Dockerfile, environment/data/sample.bin   <- what the agent sees
    tests/test.sh, tests/grade.py, tests/grader_core.py, tests/_runner.py, tests/hidden/*.bin
    solution/solve.sh                                     <- reference ("golden") solution
Hidden files are uploaded only AFTER the agent finishes (Harbor copies tests/ in at grading time).
The public export uses the repo's dev salt; real training runs should export with a private CODECRL_SALT.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from codecrl.env import load_env  # noqa: E402
from codecrl.tasks import hidden_bytes, load_manifest, visible_bytes  # noqa: E402

load_env()

ORACLE_C = '''import sys, zlib, bz2, lzma
d = open(sys.argv[1], 'rb').read()
c = [b'z' + zlib.compress(d, 9), b'b' + bz2.compress(d, 9), b'l' + lzma.compress(d, preset=9 | lzma.PRESET_EXTREME)]
open(sys.argv[2], 'wb').write(min(c, key=len))
'''
ORACLE_D = '''import sys, zlib, bz2, lzma
b = open(sys.argv[1], 'rb').read()
f = {b'z'[0]: zlib.decompress, b'b'[0]: bz2.decompress, b'l'[0]: lzma.decompress}[b[0]]
open(sys.argv[2], 'wb').write(f(b[1:]))
'''

DOCKERFILE = "FROM python:3.12-slim\nWORKDIR /app\nCOPY data/sample.bin /app/data/sample.bin\n"

TEST_SH = """#!/bin/bash
# Harbor verifier: writes the reward (0..1) to /logs/verifier/reward.txt
mkdir -p /logs/verifier
cd /root 2>/dev/null || cd /
python3 /tests/grade.py /app /logs/verifier/reward.txt
"""

GRADE_PY = '''"""Verifier entry point: grade /app/compress.py + /app/decompress.py on the hidden files in ./hidden."""
import json
import sys
from pathlib import Path

from grader_core import grade_file

sub, out = Path(sys.argv[1]), Path(sys.argv[2])
hidden = sorted((Path(__file__).parent / "hidden").glob("*.bin"))
if not all((sub / n).is_file() for n in ("compress.py", "decompress.py")):
    res, reward = [], 0.0
else:
    res = [grade_file(sub, h.read_bytes(), 60) for h in hidden]
    reward = sum(r.reward for r in res) / len(res)
out.write_text("%.6f\\n" % reward)
out.with_name("details.json").write_text(json.dumps(
    [{"ok": r.ok, "raw": r.raw, "blob": r.blob, "decoder": r.decoder, "ref": r.ref, "reward": r.reward,
      "error": r.error} for r in res]))
print("reward %.4f" % reward)
'''

INSTRUCTION = """# Lossless compression task: {family} data

Write two Python programs that losslessly compress and decompress data of the same kind as the sample in `/app/data/sample.bin`
({size} bytes, family `{family}`).

- `/app/compress.py`:   `python compress.py <input_path> <output_path>`
- `/app/decompress.py`: `python decompress.py <input_path> <output_path>`
- Python standard library only, no network. Each file must be self-contained.
- `decompress(compress(x))` must equal `x` byte for byte, otherwise the file scores 0.
- You may put model tables or dictionaries in `decompress.py` or in `/app/assets/` (their size is charged to you).

## Scoring (hidden files)
Your programs are run on {n_hidden} NEW files from the same generator, which you never see. For each file the reward is
`min(1, 0.5 * ref / total)`, where `total` is the compressed size plus the size of `decompress.py` and `assets/`, and `ref` is the size
of the best of zlib-9, bz2-9 and lzma-9e on that file. Matching the best standard-library codec scores about 0.5; beating it scores more.
A failed round trip, a crash, a timeout (60 s per step) or no compression scores 0. The final reward is the mean over files.

Work in `/app`. Test your programs on the sample before you finish.
"""

TASK_TOML = """version = "1.0"

[metadata]
author_name = "Aditya Sharma"
difficulty = "{difficulty}"
category = "compression"
tags = ["lossless-compression", "{family}", "{split}"]
codecrl_task_id = "{task_id}"

[verifier]
timeout_sec = 300.0

[agent]
timeout_sec = 900.0

[environment]
build_timeout_sec = 300.0
cpus = 1
memory_mb = 2048
"""

DIFF = {0: "easy", 1: "easy", 2: "medium", 3: "hard"}


def export(spec, root: Path):
    d = root / spec.split / spec.task_id
    if d.exists():
        shutil.rmtree(d)
    (d / "environment" / "data").mkdir(parents=True)
    (d / "tests" / "hidden").mkdir(parents=True)
    (d / "solution").mkdir()
    vis = visible_bytes(spec)
    (d / "environment" / "data" / "sample.bin").write_bytes(vis)
    (d / "environment" / "Dockerfile").write_text(DOCKERFILE, newline="\n")
    (d / "instruction.md").write_text(INSTRUCTION.format(family=spec.family, size=len(vis), n_hidden=spec.n_hidden), encoding="utf-8")
    (d / "task.toml").write_text(TASK_TOML.format(difficulty=DIFF[spec.difficulty], family=spec.family,
                                                  split=spec.split, task_id=spec.task_id), newline="\n")
    (d / "tests" / "test.sh").write_text(TEST_SH, newline="\n")
    (d / "tests" / "grade.py").write_text(GRADE_PY, newline="\n")
    core = (ROOT / "codecrl" / "grader.py").read_text(encoding="utf-8")
    core = core.replace("from .tasks import TaskSpec, hidden_bytes", "TaskSpec = object\nhidden_bytes = None")
    (d / "tests" / "grader_core.py").write_text(core, newline="\n")
    shutil.copy(ROOT / "codecrl" / "_runner.py", d / "tests" / "_runner.py")
    for k in range(spec.n_hidden):
        (d / "tests" / "hidden" / ("h%d.bin" % k)).write_bytes(hidden_bytes(spec, k))
    solve = ("#!/bin/bash\n# Reference solution: pick the smallest of zlib/bz2/lzma (scores about 0.5)\nset -e\nmkdir -p /app\n"
             "cat > /app/compress.py <<'PYEOF'\n" + ORACLE_C + "PYEOF\n"
             "cat > /app/decompress.py <<'PYEOF'\n" + ORACLE_D + "PYEOF\n")
    (d / "solution" / "solve.sh").write_text(solve, newline="\n")
    return d


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "harbor"
    specs = load_manifest(ROOT / "tasks" / "train.json") + load_manifest(ROOT / "tasks" / "eval.json")
    index = []
    for s in specs:
        export(s, out)
        index.append({"task_id": s.task_id, "split": s.split, "family": s.family, "difficulty": s.difficulty})
    (out / "dataset.json").write_text(json.dumps(index, indent=1))
    print("exported %d tasks (%d train, %d eval) to %s" % (
        len(index), sum(i["split"] == "train" for i in index), sum(i["split"] == "eval" for i in index), out))
