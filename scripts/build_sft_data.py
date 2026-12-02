"""Build the SFT warm-start dataset: (turn-1 prompt, expert reply) pairs, each expert validated by the real grader.

    python scripts/build_sft_data.py [extra_tasks_per_family] [workers]
Uses the 28 train tasks plus extra synthetic tasks (new dialect seeds >= 2,000,000), never the eval tasks.
Keeps an example only if the expert round-trips and scores above the best-of-3 reference on that task.
"""
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from codecrl.agent import PREFILL, SYSTEM, describe_sample  # noqa: E402
from codecrl.experts import expert  # noqa: E402
from codecrl.grader import grade  # noqa: E402
from codecrl.rl_env import starter_scores  # noqa: E402
from codecrl.tasks import TaskSpec, load_manifest, visible_bytes  # noqa: E402

extra, workers = int(sys.argv[1]) if len(sys.argv) > 1 else 10, int(sys.argv[2]) if len(sys.argv) > 2 else 4
fams = ["text", "logs", "json", "csv", "dna", "fastq", "binary"]
specs = load_manifest(ROOT / "tasks" / "train.json")
seed = 2_000_000
for f in fams:
    for k in range(extra):
        seed += 1
        specs.append(TaskSpec("sft-%s-d%d-%d" % (f, k % 4, seed), "train", f, seed, 65536, k % 4, 2))
ref = starter_scores(specs)


def one(sp):
    c, d = expert(sp.family)
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "compress.py").write_text(c)
        (Path(t) / "decompress.py").write_text(d)
        r = grade(sp, Path(t)).reward
    return sp, c, d, r


rows, kept = [], 0
with ThreadPoolExecutor(workers) as ex:
    for sp, c, d, r in ex.map(one, specs):
        ok = r > ref[sp.task_id] + 1e-4
        kept += ok
        print("%-28s expert %.4f ref %.4f %s" % (sp.task_id, r, ref[sp.task_id], "keep" if ok else "drop"), flush=True)
        if ok:
            rows.append({"task": sp.task_id, "family": sp.family, "expert": r, "ref": ref[sp.task_id],
                         "system": SYSTEM, "user": describe_sample(visible_bytes(sp)),
                         "completion": c + "```\n```python\n# FILE: decompress.py\n" + d + "```"})
out = ROOT / "runs" / "sft_data.jsonl"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
by = {}
for r in rows:
    by.setdefault(r["family"], []).append(r["expert"] - r["ref"])
print("KEPT %d / %d" % (kept, len(specs)), {k: (len(v), round(sum(v) / len(v), 4)) for k, v in by.items()})
