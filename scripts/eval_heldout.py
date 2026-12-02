"""Held-out eval, single turn (same protocol as GRPO training).
    python scripts/eval_heldout.py <label> <rollouts/task> <workers> [sampler_path]
Writes runs/eval_<label>.jsonl (with replies) and prints mean reward + bootstrap CI over tasks."""
import json
import random
import statistics as st
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from codecrl.agent import TinkerBackend, run_agent  # noqa: E402
from codecrl.grader import grade  # noqa: E402
from codecrl.tasks import load_manifest  # noqa: E402

MODEL = "Qwen/Qwen3.6-35B-A3B"
label, n_roll, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
path = sys.argv[4] if len(sys.argv) > 4 else None
specs = load_manifest(ROOT / "tasks" / "eval.json")
backend = TinkerBackend(MODEL, max_tokens=int(__import__("os").environ.get("MAXTOK","2500")), model_path=path)
log = ROOT / "runs" / ("eval_%s.jsonl" % label)
log.write_text("")
lock, rows = threading.Lock(), []


def one(job):
    spec, r, tmp = job
    try:
        roll = run_agent(backend, spec, Path(tmp) / spec.task_id / ("r%d" % r), max_turns=int(__import__("os").environ.get("TURNS","1")))
        g = grade(spec, roll.final_dir)
        row = {"task": spec.task_id, "family": spec.family, "rollout": r, "reward": round(g.reward, 4),
               "tokens_out": roll.tokens_out, "reply": roll.transcript[0],
               "error": (g.error or "; ".join(f.error for f in g.files if f.error))[:140]}
    except Exception as e:
        row = {"task": spec.task_id, "family": spec.family, "rollout": r, "reward": 0.0, "tokens_out": 0,
               "reply": "", "error": "EXC %s: %s" % (type(e).__name__, str(e)[:100])}
    with lock:
        rows.append(row)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


with tempfile.TemporaryDirectory(prefix="codecrl-eval-") as tmp:
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, [(s, r, tmp) for s in specs for r in range(n_roll)]))

by = {}
for x in rows:
    by.setdefault(x["task"], []).append(x["reward"])
means = [st.mean(v) for v in by.values()]
rng = random.Random(0)
boots = sorted(st.mean(rng.choices(means, k=len(means))) for _ in range(5000))
print("RESULT %s n=%d mean=%.4f CI95=[%.4f, %.4f] nonzero=%.3f above_lzma=%.3f" % (
    label, len(rows), st.mean(means), boots[125], boots[4875],
    sum(x["reward"] > 0 for x in rows) / len(rows), sum(x["reward"] > 0.46 for x in rows) / len(rows)))
