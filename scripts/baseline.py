"""Parallel baseline: every eval task x N rollouts with an LLM agent.

    python scripts/baseline.py Qwen/Qwen3.6-35B-A3B 7 8
args: model, rollouts per task, worker threads
Writes runs/<model>/baseline.jsonl and prints a summary with an estimated cost.
"""
import json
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

# USD per 1M tokens (prefill, sample); see docs/pricing.md
PRICES = {"Qwen/Qwen3.5-4B": (0.33, 1.005), "Qwen/Qwen3.5-9B": (0.30, 0.807),
          "Qwen/Qwen3.6-35B-A3B": (0.45, 1.335)}

model, n_roll, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
specs = load_manifest(ROOT / "tasks" / "eval.json")
backend = TinkerBackend(model, max_tokens=3000)
out_dir = ROOT / "runs" / model.replace("/", "_")
out_dir.mkdir(parents=True, exist_ok=True)
log = out_dir / "baseline.jsonl"
log.write_text("")
lock = threading.Lock()
rows = []


def one(job):
    spec, r, tmp = job
    try:
        roll = run_agent(backend, spec, Path(tmp) / spec.task_id / ("r%d" % r), max_turns=2)
        g = grade(spec, roll.final_dir)
        row = {"task": spec.task_id, "family": spec.family, "difficulty": spec.difficulty, "rollout": r,
               "reward": round(g.reward, 4), "visible": round(roll.best_visible, 4), "turns": roll.turns,
               "tokens_in": roll.tokens_in, "tokens_out": roll.tokens_out,
               "error": (g.error or "; ".join(f.error for f in g.files if f.error))[:140],
               "transcript": roll.transcript}
    except Exception as e:  # keep the batch going; record the failure
        row = {"task": spec.task_id, "family": spec.family, "difficulty": spec.difficulty, "rollout": r,
               "reward": 0.0, "visible": 0.0, "turns": 0, "tokens_in": 0, "tokens_out": 0,
               "error": "EXC %s: %s" % (type(e).__name__, str(e)[:100])}
    with lock:
        rows.append(row)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print("done %d  %s r%d reward=%.3f" % (len(rows), spec.task_id, r, row["reward"]), flush=True)


with tempfile.TemporaryDirectory(prefix="codecrl-base-") as tmp:
    jobs = [(s, r, tmp) for s in specs for r in range(n_roll)]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))

by_task = {}
for x in rows:
    by_task.setdefault(x["task"], []).append(x["reward"])
tin, tout = sum(x["tokens_in"] for x in rows), sum(x["tokens_out"] for x in rows)
pin, pout = PRICES.get(model, (0, 0))
summary = {
    "model": model, "rollouts": len(rows), "tasks": len(by_task),
    "mean_reward": round(st.mean(x["reward"] for x in rows), 4),
    "frac_nonzero": round(sum(x["reward"] > 0 for x in rows) / len(rows), 3),
    "frac_beats_lzma_0.46": round(sum(x["reward"] > 0.46 for x in rows) / len(rows), 3),
    "tasks_with_spread": sum(len(set(v)) > 1 for v in by_task.values()),
    "mean_within_task_std": round(st.mean(st.pstdev(v) for v in by_task.values()), 4),
    "max_reward": max(x["reward"] for x in rows),
    "tokens_in": tin, "tokens_out": tout,
    "est_cost_usd": round(tin * pin / 1e6 + tout * pout / 1e6, 3),
    "exceptions": sum(x["error"].startswith("EXC") for x in rows),
}
print("SUMMARY " + json.dumps(summary))
(out_dir / "baseline_summary.json").write_text(json.dumps(summary, indent=1))
