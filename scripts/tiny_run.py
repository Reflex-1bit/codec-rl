"""Tiny capped real-model run to measure token use per rollout.

    python scripts/tiny_run.py Qwen/Qwen3.5-4B 2 1
args: model, number of tasks, rollouts per task
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from codecrl.agent import TinkerBackend, run_agent  # noqa: E402
from codecrl.grader import grade  # noqa: E402
from codecrl.tasks import load_manifest  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
model, n_tasks, n_roll =sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
specs = load_manifest(Path(__file__).resolve().parent.parent / "tasks" / "eval.json")
# spread across families: take every k-th task
step = max(1, len(specs) // n_tasks)
specs = specs[::step][:n_tasks]
backend = TinkerBackend(model, max_tokens=3000)
rows = []
with tempfile.TemporaryDirectory(prefix="codecrl-tiny-") as tmp:
    for spec in specs:
        for r in range(n_roll):
            roll = run_agent(backend, spec, Path(tmp) / spec.task_id / ("r%d" % r), max_turns=2)
            g = grade(spec, roll.final_dir)
            rows.append({"task": spec.task_id, "reward": round(g.reward, 4), "visible": round(roll.best_visible, 4),
                         "turns": roll.turns, "tokens_in": roll.tokens_in, "tokens_out": roll.tokens_out,
                         "error": (g.error or "; ".join(f.error for f in g.files if f.error))[:120]})
            print(json.dumps(rows[-1]), flush=True)
            tdir = Path(__file__).resolve().parent.parent / "runs" / model.replace("/", "_")
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / ("%s-r%d.txt" % (spec.task_id, r))).write_text("\n\n=====\n\n".join(roll.transcript), encoding="utf-8")
print("TOTAL tokens_in=%d tokens_out=%d" % (sum(x["tokens_in"] for x in rows), sum(x["tokens_out"] for x in rows)))
