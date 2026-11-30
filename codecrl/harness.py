"""Baseline harness: run agents on tasks, grade, and report the statistics that
matter for GRPO (headroom, spread within a task, share of "kept" groups).

An agent is any object with:
    name: str
    solve(spec, visible_path, out_dir, rollout) -> float   # returns cost in USD

and writes compress.py / decompress.py (and optionally assets/) into out_dir.
Reference agents below need no model. An LLM agent plugs in the same way.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import tempfile
import time
from pathlib import Path

from .grader import grade
from .tasks import TaskSpec, load_manifest, make_manifest, visible_bytes

_ROOT = Path(__file__).resolve().parent.parent


def _write(out: Path, comp: str, decomp: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "compress.py").write_text(comp)
    (out / "decompress.py").write_text(decomp)


def _lib_agent(name: str, lib: str, call_c: str, call_d: str):
    comp = "import sys, %s\nd=open(sys.argv[1],'rb').read()\nopen(sys.argv[2],'wb').write(%s)\n" % (lib, call_c)
    decomp = "import sys, %s\nd=open(sys.argv[1],'rb').read()\nopen(sys.argv[2],'wb').write(%s)\n" % (lib, call_d)

    class _A:
        def __init__(self):
            self.name = name

        def solve(self, spec, visible_path, out_dir, rollout):
            _write(Path(out_dir), comp, decomp)
            return 0.0
    return _A()


def reference_agents() -> dict:
    ident = "import sys\nopen(sys.argv[2],'wb').write(open(sys.argv[1],'rb').read())\n"

    class _Ident:
        name = "identity"

        def solve(self, spec, visible_path, out_dir, rollout):
            _write(Path(out_dir), ident, ident)
            return 0.0
    return {
        "identity": _Ident(),
        "zlib": _lib_agent("zlib", "zlib", "zlib.compress(d,9)", "zlib.decompress(d)"),
        "bz2": _lib_agent("bz2", "bz2", "bz2.compress(d,9)", "bz2.decompress(d)"),
        "lzma": _lib_agent("lzma", "lzma", "lzma.compress(d,preset=9|lzma.PRESET_EXTREME)", "lzma.decompress(d)"),
    }


def run_baseline(agent, specs: list[TaskSpec], rollouts: int, workdir: Path, timeout: int = 60) -> dict:
    rows = []
    for spec in specs:
        vis = workdir / ("%s.visible.bin" % spec.task_id)
        vis.write_bytes(visible_bytes(spec))
        for r in range(rollouts):
            out = workdir / spec.task_id / ("r%d" % r)
            t0 = time.time()
            cost = agent.solve(spec, vis, out, r)
            g = grade(spec, out, timeout=timeout)
            rows.append({"task": spec.task_id, "family": spec.family, "difficulty": spec.difficulty,
                         "rollout": r, "reward": g.reward, "cost_usd": cost,
                         "error": g.error or "; ".join(f.error for f in g.files if f.error),
                         "seconds": round(time.time() - t0, 2)})
    return {"agent": agent.name, "rollouts": rollouts, "rows": rows, "summary": summarize(rows)}


def summarize(rows: list[dict]) -> dict:
    by_task: dict[str, list[float]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r["reward"])
    means = [st.mean(v) for v in by_task.values()]
    mixed = [len(set(round(x, 6) for x in v)) > 1 for v in by_task.values()]
    return {
        "tasks": len(by_task),
        "mean_reward": round(st.mean(r["reward"] for r in rows), 4),
        "frac_zero": round(sum(r["reward"] == 0 for r in rows) / len(rows), 4),
        "mean_within_task_std": round(st.mean(st.pstdev(v) for v in by_task.values()), 4),
        "frac_tasks_with_spread": round(sum(mixed) / len(mixed), 4),   # "kept groups" for GRPO
        "min_task_mean": round(min(means), 4),
        "max_task_mean": round(max(means), 4),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="zlib", choices=sorted(reference_agents()))
    ap.add_argument("--split", default="eval", choices=["train", "eval"])
    ap.add_argument("--rollouts", type=int, default=1)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    manifest = _ROOT / "tasks" / ("%s.json" % a.split)
    specs = load_manifest(manifest) if manifest.exists() else make_manifest(a.split)
    with tempfile.TemporaryDirectory(prefix="codecrl-run-") as tmp:
        res = run_baseline(reference_agents()[a.agent], specs, a.rollouts, Path(tmp))
    print(json.dumps(res["summary"], indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
