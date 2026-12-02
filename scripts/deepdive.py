"""Collect deep-dive material for one TRAINING task: golden (expert) solution with step-by-step checks and
sampled policy rollouts (successes and failures) with the grader's per-file breakdown.
    python scripts/deepdive.py <task_id> <sampler_path> <n_rollouts>
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from codecrl.agent import TinkerBackend, run_agent  # noqa: E402
from codecrl.experts import expert  # noqa: E402
from codecrl.grader import grade  # noqa: E402
from codecrl.rl_env import starter_scores  # noqa: E402
from codecrl.tasks import hidden_bytes, load_manifest, visible_bytes  # noqa: E402

task_id, path, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
spec = {s.task_id: s for s in load_manifest(ROOT / "tasks" / "train.json")}[task_id]
out = ROOT / "docs" / "deepdive"
vis = visible_bytes(spec)
ref = starter_scores([spec])[task_id]
info = {"task": task_id, "family": spec.family, "difficulty": spec.difficulty, "sample_bytes": len(vis),
        "reference_reward": ref, "sample_head_hex": vis[:48].hex(" ")}

# golden: run every step by hand and record it
c, d = expert(spec.family)
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    (t / "compress.py").write_text(c)
    (t / "decompress.py").write_text(d)
    steps = []
    for k in range(spec.n_hidden):
        raw = hidden_bytes(spec, k)
        (t / "in.bin").write_bytes(raw)
        subprocess.run([sys.executable, str(t / "compress.py"), str(t / "in.bin"), str(t / "blob")], check=True)
        subprocess.run([sys.executable, str(t / "decompress.py"), str(t / "blob"), str(t / "out.bin")], check=True)
        back = (t / "out.bin").read_bytes()
        steps.append({"hidden_file": k, "raw": len(raw), "blob": (t / "blob").stat().st_size,
                      "decoder": len(c) * 0 + len(d.encode()), "sha_match": hashlib.sha256(raw).hexdigest() == hashlib.sha256(back).hexdigest()})
    g = grade(spec, t)
    info["golden"] = {"compress_py": c, "decompress_py": d, "steps": steps, "reward": g.reward,
                      "per_file": [{"raw": f.raw, "blob": f.blob, "decoder": f.decoder, "ref": f.ref, "reward": round(f.reward, 4)} for f in g.files]}

backend = TinkerBackend("Qwen/Qwen3.6-35B-A3B", max_tokens=2000, model_path=path)
rolls = []
for r in range(n):
    with tempfile.TemporaryDirectory() as tmp:
        roll = run_agent(backend, spec, Path(tmp) / "r", max_turns=2)
        g = grade(spec, roll.final_dir)
        rolls.append({"rollout": r, "reward": round(g.reward, 4), "error": g.error or "; ".join(f.error for f in g.files if f.error),
                      "turn_replies": roll.transcript, "per_file": [{"raw": f.raw, "blob": f.blob, "decoder": f.decoder, "ref": f.ref,
                                                                      "reward": round(f.reward, 4), "error": f.error} for f in g.files]})
info["rollouts"] = rolls
(out / ("%s.json" % task_id)).write_text(json.dumps(info, indent=1), encoding="utf-8")
print(json.dumps({"golden_reward": info["golden"]["reward"], "ref": ref, "rollout_rewards": [x["reward"] for x in rolls]}))
