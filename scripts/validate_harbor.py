"""Validate the exported Harbor tasks without Docker.

For every task: (1) run solution/solve.sh against a temp /app and grade it with tests/grade.py,
(2) check the reward equals codecrl.grader.grade on the same files, (3) check an empty /app scores 0,
(4) check an identity (no compression) submission scores 0, (5) bash -n on test.sh and solve.sh.
    python scripts/validate_harbor.py [harbor_dir]
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from codecrl.env import load_env  # noqa: E402
from codecrl.grader import grade  # noqa: E402
from codecrl.tasks import load_manifest  # noqa: E402

load_env()
root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "harbor"
specs = {s.task_id: s for s in load_manifest(ROOT / "tasks" / "train.json") + load_manifest(ROOT / "tasks" / "eval.json")}


def run_verifier(task: Path, app: Path) -> float:
    out = app.parent / "reward.txt"
    subprocess.run([sys.executable, str(task / "tests" / "grade.py"), str(app), str(out)], check=True,
                   capture_output=True, cwd=str(task / "tests"))
    return float(out.read_text())


bad, rows = [], []
for task in sorted(p for p in root.glob("*/*") if (p / "task.toml").is_file()):
    spec = specs[task.name]
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        app = t / "app"
        app.mkdir()
        solve = (task / "solution" / "solve.sh").read_text()
        for name, body in re.findall(r"cat > /app/(\w+\.py) <<'PYEOF'\n(.*?)PYEOF", solve, re.S):
            (app / name).write_text(body)
        golden = run_verifier(task, app)
        direct = grade(spec, app).reward
        empty = app.parent / "empty"
        empty.mkdir()
        none = run_verifier(task, empty)
        ident = t / "ident"
        ident.mkdir()
        (ident / "compress.py").write_text("import sys,shutil;shutil.copy(sys.argv[1],sys.argv[2])\n")
        (ident / "decompress.py").write_text("import sys,shutil;shutil.copy(sys.argv[1],sys.argv[2])\n")
        idr = run_verifier(task, ident)
    ok = abs(golden - direct) < 1e-5 and none == 0.0 and idr == 0.0 and 0.3 < golden <= 1.0
    for sh in (task / "tests" / "test.sh", task / "solution" / "solve.sh"):
        ok &= subprocess.run(["bash", "-n", str(sh)], capture_output=True).returncode == 0
    ok &= (task / "environment" / "Dockerfile").is_file() and (task / "instruction.md").is_file()
    rows.append((task.name, golden, direct, none, idr, ok))
    if not ok:
        bad.append(task.name)
    print("%-26s golden=%.4f direct=%.4f empty=%.1f identity=%.1f %s" % (task.name, golden, direct, none, idr, "OK" if ok else "FAIL"))
print("TASKS %d  PASSED %d  FAILED %s" % (len(rows), len(rows) - len(bad), bad))
sys.exit(1 if bad else 0)
