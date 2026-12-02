"""Grade the hand-written experts (codecrl/experts.py) on every task with the real grader."""
import statistics as st
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from codecrl.experts import expert  # noqa: E402
from codecrl.grader import grade  # noqa: E402
from codecrl.rl_env import starter_scores  # noqa: E402
from codecrl.tasks import load_manifest  # noqa: E402

root = Path(__file__).resolve().parent.parent
specs = load_manifest(root / "tasks" / "train.json") + load_manifest(root / "tasks" / "eval.json")
ref = starter_scores(specs)
R, tot = {}, []
for sp in specs:
    c, d = expert(sp.family)
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "compress.py").write_text(c)
        (Path(t) / "decompress.py").write_text(d)
        r = grade(sp, Path(t))
    R.setdefault(sp.family, []).append((r.reward, ref[sp.task_id], sp.split, [f.error for f in r.files if f.error]))
for fam, v in R.items():
    print(fam, "expert %.4f ref %.4f gain %+.4f" % (st.mean(x[0] for x in v), st.mean(x[1] for x in v), st.mean(x[0] - x[1] for x in v)),
          "errors:", [x[3][0][:80] for x in v if x[3]][:1])
    tot += [x[0] - x[1] for x in v]
print("ALL gain vs reference %+.4f over %d tasks" % (st.mean(tot), len(tot)))
