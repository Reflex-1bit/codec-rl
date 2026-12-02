"""Verifier entry point: grade /app/compress.py + /app/decompress.py on the hidden files in ./hidden."""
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
out.write_text("%.6f\n" % reward)
out.with_name("details.json").write_text(json.dumps(
    [{"ok": r.ok, "raw": r.raw, "blob": r.blob, "decoder": r.decoder, "ref": r.ref, "reward": r.reward,
      "error": r.error} for r in res]))
print("reward %.4f" % reward)
