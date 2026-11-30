"""Hardened grader for the compression tasks.

Submission layout (a directory the agent produces):
    compress.py    python compress.py <input_path> <output_path>
    decompress.py  python decompress.py <input_path> <output_path>
    assets/        optional files that decompress.py may read (counted in size)

Reward per hidden file:
    0                      if the round trip is not byte-exact, a step errors or
                           times out, or total size >= raw size
    min(1, 0.5 * ref / total)   otherwise, where
        total = compressed bytes + decoder bytes (decompress.py + assets/)
        ref   = best of zlib-9, bz2-9, lzma-9e on that hidden file
So matching the best standard-library codec scores 0.5, and the score can only
rise by making the *total* (payload plus decoder) smaller. Final reward is the
mean over hidden files.

Anti-exploit design:
  * hidden files are generated at grading time from a secret salt and never
    exist in any directory the agent can see;
  * decompress runs in a fresh directory containing only decompress.py, assets/
    and the compressed blob, so side-channel files written by compress.py are
    unavailable;
  * the decoder's size is charged, so embedding data in it does not help;
  * wall-clock timeouts per step.
"""
from __future__ import annotations

import bz2
import hashlib
import lzma
import os
import shutil
import subprocess
import sys
import tempfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from .tasks import TaskSpec, hidden_bytes

RUNNER = str(Path(__file__).with_name("_runner.py"))
MAX_DECODER_BYTES = 2 * 1024 * 1024
DEFAULT_TIMEOUT = 60


@dataclass
class FileResult:
    ok: bool
    raw: int = 0
    blob: int = 0
    decoder: int = 0
    ref: int = 0
    reward: float = 0.0
    error: str = ""


@dataclass
class GradeResult:
    reward: float
    files: list[FileResult] = field(default_factory=list)
    error: str = ""


def reference_size(data: bytes) -> int:
    return min(len(zlib.compress(data, 9)), len(bz2.compress(data, 9)),
               len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)))


def _decoder_bytes(sub: Path) -> int:
    n = (sub / "decompress.py").stat().st_size
    assets = sub / "assets"
    if assets.is_dir():
        n += sum(p.stat().st_size for p in assets.rglob("*") if p.is_file())
    return n


def _run(script: Path, cwd: Path, inp: Path, outp: Path, timeout: int) -> str:
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}
    if os.name == "nt":
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
    try:
        p = subprocess.run([sys.executable, "-I", RUNNER, str(script), str(inp), str(outp)],
                           cwd=cwd, env=env, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout"
    if p.returncode != 0:
        return "exit %d: %s" % (p.returncode, p.stderr.decode(errors="replace")[-300:])
    return ""


def grade_file(sub: Path, data: bytes, timeout: int = DEFAULT_TIMEOUT) -> FileResult:
    res = FileResult(ok=False, raw=len(data), ref=reference_size(data))
    res.decoder = _decoder_bytes(sub)
    if res.decoder > MAX_DECODER_BYTES:
        res.error = "decoder too large"
        return res
    with tempfile.TemporaryDirectory(prefix="codecrl-") as tmp:
        tmp = Path(tmp)
        enc, dec = tmp / "enc", tmp / "dec"
        shutil.copytree(sub, enc)
        dec.mkdir()
        shutil.copy2(sub / "decompress.py", dec / "decompress.py")
        if (sub / "assets").is_dir():
            shutil.copytree(sub / "assets", dec / "assets")
        inp, blob = tmp / "in.bin", tmp / "blob.bin"
        inp.write_bytes(data)

        err = _run(enc / "compress.py", enc, inp, blob, timeout)
        if err:
            res.error = "compress " + err
            return res
        if not blob.is_file():
            res.error = "compress produced no output"
            return res
        res.blob = blob.stat().st_size
        dblob, dout = dec / "blob.bin", dec / "out.bin"
        shutil.copy2(blob, dblob)
        err = _run(dec / "decompress.py", dec, dblob, dout, timeout)
        if err:
            res.error = "decompress " + err
            return res
        if not dout.is_file():
            res.error = "decompress produced no output"
            return res
        out = dout.read_bytes()
        if len(out) != len(data) or hashlib.sha256(out).digest() != hashlib.sha256(data).digest():
            res.error = "round trip mismatch"
            return res
    res.ok = True
    total = res.blob + res.decoder
    if total < res.raw:
        res.reward = min(1.0, 0.5 * res.ref / total)
    else:
        res.error = "no compression (total >= raw)"
    return res


def grade(spec: TaskSpec, submission_dir: str | Path, salt: str | None = None,
          timeout: int = DEFAULT_TIMEOUT) -> GradeResult:
    sub = Path(submission_dir)
    for need in ("compress.py", "decompress.py"):
        if not (sub / need).is_file():
            return GradeResult(0.0, error="missing " + need)
    files = [grade_file(sub, hidden_bytes(spec, k, salt), timeout) for k in range(spec.n_hidden)]
    return GradeResult(sum(f.reward for f in files) / len(files), files)
