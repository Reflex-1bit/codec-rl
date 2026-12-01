"""LLM agent loop: the model writes a compressor + decompressor, gets test
feedback on the *visible* sample, and may revise for a few turns. The final
submission is graded on hidden files by codecrl.grader.

This is a lightweight stand-in for the Harbor shell environment (the model has
one "tool": submit files and see the test result). It is cheap, deterministic
to score, and good enough to measure baseline headroom and rollout spread.
"""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .grader import grade_file
from .tasks import TaskSpec, visible_bytes

SYSTEM = """You write lossless data compressors in Python.

Task: write TWO files, compress.py and decompress.py, for data of the same kind as the sample below.
- Run as: python compress.py <input_path> <output_path>   and   python decompress.py <input_path> <output_path>
- Python standard library only. No network. Each file must be self-contained (no imports of your own modules).
- decompress(compress(x)) must equal x byte for byte. Any mismatch scores 0.
- Score = how small (compressed bytes + size of decompress.py) is compared with the best of zlib/bz2/lzma on
  NEW files from the same generator (not the sample). Matching lzma scores about 0.5; beating it scores higher.
- Put any model tables or dictionaries you need inside decompress.py; their size counts.
- Ideas: exploit the structure you see (fields, repeats, numeric deltas, small alphabets), then pass the
  result through lzma/zlib. Beating lzma needs structure-aware modelling, not just calling lzma.

A WORKING starting point (scores about 0.45) is below. Improve on it: keep it correct, change it step by step, e.g. transform the data into a more compressible form (split fields, delta-encode numbers, pack symbols) before lzma, and undo the transform in decompress.py.
```python
# FILE: compress.py
import sys, lzma
d = open(sys.argv[1], 'rb').read()
open(sys.argv[2], 'wb').write(lzma.compress(d, preset=9 | lzma.PRESET_EXTREME))
```
```python
# FILE: decompress.py
import sys, lzma
open(sys.argv[2], 'wb').write(lzma.decompress(open(sys.argv[1], 'rb').read()))
```
A broken round trip scores 0, so a safe small improvement beats a risky rewrite.
Do NOT explain or analyse. Keep the code short and simple. Your whole reply must be only the two fenced code blocks (replies are cut off after about 3000 tokens, so anything after that is lost).
Reply with exactly two fenced code blocks. The first line inside each block must be a comment naming the file:
```python
# FILE: compress.py
...
```
```python
# FILE: decompress.py
...
```
You get test feedback on the sample after each attempt and may revise."""

_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def parse_files(text: str) -> dict[str, str]:
    files = {}
    for body in _BLOCK.findall(text):
        m = re.match(r"\s*#\s*FILE:\s*(compress\.py|decompress\.py)\s*\n", body)
        if m:
            files[m.group(1)] = body[m.end():]
    return files


def describe_sample(data: bytes) -> str:
    try:
        head = data[:900].decode("utf-8")
        kind = "text"
    except UnicodeDecodeError:
        head = data[:96].hex(" ")
        kind = "binary (hex of first 96 bytes)"
    return "Sample: %d bytes, %s. Beginning:\n%s" % (len(data), kind, head)


@dataclass
class Rollout:
    final_dir: Path
    best_visible: float = 0.0
    turns: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    transcript: list = field(default_factory=list)


def run_agent(backend, spec: TaskSpec, out_dir: Path, max_turns: int = 3, timeout: int = 60) -> Rollout:
    out_dir = Path(out_dir)
    vis = visible_bytes(spec)
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": describe_sample(vis)}]
    roll = Rollout(out_dir)
    best = None
    for turn in range(max_turns):
        text, n_in, n_out = backend.generate(msgs)
        roll.turns += 1
        roll.tokens_in += n_in
        roll.tokens_out += n_out
        roll.transcript.append(text)
        files = parse_files(text)
        if set(files) != {"compress.py", "decompress.py"}:
            feedback = "Could not find both files. Reply with two fenced blocks starting with '# FILE: compress.py' and '# FILE: decompress.py'."
        else:
            cand = out_dir / ("turn%d" % turn)
            if cand.exists():
                shutil.rmtree(cand)
            cand.mkdir(parents=True)
            for name, body in files.items():
                (cand / name).write_text(body, encoding="utf-8")
            r = grade_file(cand, vis, timeout)
            score = r.reward
            if best is None or score > best[0]:
                best = (score, cand)
            if r.ok:
                feedback = ("Test on the sample: round trip OK. compressed=%d decoder=%d total=%d raw=%d "
                            "best-stdlib=%d. Sample score=%.3f. Improve it or reply with the same files."
                            % (r.blob, r.decoder, r.blob + r.decoder, r.raw, r.ref, r.reward))
            else:
                feedback = "Test on the sample FAILED: %s. Fix it and resend both files." % (r.error or "unknown error")
        msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": feedback}]
        roll.transcript.append(feedback)
    final = out_dir / "final"
    if final.exists():
        shutil.rmtree(final)
    if best is not None:
        shutil.copytree(best[1], final)
        roll.best_visible = best[0]
    else:
        final.mkdir(parents=True)
    roll.final_dir = final
    return roll


# ------------------------------------------------------------------ backends
class FakeBackend:
    """Scripted model for tests: returns canned replies in order."""
    name = "fake"

    def __init__(self, replies):
        self.replies, self.i = list(replies), 0

    def generate(self, messages):
        r = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return r, 100, len(r) // 4


class TinkerBackend:
    def __init__(self, base_model: str, max_tokens: int = 3000, temperature: float = 1.0):
        from .env import load_env
        load_env()
        import tinker
        self.name = base_model
        self._t = tinker
        self.client = tinker.ServiceClient().create_sampling_client(base_model=base_model)
        self.tok = self.client.get_tokenizer()
        self.params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature)

    def generate(self, messages):
        try:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok.encode(text, add_special_tokens=False)
        prompt = self._t.ModelInput.from_ints(ids)
        resp = self.client.sample(prompt=prompt, num_samples=1, sampling_params=self.params).result()
        toks = list(resp.sequences[0].tokens)
        return self.tok.decode(toks), len(ids), len(toks)
