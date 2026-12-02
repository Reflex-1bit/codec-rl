"""GRPO environment for tinker-cookbook: one episode = write compress.py/decompress.py once.

Reward = codecrl.grader.grade on HIDDEN files (never shown to the model).
"""
from __future__ import annotations

import asyncio
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chz
import tinker
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder, StepResult
from tinker_cookbook.tokenizer_utils import get_tokenizer

from .agent import PREFILL, SYSTEM, describe_sample, parse_files
from .env import load_env
from .grader import grade
from .tasks import TaskSpec, load_manifest, visible_bytes

ROOT = Path(__file__).resolve().parent.parent
_EMPTY = tinker.ModelInput.from_ints([])


class CompressionEnv(Env):
    def __init__(self, spec: TaskSpec, model_name: str):
        self.spec, self.model_name = spec, model_name

    def _tok(self):
        return get_tokenizer(self.model_name)

    async def initial_observation(self):
        tok = self._tok()
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": describe_sample(visible_bytes(self.spec))}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) + PREFILL
        ids = tok.encode(text, add_special_tokens=False)
        return tinker.ModelInput.from_ints(ids), [tok.eos_token_id]

    async def step(self, action, *, extra=None):
        tok = self._tok()
        text = PREFILL + tok.decode(action)
        files = parse_files(text)
        reward, ok = 0.0, 0
        if set(files) == {"compress.py", "decompress.py"}:
            with tempfile.TemporaryDirectory(prefix="codecrl-rl-") as d:
                for name, body in files.items():
                    (Path(d) / name).write_text(body, encoding="utf-8")
                g = await asyncio.to_thread(grade, self.spec, Path(d))
            reward, ok = g.reward, int(g.reward > 0)
        return StepResult(reward=reward, episode_done=True, next_observation=_EMPTY,
                          next_stop_condition=[tok.eos_token_id],
                          metrics={"valid": ok, "beats_lzma": int(reward > 0.46),
                                   "has_files": int(set(files) == {"compress.py", "decompress.py"}),
                                   "n_tokens": len(action)})


@dataclass(frozen=True)
class CompressionGroupBuilder(EnvGroupBuilder):
    spec: TaskSpec
    model_name: str
    group_size: int

    async def make_envs(self) -> Sequence[Env]:
        return [CompressionEnv(self.spec, self.model_name) for _ in range(self.group_size)]

    def logging_tags(self) -> list[str]:
        return [self.spec.family]


class CompressionDataset(RLDataset):
    def __init__(self, builders: list[CompressionGroupBuilder], groups_per_batch: int, seed: int = 0):
        self.builders, self.k = builders, groups_per_batch
        random.Random(seed).shuffle(self.builders)

    def get_batch(self, index: int):
        n = len(self.builders)
        return [self.builders[(index * self.k + j) % n] for j in range(self.k)]

    def __len__(self) -> int:
        return max(1, len(self.builders) // self.k)


@chz.chz
class CompressionDatasetBuilder(RLDatasetBuilder):
    model_name: str
    group_size: int = 8
    groups_per_batch: int = 8
    families: str = "text,binary,dna,fastq"  # comma list, or "all"

    async def __call__(self):
        load_env()
        fams = None if self.families == "all" else set(self.families.split(","))
        train = [s for s in load_manifest(ROOT / "tasks" / "train.json") if fams is None or s.family in fams]
        evals = [s for s in load_manifest(ROOT / "tasks" / "eval.json") if fams is None or s.family in fams]
        mk = lambda ss, g: [CompressionGroupBuilder(s, self.model_name, g) for s in ss]
        return (CompressionDataset(mk(train, self.group_size), self.groups_per_batch),
                CompressionDataset(mk(evals, self.group_size), max(1, len(evals))))
