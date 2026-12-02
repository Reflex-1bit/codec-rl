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

from .agent import PREFILL, SYSTEM, describe_sample, missing_feedback, parse_files, visible_feedback
from .env import load_env
from .grader import grade, grade_file
from .tasks import TaskSpec, load_manifest, visible_bytes

ROOT = Path(__file__).resolve().parent.parent
_EMPTY = tinker.ModelInput.from_ints([])


class CompressionEnv(Env):
    """Up to `max_turns` replies. After each, the model sees its score on the VISIBLE sample.
    The final reward is the hidden-file grade of the best-visible submission (floor = whatever
    the model first submitted correctly, so a failed experiment no longer costs everything)."""

    def __init__(self, spec: TaskSpec, model_name: str, max_turns: int = 2):
        self.spec, self.model_name, self.max_turns = spec, model_name, max_turns
        self.vis = visible_bytes(spec)
        self.msgs = [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": describe_sample(self.vis)}]
        self.turn, self.best, self.n_tok = 0, None, 0  # best = (visible_score, files)

    def _tok(self):
        return get_tokenizer(self.model_name)

    def _obs(self):
        tok = self._tok()
        text = tok.apply_chat_template(self.msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) + PREFILL
        return tinker.ModelInput.from_ints(tok.encode(text, add_special_tokens=False))

    async def initial_observation(self):
        return self._obs(), [self._tok().eos_token_id]

    async def step(self, action, *, extra=None):
        tok = self._tok()
        text = PREFILL + tok.decode(action)
        self.n_tok += len(action)
        files = parse_files(text)
        if set(files) != {"compress.py", "decompress.py"}:
            feedback = missing_feedback(files)
        else:
            with tempfile.TemporaryDirectory(prefix="codecrl-rl-") as d:
                for name, body in files.items():
                    (Path(d) / name).write_text(body, encoding="utf-8")
                r = await asyncio.to_thread(grade_file, Path(d), self.vis, 30)
            feedback = visible_feedback(r)
            if r.ok and (self.best is None or r.reward > self.best[0]):
                self.best = (r.reward, files)
        self.turn += 1
        stop = [tok.eos_token_id]
        if self.turn >= self.max_turns:
            reward, vis = 0.0, 0.0
            if self.best is not None:
                vis = self.best[0]
                with tempfile.TemporaryDirectory(prefix="codecrl-rl-") as d:
                    for name, body in self.best[1].items():
                        (Path(d) / name).write_text(body, encoding="utf-8")
                    reward = (await asyncio.to_thread(grade, self.spec, Path(d))).reward
            return StepResult(reward=reward, episode_done=True, next_observation=_EMPTY, next_stop_condition=stop,
                              metrics={"valid": int(reward > 0), "beats_lzma": int(reward > 0.46),
                                       "best_visible": vis, "n_tokens": self.n_tok})
        self.msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": feedback}]
        return StepResult(reward=0.0, episode_done=False, next_observation=self._obs(), next_stop_condition=stop)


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
