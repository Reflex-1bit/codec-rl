"""Task specs and manifests.

Seed ranges follow the held-out convention: eval seeds in [500_000, 600_000),
train seeds from 1_000_000 up, so the two can never collide.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from .datagen import FAMILIES, generate

EVAL_SEED_BASE = 500_000
TRAIN_SEED_BASE = 1_000_000
DEFAULT_SIZE = 64 * 1024
N_HIDDEN = 2


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    split: str          # "train" | "eval"
    family: str
    seed: int
    size: int
    difficulty: int     # 0 (easy, very redundant) .. 3 (hard, noisy)
    n_hidden: int = N_HIDDEN


def visible_bytes(spec: TaskSpec) -> bytes:
    """The sample the agent is allowed to see. Uses no secret salt."""
    return generate(spec.family, spec.seed, "visible", spec.size, spec.difficulty)


def hidden_bytes(spec: TaskSpec, k: int, salt: str | None = None) -> bytes:
    """Held-out file k. The grader must run with a secret CODECRL_SALT so that
    knowing this repository does not reveal the hidden bytes."""
    if salt is None:
        salt = os.environ.get("CODECRL_SALT", "dev-salt")
    return generate(spec.family, spec.seed, "hidden:%d" % k, spec.size, spec.difficulty, salt)


def make_manifest(split: str) -> list[TaskSpec]:
    if split == "eval":
        base, diffs = EVAL_SEED_BASE, (1, 3)
    elif split == "train":
        base, diffs = TRAIN_SEED_BASE, (0, 1, 2, 3)
    else:
        raise ValueError(split)
    specs, seed = [], base
    for fam in FAMILIES:
        for diff in diffs:
            seed += 1
            specs.append(TaskSpec("%s-%s-d%d-%d" % (split, fam, diff, seed), split, fam, seed,
                                  DEFAULT_SIZE, diff))
    return specs


def load_manifest(path: str | Path) -> list[TaskSpec]:
    return [TaskSpec(**row) for row in json.loads(Path(path).read_text())]


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "tasks"
    out.mkdir(exist_ok=True)
    tr, ev = make_manifest("train"), make_manifest("eval")
    assert not {t.seed for t in tr} & {t.seed for t in ev}
    for name, specs in (("train", tr), ("eval", ev)):
        (out / ("%s.json" % name)).write_text(json.dumps([asdict(s) for s in specs], indent=1) + "\n")
    print("wrote %d train and %d eval task specs to %s" % (len(tr), len(ev), out), file=sys.stderr)


if __name__ == "__main__":
    main()
