"""GRPO training run.   python scripts/train_grpo.py <run-name> <steps> <groups_per_batch> <group_size> [families]"""
import asyncio
import sys
from pathlib import Path

import chz
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tinker_cookbook.rl import train  # noqa: E402

from codecrl.env import load_env  # noqa: E402
from codecrl.rl_env import CompressionDatasetBuilder  # noqa: E402

MODEL = "Qwen/Qwen3.6-35B-A3B"
name, steps, gpb, gs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
fams = sys.argv[5] if len(sys.argv) > 5 else "text,binary,dna,fastq"
ckpt = sys.argv[6] if len(sys.argv) > 6 else None
scale = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
load_env()
cfg = chz.Blueprint(train.Config).apply({
    "model_name": MODEL, "recipe_name": "codecrl", "log_path": str(ROOT / "runs" / name),
    "dataset_builder": CompressionDatasetBuilder(model_name=MODEL, group_size=gs, groups_per_batch=gpb, families=fams, scale=scale),
    "learning_rate": float(__import__("os").environ.get("LR", "2e-5")), "max_tokens": 2000, "eval_every": 0, "save_every": 10,
    "remove_constant_reward_groups": True, "renderer_name": "qwen3_5_disable_thinking",
}).make()
cfg = chz.replace(cfg, max_steps=steps, num_epochs=20, load_checkpoint_path=ckpt)
asyncio.run(train.main(cfg))
