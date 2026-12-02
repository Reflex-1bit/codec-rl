"""Supervised warm start on validated expert solutions.   python scripts/sft.py <run-name> <start_state_path> [epochs] [lr] [batch]"""
import json
import random
import sys
from pathlib import Path

import tinker
import torch
from tinker_cookbook import checkpoint_utils
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from codecrl.agent import PREFILL  # noqa: E402
from codecrl.env import load_env  # noqa: E402

MODEL = "Qwen/Qwen3.6-35B-A3B"
name, start = sys.argv[1], sys.argv[2]
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
lr = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-4
bs = int(sys.argv[5]) if len(sys.argv) > 5 else 16
load_env()
tok = get_tokenizer(MODEL)
rows = [json.loads(l) for l in (ROOT / "runs" / "sft_data.jsonl").read_text(encoding="utf-8").splitlines()]
eos = tok.eos_token_id
data = []
for r in rows:
    msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}]
    p = tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) + PREFILL,
                   add_special_tokens=False)
    c = tok.encode(r["completion"], add_special_tokens=False) + [eos]
    data.append(datum_from_model_input_weights(tinker.ModelInput.from_ints(p + c),
                                               torch.tensor([0.0] * len(p) + [1.0] * len(c)), max_length=8192, reduction="mean"))
print("examples", len(data), "avg tokens", sum(d.model_input.length for d in data) // len(data), flush=True)

svc = tinker.ServiceClient()
tc = svc.create_training_client_from_state(start).result()
log = ROOT / "runs" / name
log.mkdir(parents=True, exist_ok=True)
steps = epochs * (len(data) // bs)
step = 0
rng = random.Random(0)
for ep in range(epochs):
    order = list(range(len(data)))
    rng.shuffle(order)
    for b in range(len(data) // bs):
        batch = [data[i] for i in order[b * bs:(b + 1) * bs]]
        cur = lr * max(0.1, 1.0 - step / steps)
        f = tc.forward_backward(batch, loss_fn="cross_entropy")
        o = tc.optim_step(tinker.AdamParams(learning_rate=cur, beta1=0.9, beta2=0.95, eps=1e-8))
        res = f.result()
        o.result()
        nll = 0.0
        n = 0
        for out, d in zip(res.loss_fn_outputs, batch):
            lp = out["logprobs"].to_torch()
            w = d.loss_fn_inputs["weights"].to_torch()
            nll += float(-(lp * w).sum())
            n += 1
        print("epoch %d step %d lr %.2e train_nll %.4f" % (ep, step, cur, nll / n), flush=True)
        step += 1
checkpoint_utils.save_checkpoint(training_client=tc, name="final", log_path=str(log), kind="both",
                                 loop_state={"batch": step}, ttl_seconds=None)
print("saved", (log / "checkpoints.jsonl").read_text()[-300:])
