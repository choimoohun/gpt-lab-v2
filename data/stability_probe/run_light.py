"""Controlled Light ablations; keeps the earlier Smoke and classifier artifacts intact.

Run: .venv/bin/python data/stability_probe/run_light.py forward|lm|long
No project checkpoint is overwritten. Results: light_forward.json, light_lm.json,
and light_lm_long.json (16-epoch comparison).
"""
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import attention as attention_module
from src.bpe import BPETokenizer
from src.configs import LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN, assert_vocab_match
from src.dataset import GPTDatasetV1
from src.model import GPTModel
from src.utils import get_device, set_seed

OUT = Path(__file__).parent
DEVICE = get_device()
SEED = 42
EPOCHS = 5


def save(name, result):
    path = OUT / f"{name}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def data():
    train_text = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")[:LIGHT_DATA["chars"]]
    val_text = (ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")[:LIGHT_DATA["chars"] // 10]
    tokenizer = BPETokenizer(LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
    assert_vocab_match(LIGHT_CONFIG, tokenizer)
    context = LIGHT_CONFIG["context_length"]
    train = GPTDatasetV1(train_text, tokenizer, context, context)
    val = GPTDatasetV1(val_text, tokenizer, context, context)
    assert len(train) > 0 and len(val) > 0
    return train, val


def eval_lm(model, dataset):
    model.eval()
    total, tokens = 0.0, 0
    with torch.no_grad():
        for x, y in DataLoader(dataset, batch_size=LIGHT_TRAIN["batch_size"], shuffle=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            n = y.numel()
            total += torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item() * n
            tokens += n
    assert tokens
    return total / tokens


def no_scale_attention(q, k, v, mask=None, dropout=None):
    scores = q @ k.transpose(-2, -1)
    if mask is not None:
        scores = scores.masked_fill(mask, -torch.inf)
    weights = torch.softmax(scores, dim=-1)
    used = dropout(weights) if dropout is not None else weights
    return used @ v, weights


def forward():
    """Compare score scaling on the fixed ORIGINAL Light pretraining checkpoint."""
    set_seed(SEED)
    _, val = data()
    model = GPTModel(LIGHT_CONFIG).to(DEVICE)
    checkpoint = torch.load(ROOT / "data/light_ckpt.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    attention = model.trf_blocks[0].att
    seen = []
    hook = attention.register_forward_pre_hook(lambda _module, args: seen.append(args[0].detach()))
    samples = {"scaled": [], "unscaled": []}
    try:
        with torch.no_grad():
            for x, _ in DataLoader(val, batch_size=LIGHT_TRAIN["batch_size"], shuffle=False):
                seen.clear()
                model(x.to(DEVICE))
                assert len(seen) == 1
                b, t, _ = seen[0].shape
                q = attention.W_query(seen[0]).view(b, t, attention.num_heads, attention.head_dim).transpose(1, 2)
                k = attention.W_key(seen[0]).view(b, t, attention.num_heads, attention.head_dim).transpose(1, 2)
                scores = (q @ k.transpose(-2, -1))[:, :, -1, :]
                for name, divisor in (("scaled", math.sqrt(attention.head_dim)), ("unscaled", 1.0)):
                    weights = torch.softmax(scores / divisor, dim=-1)
                    entropy = -(weights * weights.clamp_min(1e-12).log()).sum(-1) / math.log(t)
                    samples[name].extend(zip(weights.max(-1).values.cpu().reshape(-1).tolist(),
                                             entropy.cpu().reshape(-1).tolist()))
    finally:
        hook.remove()
    result = {"environment": {"device": str(DEVICE), "torch": torch.__version__, "seed": SEED},
              "source_checkpoint": "data/light_ckpt.pth (original 5-epoch Light pretraining)",
              "scope": "Fixed checkpoint, first block, all heads, final query, entire Light configured validation slice; no retraining",
              "data": {"val_samples": len(val), "context": LIGHT_CONFIG["context_length"], "head_dim": attention.head_dim},
              "conditions": {name: {"rows": len(rows),
                                    "mean_largest_weight": sum(r[0] for r in rows) / len(rows),
                                    "mean_normalized_entropy": sum(r[1] for r in rows) / len(rows)}
                             for name, rows in samples.items()}}
    save("light_forward", result)
    print("light_forward", json.dumps(result, ensure_ascii=False), flush=True)


def lm(epochs=EPOCHS, output="light_lm"):
    """Train three Light runs from identical initialization, fixed batches and optimizer."""
    set_seed(SEED)
    train, val = data()
    generator = torch.Generator().manual_seed(SEED)
    batches = [[(x, y) for x, y in DataLoader(train, batch_size=LIGHT_TRAIN["batch_size"],
                                                 shuffle=True, drop_last=True, generator=generator)]
               for _ in range(epochs)]
    assert all(len(epoch) == len(batches[0]) for epoch in batches)
    set_seed(SEED)
    initial = copy.deepcopy(GPTModel(LIGHT_CONFIG).state_dict())
    original = attention_module.scaled_dot_product_attention
    result = {"environment": {"device": str(DEVICE), "torch": torch.__version__, "seed": SEED},
              "data": {"train_samples": len(train), "val_samples": len(val),
                       "context": LIGHT_CONFIG["context_length"], "batch_size": LIGHT_TRAIN["batch_size"]},
              "scope": f"Light LM, {epochs} epochs from same random initial weights, batch order and AdamW; entire configured validation slice; single seed",
              "conditions": {}}
    try:
        for name, scaling, clipping in (("baseline", True, True), ("no_scale", False, True),
                                        ("no_clip", True, False)):
            attention_module.scaled_dot_product_attention = original if scaling else no_scale_attention
            set_seed(SEED)
            model = GPTModel(LIGHT_CONFIG).to(DEVICE)
            model.load_state_dict(initial)
            optimizer = torch.optim.AdamW(model.parameters(), lr=LIGHT_TRAIN["learning_rate"],
                                          weight_decay=LIGHT_TRAIN["weight_decay"])
            history, norms = [], []
            started = time.perf_counter()
            for epoch_index, epoch_batches in enumerate(batches, start=1):
                model.train()
                for x, y in epoch_batches:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    optimizer.zero_grad()
                    logits = model(x)
                    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                    loss.backward()
                    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                                1.0 if clipping else float("inf")))
                    norms.append(norm)
                    optimizer.step()
                history.append({"epoch": epoch_index, "train_full_loss": eval_lm(model, train),
                                "val_full_loss": eval_lm(model, val)})
                result["conditions"][name] = {"scale_scores": scaling, "clip_at_1": clipping,
                    "epochs": history, "steps": len(norms), "preclip_norm_over_1": sum(n > 1.0 for n in norms),
                    "preclip_norm_max": max(norms), "preclip_norm_mean": sum(norms) / len(norms),
                    "elapsed_seconds": time.perf_counter() - started}
                save(output, result)
                print(name, epoch_index, f"val={history[-1]['val_full_loss']:.4f}",
                      f"elapsed={result['conditions'][name]['elapsed_seconds']:.1f}s", flush=True)
    finally:
        attention_module.scaled_dot_product_attention = original


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action == "forward":
        forward()
    elif action == "lm":
        lm()
    elif action == "long":
        lm(epochs=16, output="light_lm_long")
    else:
        raise SystemExit("usage: run_light.py forward|lm|long")
