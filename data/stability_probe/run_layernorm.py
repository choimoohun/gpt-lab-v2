"""Light pre-LayerNorm ablation for the presentation; never edits src or checkpoints.

Run: .venv/bin/python data/stability_probe/run_layernorm.py
Writes light_layernorm_forward.json and light_layernorm.json beside this script.
"""
import copy
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.configs import LIGHT_CONFIG, LIGHT_TRAIN
from src.model import GPTModel
from src.utils import set_seed
from run_light import DEVICE, data, eval_lm

OUT = Path(__file__).parent
SEED = 42
EPOCHS = 16


def save(name, result):
    path = OUT / f"{name}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def fixed_checkpoint_probe(val):
    """Measure first block's norm1 input/output at fixed original Light weights."""
    set_seed(SEED)
    model = GPTModel(LIGHT_CONFIG).to(DEVICE)
    checkpoint = torch.load(ROOT / "data/light_ckpt.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    rows = {"input": [], "output": []}

    def observe(_module, arguments, output):
        for name, tensor in (("input", arguments[0]), ("output", output)):
            feature_std = tensor.std(dim=-1, unbiased=False)
            feature_mean = tensor.mean(dim=-1)
            rows[name].append((feature_std.mean().item(), feature_std.max().item(),
                               feature_mean.abs().mean().item(), tensor.shape[0] * tensor.shape[1]))

    hook = model.trf_blocks[0].norm1.register_forward_hook(observe)
    try:
        with torch.no_grad():
            for x, _ in DataLoader(val, batch_size=LIGHT_TRAIN["batch_size"], shuffle=False):
                model(x.to(DEVICE))
    finally:
        hook.remove()
    result = {"environment": {"device": str(DEVICE), "torch": torch.__version__, "seed": SEED},
              "source_checkpoint": "data/light_ckpt.pth (original 5-epoch Light pretraining)",
              "scope": "Fixed weights, first block norm1 only; 128 Light validation input windows x 64 tokens; no retraining",
              "conditions": {}}
    for name, batches in rows.items():
        tokens = sum(row[3] for row in batches)
        result["conditions"][name] = {
            "tokens": tokens,
            "mean_feature_std": sum(row[0] * row[3] for row in batches) / tokens,
            "max_feature_std": max(row[1] for row in batches),
            "mean_abs_feature_mean": sum(row[2] * row[3] for row in batches) / tokens,
        }
    save("light_layernorm_forward", result)
    print("forward", json.dumps(result, ensure_ascii=False), flush=True)


def train_comparison(train, val):
    generator = torch.Generator().manual_seed(SEED)
    batches = [[(x, y) for x, y in DataLoader(
        train, batch_size=LIGHT_TRAIN["batch_size"], shuffle=True,
        drop_last=True, generator=generator)] for _ in range(EPOCHS)]
    assert all(len(epoch) == len(batches[0]) for epoch in batches)
    set_seed(SEED)
    initial = copy.deepcopy(GPTModel(LIGHT_CONFIG).state_dict())
    result = {"environment": {"device": str(DEVICE), "torch": torch.__version__, "seed": SEED},
              "data": {"train_samples": len(train), "val_samples": len(val),
                       "context": LIGHT_CONFIG["context_length"], "batch_size": LIGHT_TRAIN["batch_size"]},
              "scope": "Fresh Light LM, 16 epochs from identical initial shared weights, same batches and AdamW; only block norm1/norm2 -> Identity; final_norm, dropout, score scaling and clipping at 1.0 retained; single seed",
              "conditions": {}}
    for name, remove in (("baseline", False), ("no_block_norm", True)):
        set_seed(SEED)
        model = GPTModel(LIGHT_CONFIG).to(DEVICE)
        model.load_state_dict(initial)
        if remove:
            for block in model.trf_blocks:
                block.norm1 = torch.nn.Identity()
                block.norm2 = torch.nn.Identity()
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
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"{name}: nonfinite loss in epoch {epoch_index}")
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if not torch.isfinite(torch.tensor(norm)).item():
                    raise RuntimeError(f"{name}: nonfinite gradient in epoch {epoch_index}")
                norms.append(norm)
                optimizer.step()
            history.append({"epoch": epoch_index, "train_full_loss": eval_lm(model, train),
                            "val_full_loss": eval_lm(model, val)})
            result["conditions"][name] = {
                "block_norm": not remove,
                "final_norm": True,
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "epochs": history,
                "steps": len(norms),
                "preclip_norm_over_1": sum(n > 1.0 for n in norms),
                "preclip_norm_max": max(norms),
                "elapsed_seconds": time.perf_counter() - started,
            }
            save("light_layernorm", result)
            print(name, epoch_index, f"val={history[-1]['val_full_loss']:.4f}", flush=True)


if __name__ == "__main__":
    set_seed(SEED)
    training, validation = data()
    fixed_checkpoint_probe(validation)
    train_comparison(training, validation)
