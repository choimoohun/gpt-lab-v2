"""Bounded, one-seed probes for a four-minute presentation; no source/checkpoint writes.

Run from repo root: .venv/bin/python data/stability_probe/run.py smoke|classify
Results are written beside this file. This is not the notebook baseline.
"""
import copy
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import attention as attention_module
from src.bpe import BPETokenizer
from src.configs import SMOKE_CONFIG, SMOKE_DATA, SMOKE_TRAIN, LIGHT_CONFIG, LIGHT_DATA
from src.dataset import GPTDatasetV1
from src.finetune import NSMCDataset, load_sentiment_jsonl, prepare_for_classification, last_token_logits
from src.model import GPTModel
from src.utils import get_device, set_seed

OUT = Path(__file__).parent
DEVICE = get_device()
SEED = 42


def write(name, payload):
    path = OUT / f'{name}.json'
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(name, json.dumps(payload, ensure_ascii=False), flush=True)


def unscaled_attention(q, k, v, mask=None, dropout=None):
    """Only remove /sqrt(D); preserve mask, softmax axis and dropout behavior."""
    scores = q @ k.transpose(-2, -1)
    if mask is not None:
        scores = scores.masked_fill(mask, -torch.inf)
    weights = torch.softmax(scores, dim=-1)
    used = dropout(weights) if dropout is not None else weights
    return used @ v, weights


def evaluate_lm(model, dataset, batch_size=4):
    model.eval()
    total, tokens = 0.0, 0
    with torch.no_grad():
        for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            n = y.numel()
            total += torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)).item() * n
            tokens += n
    return total / tokens


def probe_smoke():
    set_seed(SEED)
    corpus = (ROOT / 'data/nsmc_lm_train.txt').read_text(encoding='utf-8')[:SMOKE_DATA['chars']]
    val_text = (ROOT / 'data/nsmc_lm_val.txt').read_text(encoding='utf-8')[:SMOKE_DATA['chars'] // 5]
    tok = BPETokenizer(SMOKE_DATA['vocab_size']).train(corpus)
    train_ds = GPTDatasetV1(corpus, tok, SMOKE_CONFIG['context_length'], SMOKE_CONFIG['context_length'])
    val_ds = GPTDatasetV1(val_text, tok, SMOKE_CONFIG['context_length'], SMOKE_CONFIG['context_length'])
    assert len(train_ds) > 0 and len(val_ds) > 0
    g = torch.Generator().manual_seed(SEED)
    batches = []
    for epoch in range(5):
        batches.append([(x, y) for x, y in DataLoader(train_ds, batch_size=SMOKE_TRAIN['batch_size'], shuffle=True, drop_last=True, generator=g)])
    set_seed(SEED)
    initial = copy.deepcopy(GPTModel(SMOKE_CONFIG).state_dict())
    original = attention_module.scaled_dot_product_attention
    result = {'environment': {'device': str(DEVICE), 'torch': torch.__version__, 'seed': SEED},
              'data': {'train_samples': len(train_ds), 'val_samples': len(val_ds), 'context': 32},
              'conditions': {}, 'scope': 'Smoke LM, 5 epochs from identical initial weights, batch order and optimizer settings; entire configured validation slice'}
    try:
        for name, scale, clip in [('baseline', True, True), ('no_scale', False, True), ('no_clip', True, False)]:
            attention_module.scaled_dot_product_attention = original if scale else unscaled_attention
            set_seed(SEED)
            model = GPTModel(SMOKE_CONFIG).to(DEVICE)
            model.load_state_dict(initial)
            optimizer = torch.optim.AdamW(model.parameters(), lr=SMOKE_TRAIN['learning_rate'], weight_decay=SMOKE_TRAIN['weight_decay'])
            hist = []
            pre_norms = []
            for epoch, epoch_batches in enumerate(batches, start=1):
                model.train()
                for x, y in epoch_batches:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    optimizer.zero_grad()
                    logits = model(x)
                    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                    loss.backward()
                    pre = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0 if clip else float('inf')))
                    pre_norms.append(pre)
                    optimizer.step()
                hist.append({'epoch': epoch, 'train_full_loss': evaluate_lm(model, train_ds),
                             'val_full_loss': evaluate_lm(model, val_ds)})
            result['conditions'][name] = {'scale_scores': scale, 'clip_at_1': clip, 'epochs': hist,
                'steps': len(pre_norms), 'preclip_norm_over_1': sum(v > 1.0 for v in pre_norms),
                'preclip_norm_max': max(pre_norms), 'preclip_norm_mean': sum(pre_norms)/len(pre_norms)}
            write('smoke', result)
    finally:
        attention_module.scaled_dot_product_attention = original


def evaluate_clf(model, dataset, batch_size=64):
    model.eval()
    total, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = last_token_logits(model, x, 0)
            total += torch.nn.functional.cross_entropy(logits, y, reduction='sum').item()
            correct += (logits.argmax(-1) == y).sum().item()
            count += len(y)
    return {'loss': total/count, 'accuracy': correct/count, 'count': count}


def probe_classifier():
    set_seed(SEED)
    tok = BPETokenizer(LIGHT_DATA['vocab_size']).load(ROOT / LIGHT_DATA['vocab_path'])
    rows = load_sentiment_jsonl(ROOT / 'data/nsmc_sentiment_train.jsonl', limit=4000)
    vals = load_sentiment_jsonl(ROOT / 'data/nsmc_sentiment_val.jsonl', limit=800)
    train_ds = NSMCDataset(rows, tok, max_length=LIGHT_CONFIG['context_length'], pad_token_id=0)
    val_ds = NSMCDataset(vals, tok, max_length=LIGHT_CONFIG['context_length'], pad_token_id=0)
    ckpt = torch.load(ROOT / 'data/light_ckpt.pth', map_location='cpu', weights_only=True)
    result = {'environment': {'device': str(DEVICE), 'torch': torch.__version__, 'seed': SEED},
              'data': {'train_rows': len(train_ds), 'val_rows': len(val_ds), 'context': 64},
              'source_checkpoint': 'data/light_ckpt.pth (original 5-epoch pretraining)',
              'scope': 'Light classifier, 5 fixed epochs; global dropout p=0.1 vs p=0, same initial weights, shuffle generator, data, steps and full train/validation evaluation; single seed',
              'conditions': {}}
    for name, p in [('dropout_0_1', 0.1), ('dropout_0', 0.0)]:
        cfg = {**LIGHT_CONFIG, 'drop_rate': p}
        set_seed(SEED)
        model = GPTModel(cfg)
        model.load_state_dict(ckpt['model_state_dict'])
        set_seed(SEED)
        model = prepare_for_classification(model).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=True,
                                  generator=torch.Generator().manual_seed(SEED))
        history = []
        for epoch in range(1, 6):
            model.train()
            for x, y in train_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(last_token_logits(model, x, 0), y)
                loss.backward()
                opt.step()
            history.append({'epoch': epoch, 'train_full': evaluate_clf(model, train_ds),
                            'val_full': evaluate_clf(model, val_ds)})
            result['conditions'][name] = {'drop_rate': p, 'epochs': history}
            write('classifier', result)


def probe_forward():
    """Observe softmax concentration on the same checkpoint/input, without retraining."""
    set_seed(SEED)
    corpus = (ROOT / 'data/nsmc_lm_train.txt').read_text(encoding='utf-8')[:SMOKE_DATA['chars']]
    val_text = (ROOT / 'data/nsmc_lm_val.txt').read_text(encoding='utf-8')[:SMOKE_DATA['chars'] // 5]
    tok = BPETokenizer(SMOKE_DATA['vocab_size']).train(corpus)
    val_ds = GPTDatasetV1(val_text, tok, SMOKE_CONFIG['context_length'], SMOKE_CONFIG['context_length'])
    model = GPTModel(SMOKE_CONFIG).to(DEVICE)
    ckpt = torch.load(ROOT / 'data/smoke_ckpt.pth', map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    att = model.trf_blocks[0].att
    seen = []
    hook = att.register_forward_pre_hook(lambda _module, args: seen.append(args[0].detach()))
    rows = {'scaled': [], 'unscaled': []}
    try:
        with torch.no_grad():
            for x, _y in DataLoader(val_ds, batch_size=4, shuffle=False):
                seen.clear()
                model(x.to(DEVICE))
                assert len(seen) == 1
                b, t, _ = seen[0].shape
                q = att.W_query(seen[0]).view(b, t, att.num_heads, att.head_dim).transpose(1, 2)
                k = att.W_key(seen[0]).view(b, t, att.num_heads, att.head_dim).transpose(1, 2)
                score = (q @ k.transpose(-2, -1))[:, :, -1, :]
                for name, divisor in [('scaled', math.sqrt(att.head_dim)), ('unscaled', 1.0)]:
                    w = torch.softmax(score / divisor, dim=-1)
                    entropy = -(w * w.clamp_min(1e-12).log()).sum(-1) / math.log(t)
                    rows[name].extend(zip(w.max(-1).values.cpu().reshape(-1).tolist(),
                                          entropy.cpu().reshape(-1).tolist()))
    finally:
        hook.remove()
    result = {'environment': {'device': str(DEVICE), 'torch': torch.__version__, 'seed': SEED},
              'scope': 'Original Smoke 1-epoch checkpoint; first block, all heads, final query, full configured validation slice; fixed weights, no retraining',
              'val_samples': len(val_ds), 'head_dim': att.head_dim, 'token_context': SMOKE_CONFIG['context_length'],
              'conditions': {name: {'rows': len(samples),
                                    'mean_largest_weight': sum(v[0] for v in samples)/len(samples),
                                    'mean_normalized_entropy': sum(v[1] for v in samples)/len(samples)}
                             for name, samples in rows.items()}}
    write('forward', result)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else ''
    if which == 'smoke':
        probe_smoke()
    elif which == 'classify':
        probe_classifier()
    elif which == 'forward':
        probe_forward()
    else:
        raise SystemExit('usage: run.py smoke|classify|forward')
