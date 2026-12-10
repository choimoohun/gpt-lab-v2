"""Bounded continuation experiment; never overwrite project checkpoints or sources."""
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path('/Users/hyeonji/Documents/Jungle/gpt-lab-v2')
OUT = Path(__file__).parent
sys.path.insert(0, str(ROOT / 'src'))
from bpe import BPETokenizer
from configs import (SMOKE_CONFIG, LIGHT_CONFIG, BASIC_CONFIG,
                     SMOKE_DATA, LIGHT_DATA, BASIC_DATA,
                     SMOKE_TRAIN, LIGHT_TRAIN, BASIC_TRAIN, assert_vocab_match)
from dataset import create_dataloader_v1
from finetune import (NSMCDataset, load_sentiment_jsonl, prepare_for_classification,
                      last_token_logits)
from model import GPTModel
from train import calc_loss_batch as lm_loss, load_checkpoint
from utils import get_device, set_seed

DEVICE = get_device()
CONFIG = {'smoke': (SMOKE_CONFIG, SMOKE_DATA, SMOKE_TRAIN, 1),
          'light': (LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN, 5),
          'basic': (BASIC_CONFIG, BASIC_DATA, BASIC_TRAIN, 2)}


def save_result(name, result):
    target = OUT / f'{name}.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    temp.replace(target)


def evaluate_lm(model, loader, limit=None):
    model.eval()
    total_loss = 0.0
    tokens = 0
    with torch.no_grad():
        for j, (x, y) in enumerate(loader):
            if limit is not None and j >= limit:
                break
            n = y.numel()
            total_loss += lm_loss(x, y, model, DEVICE).item() * n
            tokens += n
    return total_loss / tokens, tokens


def evaluate_clf(model, loader, pad_id, limit=None):
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for j, (x, y) in enumerate(loader):
            if limit is not None and j >= limit:
                break
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = last_token_logits(model, x, pad_id)
            loss_sum += torch.nn.functional.cross_entropy(logits, y, reduction='sum').item()
            correct += (logits.argmax(-1) == y).sum().item()
            count += len(y)
    return loss_sum / count, correct / count, count


def persist_best(model, opt, name, epoch, metric):
    torch.save({'model_state_dict': model.state_dict(),
                'optimizer_state_dict': opt.state_dict(),
                'epoch': epoch, 'validation_loss': metric}, OUT / f'{name}_best.pth')


def run_lm(key):
    cfg, data_cfg, train_cfg, original_epochs = CONFIG[key]
    name = f'lm_{key}'
    source = ROOT / 'data' / f'{key}_ckpt.pth'
    set_seed(42)
    tok = BPETokenizer(vocab_size=data_cfg['vocab_size'])
    if key == 'smoke':
        corpus = (ROOT / 'data/nsmc_lm_train.txt').read_text()[:data_cfg['chars']]
        tok.train(corpus)
    else:
        tok.load(str(ROOT / data_cfg['vocab_path']))
        corpus = (ROOT / 'data/nsmc_lm_train.txt').read_text()[:data_cfg['chars']]
    assert_vocab_match(cfg, tok)
    val_corpus = (ROOT / 'data/nsmc_lm_val.txt').read_text()
    val_corpus = val_corpus if key == 'basic' else val_corpus[:data_cfg['chars'] // (5 if key == 'smoke' else 10)]
    ctx = cfg['context_length']
    train_loader = create_dataloader_v1(corpus, tok, batch_size=train_cfg['batch_size'],
                                         max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
    fixed_train_loader = create_dataloader_v1(corpus, tok, batch_size=train_cfg['batch_size'],
                                               max_length=ctx, stride=ctx, drop_last=True, shuffle=False)
    val_loader = create_dataloader_v1(val_corpus, tok, batch_size=train_cfg['batch_size'],
                                       max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    model = GPTModel(cfg).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg['learning_rate'],
                                   weight_decay=train_cfg['weight_decay'])
    load_checkpoint(model, optimizer, str(source), DEVICE)
    result = {'task': name, 'environment': {'python': sys.version.split()[0],
              'torch': torch.__version__, 'device': str(DEVICE)},
              'source_checkpoint': str(source), 'original_epochs': original_epochs,
              'resume_rng': 'seed 42 reset; original RNG state not in checkpoint',
              'selection': 'full validation token-weighted cross entropy after each epoch',
              'stop': '3 consecutive epochs without validation loss improvement >= 0.002; maximum 20 extra epochs',
              'data': {'train_samples': len(train_loader.dataset), 'val_samples': len(val_loader.dataset),
                       'train_batches': len(train_loader), 'val_batches': len(val_loader)},
              'history': []}
    val_loss, val_tokens = evaluate_lm(model, val_loader)
    train_loss, train_tokens = evaluate_lm(model, fixed_train_loader, limit=train_cfg['eval_iter'])
    result['history'].append({'epoch': original_epochs, 'train_sample_loss': train_loss,
                              'train_sample_tokens': train_tokens, 'val_full_loss': val_loss,
                              'val_tokens': val_tokens, 'stage': 'loaded checkpoint'})
    best = val_loss
    best_epoch = original_epochs
    persist_best(model, optimizer, name, best_epoch, best)
    save_result(name, result)
    print(name, 'baseline', result['history'][-1], flush=True)
    misses = 0
    for extra in range(1, 21):
        t0 = time.monotonic()
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = lm_loss(x, y, model, DEVICE)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg['grad_clip'])
            optimizer.step()
        epoch = original_epochs + extra
        val_loss, _ = evaluate_lm(model, val_loader)
        train_loss, _ = evaluate_lm(model, fixed_train_loader, limit=train_cfg['eval_iter'])
        if math.isfinite(val_loss) and val_loss < best - 0.002:
            best, best_epoch, misses = val_loss, epoch, 0
            persist_best(model, optimizer, name, epoch, best)
        else:
            misses += 1
        entry = {'epoch': epoch, 'train_sample_loss': train_loss, 'val_full_loss': val_loss,
                 'best_val_loss': best, 'best_epoch': best_epoch, 'misses': misses,
                 'elapsed_sec': round(time.monotonic() - t0, 1)}
        result['history'].append(entry)
        save_result(name, result)
        print(name, entry, flush=True)
        if misses >= 3:
            result['outcome'] = 'patience reached'
            break
    else:
        result['outcome'] = 'max extra epochs reached; no plateau conclusion'
    result['best_epoch'] = best_epoch
    result['best_val_loss'] = best
    save_result(name, result)
    print(name, 'DONE', result['outcome'], flush=True)


def run_clf(key):
    assert key in ('smoke', 'light')
    cfg, data_cfg, _train_cfg, original_epochs = CONFIG[key]
    name = f'clf_{key}'
    original_epochs = 2 if key == 'smoke' else 3
    set_seed(42)
    tok = BPETokenizer(vocab_size=data_cfg['vocab_size'])
    if key == 'smoke':
        tok.train((ROOT / 'data/nsmc_lm_train.txt').read_text()[:data_cfg['chars']])
    else:
        tok.load(str(ROOT / data_cfg['vocab_path']))
    assert_vocab_match(cfg, tok)
    source = ROOT / 'data' / f'{key}_ckpt.pth'
    backbone = GPTModel(cfg).to(DEVICE)
    load_checkpoint(backbone, None, str(source), DEVICE)
    set_seed(42)
    n_train, n_val = (2000, 500) if key == 'smoke' else (4000, 800)
    pad = tok.get_pad_id()
    train_rows = load_sentiment_jsonl(str(ROOT / 'data/nsmc_sentiment_train.jsonl'), limit=n_train)
    val_rows = load_sentiment_jsonl(str(ROOT / 'data/nsmc_sentiment_val.jsonl'), limit=n_val)
    train_data = NSMCDataset(train_rows, tok, max_length=cfg['context_length'], pad_token_id=pad)
    val_data = NSMCDataset(val_rows, tok, max_length=cfg['context_length'], pad_token_id=pad)
    train_loader = DataLoader(train_data, batch_size=16, shuffle=True, drop_last=True)
    fixed_train_loader = DataLoader(train_data, batch_size=64, shuffle=False)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False)
    model = prepare_for_classification(backbone, num_classes=2).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
    result = {'task': name, 'environment': {'python': sys.version.split()[0],
              'torch': torch.__version__, 'device': str(DEVICE)},
              'source_checkpoint': str(source),
              'restart': 'classification from pretrained backbone; no classification checkpoint exists',
              'selection': 'full validation example-weighted cross entropy after each epoch',
              'stop': 'after original epoch count, 3 consecutive epochs without loss improvement >= 0.002; maximum 20 total epochs',
              'data': {'train_rows': n_train, 'val_rows': n_val,
                       'train_batches': len(train_loader), 'val_batches': len(val_loader)},
              'history': []}
    best = float('inf')
    best_epoch = None
    misses = 0
    save_result(name, result)
    for epoch in range(1, 21):
        t0 = time.monotonic()
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = last_token_logits(model, x, pad)
            loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
        val_loss, val_acc, val_count = evaluate_clf(model, val_loader, pad)
        train_loss, train_acc, train_count = evaluate_clf(model, fixed_train_loader, pad, limit=5)
        if math.isfinite(val_loss) and val_loss < best - 0.002:
            best, best_epoch, misses = val_loss, epoch, 0
            persist_best(model, optimizer, name, epoch, best)
        else:
            misses += 1
        entry = {'epoch': epoch, 'train_sample_loss': train_loss, 'train_sample_acc': train_acc,
                 'train_sample_count': train_count, 'val_full_loss': val_loss,
                 'val_full_acc': val_acc, 'val_count': val_count,
                 'best_val_loss': best, 'best_epoch': best_epoch, 'misses': misses,
                 'elapsed_sec': round(time.monotonic() - t0, 1)}
        result['history'].append(entry)
        save_result(name, result)
        print(name, entry, flush=True)
        if epoch >= original_epochs and misses >= 3:
            result['outcome'] = 'patience reached'
            break
    else:
        result['outcome'] = 'max epochs reached; no plateau conclusion'
    result['best_epoch'] = best_epoch
    result['best_val_loss'] = best
    save_result(name, result)
    print(name, 'DONE', result['outcome'], flush=True)


if __name__ == '__main__':
    for task in ('lm_smoke', 'lm_light', 'lm_basic', 'clf_smoke', 'clf_light'):
        print('START', task, flush=True)
        if task.startswith('lm_'):
            run_lm(task[3:])
        else:
            run_clf(task[4:])
