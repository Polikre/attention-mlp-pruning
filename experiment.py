"""Paired pruning experiments on a character-level causal Transformer."""
import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (17, 29, 43)
LEVELS = (1, 10, 30, 50, 70, 90)
CONTEXT, WIDTH, HEADS, LAYERS, BATCH = 32, 48, 4, 2, 64
BASE_EPOCHS = 2
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.attn = nn.ModuleDict({k: nn.Linear(WIDTH, WIDTH) for k in ("q", "k", "v", "o")})
        self.norm2 = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x):
        n = self.norm1(x)
        b, t, d = n.shape
        q, k, v = [self.attn[key](n).reshape(b, t, HEADS, d // HEADS).transpose(1, 2)
                   for key in ("q", "k", "v")]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attn["o"](a.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.norm2(x))


class LanguageModel(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.tokens = nn.Embedding(vocab, WIDTH)
        self.positions = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.Sequential(*(Block() for _ in range(LAYERS)))
        self.norm = nn.LayerNorm(WIDTH)
        self.output = nn.Linear(WIDTH, vocab)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        h = self.blocks(self.tokens(x) + self.positions(positions))
        return self.output(self.norm(h))


def read_data(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected corpus SHA-256. See README.md.")
    text = raw.decode("utf-8")
    split = 9 * len(text) // 10
    vocab = {c: i for i, c in enumerate(sorted(set(text[:split])))}
    ids = torch.tensor([vocab[c] for c in text])
    # Each window includes the extra character needed for the final target.
    train, val = [part.unfold(0, CONTEXT + 1, CONTEXT) for part in (ids[:split], ids[split:])]
    return train, val, vocab


def epoch(model, data, order, optimizer, masks):
    model.train()
    for rows in order.split(BATCH):
        window = data[rows]
        target = window[:, 1:].reshape(-1)
        loss = F.cross_entropy(model(window[:, :-1]).flatten(0, 1), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for weight, mask in masks:
                weight.masked_fill_(mask, 0)


@torch.inference_mode()
def evaluate(model, data):
    model.eval()
    total = 0.0
    for window in data.split(BATCH):
        logits = model(window[:, :-1])
        total += F.cross_entropy(logits.flatten(0, 1), window[:, 1:].reshape(-1), reduction="sum").item()
    return total / (len(data) * CONTEXT)


def target_weights(model, group):
    for block in model.blocks:
        layers = block.attn.values() if group == "attention" else (block.mlp[0], block.mlp[2])
        yield from (layer.weight for layer in layers)


@torch.no_grad()
def prune(model, group, level, protocol):
    weights = list(target_weights(model, group))
    # Target matrices are equal-sized within each group. Distribute any remainder
    # in module order to preserve the exact group budget even at 1 percent.
    group_size = sum(w.numel() for w in weights)
    budget_size = group_size if protocol == "fraction" else sum(
        w.numel() for w in target_weights(model, "attention"))
    budget = round(budget_size * level / 100)
    return mask_small_weights(weights, budget), budget, group_size


@torch.no_grad()
def mask_small_weights(weights, budget):
    per_matrix, remainder = divmod(budget, len(weights))
    masks = []
    for i, weight in enumerate(weights):
        count = per_matrix + int(i < remainder)
        indices = torch.argsort(weight.abs().flatten(), stable=True)[:count]
        mask = torch.zeros_like(weight, dtype=torch.bool)
        mask.view(-1)[indices] = True
        weight.masked_fill_(mask, 0)
        masks.append((weight, mask))
    return masks


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(seed, train, val, vocab, dest):
    start = time.perf_counter()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1000)
    model = LanguageModel(len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    initial = evaluate(model, val)
    for _ in range(BASE_EPOCHS):
        epoch(model, train, torch.randperm(len(train), generator=generator), opt, [])
    baseline = evaluate(model, val)
    train_seconds = time.perf_counter() - start
    for group in ("attention", "mlp"):
        assert all(w.count_nonzero() == w.numel() for w in target_weights(model, group))
    checkpoint = dest / f"baseline-{seed}.pt"
    torch.save({"weights": model.state_dict(), "vocabulary": vocab, "seed": seed}, checkpoint)
    recovery_order = torch.randperm(len(train), generator=generator)
    rows = []

    def record(protocol, level, group, stage, removed, eligible, value, elapsed):
        rows.append(dict(seed=seed, protocol=protocol, level_pct=level, group=group, stage=stage,
                         removed=removed, eligible=eligible, val_loss=value, perplexity=math.exp(value),
                         delta_from_baseline=value - baseline, elapsed_seconds=elapsed))

    record("dense", 0, "baseline", "post", 0, 0, baseline, train_seconds)

    def recover(candidate, masks):
        optimizer = torch.optim.AdamW(candidate.parameters(), lr=0.0003)
        epoch(candidate, train, recovery_order, optimizer, masks)
        for weight, mask in masks:
            assert weight[mask].count_nonzero() == 0
        return evaluate(candidate, val)

    then = time.perf_counter()
    dense = recover(copy.deepcopy(model), [])
    record("dense", 0, "baseline", "recovered", 0, 0, dense, time.perf_counter() - then)
    for level in LEVELS:
        for group, protocol in (("attention", "fraction"), ("mlp", "fraction"), ("mlp", "count")):
            then = time.perf_counter()
            candidate = copy.deepcopy(model)
            masks, removed, eligible = prune(candidate, group, level, protocol)
            assert sum(int((w == 0).sum()) for w, _ in masks) == removed
            value = evaluate(candidate, val)
            record(protocol, level, group, "post", removed, eligible, value, time.perf_counter() - then)
            if protocol == "fraction":
                then = time.perf_counter()
                value = recover(candidate, masks)
                record(protocol, level, group, "recovered", removed, eligible, value, time.perf_counter() - then)
        print(f"seed={seed} level={level}% complete", flush=True)
    write_csv(dest / f"seed-{seed}.csv", rows)
    return dict(seed=seed, initial_loss=initial, baseline_loss=baseline, train_seconds=train_seconds,
                total_seconds=time.perf_counter() - start, parameters=sum(p.numel() for p in model.parameters()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/input.txt"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    train, val, vocab = read_data(args.data)
    metadata = dict(python=platform.python_version(), torch=str(torch.__version__), platform=platform.platform(),
                    threads=args.threads, device="cpu", train_windows=len(train), val_windows=len(val),
                    vocab=len(vocab), corpus_sha256=SHA256, runs=[])
    for seed in SEEDS:
        metadata["runs"].append(run(seed, train, val, vocab, args.out))
        (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
