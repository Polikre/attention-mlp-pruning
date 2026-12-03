"""Measure validation loss after removing a fixed number of weights from one projection."""
import argparse
import copy
from pathlib import Path
from statistics import mean, stdev

import torch

from experiment import LanguageModel, SEEDS, evaluate, mask_small_weights, read_data, write_csv


def run(data, directory):
    _, validation, vocab = read_data(data)
    rows = []
    summary = []
    for seed in SEEDS:
        checkpoint = torch.load(directory / f"baseline-{seed}.pt", map_location="cpu", weights_only=True)
        assert checkpoint["vocabulary"] == vocab and checkpoint["seed"] == seed
        model = LanguageModel(len(vocab))
        model.load_state_dict(checkpoint["weights"])
        baseline = evaluate(model, validation)
        for name in ("attn.q", "attn.k", "attn.v", "attn.o", "mlp.0", "mlp.2"):
            for budget in (2304, 4147):
                candidate = copy.deepcopy(model)
                weights = [block.get_submodule(name).weight for block in candidate.blocks]
                size = sum(w.numel() for w in weights)
                mask_small_weights(weights, budget)
                changed = sum((a != b).sum().item() for a, b in zip(model.parameters(), candidate.parameters()))
                assert changed == budget and sum(int((w == 0).sum()) for w in weights) == budget
                loss = evaluate(candidate, validation)
                rows.append(dict(seed=seed, projection=name, removed=budget, eligible=size,
                                 group_pct=100 * budget / size, baseline=baseline, loss=loss, delta=loss-baseline))
    for name, budget in dict.fromkeys((r["projection"], r["removed"]) for r in rows):
        deltas = [r["delta"] for r in rows if r["projection"] == name and r["removed"] == budget]
        summary.append(dict(projection=name, removed=budget, delta_mean=mean(deltas), delta_sd=stdev(deltas)))
    write_csv(directory / "projections.csv", rows)
    write_csv(directory / "projections-summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/input.txt"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    run(args.data, args.out)
