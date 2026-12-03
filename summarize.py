"""Aggregate paired seed measurements and draw the validation-loss curves."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment import LEVELS, SEEDS, write_csv


def summarize(directory):
    measurements = {}
    for seed in SEEDS:
        with (directory / f"seed-{seed}.csv").open() as source:
            rows = list(csv.DictReader(source))
        assert len(rows) == 2 + 5 * len(LEVELS)
        for row in rows:
            key = (seed, row["protocol"], int(row["level_pct"]), row["group"], row["stage"])
            assert key not in measurements and int(row["seed"]) == seed
            measurements[key] = row
    summary = []
    paired = []
    for protocol, stage in (("fraction", "post"), ("count", "post"), ("fraction", "recovered")):
        for level in LEVELS:
            samples = {}
            budgets = {}
            for group in ("attention", "mlp"):
                source = "fraction" if group == "attention" else protocol
                data = [measurements[s, source, level, group, stage] for s in SEEDS]
                samples[group] = [float(r["val_loss"]) for r in data]
                budgets[group] = int(data[0]["removed"])
                eligible = int(data[0]["eligible"])
                assert all(int(r["removed"]) == budgets[group] and int(r["eligible"]) == eligible for r in data)
                assert budgets[group] == round((18432 if protocol == "count" else eligible) * level / 100)
                deltas = [v - float(measurements[s, "dense", 0, "baseline", stage]["val_loss"])
                          for s, v in zip(SEEDS, samples[group])]
                summary.append(dict(protocol=protocol, stage=stage, level_pct=level, group=group,
                                    removed=budgets[group], group_pct=100 * budgets[group] / eligible,
                                    loss_mean=mean(samples[group]), loss_sd=stdev(samples[group]),
                                    delta_matched_mean=mean(deltas), delta_matched_sd=stdev(deltas)))
            if protocol == "count":
                assert budgets["mlp"] == budgets["attention"]
            diff = [a - m for a, m in zip(samples["attention"], samples["mlp"])]
            paired.append(dict(protocol=protocol, stage=stage, level_pct=level,
                               attention_minus_mlp_mean=mean(diff), paired_sd=stdev(diff),
                               attention_worse_seeds=sum(x > 0 for x in diff)))
    write_csv(directory / "summary.csv", summary)
    write_csv(directory / "paired.csv", paired)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.55), sharey=True)
    titles = ("Одинаковая доля", "Одинаковое число", "После дообучения")
    for ax, title, (protocol, stage) in zip(axes, titles, (("fraction", "post"), ("count", "post"),
                                                           ("fraction", "recovered"))):
        for group, color, marker in (("attention", "#1a5987", "o"), ("mlp", "#bf502b", "s")):
            points = [r for r in summary if (r["protocol"], r["stage"], r["group"]) == (protocol, stage, group)]
            ax.errorbar([p["level_pct"] for p in points], [p["delta_matched_mean"] for p in points],
                        yerr=[p["delta_matched_sd"] for p in points], marker=marker, markersize=4,
                        capsize=2, color=color, label="Attention" if group == "attention" else "MLP")
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks([1, 30, 50, 70, 90])
        ax.set_xlabel("Бюджет, %" if protocol == "count" else "Доля, %")
    axes[0].set_ylabel("Прирост validation loss, нат/символ")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(directory / "loss.png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    summarize(parser.parse_args().out)
