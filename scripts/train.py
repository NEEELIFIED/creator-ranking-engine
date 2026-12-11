"""Train the ranker, compare it with simple baselines, and save charts to assets/.

Usage:  python scripts/train.py [--epochs 40] [--loss ranknet|mse]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from rankradar.model import TrainConfig  # noqa: E402
from rankradar.pipeline import train_system  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--loss", choices=["ranknet", "mse"], default="ranknet")
    args = parser.parse_args()

    start = time.time()
    system = train_system(seed=args.seed, cfg=TrainConfig(epochs=args.epochs, loss=args.loss), verbose=True)
    print(f"\nTrained in {time.time() - start:.1f}s on {len(system.creators):,} creators\n")
    print(system.report.to_string())

    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)

    report = system.report.sort_values("NDCG@10")
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    colors = ["#9aa5b1"] * (len(report) - 1) + ["#2563eb"]
    ax.barh(report.index, report["NDCG@10"], color=colors)
    for y, value in enumerate(report["NDCG@10"]):
        ax.text(value + 0.01, y, f"{value:.3f}", va="center")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("NDCG@10 on held-out campaigns (higher is better)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(assets / "ndcg_comparison.png", dpi=150)
    plt.close(fig)

    history = pd.DataFrame(system.history)
    fig, ax = plt.subplots(figsize=(7.5, 3))
    ax.plot(history["epoch"], history["val_ndcg@10"], color="#2563eb", marker="o", ms=3)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation NDCG@10")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(assets / "training_curve.png", dpi=150)
    plt.close(fig)
    print(f"\nCharts saved to {assets}")


if __name__ == "__main__":
    main()
