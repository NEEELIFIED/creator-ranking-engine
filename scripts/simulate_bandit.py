"""Simulate online creator booking with contextual bandits and save a regret chart.

Usage:  python scripts/simulate_bandit.py [--rounds 1500]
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

from rankradar.bandit import run_simulation  # noqa: E402
from rankradar.pipeline import train_system  # noqa: E402

COLORS = {
    "Random": "#9aa5b1",
    "Greedy (no exploration)": "#f59e0b",
    "ε-greedy (ε = 0.1)": "#a855f7",
    "LinUCB": "#2563eb",
    "Thompson sampling": "#16a34a",
    "Neural-LinUCB (MLP features)": "#dc2626",
    "Offline MLP (no online learning)": "#111827",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    system = train_system()
    start = time.time()
    regret = run_simulation(system, rounds=args.rounds, seed=args.seed)
    print(f"Simulated {args.rounds} campaigns in {time.time() - start:.1f}s\n")
    print(regret.iloc[-1].sort_values().round(1).to_string())

    fig, ax = plt.subplots(figsize=(8, 4))
    for name in regret.columns.drop("Random"):
        style = "--" if name.startswith("Offline") else "-"
        ax.plot(regret.index, regret[name], style, label=name, color=COLORS.get(name), lw=1.8)
    ax.set_xlabel("campaigns booked")
    ax.set_ylabel("cumulative regret (lower is better)")
    ax.set_title(f"Random booking ends at {regret['Random'].iloc[-1]:.0f} (off the chart)", fontsize=9, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = ROOT / "assets" / "bandit_regret.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"\nChart saved to {out}")


if __name__ == "__main__":
    main()
