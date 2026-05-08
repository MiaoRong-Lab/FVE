#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot initial population distributions for saved experiment data."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
ALGORITHMS = {
    "DMOEA_dataset": ("DMOEA", "#1f77b4", "o"),
    "NFVdataset_DNSGAII_A": ("DNSGA-II-A", "#ff7f0e", "s"),
    "DNSGA_II_B_dataset": ("DNSGA-II-B", "#2ca02c", "D"),
    "FVE_dataset": ("FVE", "#d62728", "o"),
    "mEDCMOA_dataset": ("mEDCMOA", "#9467bd", "^"),
    "TDCEA_dataset": ("TDCEA", "#8c564b", "p"),
    "PWDCMO_dataset": ("PWDCMO", "#e377c2", "*"),
}


def parse_time_steps(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def plot_initialization(problem: str, time_step: str, data_root: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    for folder, (label, color, marker) in ALGORITHMS.items():
        init_path = data_root / folder / problem / "initialization_pop" / f"t={time_step}.npy"
        if not init_path.exists():
            continue

        population = np.load(init_path)[:, 10:12]
        if label == "FVE":
            ax.scatter(
                population[:, 0],
                population[:, 1],
                facecolors=color,
                edgecolors="black",
                marker=marker,
                s=90,
                linewidths=0.8,
                alpha=0.9,
                label=label,
                zorder=10,
            )
        else:
            ax.scatter(
                population[:, 0],
                population[:, 1],
                facecolors="none",
                edgecolors=color,
                marker=marker,
                s=55,
                linewidths=1.0,
                alpha=0.7,
                label=label,
            )

    ax.set_xlabel("f1", fontweight="bold")
    ax.set_ylabel("f2", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.85, edgecolor="black")
    fig.tight_layout()
    fig.savefig(output_dir / f"{problem}_t={time_step}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot initialization snapshots from data_all.")
    parser.add_argument("--problem", default="DCP8")
    parser.add_argument("--time-steps", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20")
    parser.add_argument("--data-root", default=str(ROOT / "data_all"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs" / "figures" / "initialization"))
    args = parser.parse_args()

    for time_step in parse_time_steps(args.time_steps):
        plot_initialization(args.problem, time_step, Path(args.data_root), Path(args.output_dir))
    print(f"Saved figures to {args.output_dir}")


if __name__ == "__main__":
    main()
