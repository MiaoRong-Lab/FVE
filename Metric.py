#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compute simple quality indicators for saved Pareto front files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


ROOT = Path(__file__).resolve().parent


def remove_invalid_solutions(pf: np.ndarray) -> np.ndarray:
    pf = np.atleast_2d(pf)
    return pf[~np.isnan(pf).any(axis=1) & ~np.isinf(pf).any(axis=1)]


def compute_igd(true_pf: np.ndarray, approx_pf: np.ndarray) -> float:
    true_pf = remove_invalid_solutions(true_pf)
    approx_pf = remove_invalid_solutions(approx_pf)
    if true_pf.size == 0 or approx_pf.size == 0:
        return np.nan
    return float(np.mean(np.min(cdist(true_pf, approx_pf), axis=1)))


def compute_igd_plus(true_pf: np.ndarray, approx_pf: np.ndarray, ref_point: np.ndarray) -> float:
    true_pf = remove_invalid_solutions(true_pf)
    approx_pf = remove_invalid_solutions(approx_pf)
    if true_pf.size == 0 or approx_pf.size == 0:
        return np.nan
    return float(np.mean(np.linalg.norm(true_pf - ref_point, axis=1)))


def compute_hv(approx_pf: np.ndarray, ref_point: np.ndarray) -> float:
    approx_pf = remove_invalid_solutions(approx_pf)
    if approx_pf.size == 0:
        return np.nan
    dominated_volume = np.prod(ref_point - approx_pf, axis=1)
    return float(np.sum(dominated_volume))


def compute_spread(approx_pf: np.ndarray) -> float:
    approx_pf = remove_invalid_solutions(approx_pf)
    if approx_pf.shape[0] < 2:
        return np.nan
    distances = cdist(approx_pf, approx_pf)
    np.fill_diagonal(distances, np.inf)
    return float(np.mean(np.min(distances, axis=1)))


def extract_timestep(path: Path) -> float:
    return float(path.stem.split("=")[-1])


def compute_metrics(compromise_path: Path, front_path: Path) -> dict[float, dict[str, float]]:
    results: dict[float, dict[str, float]] = {}
    compromise_files = {extract_timestep(p): p for p in compromise_path.glob("t=*.npy")}
    front_files = {extract_timestep(p): p for p in front_path.glob("t=*.npy")}

    for timestep in sorted(set(compromise_files) & set(front_files)):
        compromise_solu = np.atleast_2d(np.load(compromise_files[timestep]))
        front_solu = np.atleast_2d(np.load(front_files[timestep]))
        if compromise_solu.shape[1] < 12 or front_solu.shape[1] < 12:
            continue

        compromise_pf = compromise_solu[:, 10:12]
        front_pf = front_solu[:, 10:12]
        ref_point = np.max(np.concatenate((compromise_pf, front_pf), axis=0), axis=0) + 1
        results[timestep] = {
            "IGD": compute_igd(front_pf, compromise_pf),
            "IGD+": compute_igd_plus(front_pf, compromise_pf, ref_point),
            "HV": compute_hv(front_pf, ref_point),
            "SP": compute_spread(front_pf),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute metrics for one algorithm/problem result set.")
    parser.add_argument("--algorithm", default="PWDCMO")
    parser.add_argument("--problem", default="DCP8")
    parser.add_argument("--data-root", default=str(ROOT / "data_all"))
    parser.add_argument("--output-root", default=str(ROOT / "outputs" / "metrics"))
    args = parser.parse_args()

    dataset_name = "NFVdataset_DNSGAII_A" if args.algorithm == "DNSGA_II_A" else f"{args.algorithm}_dataset"
    compromise_path = Path(args.data_root) / dataset_name / args.problem / "compromise_solu"
    front_path = Path(args.data_root) / dataset_name / args.problem / "front_solu"
    results = compute_metrics(compromise_path, front_path)

    output_path = Path(args.output_root) / args.algorithm / args.problem / "metrics_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame.from_dict(results, orient="index")
    df.index.name = "t"
    df.to_csv(output_path, encoding="utf-8")
    print(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
