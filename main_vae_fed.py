#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reproducible FVE demo entry point.

This script keeps the public release runnable without editing hard-coded
absolute paths. It demonstrates the VAFL part of FVE on the DCP8 streaming
constraint benchmark and writes generated populations to outputs/FVE/.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

from models.Fed import FedAvg1, FedAvg2
from models.VAE import VAEDiscriminator, VAEGenerator, train
from utils.Nondominated_sort import fast_non_dominated_sort
from utils.constraint_calculate import constraint_DCP8_c1, constraint_DCP8_c1c2
from utils.object import objective_DCP8_c1, objective_DCP8_c1c2
from utils.sample import generateDATA_DCP8


ROOT = Path(__file__).resolve().parent
DEFAULT_TIME_STEPS = "0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45"
SINGLE_CONSTRAINT_STEPS = {0.0, 0.05, 0.2, 0.45}


def parse_time_steps(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def build_dataset(samples: np.ndarray, batch_size: int) -> tf.data.Dataset:
    samples = samples.astype("float32")
    return (
        tf.data.Dataset.from_tensor_slices(samples)
        .shuffle(buffer_size=max(len(samples), 1))
        .batch(batch_size)
    )


def ensure_dirs(base: Path) -> dict[str, Path]:
    paths = {
        "weight": base / "weight",
        "initialization": base / "initialization_pop",
        "front": base / "front_solu",
        "compromise": base / "compromise_solu",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def select_compromise(front: np.ndarray, v_dim: int, objectives: int = 2) -> np.ndarray:
    objective_values = front[:, v_dim : v_dim + objectives]
    span = np.ptp(objective_values, axis=0)
    span[span == 0] = 1.0
    normalized = (objective_values - np.min(objective_values, axis=0)) / span
    return front[int(np.argmin(np.sum(normalized, axis=1)))]


def train_federated_vae(
    clients: list[np.ndarray],
    epochs: int,
    batch_size: int,
    input_length: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    generator = VAEGenerator(InputLength=input_length, Batch=batch_size)
    discriminator = VAEDiscriminator(InputLength=input_length, Batch=batch_size)
    initial_gen_weights = generator.get_weights()
    initial_dis_weights = discriminator.get_weights()

    local_gen_weights = []
    local_dis_weights = []
    for client_samples in clients:
        dataset = build_dataset(client_samples, batch_size)
        gen_w, dis_w = train(dataset, epochs, initial_gen_weights, initial_dis_weights)
        local_gen_weights.append(gen_w)
        local_dis_weights.append(dis_w)

    if len(local_gen_weights) == 1:
        return FedAvg1(local_gen_weights[0]), FedAvg1(local_dis_weights[0])
    if len(local_gen_weights) == 2:
        return (
            FedAvg2(local_gen_weights[0], local_gen_weights[1]),
            FedAvg2(local_dis_weights[0], local_dis_weights[1]),
        )
    raise ValueError("This demo currently supports one or two active constraints.")


def run(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    random.seed(args.seed)
    tf.random.set_seed(args.seed)

    v_dim = 10
    m_dim = 3
    min_val = [0] + [-1] * (v_dim - 1)
    max_val = [1] + [1] * (v_dim - 1)

    output_paths = ensure_dirs(ROOT / "outputs" / "FVE")
    summary_rows = []

    for t in parse_time_steps(args.time_steps):
        c1_samples, c2_samples = generateDATA_DCP8(
            args.population_size, v_dim, min_val, max_val, t
        )
        active_clients = [c1_samples] if t in SINGLE_CONSTRAINT_STEPS else [c1_samples, c2_samples]

        fed_gen_weights, fed_dis_weights = train_federated_vae(
            active_clients, args.epochs, args.batch_size, v_dim
        )
        np.save(
            output_paths["weight"] / f"vae_generator_weights_t={t}.npy",
            np.array(fed_gen_weights, dtype=object),
            allow_pickle=True,
        )
        np.save(
            output_paths["weight"] / f"vae_discriminator_weights_t={t}.npy",
            np.array(fed_dis_weights, dtype=object),
            allow_pickle=True,
        )

        generator = VAEGenerator(InputLength=v_dim, Batch=args.batch_size)
        generator.set_weights(fed_gen_weights)
        latent_samples = tf.random.normal([args.sample_number, v_dim, 1])
        generated, _, _ = generator(latent_samples, training=False)
        generated_np = np.squeeze(generated.numpy())

        if len(active_clients) == 1:
            constrained = constraint_DCP8_c1(
                generated_np, v_dim, min_val, max_val, args.sample_number, t
            )
            objective_values = objective_DCP8_c1
        else:
            constrained = constraint_DCP8_c1c2(
                generated_np, v_dim, min_val, max_val, args.sample_number, t
            )
            objective_values = objective_DCP8_c1c2

        constrained = constrained[constrained[:, -1].argsort()]
        feasible_count = int(np.count_nonzero(constrained[:, -1] == 0))

        if feasible_count >= args.population_size:
            selected = constrained[:feasible_count, :v_dim]
            selected = selected[: args.population_size]
        else:
            selected = constrained[: args.population_size, :v_dim]

        objectives = objective_values(selected, t, m_dim, v_dim, len(selected))
        ranked = fast_non_dominated_sort(selected.tolist(), objectives)
        ranked = ranked[: args.population_size, :]
        front = ranked[ranked[:, -2] == 1]
        if front.size == 0:
            front = ranked[:1]
        compromise = select_compromise(front, v_dim)

        np.save(output_paths["initialization"] / f"t={t}.npy", ranked)
        np.save(output_paths["front"] / f"t={t}.npy", front)
        np.save(output_paths["compromise"] / f"t={t}.npy", compromise)

        summary_rows.append(
            {
                "t": t,
                "active_constraints": len(active_clients),
                "feasible_generated": feasible_count,
                "front_size": int(len(front)),
            }
        )
        print(
            f"t={t}: constraints={len(active_clients)}, "
            f"feasible={feasible_count}, front={len(front)}"
        )

    summary_path = ROOT / "outputs" / "FVE" / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["t", "active_constraints", "feasible_generated", "front_size"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved FVE demo outputs to {summary_path.parent}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FVE VAFL demo on DCP8.")
    parser.add_argument("--time-steps", default=DEFAULT_TIME_STEPS)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--population-size", type=int, default=200)
    parser.add_argument("--sample-number", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
