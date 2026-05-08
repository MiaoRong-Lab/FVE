#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Data helpers for the ICMES part of the FVE experiments.

The benchmark experiments in this release use ``utils.sample``. This module is
kept because several original scripts import it and because the ICMES case
stores small balance data files under ``DATA/``.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def icmes_bounds(t: int) -> tuple[np.ndarray, np.ndarray]:
    """Return lower and upper bounds for the 19 ICMES decision variables."""
    wind = [120, 110, 120, 100, 110, 100, 65, 45, 55, 60, 50, 45, 55, 35, 35, 35, 30, 35, 35, 65, 75, 85, 200, 200]
    pv = [0, 0, 0, 0, 0, 0, 0, 140, 124, 150, 178, 180, 190, 205, 200, 188, 178, 150, 124, 140, 120, 0, 0, 0]
    idx = int(t) % 24
    lower = np.array([0, 200, 20, 20, 0, 0, 0, 0, 0, 0, 0, 0, 30, 30, 30, 30, -0.5, -0.5, 0], dtype=float)
    upper = np.array([800, 350, 100, 80, wind[idx], pv[idx], 30, 30, 30, 30, 200, 200, 150, 100, 80, 80, 2.5, 2.5, 1], dtype=float)
    return lower, upper


def consdata_deal(trainData, Batch, t):
    """Normalize ICMES samples and return a TensorFlow dataset."""
    train_data = np.asarray(trainData, dtype=np.float32)[:1000, :]
    lower, upper = icmes_bounds(int(t))
    width = np.maximum(upper - lower, 1e-8)
    normalized = (train_data - lower[: train_data.shape[1]]) / width[: train_data.shape[1]]
    normalized = np.expand_dims(normalized, 2).astype(np.float32)
    return tf.data.Dataset.from_tensor_slices(normalized).shuffle(60000).batch(Batch)


def Generate_Data(t, x_best=None):
    """Generate lightweight ICMES candidate samples for compatibility.

    The original manuscript-development script contained a long handcrafted
    sampler. For the public release we keep a deterministic, bounded sampler so
    imported experiment scripts remain usable without local absolute paths.
    """
    rng = np.random.default_rng(int(float(t) * 1000) + 2026)
    lower, upper = icmes_bounds(int(float(t)))
    samples = rng.uniform(lower, upper, size=(1000, len(lower)))
    if x_best is not None and len(x_best) >= len(lower):
        samples[:1, :] = np.asarray(x_best[: len(lower)], dtype=float)

    cool = samples.copy()
    hot = samples.copy()
    elec = samples.copy()
    storage_elec = samples.copy()
    storage_hot = samples.copy()
    climb = samples.copy()
    return cool, hot, elec, storage_elec, storage_hot, climb
