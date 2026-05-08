#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared command-line defaults retained for original experiment scripts."""

from __future__ import annotations

import argparse


def args_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--population-size", type=int, default=200)
    parser.add_argument("--sample-number", type=int, default=1000)
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=1)
    return parser.parse_known_args()[0]
