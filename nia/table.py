"""Tiny CSV helpers (no pandas needed).

A *table* is a dict that maps a column name to a numpy array. Empty cells are
read as NaN and NaN is written as an empty cell, so values that were never
reached (for example "evals_to_1e-08" of a failed run) survive a round trip.
"""
import csv
import math
import os
import re

import numpy as np

_INT = re.compile(r"^-?\d+$")


def _column(values):
    """Convert one column of strings: int if all cells are integers, float if
    all are numbers or empty, otherwise strings."""
    if values and all(_INT.match(v) for v in values):
        return np.array([int(v) for v in values], dtype=np.int64)
    try:
        return np.array([float(v) if v != "" else math.nan for v in values], dtype=float)
    except ValueError:
        return np.array(values, dtype=object)


def read_csv(path):
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        cells = [[] for _ in header]
        for row in reader:
            for i, v in enumerate(row):
                cells[i].append(v)
    return {name: _column(col) for name, col in zip(header, cells)}


def select(table, **conditions):
    """Boolean mask of the rows where every column equals the given value."""
    n = len(next(iter(table.values())))
    mask = np.ones(n, dtype=bool)
    for key, value in conditions.items():
        mask &= table[key] == value
    return mask


def _cell(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return "" if math.isnan(v) else repr(v)
    return "" if v is None else str(v)


def write_csv(path, rows, cols=None):
    """Write a list of dicts. Columns default to the keys in order of first
    appearance. The file is written to a temporary name first and then renamed,
    so an interrupted run never leaves a half-written file behind."""
    rows = list(rows)
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([_cell(r.get(c)) for c in cols])
    os.replace(tmp, path)
