"""Benchmark test functions.

All functions are vectorised: X has shape (n, dim) and the result has shape (n,).
Every function has its global minimum f* = 0, so the returned value is directly
the error |f(x) - f*|.
"""
import numpy as np


def sphere(X):
    return np.sum(X ** 2, axis=-1)


def rastrigin(X):
    d = X.shape[-1]
    return 10.0 * d + np.sum(X ** 2 - 10.0 * np.cos(2.0 * np.pi * X), axis=-1)


def rosenbrock(X):
    return np.sum(100.0 * (X[..., 1:] - X[..., :-1] ** 2) ** 2 + (1.0 - X[..., :-1]) ** 2, axis=-1)


def ackley(X):
    d = X.shape[-1]
    a = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(X ** 2, axis=-1) / d))
    b = -np.exp(np.sum(np.cos(2.0 * np.pi * X), axis=-1) / d)
    return a + b + 20.0 + np.e


# name -> function, search bounds (same in every dimension), short description
FUNCTIONS = {
    "sphere": dict(f=sphere, lb=-100.0, ub=100.0,
                   desc="unimodal, separable - tests pure convergence speed"),
    "rosenbrock": dict(f=rosenbrock, lb=-30.0, ub=30.0,
                       desc="unimodal-ish narrow curved valley - tests exploitation"),
    "ackley": dict(f=ackley, lb=-32.768, ub=32.768,
                   desc="multimodal, flat outer region with a deep central funnel"),
    "rastrigin": dict(f=rastrigin, lb=-5.12, ub=5.12,
                      desc="highly multimodal, regular grid of local optima - tests exploration"),
}


# --------------------------------------------------------------- shifted variants (opt-in)
# The standard functions above all have their optimum at the centre of the box (Rosenbrock
# at (1, ..., 1)), which favours methods that happen to contract towards the centre. The
# shifted variants move the optimum to a fixed random point inside 80 % of the box, as in
# the CEC test suites. They are only used with `--shift`; the default experiment is unchanged.
SHIFT_FRACTION = 0.8
SHIFT_SEED = 20261201


def shift_vector(func, dim):
    """Optimum location of the shifted `func` in `dim` dimensions. It depends only on
    the problem, so every algorithm and every run sees the same shifted function."""
    fidx = list(FUNCTIONS).index(func)
    rng = np.random.default_rng([SHIFT_SEED, fidx, dim])
    lb, ub = FUNCTIONS[func]["lb"], FUNCTIONS[func]["ub"]
    mid, half = 0.5 * (ub + lb), 0.5 * (ub - lb)
    return mid + rng.uniform(-SHIFT_FRACTION * half, SHIFT_FRACTION * half, dim)


def shifted(func, dim):
    """Shifted version of `func`; its global minimum is still 0, now at shift_vector(func, dim)."""
    o = shift_vector(func, dim)
    base = FUNCTIONS[func]["f"]
    if func == "rosenbrock":          # unshifted optimum is (1, ..., 1), so move that point to o
        return lambda X: base(X - o + 1.0)
    return lambda X: base(X - o)
