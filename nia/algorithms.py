"""Nature-inspired optimisation algorithms + a budget-counting evaluator.

Fairness rules enforced here:
  * every algorithm only sees the objective through `Evaluator`, which counts
    function evaluations and refuses to evaluate past the budget;
  * every algorithm uses the same population size by default (30);
  * all randomness comes from the numpy Generator passed in (fixed seed).

Implemented algorithms (default parameters = values from the original papers):
  PSO   Particle Swarm Optimization - Kennedy & Eberhart 1995, inertia/constriction
        values from Eberhart & Shi 2000 (w = 0.7298, c1 = c2 = 1.49618).
  BAT   Bat Algorithm, a variant of Yang 2010 (A0 = 1, r0 = 0.5, alpha = gamma = 0.9). It differs
        from the paper in fmax (2 instead of 100), population (30 instead of 40), r0 (fixed at 0.5),
        the velocity (clipped to the box range) and the acceptance rule (a new solution replaces the
        bat's own position if it is not worse, with probability A_i, instead of being compared with
        the global best). The paper describes it as a variant for this reason.
  ACOR  Ant Colony Optimization for continuous domains - Socha & Dorigo 2008
        (archive k = 50, m = 2 ants, q = 1e-4, xi = 0.85).
  GA    Real-coded Genetic Algorithm baseline - tournament selection (size 2),
        BLX-0.5 crossover (Eshelman & Schaffer 1993), Gaussian mutation, 1 elite.
"""
import numpy as np


class Evaluator:
    """Wraps the objective: counts evaluations, enforces the budget and
    records best-so-far error at log-spaced checkpoints and the evaluation
    count at which each target error was first reached."""

    def __init__(self, f, budget, targets, n_checkpoints=60, callback=None):
        self.f = f
        self.callback = callback  # called as callback(evals, best) at each checkpoint
        self.budget = int(budget)
        self.n = 0
        self.best = np.inf
        self.best_x = None
        self.targets = np.array(sorted(targets, reverse=True), dtype=float)
        self.hit = np.full(len(self.targets), np.nan)
        cps = np.unique(np.round(np.logspace(0, np.log10(self.budget), n_checkpoints)).astype(int))
        self.checkpoints = cps[(cps >= 1) & (cps <= self.budget)]
        self._ci = 0
        self.curve = []  # list of (evaluations, best-so-far error)

    @property
    def remaining(self):
        return self.budget - self.n

    def __call__(self, X):
        X = np.atleast_2d(X)
        k = min(len(X), self.remaining)
        out = np.full(len(X), np.inf)
        if k <= 0:
            return out
        fx = np.asarray(self.f(X[:k]), dtype=float)
        if np.isnan(fx).any():            # a NaN must never count as "better than everything"
            fx = np.where(np.isnan(fx), np.inf, fx)
        out[:k] = fx
        bs = np.minimum(np.minimum.accumulate(fx), self.best)  # best-so-far after each eval
        last = self.n + k
        for j, t in enumerate(self.targets):
            if np.isnan(self.hit[j]):
                idx = np.flatnonzero(bs <= t)
                if idx.size:
                    self.hit[j] = self.n + idx[0] + 1
        while self._ci < len(self.checkpoints) and self.checkpoints[self._ci] <= last:
            c = self.checkpoints[self._ci]
            self.curve.append((int(c), float(bs[c - self.n - 1])))
            if self.callback is not None:
                self.callback(*self.curve[-1])
            self._ci += 1
        i = int(np.argmin(fx))
        if fx[i] < self.best:
            self.best = float(fx[i])
            self.best_x = X[i].copy()
        self.n = last
        return out


# --------------------------------------------------------------------------- PSO
def pso(ev, dim, lb, ub, rng, n=30, w=0.7298, c1=1.49618, c2=1.49618, vmax_frac=0.2):
    span = ub - lb
    vmax = vmax_frac * span
    X = rng.uniform(lb, ub, (n, dim))
    V = rng.uniform(-vmax, vmax, (n, dim))
    fx = ev(X)
    P, pf = X.copy(), fx.copy()           # personal bests
    g = int(np.argmin(pf))                # global best index
    while ev.remaining > 0:
        r1, r2 = rng.random((n, dim)), rng.random((n, dim))
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (P[g] - X)
        V = np.clip(V, -vmax, vmax)
        X = np.clip(X + V, lb, ub)
        fx = ev(X)
        imp = fx < pf
        P[imp], pf[imp] = X[imp], fx[imp]
        g = int(np.argmin(pf))


# --------------------------------------------------------------------------- Bat
def bat(ev, dim, lb, ub, rng, n=30, fmin=0.0, fmax=2.0, A0=1.0, r0=0.5, alpha=0.9, gamma=0.9):
    span = ub - lb
    X = rng.uniform(lb, ub, (n, dim))
    V = np.zeros((n, dim))
    fx = ev(X)
    A = np.full(n, A0)                    # loudness
    r = np.full(n, r0)                    # pulse emission rate
    b = int(np.argmin(fx))
    gbest, gf = X[b].copy(), fx[b]
    t = 0
    while ev.remaining > 0:
        t += 1
        freq = fmin + (fmax - fmin) * rng.random(n)
        V = np.clip(V + (X - gbest) * freq[:, None], -span, span)
        Xn = X + V
        local = rng.random(n) > r         # local random walk around the best bat
        if local.any():
            eps = rng.uniform(-1.0, 1.0, (int(local.sum()), dim))
            Xn[local] = gbest + eps * A.mean()
        Xn = np.clip(Xn, lb, ub)
        fn = ev(Xn)
        acc = (fn <= fx) & (rng.random(n) < A)
        X[acc], fx[acc] = Xn[acc], fn[acc]
        A[acc] *= alpha
        r[acc] = r0 * (1.0 - np.exp(-gamma * t))
        j = int(np.argmin(fn))
        if fn[j] <= gf:
            gbest, gf = Xn[j].copy(), fn[j]


# --------------------------------------------------------------------------- ACO_R
def acor(ev, dim, lb, ub, rng, k=50, m=2, q=1e-4, xi=0.85):
    # Note: with the default q = 1e-4 (and also q = 1e-3) the rank weights below are exactly
    # 1 for the best solution and underflow to 0 for all others, so every ant samples around
    # the best archive member: the algorithm then behaves like a (1+m) evolution strategy whose
    # step size is the mean distance to the archive. Only q >= 1e-2 mixes in other solutions.
    S = rng.uniform(lb, ub, (k, dim))     # solution archive (the "pheromone")
    fs = ev(S)
    order = np.argsort(fs)
    S, fs = S[order], fs[order]
    ranks = np.arange(k)
    wts = np.exp(-(ranks ** 2) / (2.0 * (q * k) ** 2))
    p = wts / wts.sum()
    while ev.remaining > 0:
        l = rng.choice(k, size=m, p=p)    # each ant picks a guiding solution
        sigma = xi * np.abs(S[None, :, :] - S[l][:, None, :]).sum(axis=1) / (k - 1)
        Xn = np.clip(S[l] + sigma * rng.standard_normal((m, dim)), lb, ub)
        fn = ev(Xn)
        S_all = np.vstack([S, Xn])
        f_all = np.concatenate([fs, fn])
        order = np.argsort(f_all, kind="stable")[:k]
        S, fs = S_all[order], f_all[order]


# --------------------------------------------------------------------------- GA
def ga(ev, dim, lb, ub, rng, n=30, pc=0.9, blx_alpha=0.5, pm=None, sigma_frac=0.1, elite=1):
    span = ub - lb
    pm = 1.0 / dim if pm is None else pm
    X = rng.uniform(lb, ub, (n, dim))
    fx = ev(X)
    while ev.remaining > 0:
        # binary tournament selection
        a, b = rng.integers(0, n, (2, n))
        parents = X[np.where(fx[a] < fx[b], a, b)]
        p1, p2 = parents[0::2], parents[1::2]
        lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
        d = hi - lo
        cross = rng.random(len(p1)) < pc
        c1 = np.where(cross[:, None], rng.uniform(lo - blx_alpha * d, hi + blx_alpha * d), p1)
        c2 = np.where(cross[:, None], rng.uniform(lo - blx_alpha * d, hi + blx_alpha * d), p2)
        C = np.vstack([c1, c2])
        mut = rng.random(C.shape) < pm
        C = C + mut * rng.normal(0.0, sigma_frac * span, C.shape)
        C = np.clip(C, lb, ub)
        fc = ev(C)
        # elitism: keep the best `elite` parents, replace the worst children
        e = np.argsort(fx)[:elite]
        w = np.argsort(fc)[::-1][:elite]
        C[w], fc[w] = X[e], fx[e]
        X, fx = C, fc


ALGORITHMS = {
    "pso": dict(fn=pso, label="PSO", params=dict(n=30, w=0.7298, c1=1.49618, c2=1.49618, vmax_frac=0.2)),
    "bat": dict(fn=bat, label="Bat", params=dict(n=30, fmin=0.0, fmax=2.0, A0=1.0, r0=0.5, alpha=0.9, gamma=0.9)),
    "acor": dict(fn=acor, label="ACO_R", params=dict(k=50, m=2, q=1e-4, xi=0.85)),
    "ga": dict(fn=ga, label="GA (baseline)", params=dict(n=30, pc=0.9, blx_alpha=0.5, pm=None, sigma_frac=0.1, elite=1)),
}

# one key parameter per algorithm for the sensitivity experiment
SENSITIVITY = {
    "pso": ("w", [0.4, 0.55, 0.7298, 0.85, 1.0]),
    "bat": ("fmax", [0.5, 1.0, 2.0, 5.0, 10.0]),
    "acor": ("q", [1e-4, 1e-3, 1e-2, 1e-1, 0.5]),
    "ga": ("sigma_frac", [0.01, 0.05, 0.1, 0.2, 0.4]),
}
