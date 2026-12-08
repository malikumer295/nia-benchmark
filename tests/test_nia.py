"""Tests for the benchmark code. Run from the repository root:

    python -m unittest discover -s tests -v

They check the parts that the paper relies on: exact budget counting, the test
functions, the seeds, the statistics helpers and that an interrupted experiment
can be resumed without changing the results. They take well under a minute.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nia import runner                                              # noqa: E402
from nia.algorithms import ALGORITHMS, Evaluator                    # noqa: E402
from nia.analysis import a12, ert, holm, nemenyi_cd                 # noqa: E402
from nia.functions import FUNCTIONS, shift_vector, shifted          # noqa: E402
from nia.runner import run_experiment, run_one, seed_for            # noqa: E402
from nia.table import read_csv, write_csv                           # noqa: E402


class TestFunctions(unittest.TestCase):
    def test_minimum_is_zero_at_the_optimum(self):
        x0 = np.zeros((1, 10))
        for name in ("sphere", "rastrigin", "ackley"):
            self.assertAlmostEqual(float(FUNCTIONS[name]["f"](x0)[0]), 0.0, places=12, msg=name)
        self.assertEqual(float(FUNCTIONS["rosenbrock"]["f"](np.ones((1, 10)))[0]), 0.0)

    def test_values_are_positive_elsewhere(self):
        rng = np.random.default_rng(1)
        for name, d in FUNCTIONS.items():
            X = rng.uniform(d["lb"], d["ub"], (200, 10))
            self.assertTrue(np.all(d["f"](X) > 0), name)

    def test_shifted_functions(self):
        for name, d in FUNCTIONS.items():
            for dim in (10, 30):
                o = shift_vector(name, dim)
                self.assertTrue(np.array_equal(o, shift_vector(name, dim)))       # deterministic
                self.assertTrue(np.all(o > d["lb"]) and np.all(o < d["ub"]))      # optimum inside the box
                self.assertAlmostEqual(float(shifted(name, dim)(o[None, :])[0]), 0.0, places=10, msg=name)
                self.assertGreater(float(shifted(name, dim)(np.zeros((1, dim)))[0]), 1e-3)  # centre is no longer optimal


class TestEvaluator(unittest.TestCase):
    def test_hits_and_budget(self):
        ev = Evaluator(lambda X: np.sum(X ** 2, axis=-1), budget=5, targets=[10.0, 1.0])
        out = ev(np.array([[4.0], [3.0], [1.0], [0.5]]))               # errors 16, 9, 1, 0.25
        np.testing.assert_allclose(out, [16, 9, 1, 0.25])
        self.assertEqual(list(ev.hit), [2, 3])                          # first evaluation that reached 10 and 1
        out = ev(np.array([[2.0], [2.0], [2.0]]))                       # only one evaluation is left
        self.assertEqual(ev.n, 5)
        self.assertEqual(out[0], 4.0)
        self.assertTrue(np.all(np.isinf(out[1:])))
        self.assertTrue(np.all(np.isinf(ev(np.array([[0.0]])))))        # nothing is evaluated after the budget
        self.assertEqual(ev.n, 5)
        self.assertEqual(ev.best, 0.25)

    def test_nan_never_counts_as_best(self):
        ev = Evaluator(lambda X: np.array([np.nan, 3.0]), budget=10, targets=[1.0])
        ev(np.zeros((2, 1)))
        self.assertEqual(ev.best, 3.0)


class TestAlgorithms(unittest.TestCase):
    def test_exact_budget_bounds_and_determinism(self):
        for algo in ALGORITHMS:
            for budget in (500, 503):                                   # 503 is not a multiple of any population size
                a, _ = run_one(algo, "rastrigin", 5, 123, budget)
                b, _ = run_one(algo, "rastrigin", 5, 123, budget)
                self.assertEqual(a["evals_used"], budget, algo)
                self.assertEqual(a["final_error"], b["final_error"], algo)  # same seed -> same result
                self.assertGreaterEqual(a["final_error"], 0.0)

    def test_best_point_stays_in_the_box(self):
        for algo, p in ALGORITHMS.items():
            fdef = FUNCTIONS["ackley"]
            ev = Evaluator(fdef["f"], 600, runner.TARGETS)
            p["fn"](ev, 6, fdef["lb"], fdef["ub"], np.random.default_rng(5), **p["params"])
            self.assertTrue(np.all(ev.best_x >= fdef["lb"]) and np.all(ev.best_x <= fdef["ub"]), algo)
            self.assertAlmostEqual(float(fdef["f"](ev.best_x[None, :])[0]), ev.best, places=12)

    def test_acor_default_q_always_picks_the_best_solution(self):
        k = ALGORITHMS["acor"]["params"]["k"]

        def p(q):
            w = np.exp(-(np.arange(k) ** 2) / (2.0 * (q * k) ** 2))
            return w / w.sum()
        self.assertEqual(p(1e-4)[0], 1.0)
        self.assertEqual(p(1e-3)[0], 1.0)           # q = 1e-3 behaves exactly like the default
        self.assertLess(p(1e-2)[0], 0.9)

    def test_seeds_do_not_depend_on_the_algorithm(self):
        seeds = {seed_for(2026, f, d, r) for f in FUNCTIONS for d in (10, 30) for r in range(30)}
        self.assertEqual(len(seeds), len(FUNCTIONS) * 2 * 30)           # no two runs share a seed
        row_a, _ = run_one("pso", "sphere", 4, seed_for(2026, "sphere", 4, 0), 200)
        row_b, _ = run_one("bat", "sphere", 4, seed_for(2026, "sphere", 4, 0), 200)
        self.assertEqual(row_a["seed"], row_b["seed"])


class TestStatistics(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_a12(self):
        self.assertEqual(a12([1, 2], [3, 4]), 1.0)          # X always smaller (better)
        self.assertEqual(a12([3, 4], [1, 2]), 0.0)
        self.assertEqual(a12([1, 1], [1, 1]), 0.5)

    def test_ert(self):
        hit = np.array([100.0, np.nan, 300.0])
        self.assertEqual(ert(hit, np.full(3, 1000)), (100 + 1000 + 300) / 2)
        self.assertEqual(ert(np.full(3, np.nan), np.full(3, 1000)), np.inf)

    def test_nemenyi_critical_difference(self):
        self.assertAlmostEqual(nemenyi_cd(3, 8), 1.172, places=3)     # the value in the paper (Demsar's table: 1.1715)
        self.assertAlmostEqual(nemenyi_cd(4, 10), 1.483, places=2)    # Demsar's table: q = 2.569


class TestTable(unittest.TestCase):
    def test_round_trip(self):
        rows = [dict(a="x", n=3, v=1.5, h=float("nan")), dict(a="y", n=4, v=1e-300, h=7.0)]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.csv")
            write_csv(path, rows)
            t = read_csv(path)
        self.assertEqual(list(t["a"]), ["x", "y"])
        self.assertEqual(t["n"].dtype.kind, "i")
        self.assertEqual(t["v"][1], 1e-300)
        self.assertTrue(np.isnan(t["h"][0]) and t["h"][1] == 7.0)


class TestResume(unittest.TestCase):
    ARGS = dict(algos=["pso", "bat", "acor"], funcs=["sphere", "rastrigin"], dims=[3], runs=2,
                budget_per_dim=100, base_seed=7, verbose=False)

    def test_interrupted_experiment_gives_the_same_results(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            run_experiment(a, **self.ARGS)
            real, calls = runner._task, [0]

            def flaky(t):                                  # the experiment "crashes" after 5 runs
                calls[0] += 1
                if calls[0] > 5:
                    raise RuntimeError("simulated crash")
                return real(t)
            with mock.patch.object(runner, "_task", flaky):
                with self.assertRaises(RuntimeError):
                    run_experiment(b, **self.ARGS)
            self.assertTrue(os.path.exists(os.path.join(b, "partial.jsonl")))
            run_experiment(b, resume=True, **self.ARGS)
            self.assertFalse(os.path.exists(os.path.join(b, "partial.jsonl")))
            ra, rb = read_csv(os.path.join(a, "runs.csv")), read_csv(os.path.join(b, "runs.csv"))
            for col in ra:
                if col != "time_s":                        # runtimes differ between sessions
                    np.testing.assert_array_equal(ra[col], rb[col], err_msg=col)
            with open(os.path.join(b, "config.json")) as fh:
                self.assertEqual(json.load(fh)["resumed_runs"], 5)


if __name__ == "__main__":
    unittest.main()
