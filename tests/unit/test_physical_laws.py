import math
import unittest

import laws


CASES = [dict(theta=0.25, rho=r, efficiency=0.7, pilots=16, slots=64)
         for r in (0, 0.1, 0.5, 0.8, 0.95, 0.95)]


class PhysicalLawTests(unittest.TestCase):
    def test_null_limits(self):
        for case in (CASES[0], dict(CASES[1], theta=0), dict(CASES[2], pilots=0)):
            self.assertEqual(set(laws.predictors(case).values()), {0.0})

    def test_known_relation_and_group_holdout(self):
        baseline = math.sin(0.25)**2
        scores = [{"periodic": baseline - laws.predictors(c)["steady"]} for c in CASES]
        result = laws.run(CASES, scores)["predictions"]["periodic"]
        self.assertLess(result["rmse"], 1e-14)
        self.assertGreater(result["constant_rmse"], result["rmse"])
        self.assertEqual(result["folds"][-1]["n"], 2)

    def test_no_training_leakage(self):
        rows = [{"a": 0.05} for _ in CASES]
        fold = laws.run(CASES, rows)["predictions"]["a"]["folds"][-1]
        rows[-1]["a"] = 0.2
        changed = laws.run(CASES, rows)["predictions"]["a"]["folds"][-1]
        self.assertEqual(changed["slope"], fold["slope"])
        self.assertEqual(changed["model"], fold["model"])
        self.assertNotEqual(changed["rmse"], fold["rmse"])

    def test_missing_data(self):
        with self.assertRaises(ValueError):
            laws.run(CASES, [{"adaptive": 0.2}])
        report = laws.run(CASES[:1], [{"adaptive": 0.2}])
        self.assertEqual(report["status"], "insufficient persistence coverage")
