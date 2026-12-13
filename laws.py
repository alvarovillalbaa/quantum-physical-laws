"""Exploratory predictions of polarization-error reduction by persistence regime."""

import math
from statistics import fmean


def predictors(case):
    """Dimensionless candidate relations under a constant pilot probability."""
    theta, rho = case["theta"], case["rho"]
    rate = case["efficiency"] * case["pilots"] / case["slots"]
    s2 = math.sin(2 * theta)**2
    c = math.cos(2 * theta)
    if not (0 <= theta < math.pi / 4 and 0 <= rho <= 1 and 0 <= rate < 1):
        raise ValueError("outside the two-state model")
    drive = rate * rho**2 * s2
    scale = math.sin(theta)**2
    if not drive:
        return {key: 0.0 for key in ("one_step", "steady", "closure")}
    # Close E[m²] at the previous second moment. Exact for the first update
    # from an unbiased prior. The nonlinear closure is approximate thereafter.
    q = gain = 0.0
    for _ in range(case["slots"]):
        gain += (math.sqrt(c*c + q*s2) - c) / 2
        q = rho**2 * q + drive * (1 - q)**2 / (1 - q*s2)
    return {
        "one_step": scale * drive,
        "steady": scale * drive / (1 - rho**2 + drive),
        "closure": gain / case["slots"],
    }


def _prediction(row, model, slope):
    return min(row["limit"], slope * row["features"][model])


def _fit(train):
    """Fit a nonnegative scale and select by training squared error only."""
    scores = []
    for name in train[0]["features"]:
        xs = [r["features"][name] for r in train]
        denom = sum(x*x for x in xs)
        numer = sum(x * r["gain"] for x, r in zip(xs, train, strict=True))
        slope = max(0.0, numer / denom) if denom else 0.0
        mse = fmean((_prediction(r, name, slope) - r["gain"])**2 for r in train)
        scores.append((mse, name, slope))
    _, model, slope = min(scores)
    return model, slope


def run(cases, results):
    """Leave out contiguous ranges of nominal rho. Development diagnostics only."""
    if not results or len(cases) != len(results):
        raise ValueError("expected paired cases and scores")
    policies = sorted(set(results[0]) - {"none"})
    if not policies or any(set(row) != set(results[0]) for row in results):
        raise ValueError("incomplete policy matrix")
    regimes = sorted(set(c["rho"] for c in cases))
    if len(regimes) < 2:
        return {"status": "insufficient persistence coverage"}
    count = min(3, len(regimes))
    partitions = {value: i * count // len(regimes) for i, value in enumerate(regimes)}
    data = []
    for case, outcome in zip(cases, results, strict=True):
        if any(not 0 <= score <= 1 for score in outcome.values()):
            raise ValueError("expected probability scores")
        data.append({"features": predictors(case), "limit": math.sin(case["theta"])**2,
                     "fold": partitions[case["rho"]], "rho": case["rho"], "outcome": outcome})
    reports = {}
    for policy in policies:
        for r in data:
            r["gain"] = r["limit"] - r["outcome"][policy]
        folds = []
        residuals, constants = [], []
        for i in range(count):
            train = [r for r in data if r["fold"] != i]
            test = [r for r in data if r["fold"] == i]
            model, slope = _fit(train)
            base = fmean(r["gain"] for r in train)
            errors = [_prediction(r, model, slope) - r["gain"] for r in test]
            rh = [r["rho"] for r in test]
            folds.append({"held_rho": [min(rh), max(rh)], "n": len(test),
                          "model": model, "slope": slope,
                          "rmse": math.sqrt(fmean(e*e for e in errors))})
            residuals.extend(e*e for e in errors)
            constants.extend((base - r["gain"])**2 for r in test)
        reports[policy] = {"folds": folds, "rmse": math.sqrt(fmean(residuals)),
                           "constant_rmse": math.sqrt(fmean(constants))}
    return {"status": "exploratory", "n": len(data), "predictions": reports}
