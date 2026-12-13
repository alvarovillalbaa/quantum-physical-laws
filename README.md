# QP-04 • Physical scaling candidates

[Quantum lab](https://github.com/alvarovillalbaa/quantum) · [Study results](https://github.com/alvarovillalbaa/quantum/blob/main/docs/synthesis/findings.md)

The coordinator fits these formulas to [adaptive-control](https://github.com/alvarovillalbaa/adaptive-quantum-control) outcomes across [noise regimes](https://github.com/alvarovillalbaa/photonic-noise).

**Hypothesis.** A dimensionless approximation to polarization tracking can
predict the gain over an uncorrected link on unseen persistence regimes more
accurately than a constant estimated from the training trajectories.

`laws.run(cases, results)` consumes [QP-03](https://github.com/alvarovillalbaa/adaptive-quantum-control)
development scores. The target is `sin² θ − residual error` per case. Negative
observations remain in the data. The predictors use the nominal persistence
ρ, pilot fraction, detection efficiency η and rotation angle θ in radians.
Let `s = sin(2θ)`, `c = cos(2θ)` and `d = ρ² s² η pilots/slots`.

| Candidate | Predicted gain before fitted scaling |
|---|---|
| One step | `sin² θ × d` |
| Steady | `sin² θ × d / (1 − ρ² + d)` |
| Moment closure | Average `(sqrt(c² + q s²) − c)/2` over the horizon |

For the last candidate q approximates the expected squared conditional sign
mean. Start at zero and iterate `q ← ρ² q + d (1 − q)² / (1 − q s²)`.
This substitutes the mean into a nonlinear update and treats the calibration
rate as uniform. The approximation can fail for concentrated pilot timing or
changed dynamics. All candidates return zero when the information drive is zero.

Group distinct ordered values of ρ into up to three contiguous folds. Hold out
one entire fold at a time. On the other folds fit a nonnegative least-squares
multiplier through the origin per formula, cap predicted gains by the
uncorrected error and select the lowest training mean squared error. Compare
pooled held-out RMSE with the fold-wise training mean. A single persistence
value gives insufficient coverage. This is exploratory model selection, with
no claim of a universal physical law.

Run `python3.12 -B -m unittest discover -s tests/unit` here. Tests check a
known relation, the zero-drive limit, missing inputs and leakage across
folds. Next, freeze fitted coefficients before collecting new noise families.
