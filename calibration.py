"""Leave-one-recording-out calibration for an OWLv2 text score and region age."""

import numpy as np


def _objective(weights, x, targets, offsets):
    scores = x @ weights
    sizes = np.diff(np.r_[offsets, len(x)])
    scores -= np.repeat(np.maximum.reduceat(scores, offsets), sizes)
    exp = np.exp(scores)
    denom = np.add.reduceat(exp, offsets)
    prob = exp / np.repeat(denom, sizes)
    loss = (np.log(denom).sum() - targets @ scores) / len(offsets)
    gradient = x.T @ (prob - targets) / len(offsets)
    return loss + 0.005 * (weights @ weights), gradient + 0.01 * weights


def fit(recordings, held_out):
    """Fit (logit, age) weights using only the other recordings.

    Each recording maps to a list of (features, nearby) tuples, one per query.
    Features are [candidate, 2]. The Boolean mask labels nearby regions.
    """
    from scipy.optimize import minimize

    if held_out not in recordings:
        raise ValueError("missing held-out recording")
    rows = []
    for name, requests in recordings.items():
        if name == held_out:
            continue
        for features, nearby in requests:
            x = np.asarray(features, dtype=float)
            y = np.asarray(nearby, dtype=bool)
            if y.ndim != 1 or x.shape != (y.size, 2) or not np.isfinite(x).all():
                raise ValueError("expected two features and a label for each candidate")
            if y.any():
                rows.append((x, y / y.sum()))
    if not rows:
        raise ValueError("no training queries with nearby candidates")
    x = np.concatenate([features for features, _ in rows])
    targets = np.concatenate([p for _, p in rows])
    offsets = np.cumsum([0] + [len(features) for features, _ in rows[:-1]])
    sigma = np.maximum(x.std(0), 1e-6)
    z = np.ascontiguousarray((x - x.mean(0)) / sigma)
    result = minimize(
        _objective,
        np.zeros(2),
        args=(z, targets, offsets),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-11, "maxiter": 350},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(str(result.message))
    # The offset from mean centering is constant within each request.
    return result.x / sigma
