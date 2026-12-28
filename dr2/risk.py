"""Referral policies and image-level metrics. Grade 2 is the referral boundary.
A prediction of 2+ is an automatic positive. Review is an additional deferral.
"""

import math

import numpy as np

TARGET = 0.05
DELTA = 0.05
GRID = (
    -1.0,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.925,
    0.95,
    0.975,
    0.99,
    0.995,
    0.999,
    1.0,
)


def prob(z, t=1.0):
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 5 or not np.isfinite(z).all() or t <= 0:
        raise ValueError("Bad logits")
    p = np.exp((z - z.max(1, keepdims=True)) / t)
    return p / p.sum(1, keepdims=True)


def temperature(z, y):
    # Convex NLL in inverse temperature. Only empirical policies consume this estimate.
    lo, hi = 0.01, 100.0
    actual = z[np.arange(len(y)), y].mean()
    for _ in range(55):
        b = (lo + hi) / 2
        if (prob(z, 1 / b) * z).sum(1).mean() > actual:
            hi = b
        else:
            lo = b
    return 1 / b


def ratio(n, d):
    return float(n / d) if d else None


def wilson(k, n):
    if not n:
        return None, None
    z = 1.95996398454
    centre = (k + z * z / 2) / (n + z * z)
    half = z * math.sqrt(k * (1 - k / n) + z * z / 4) / (n + z * z)
    return max(0.0, centre - half), min(1.0, centre + half)


def auc(y, s):
    a, b = s[y], np.sort(s[~y])
    if not len(a) or not len(b):
        return None
    return float(
        (np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).mean()
        / (2 * len(b))
    )


def metrics(y, p, keep):
    pred = p.argmax(1)
    pos = y >= 2
    auto = pred >= 2
    fn = pos & ~auto
    n = int(keep.sum())
    r = int((keep & pos).sum())
    k = int((keep & fn).sum())
    low, high = wilson(k, r)
    out = {
        "n": len(y),
        "review": len(y) - n,
        "workload": ratio(len(y) - n, len(y)),
        "retained": n,
        "retained_ref": r,
        "missed": k,
        "retained_miss": ratio(k, r),
        "ci_low": low,
        "ci_high": high,
        "all_ref": int(pos.sum()),
        "miss_per_all_ref": ratio(k, pos.sum()),
        "auto_positive": int((auto & keep).sum()),
        "false_positive": int((keep & auto & ~pos).sum()),
        "retained_specificity": ratio((keep & ~auto & ~pos).sum(), (keep & ~pos).sum()),
        "retained_sensitivity": ratio(r - k, r),
        "accuracy": None,
        "qwk": None,
        "macro_f1": None,
        "auc": None,
        "ece": None,
        "brier": None,
    }
    for g in range(5):
        out[f"grade{g}_retained"] = int(((y == g) & keep).sum())
        out[f"grade{g}_missed"] = int(((y == g) & keep & fn).sum())
    if not n:
        return out
    truth = y[keep]
    guess = pred[keep]
    confidence = p[keep].max(1)
    mat = np.bincount(5 * truth + guess, minlength=25).reshape(5, 5)
    a, b = mat.sum(0), mat.sum(1)
    d = (np.arange(5)[:, None] - np.arange(5)) ** 2
    expected = (d * np.outer(b, a)).sum() / n
    bins = np.minimum(14, (confidence * 15).astype(int))
    out.update(
        accuracy=float((truth == guess).mean()),
        qwk=float(1 - (d * mat).sum() / expected) if expected else None,
        macro_f1=float((2 * mat.diagonal() / np.maximum(1, a + b)).mean()),
        auc=auc(truth >= 2, p[keep, 2:].sum(1)),
        ece=float(
            abs(np.bincount(bins, weights=confidence - (truth == guess))).sum() / n
        ),
        brier=float(((p[keep] - np.eye(5)[truth]) ** 2).sum() / n),
    )
    return out


def binomial_lower(k, n, rate=TARGET):
    """P[Binomial(n, rate) <= k], a one-sided p-value against excessive risk."""
    if not n or k >= rate * n:
        return 1.0  # conservative for high observed errors
    term = math.exp(n * math.log1p(-rate))
    total = term
    for i in range(1, k + 1):
        term *= ((n - i + 1) / i) * (rate / (1 - rate))
        total += term
    return min(total, 1.0)


def scores(p, negative_only):
    s = p.max(1)
    # Retain automated positives. The remaining missed cases are nested as cutoff rises.
    return np.where(p.argmax(1) >= 2, 2.0, s) if negative_only else s


def policy(name, threshold, negative=False, t=1.0, **kw):
    return dict(policy=name, cutoff=threshold, negative_only=negative, T=t, **kw)


def fit(z, y, t=None):
    if not len(y):
        raise ValueError("Empty calibration")
    t = temperature(z, y) if t is None else t
    p = prob(z, t)
    conf = scores(p, False)
    ref = y >= 2
    miss = ref & (p.argmax(1) < 2)
    ordered = np.sort(conf)

    def empirical(f):
        k = math.floor(f * len(y) + 0.5)
        return float(ordered[k - 1]) if k else -1.0

    r2 = None
    for i in range(51):
        c = empirical(i / 100)
        select = conf > c
        rate = ratio((miss & select).sum(), (ref & select).sum())
        if rate is not None and rate <= TARGET:
            r2 = c
            break
    policies = [
        policy("raw", -1.0),
        policy("temperature", -1.0, t=t),
        policy("R1", empirical(0.2), t=t),
        policy("R2", r2, t=t),
    ]
    # Neither CRC nor LTT uses a fitted temperature on its own calibration set.
    s = scores(prob(z), True)
    # Isolate the benefit of asymmetric deferral from the choice of statistical rule.
    naive = None
    for c in GRID:
        kept = s > c
        risk = ratio((miss & kept).sum(), (ref & kept).sum())
        if risk is not None and risk <= TARGET:
            naive = c
            break
    policies.append(policy("empirical_negative", naive, True))
    # CRC on the true-referable stratum: (misses+1)/(n_ref+1) <= alpha.
    # This denominator is all referable images, including those sent for review.
    allowed = math.floor(TARGET * (ref.sum() + 1)) - 1
    errors = np.sort(s[miss])[::-1]
    crc = (
        None
        if allowed < 0
        else (-1.0 if len(errors) <= allowed else float(errors[allowed]))
    )
    policies.append(policy("CRC_all_ref", crc, True, cal_ref=int(ref.sum())))
    # LTT tests the actual conditional rate. Family-wise Bonferroni over fixed candidates.
    candidates = []
    for c in GRID:
        kept = s > c
        n = int((ref & kept).sum())
        k = int((miss & kept).sum())
        value = binomial_lower(k, n)
        if value <= DELTA / len(GRID):
            candidates.append((c, n, k, value))
    cutoff, n, k, pval = candidates[0] if candidates else (None, None, None, None)
    policies.append(
        policy("LTT_retained", cutoff, True, cal_ref=n, cal_missed=k, p_value=pval)
    )
    return policies


def evaluate(z, y, policies):
    for cfg in policies:
        if cfg["cutoff"] is None:
            yield dict(**cfg, status="no_feasible_cutoff", n=len(y))
            continue
        p = prob(z, cfg["T"])
        keep = scores(p, cfg["negative_only"]) > cfg["cutoff"]
        yield dict(**cfg, status="evaluated", **metrics(y, p, keep))


def curve(z, y):
    p = prob(z)
    for neg in (False, True):
        for c in GRID:
            yield dict(cutoff=c, negative_only=neg, **metrics(y, p, scores(p, neg) > c))


def local_split(groups, seed, budgets=(50, 100, 250)):
    """Nested calibration samples, with one common disjoint evaluation set per repeat."""
    g = np.asarray(groups)
    unique = np.unique(g)
    order = np.random.default_rng(seed).permutation(unique)
    candidates = {}
    used = []
    positions = {}
    for i, key in enumerate(g):
        positions.setdefault(key, []).append(i)
    for key in order:
        used.extend(positions[key])
        if len(used) > len(g) * 0.6:
            break
        if len(used) in budgets:
            candidates[len(used)] = np.array(used)
        if len(used) >= max(budgets):
            break
    if not candidates:
        return {}, np.arange(len(g))
    held = np.setdiff1d(np.arange(len(g)), candidates[max(candidates)])
    return candidates, held
