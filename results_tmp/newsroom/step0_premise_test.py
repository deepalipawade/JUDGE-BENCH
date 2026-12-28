"""
Step 0 of the proposal (§10): test the premise before fitting anything.

Question: ON THE SAME ITEM, is the judge that is more confident than the other
judges the one closer to the human score?

This is NOT what §5 measured (that compared items within one judge).

Protocol:
  z        confidence, ranked within judge (and within the grade it gave), z-scored
  e_ij     z_ij minus the mean z of the OTHER judges on item j
  error    |percentile(judge score) - percentile(mean_human)|, per judge per item
  stat 1   per-item Kendall tau-b between e and error over the 5 judges, averaged
           (tau-b, not Spearman: it is defined under the ties the tie rule creates)
  stat 2   pooled Spearman between e and item-centred error over all 5 x N pairs
  CI       300 bootstrap resamples over the 60 ARTICLES (z recomputed inside each)

Premise holds if these are clearly NEGATIVE (more confident -> smaller error).

Two error definitions are run, because `expected_rating` is itself confidence-
dependent: an unsure judge spreads probability and is pulled toward the middle of
the scale, which inflates its error on items the humans place near an end. The
top-grade error is coarser but does not depend on confidence.

Three confidence definitions are run: raw, within-grade with standard midrank tie
handling, and within-grade with the conservative rule of §8 step 4 (tied items get
z = 0, and a cell more than TIE_MAX tied is zeroed entirely).
"""
import json, hashlib, collections
import numpy as np
from scipy.stats import rankdata

JUDGES = {"Qwen/Qwen3-8B": "Qwen3-8B", "microsoft/Phi-4": "Phi-4",
          "mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B",
          "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B",
          "google/gemma-2-9b-it": "gemma-2-9b"}
DIMS = ["rel", "info", "flu", "coh"]
JK = list(JUDGES)
J = len(JK)
TIE_EPS = 0.001     # items within this of the cell max count as tied
TIE_MAX = 0.50      # a cell more than this fraction tied is zeroed (doc rule only)
MIN_CELL = 10       # §8 step 3
NBOOT = 300
RNG = np.random.default_rng(0)

IU, JU = np.triu_indices(J, 1)          # the 10 judge pairs


def pct(v):
    return (rankdata(v, method="average") - 0.5) / len(v)


def zs(v):
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def merge_cells(grades):
    """§8 steps 1+3: merge grade cells with fewer than MIN_CELL items into a neighbour."""
    lab = grades.copy()
    while True:
        cnt = collections.Counter(lab)
        if len(cnt) <= 1:
            break
        small = [g for g, n in cnt.items() if n < MIN_CELL]
        if not small:
            break
        g = min(small, key=lambda g: cnt[g])
        others = [o for o in cnt if o != g]
        tgt = min(others, key=lambda o: (abs(o - g), o))
        lab[lab == g] = tgt
    return lab


def within_grade_z(conf, grades, rule):
    """rule: 'raw' | 'midrank' | 'zero' """
    if rule == "raw":
        return zs(pct(conf))
    lab = merge_cells(grades)
    out = np.zeros(len(conf))
    for g in np.unique(lab):
        m = lab == g
        c = conf[m]
        if len(c) < 2:
            continue
        tied = c >= c.max() - TIE_EPS
        if rule == "midrank":
            out[m] = zs(pct(c))
        else:                                   # 'zero' = §8 step 4 as written
            if tied.mean() > TIE_MAX:
                continue                        # whole cell -> 0
            v = np.zeros(len(c))
            if (~tied).sum() >= 2:
                v[~tied] = zs(pct(c[~tied]))
            out[m] = v
    return out


def tau_b_rows(X, Y):
    """Per-row Kendall tau-b for rows of 5 values. NaN where either side is all-tied."""
    sx = np.sign(X[:, IU] - X[:, JU])
    sy = np.sign(Y[:, IU] - Y[:, JU])
    num = (sx * sy).sum(1)
    n1 = (sx == 0).sum(1)
    n2 = (sy == 0).sum(1)
    den = np.sqrt((10 - n1) * (10 - n2))
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(den > 0, num / den, np.nan)
    return t, (n1 == 10)


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    return np.corrcoef(ra, rb)[0, 1]


def stats_for(conf, grades, exp_r, top_g, human, rule, err_kind):
    """conf/grades/exp_r/top_g: (n, J).  human: (n,).  Returns (mean tau-b, pooled rho, n_skipped)."""
    n = len(human)
    z = np.column_stack([within_grade_z(conf[:, i], grades[:, i], rule) for i in range(J)])
    S = z.sum(1, keepdims=True)
    e = (J * z - S) / (J - 1)                        # == z - mean of the other judges' z
    src = exp_r if err_kind == "expected" else top_g
    r = np.column_stack([pct(src[:, i]) for i in range(J)])
    h = pct(human)[:, None]
    err = np.abs(r - h)
    t, alltied = tau_b_rows(e, err)
    mt = np.nanmean(t)
    errc = err - err.mean(1, keepdims=True)
    rho = spearman(e.ravel(), errc.ravel())
    return mt, rho, int(alltied.sum())


# ---------------------------------------------------------------- load
data = {}
for c in DIMS:
    d = json.load(open(f"logprob_judgement_{c}.json", encoding="utf-8"))
    rec = d["records"]
    art = np.array([hashlib.md5(r["instance"].split("### Source Article", 1)[1].encode()).hexdigest()
                    for r in rec])
    conf = np.array([[max(r["model_outputs"][j]["p_rating"].values()) for j in JK] for r in rec])
    grad = np.array([[r["model_outputs"][j]["rating"] for j in JK] for r in rec])
    expr = np.array([[r["model_outputs"][j]["expected_rating"] for j in JK] for r in rec])
    hum = np.array([r["mean_human"] for r in rec], float)
    data[c] = (conf, grad, expr, hum, art)

RULES = [("raw", "raw confidence"),
         ("midrank", "within-grade (midrank ties)"),
         ("zero", "within-grade (§8 rule: tied -> 0)")]
ERRS = [("expected", "expected_rating"), ("top", "top grade")]

print("=" * 108)
print("STEP 0 PREMISE TEST — across judges, within item.  Negative = premise holds.")
print(f"ties: eps={TIE_EPS}, cell zeroed above {TIE_MAX:.0%} tied; min cell {MIN_CELL}; "
      f"{NBOOT} bootstraps over 60 articles")
print("=" * 108)

summary = {}
for c in DIMS:
    conf, grad, expr, hum, art = data[c]
    uarts = np.unique(art)
    idx_by_art = {a: np.where(art == a)[0] for a in uarts}
    print(f"\n### {c}   (n = {len(hum)} items, {len(uarts)} articles)")
    print(f"{'confidence':<34}{'error from':<18}{'mean tau-b':>22}{'pooled rho':>24}{'skipped':>9}")
    for rk, rn in RULES:
        for ek, en in ERRS:
            mt, rho, sk = stats_for(conf, grad, expr, grad, hum, rk, ek)
            bt, br = [], []
            for _ in range(NBOOT):
                pick = RNG.choice(uarts, len(uarts), replace=True)
                sel = np.concatenate([idx_by_art[a] for a in pick])
                m, r_, _ = stats_for(conf[sel], grad[sel], expr[sel], grad[sel], hum[sel], rk, ek)
                bt.append(m); br.append(r_)
            lo_t, hi_t = np.nanpercentile(bt, [2.5, 97.5])
            lo_r, hi_r = np.nanpercentile(br, [2.5, 97.5])
            star = "*" if hi_t < 0 else " "
            print(f"{rn:<34}{en:<18}{mt:>8.3f} [{lo_t:+.3f},{hi_t:+.3f}]{star}"
                  f"{rho:>10.3f} [{lo_r:+.3f},{hi_r:+.3f}]{'*' if hi_r < 0 else ' '}{sk:>8}")
            summary[(c, rk, ek)] = (mt, lo_t, hi_t, rho, lo_r, hi_r, sk)

print("\n" + "=" * 108)
print("POOLED OVER THE FOUR DIMENSIONS (simple average of the per-dimension point estimates)")
print("=" * 108)
print(f"{'confidence':<34}{'error from':<18}{'mean tau-b':>14}{'pooled rho':>14}")
for rk, rn in RULES:
    for ek, en in ERRS:
        mt = np.mean([summary[(c, rk, ek)][0] for c in DIMS])
        rho = np.mean([summary[(c, rk, ek)][3] for c in DIMS])
        print(f"{rn:<34}{en:<18}{mt:>14.3f}{rho:>14.3f}")
print("\n* = 95% CI entirely below zero")
