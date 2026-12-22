"""Graded (1-5) aggregators for the NEWSROOM judge panel.

RECOVERED 2026-12-21 from a session transcript - this file was never committed and
was lost when the scratchpad was cleared. It is the code that produced
results_tmp/newsroom/graded_aggregators.json. It has NOT been re-run and verified
against that JSON; do that before trusting it.

Counterpart to utils/aggregation.py, which holds the binary versions.

Two things worth knowing (see results_tmp/newsroom/HANDOFF.md):
  * these models consume the EMITTED integer ratings, one-hot encoded. The judges'
    probability distributions (p_rating) never enter.
  * dawid_skene_ordinal grid-searches bias over linspace(-2, 2, 41). Llama-3.1-8B
    fits at exactly +2.000 on Relevance and Coherence, i.e. railed at the boundary,
    so its true leniency may be larger than the model can express.
"""

cat > "C:/Users/Deepali/AppData/Local/Temp/claude/c--Users-Deepali-Downloads-Thesis-Ivaxi-LLMs-JUDGE-BENCH/0bef273e-a49b-4dee-85c6-e18ec7e1e69b/scratchpad/agg_graded.py" << 'PYEOF'
"""Label-aggregation algorithms rewritten for the GRADED (1-5) NEWSROOM task.

Everything here is UNSUPERVISED: no method ever sees mean_human.  Each one takes
the five judges' whole-number grades and infers a hidden true grade per article.

Every method returns a posterior / score matrix of shape (items, 5).  The caller
turns that into a continuous score with  sum_k k * p(k)  (the expected grade),
which is what makes these comparable to our own soft aggregators.

Methods
  dawid_skene          each judge gets a free 5x5 confusion table (125 params)
  dawid_skene_ordinal  the same table forced to be a bell curve: 2 params/judge
  mace                 each judge either KNOWS the grade or spams from a habit
  glad                 judge ability x item difficulty  (the only one with a
                       per-ITEM parameter, which is what fixed weights lack)
  isp                  Inverse Surprising Popularity, Algorithm 2 of
                       arXiv:2510.01499, generalised from K=2 to K=5 here
  owi                  OW-I: ISP labels as pseudo-truth -> accuracy -> log-odds
                       weight -> one weighted vote
"""
import numpy as np

K = 5
GRADES = np.arange(1, K + 1, dtype=float)
EPS = 1e-12


def _onehot(R):
    n, J = R.shape
    o = np.zeros((n, J, K))
    o[np.arange(n)[:, None], np.arange(J)[None, :], R] = 1.0
    return o


def expected_grade(T):
    """Posterior over the five grades -> one continuous number."""
    return T @ GRADES


# ───────────────────────────────────────────────────────────────────────────
# Dawid-Skene
# ───────────────────────────────────────────────────────────────────────────
def dawid_skene(R, n_iter=300, tol=1e-9, smooth=0.01):
    O = _onehot(R)
    T = O.mean(1)
    prev = None
    for _ in range(n_iter):
        pi = T.sum(0) + smooth
        pi /= pi.sum()
        th = np.einsum("ik,ijl->jkl", T, O) + smooth
        th /= th.sum(2, keepdims=True)
        lg = np.log(pi)[None, :] + np.einsum("ijl,jkl->ik", O, np.log(th))
        lg -= lg.max(1, keepdims=True)
        T = np.exp(lg); T /= T.sum(1, keepdims=True)
        ll = float(lg.sum())
        if prev is not None and abs(ll - prev) < tol:
            break
        prev = ll
    return T


def dawid_skene_ordinal(R, n_iter=300, tol=1e-9):
    """Ordinal Dawid-Skene.

    Plain DS treats the grades as five unrelated names, so it needs 25 free
    numbers per judge and it does not know that 4 is nearer to 5 than to 1.

    Here the same confusion table is forced into a bell curve around the truth:

        P(judge j says l | the truth is k)  proportional to
            exp( -(l - k - bias_j)^2 / (2 * sd_j^2) )

    Two numbers per judge instead of twenty-five: how far it leans (bias) and
    how noisy it is (sd).  Being off by one is now automatically cheaper than
    being off by three, and the fit is far better determined on 420 articles.
    """
    n, J = R.shape
    O = _onehot(R)
    kk = np.arange(K)
    D = kk[None, :] - kk[:, None]          # D[k, l] = l - k
    BIAS = np.linspace(-2.0, 2.0, 41)
    SD = np.linspace(0.25, 4.0, 46)
    # table[b, s, k, l] = log P(say l | truth k) for every (bias, sd) on the grid
    grid = np.exp(-((D[None, None] - BIAS[:, None, None, None]) ** 2)
                  / (2.0 * SD[None, :, None, None] ** 2))
    grid /= grid.sum(3, keepdims=True)
    lgrid = np.log(grid + EPS)

    T = O.mean(1)
    prev = None
    for _ in range(n_iter):
        pi = T.sum(0) + 0.01
        pi /= pi.sum()
        # M-step: for each judge pick the (bias, sd) with the best weighted fit
        cnt = np.einsum("ik,ijl->jkl", T, O)              # soft counts per judge
        fit = np.einsum("jkl,bskl->jbs", cnt, lgrid)
        lth = np.empty((J, K, K))
        for j in range(J):
            b, s = np.unravel_index(int(np.argmax(fit[j])), fit[j].shape)
            lth[j] = lgrid[b, s]
        # E-step
        lg = np.log(pi)[None, :] + np.einsum("ijl,jkl->ik", O, lth)
        lg -= lg.max(1, keepdims=True)
        T = np.exp(lg); T /= T.sum(1, keepdims=True)
        ll = float(lg.sum())
        if prev is not None and abs(ll - prev) < tol:
            break
        prev = ll
    return T


# ───────────────────────────────────────────────────────────────────────────
# MACE
# ───────────────────────────────────────────────────────────────────────────
def mace(R, n_iter=300, restarts=8, smooth=0.01, seed=0):
    rng = np.random.default_rng(seed)
    n, J = R.shape
    O = _onehot(R)
    best_T, best_ll = None, -np.inf
    for _ in range(restarts):
        th = rng.uniform(0.4, 0.9, J)                 # P(judge is NOT spamming)
        xi = rng.dirichlet(np.ones(K) * 5.0, J)       # its spamming habit
        prev = None
        for _ in range(n_iter):
            spam = ((1.0 - th)[None, :, None] * xi[None, :, :] * O).sum(2)
            hit = th[None, :, None] * O
            lik = np.stack([np.prod(hit[:, :, k] + spam, axis=1) for k in range(K)], 1)
            T = lik + 1e-300
            T /= T.sum(1, keepdims=True)
            num = (T[:, None, :] * hit).sum(2)
            r_know = num / (num + spam + 1e-300)
            th = (r_know.sum(0) + smooth) / (n + 2 * smooth)
            xi = np.einsum("ij,ijl->jl", 1.0 - r_know, O) + smooth
            xi /= xi.sum(1, keepdims=True)
            ll = float(np.log(lik.sum(1) + 1e-300).sum())
            if prev is not None and abs(ll - prev) < 1e-9:
                break
            prev = ll
        if prev is not None and prev > best_ll:
            best_ll, best_T = prev, T
    return best_T


# ───────────────────────────────────────────────────────────────────────────
# GLAD
# ───────────────────────────────────────────────────────────────────────────
def glad(R, n_iter=60, m_steps=40, lr=0.02):
    """P(judge j is right on article i) = sigmoid(ability_j * easiness_i).

    If it is wrong it picks uniformly among the other four grades.  GLAD is the
    only method here with a PER-ARTICLE parameter, so it is the natural test of
    'some articles are harder than others' - the thing fixed weights cannot do.
    """
    n, J = R.shape
    O = _onehot(R)
    alpha = np.ones(J)                     # judge ability
    b = np.zeros(n)                        # easiness_i = exp(b_i) > 0
    T = O.mean(1)
    log_km1 = np.log(K - 1.0)
    for _ in range(n_iter):
        beta = np.exp(np.clip(b, -4, 4))
        x = np.clip(alpha[None, :] * beta[:, None], -30, 30)
        sig = 1.0 / (1.0 + np.exp(-x))
        # E-step
        lp_hit = np.log(sig + EPS)
        lp_miss = np.log(1.0 - sig + EPS) - log_km1
        lg = np.einsum("ijl,ij->il", O, lp_hit - lp_miss) + lp_miss.sum(1)[:, None]
        lg -= lg.max(1, keepdims=True)
        T = np.exp(lg); T /= T.sum(1, keepdims=True)
        # M-step: gradient ascent on alpha and b
        c = np.einsum("ik,ijk->ij", T, O)        # posterior mass on the given grade
        for _ in range(m_steps):
            beta = np.exp(np.clip(b, -4, 4))
            x = np.clip(alpha[None, :] * beta[:, None], -30, 30)
            sig = 1.0 / (1.0 + np.exp(-x))
            resid = c - sig
            alpha += lr * (resid * beta[:, None]).sum(0) / n
            b += lr * beta * (resid * alpha[None, :]).sum(1)
            alpha = np.clip(alpha, -8, 8); b = np.clip(b, -4, 4)
    return T


# ───────────────────────────────────────────────────────────────────────────
# ISP  and  OW-I
# ───────────────────────────────────────────────────────────────────────────
def _conditionals(R, eps=1e-6):
    """cond[i, j, k, l] = P_hat(judge i says k | judge j says l), counted over all items."""
    n, J = R.shape
    cond = np.full((J, J, K, K), 1.0 / K)
    for i in range(J):
        for j in range(J):
            if i == j:
                continue
            for l in range(K):
                sel = R[:, j] == l
                if sel.sum() == 0:
                    continue                      # no data -> stay uninformative
                p = np.bincount(R[sel, i], minlength=K).astype(float)
                p = (p + eps) / (p.sum() + K * eps)
                cond[i, j, :, l] = p
    return cond


def isp(R):
    """Inverse Surprising Popularity, Algorithm 2 of arXiv:2510.01499, K=5.

    A grade is 'surprisingly popular' when judges pick it even though, had the
    others answered differently, they would not have.  For every candidate
    grade s we compare the real vote count against a COUNTERFACTUAL count:
    how much support s would still have if each other judge had said something
    else.  A grade that only wins because the judges copy one another loses its
    advantage; a grade that survives the counterfactual keeps it.

    Generalisation from the paper's binary case: where K=2 conditions on the one
    other label (1 - a_j), here we average over all four labels l != a_j.
    """
    n, J = R.shape
    cond = _conditionals(R)
    # cmean[i, j, s, a] = mean over l != a of P(i says s | j says l)
    tot = cond.sum(3)
    cmean = (tot[:, :, :, None] - cond) / (K - 1.0)

    adv = np.zeros((n, K))
    for t in range(n):
        a = R[t]
        Mt = cmean[:, :, :, :][np.arange(J)[:, None], np.arange(J)[None, :], :,
                               a[None, :]]        # (i, j, s)
        for i in range(J):
            Mt[i, i, :] = 0.0
        sisp = (Mt.sum(1) / (J - 1.0)).sum(0)     # sum over i of the mean over j != i
        votes = np.bincount(a, minlength=K).astype(float)
        adv[t] = votes - sisp
    return adv


def owi(R, isp_adv):
    """OW-I: take ISP's labels as pseudo-truth, score each judge against them,
    turn that accuracy into a log-odds weight, then do ONE weighted vote."""
    n, J = R.shape
    pseudo = isp_adv.argmax(1)
    accs = np.array([(R[:, j] == pseudo).mean() for j in range(J)])
    accs = np.clip(accs, 1.0 / K + 1e-3, 1 - 1e-3)
    w = np.log(accs * (K - 1.0) / (1.0 - accs))       # multi-class log-odds weight
    w = np.maximum(w, 0.0)
    if w.sum() <= 0:
        w = np.ones(J)
    sc = np.zeros((n, K))
    for j in range(J):
        sc[np.arange(n), R[:, j]] += w[j]
    return sc


def softmax_rows(S, temp=1.0):
    """Scores (not probabilities) -> a distribution, so we can take an expected grade."""
    Z = S / temp
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)
PYEOF
echo "written"