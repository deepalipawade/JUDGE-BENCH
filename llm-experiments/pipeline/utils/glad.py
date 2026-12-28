"""
GLAD aggregation (Generative model of Labels, Abilities, and Difficulties — Whitehill et al. 2009).

Separated from aggregation.py because it requires crowd-kit + pandas.

Unlike MACE (single spamming prob per judge), GLAD models two things:
  alpha_i : judge ability  — higher = more reliable, negative = adversarial
  beta_j  : item easiness  — lower = harder/more ambiguous item

P(judge i correct on item j) = sigmoid(alpha_i * beta_j)
"""
from __future__ import annotations

import math

try:
    import pandas as pd
    from crowdkit.aggregation import GLAD as _CrowdGLAD
    _CROWDKIT_AVAILABLE = True
except ImportError:
    _CROWDKIT_AVAILABLE = False


def run_glad(
    models: list[str],
    matrix: dict[str, list[int | None]],
    n_iter: int          = 100,
    tol: float           = 1e-5,
    m_step_max_iter: int = 25,
    m_step_tol: float    = 1e-2,
) -> tuple[list[int | None], dict[str, float], list[float | None], list[float | None]]:
    """Run GLAD via crowd-kit.

    Returns
    -------
    labels    : hard prediction per sample (1/0/None)
    abilities : alpha per judge — higher = more reliable, can be negative
    easiness  : beta per task  — lower = harder/more ambiguous item (None if missing)
    entropy   : per-sample label entropy from probas_ (None if missing)
    """
    if not _CROWDKIT_AVAILABLE:
        raise ImportError("crowd-kit is required for GLAD.  Run: pip install crowd-kit")

    rows = []
    for worker, votes in matrix.items():
        for task_idx, vote in enumerate(votes):
            if vote is not None:
                rows.append({"task": task_idx, "worker": worker, "label": vote})

    df = pd.DataFrame(rows)
    glad = _CrowdGLAD(
        n_iter=n_iter,
        tol=tol,
        silent=True,
        m_step_max_iter=m_step_max_iter,
        m_step_tol=m_step_tol,
    )
    glad.fit_predict(df)

    n_tasks = len(next(iter(matrix.values())))

    labels: list[int | None] = [None] * n_tasks
    for task_idx, label in glad.labels_.items():
        labels[task_idx] = int(label)

    abilities: dict[str, float] = {
        m: float(glad.alphas_.get(m, float("nan")))
        for m in models
    }

    easiness: list[float | None] = []
    for i in range(n_tasks):
        val = glad.betas_.get(i)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            easiness.append(None)
        else:
            easiness.append(float(val))

    entropy: list[float | None] = []
    for i in range(n_tasks):
        if i in glad.probas_.index:
            probs = glad.probas_.loc[i].values
            h = -sum(p * math.log(p + 1e-10) for p in probs if p > 0)
            entropy.append(None if math.isnan(h) else h)
        else:
            entropy.append(None)

    return labels, abilities, easiness, entropy
