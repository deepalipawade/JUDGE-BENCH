# Proposal: label-free ordinal EM with confidence-dependent judge reliability

**Status: draft v2, 2026-12-21.** Inspired by item response theory (IRT). Supersedes the
provisional `proposed_agora.md`. Nothing here has been fitted yet; the numbers in §5 are
preliminary checks on the Newsroom files.

## 1. Goal and scope

One score per item from a panel of LLM judges, **without human labels**, that works:

- for **any number of dimensions** — each dimension is fitted on its own, nothing is shared across
  dimensions;
- for **any ordinal scale**, including binary (K = 2);
- with data we **already have**: each judge's log-probabilities over the grades for each item.
  No new API calls.

Human labels are used only to evaluate.

## 2. Inspiration: item response theory (IRT)

IRT comes from exam scoring: a student's hidden ability and each question's difficulty and
discrimination are estimated together from the answers alone. We use its **graded response
model** (for ordered answers such as 1–5), with the roles mapped to our setting: items play the
students (hidden quality θ), judges play the questions (reliability α, grade thresholds β).

```
P(Y_ij ≥ k | θ_j) = σ( α_i θ_j − β_ik ),   k = 1 … K−1
θ_j ~ N(0, 1)
```

| | |
|---|---|
| **θ_j** | latent quality of item *j* (unobserved) |
| **α_i** | reliability (discrimination) of judge *i* |
| **β_ik** | ordered thresholds of judge *i* (its leniency / use of the scale) |

Fitted by EM on a grid; the item score is the posterior mean of θ. Each judge's weight in that
score is its Fisher information, `w_ij = α_i² · v_ij(θ_j)`.

Closest prior work: AGORA (Ahn, arXiv 2611.05556) applies this IRT model to LLM-judge panels;
we follow its EM recipe and settings (grid, penalty on α, posterior-mean score) and cite it as the
baseline. Related IRT background for multiple raters: the many-facet Rasch model and the
hierarchical rater model.

**What we leave out:** a correlation R between dimensions (multidimensional IRT, as in AGORA). It
only exists with several dimensions, and on Newsroom a fitted R lands at 0.87–0.95 — close to the
judge panel's own dimension correlation (0.87), not the humans' (0.75). It copies the judges' halo
rather than adding information. Without R, the model is one standard graded response model per
dimension. See §14.2 for R as a future option.

## 3. The proposed change

Let reliability vary **per item**, driven by the judge's own confidence on that item:

```
P(Y_ij ≥ k | θ_j) = σ( a_ij · (θ_j − b_ik) )
a_ij = α_i · exp( γ_i · z_ij )
```

- `z_ij` = judge *i*'s confidence on item *j*, **ranked within the judge and within the grade it
  gave** (definition in §4), then z-scored.
- `γ_i` = one extra parameter per judge: how much its confidence should change its reliability.
  - `γ_i > 0`: the judge is sharper on items it is confident about.
  - `γ_i = 0`: exactly the standard graded response model. The model is **nested**.
  - `γ_i < 0`: the judge's confidence is misleading; the model still uses it, inverted.

**Parameters per judge** (K = 5): α_i (1) + γ_i (1) + thresholds b_ik (4) = **6**.
Five judges: 30 parameters per dimension. Dawid–Skene would need 5 × 20 = 100.

**Deliberate choice of parameterisation.** The graded response model can be written `α θ − β` (as
in AGORA) or `a (θ − b)`; we use the second. With one α per judge these are the same model
(b = β/α). With an item-specific a they are not: in the first form, changing a also moves the judge's switching points on the θ line
(at θ = β/a), so confidence would change *leniency*. In our form the thresholds stay fixed and
confidence changes only the *sharpness*. That is the intended effect (§4).

## 4. Why confidence enters this way

**Through reliability, not location.** Judges differ in where they sit on the scale, and the
thresholds b already absorb that. A per-judge shift cannot change Spearman at all. Confidence is a
property of the distribution's *shape*, so it belongs in the sharpness term a, not in b.

**Within the grade, not raw.** Raw confidence, p(own top grade), is mostly a proxy for *extremity*:
judges are most confident when they say 1 or 5. Two consequences:

1. Extreme items are easier to rank anyway, because their human scores are further apart. Raw
   confidence therefore looks predictive partly for a mechanical reason (§5).
2. The graded-response model already expects items far from the thresholds to get sharp, extreme
   ratings (the `v(θ)` information factor in the IRT weights). Raw confidence would count that effect twice.

**Definition of z_ij.** For judge *i*: take `c_ij = p_ij(argmax)`. Among the items where judge *i*
gave the same top grade, convert c_ij to a percentile rank, then z-score. Grades with fewer than
3 items get z = 0. Because z is rank-based, it does not depend on the judge's overall log-prob scale,
so no separate per-judge temperature is needed.

## 5. Preliminary evidence (Newsroom, indicative)

Pairwise concordance with `mean_human`: pairs where the judge is confident on both items, minus
pairs where it is unconfident on both. Informativeness shown; other dimensions are similar.
No confidence intervals yet.

| judge | raw confidence | within-grade confidence |
|---|---|---|
| Qwen3-8B | +0.160 | +0.022 |
| Phi-4 | +0.217 | +0.077 |
| Mistral-7B | +0.125 | +0.086 |
| Llama-3.1-8B | +0.161 | +0.133 |
| Gemma-2-9B | +0.111 | −0.032 |

- With raw confidence, confident pairs have a human gap of about 1.2 points vs about 0.85 for
  unconfident pairs: much of the raw effect is extremity.
- Within the grade, the effect is roughly halved but stays positive in **18 of 20**
  judge × dimension combinations (typically +0.02 to +0.09).
- The pattern across judges is **not** stable: after the control, Llama is positive on all four
  dimensions (Relevance only +0.016) and Gemma drops to about zero on two (Informativeness −0.032,
  Relevance −0.012). So we should not fix in advance which judges
  must get γ > 0.

## 6. The EM algorithm

Standard EM for an IRT model (same structure as AGORA's Algorithm 1), one dimension at a time.

**E-step.** For each item, the posterior of θ on a grid G (150 points on [−4.5, 4.5]):

```
q_j(g) ∝ φ(g) · Π_i P(Y_ij | θ = g; a_ij, b_i)
```

**M-step.** For each judge separately:

```
(α_i, γ_i, b_i) = argmin   α_i²/(2·25) + γ_i²/2 + λ_b‖b_i‖²
                           − Σ_j Σ_g q_j(g) · log P(Y_ij | g; α_i e^{γ_i z_ij}, b_i)
```

One difference from the standard model: because a_ij depends on the item, the sum over items no longer reduces
to per-grade counts. That is still cheap (5 judges × N items × 150 grid points).

**Score.** `θ̂_j = Σ_g q_j(g) · g` (posterior mean). This fixes the ranking. For MAE, map back to the
rating scale with the test characteristic curve (Eq. 9).

```
INPUT   Y[i,j] = argmax grade, z[i,j] = within-grade confidence     (one dimension)
INIT    α = 1, γ = 0, b[i] from judge i's rating distribution
repeat until the log-likelihood stops improving (≤ 30 iterations):
    E-STEP   q[j](g) ∝ φ(g) · Π_i P(Y[i,j] | g; α_i·exp(γ_i·z[i,j]), b_i)
    M-STEP   for each judge i: L-BFGS-B on (log α_i, γ_i, ordered b_i)
SCORE   θ̂[j] = Σ_g q[j](g)·g
RETURN  θ̂, and α, γ, b per judge (diagnostics)
```

Settings: α ∈ [0.01, 20], γ ∈ [−3, 3], thresholds ordered via positive increments. The ridge on α
stands in for the regularised-horseshoe prior used in AGORA.

## 7. What each part does (so nothing is fitted twice)

| | acts on | fitted against | can down-weight a noisy judge? | varies per item? |
|---|---|---|---|---|
| quantile scale fix | judge's output, before pooling | judge's own marginal | no | no |
| thresholds b_ik | emission model | latent θ, via EM | no | no |
| reliability α_i | emission model | latent θ, via EM | **yes** | no |
| **γ_i · z_ij (new)** | emission model | latent θ, via EM | **yes** | **yes** |

b is the warp, α is the weight, γ makes the weight per item. With integer grades as input, the
quantile scale fix is redundant next to b.

## 8. Handling unused and rare grades

Several judges never or rarely use some grades (e.g. on Newsroom: Qwen3-8B never gives a 4, Phi-4
almost never a 5, Llama-3.1-8B gives a 4 to about 2% of Relevance items).

**Why this does not break the ranking by itself.** If a judge never uses grade 4, the model simply
pushes its 3→4 and 4→5 thresholds together: "this judge jumps from 3 to 5 at one point". The
judge's information about θ comes from the transitions it does make, and those are well estimated.
The issues are practical: the gap between merged thresholds goes to zero (numerics), the location
of a merged threshold is not meaningful, and thresholds next to **rare** grades are noisy.

**Planned handling:**

1. **Collapse unused grades per judge.** Before fitting, recode each judge onto the grades it
   actually uses (rule: a grade used for fewer than 1% of items is merged with its neighbour). The
   graded-response model allows each judge its own number of categories K_i, so nothing else
   changes. Example: Qwen3-8B on 1, 2, 3, 5 → 4 categories, 3 thresholds.
2. **Shrink rare thresholds towards the panel.** Add a mild penalty pulling each judge's threshold
   gaps (log-increments) towards the panel-average gaps. With enough data the judge's own thresholds
   win; with few items they borrow from the panel. Same idea as the penalty on α, applied to b.
3. **Within-grade confidence: minimum group size.** Compute z within a grade only if the grade has
   at least 10 items for that judge; otherwise merge it with the neighbouring grade before ranking
   confidence. Grades merged in step 1 automatically share one group.
4. **Optional: place thresholds using the log-probs.** Even an unused grade receives some
   probability in the judge's log-probs, which indicates roughly where its threshold would sit. The
   full distributions could be used only for placing thresholds, while the rating stays the top
   grade. Kept as an option, since soft ratings did not help ranking in an earlier test.

Default: 1 + 2 + 3. All are label-free and independent of the dataset.

## 9. Why it could be a contribution

Graded-response models were built for raters who output only a category. An open-weight LLM judge
outputs a full distribution, so reliability can vary per item rather than only per judge, and this
can be learned **without labels**.

Wording to use: *"label-free ordinal aggregation in which each LLM judge's reliability varies per
item, driven by its own token distribution."* Not: "no model can express this". Before claiming
novelty, check:

- explanatory IRT / covariate-dependent discrimination (person- or response-level covariates);
- response-time-weighted IRT models;
- confidence-weighted crowdsourcing aggregation;
- JudgeMoE (arXiv 2610.07109): per-example judge weights from distributions, but trained with labels;
- Decomposing LLM-Judge Uncertainty (arXiv 2609.06444): separates ambiguity from judge error.

## 10. Experiments to report

**Variants** (each dimension separately):

1. Mean of expected ratings (baseline, Newsroom avg 0.648)
2. Standard graded response model (γ = 0; equals AGORA with one dimension)
3. + γ with **raw** confidence (shows the extremity effect)
4. + γ with **within-grade** confidence (the proposal)

Reference only: best linear weighting of the 5 judges *with* labels, 0.659.

**Metrics:**

- Spearman with `mean_human`, **per dimension** (never only the average);
- within-system Spearman (system means removed);
- 95% CI from resampling **articles**, for the difference vs (1) and vs (2);
- fitted γ_i per judge, with bootstrap CIs;
- held-out log-likelihood on held-out articles (label-free model choice),
  instead of a likelihood-ratio test, which is only approximate with the penalties.

**Robustness** (as in AGORA App. F): add 2/4/8 judges with random ratings and random confidence.
Expect α ≈ 0 and γ ≈ 0 for them.

**Generality:** MEMERAG, binary (K = 2). With two grades, z is computed within each predicted label.

## 11. Expectations and success criteria

- Spearman gains will be **small**: the room between the baseline (0.648) and the labelled
  ceiling (0.659) is about 0.01.
- The main result is the **fitted γ**: clearly positive within-grade γ for most judges, plus a
  better held-out likelihood, would show that LLM confidence carries reliability information beyond
  the rating — whether or not Spearman moves.
- Success also requires within-system Spearman to be **no worse** than the standard model (γ = 0).
- γ ≈ 0 everywhere would be a clean negative result: per-item confidence adds nothing that
  per-judge reliability does not already capture.

## 12. Risks

- **Residual extremity.** Even within the grade, confident pairs still have slightly larger human
  gaps (about 1.10 vs 1.00). Report the raw-vs-within-grade comparison so this is visible.
- **Independence is still assumed.** Judges are independent given θ, as in standard IRT and Dawid–Skene.
  Correlated LLM errors are not addressed.
- **Low-variance confidence.** A judge whose confidence barely varies (Llama on some dimensions)
  gives γ little to work with; its estimate will be noisy.
- **Same model family as before.** Every latent-truth model tried so far lands at or below the plain
  mean (ODS 0.649, MACE 0.639, GLAD 0.622, OW-I 0.639). γ is the new ingredient, but the family has
  not paid off here yet.
- **Noisy gold.** Within-system, the three human raters agree at about −0.06, so evaluation is weak
  exactly where the method would have to show itself. The fit itself does not use the gold.
- **Shared bias.** Like any label-free method, it cannot correct what all judges get wrong.
- **Judges skip grades.** Several judges almost never use some grades on Newsroom (e.g. Qwen3-8B
  never gives a 4; Phi-4 almost never gives a 5; Llama-3.1-8B gives a 5 to 46–84% of items). The
  thresholds next to an unused grade are then not pinned down by the data, so they need bounds or a
  penalty, and the within-grade confidence groups for those grades are empty. Handling: §8.

## 13. Open questions

1. Which confidence measure: p(top grade), margin (top − second), or 1 − entropy — all within-grade?
2. Should a per-item ambiguity term be added later (all judges less reliable on hard items, as in
   GLAD), or is that a separate paper?
3. How large must a grade group be for a stable within-grade rank (currently ≥ 3 items)?
4. Can we confirm the Newsroom system labels from the original release, so within-system results
   can be reported as given rather than inferred?

## 14. Future steps

### 14.1 Adding text features

The same EM model can take features of the item's text (e.g. summary length, how much it copies
the article, `[UNK]` tokens, or a small embedding). Three places they could enter, all still
label-free:

1. **Expected quality (explanatory IRT).** Replace the common prior with
   `θ_j ~ N(wᵀ x_j, 1)`, with w learned in the same EM loop.
   *Risk:* on Newsroom the features identify the system that wrote the summary, so the model would
   mostly learn "this system is good". That raises item-level Spearman but not within-system
   Spearman, so evaluate within-system.
2. **Per-judge bias.** E.g. a judge that is extra lenient on long summaries:
   `P(Y_ij ≥ k) = σ( a_ij · (θ_j + δ_i · length_j − b_ik) )`, with δ_i learned per judge.
   *Limit:* only differences between judges are identifiable; a bias that all judges share is
   indistinguishable from real quality.
3. **Router for new items (links to QUORUM / routing).** Train a small model that predicts each
   judge's per-item reliability a_ij from the text alone, using the reliabilities estimated by our
   EM as targets. New items could then be sent only to the judges likely to be reliable on them.
   *Difference from Jury-on-Demand:* they train on human labels; here the targets come from the
   label-free fit, so the whole pipeline stays label-free.

Suggested order: 2 first (one or two simple features such as length, easy to interpret), then 3 if
the routing direction is pursued. With about 400 items per dataset, keep any text model small
(a few features or a linear model); a neural model on embeddings would overfit.

### 14.2 Cross-dimension sharing (multidimensional IRT), for datasets with several dimensions

The core method fits each dimension on its own. On datasets where the same items are rated on
several dimensions, a correlated prior across dimensions (multidimensional IRT, as in AGORA) could be added back as an **optional** extension:
`θ_j = (θ_j1, …, θ_jD) ~ N(0, R)`, with R estimated in the EM loop and shrunk towards "unrelated"
(AGORA §4.2, Eq. 3, 5, 7). With one dimension it switches off automatically (R = 1), so the core
method stays dimension-free.

Checks it must pass before it counts as a gain:

- **Beat the plain "average of all dimensions" baseline**, per dimension. On Newsroom, the model with R
  raised Relevance from 0.590 to 0.637, but simply averaging the panel's scores over the four
  dimensions gave 0.638. A gain that matches this baseline is borrowing the halo, not better
  judging.
- **Check where the fitted R lands.** On Newsroom it came out at 0.87–0.95, close to the judge
  panel's own dimension correlation (0.87) rather than the humans' (0.75): it copies the judges'
  tendency to treat the dimensions as the same thing.
- **Report per dimension**, never only the average, and within-system as well.

Worth trying on a dataset where some dimensions are genuinely unrelated in human ratings
(e.g. fluency vs relevance), where R has information to add.

## 15. Sources

- IRT background: the graded response model (Samejima, 1969); rater models such as the
  many-facet Rasch model and the hierarchical rater model.
- AGORA (closest prior work, EM recipe and baseline): Ahn, *AGORA: Sample-Efficient Aggregation of LLM Judges with Heterogeneous Reliability*,
  arXiv 2611.05556v3 (§4.1 Eq. 1–2, §4.3 Eq. 4–7, §4.4 Eq. 8–10, App. A.1–A.3, App. F).
- Our Newsroom files: `logprob_judgement_{coh,flu,info,rel}.json` (5 judges, 420 items).
