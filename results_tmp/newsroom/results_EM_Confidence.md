# Results: confidence-dependent reliability in a label-free ordinal EM

**Dataset:** NEWSROOM — 420 summaries (60 articles × 7 systems), 4 dimensions, 5 judge models,
3 human annotators. Human scores are used only to evaluate; every fit is label-free.

**Proposal this tests:** `plots/new_analysis/proposed_approach_confidence_irt.md` (v2.4).

**Scripts (all durable, in `results_tmp/newsroom/`):**

| script | produces |
|---|---|
| `step0_premise_test.py` | §1 below |
| `fit_irt_gamma.py` | the EM; §2 check 1 and §3 |
| `sim_recover_gamma.py` | §2 checks 2A and 2B |
| `fig_confidence_by_rating.py` | `plots/new_analysis/confidence_by_rating_<judge>.png` |

**Order of work:** step 0 (no EM) → write the EM → validate it (γ = 0 reproduction, planted-γ
recovery, penalty sensitivity) → only then compare variant 2 against variant 5.

---

## Summary for review

### What the variants are

The numbering follows proposal §10. All are **label-free** — human scores are used only to score
the output, never to fit.

| | name | what it does |
|---|---|---|
| **variant 1** | mean of expected ratings | the simple baseline: average Σ k·p(k) over the 5 judges |
| **variant 2** | standard graded response model, **γ = 0** | IRT fitted by EM. Each judge gets a reliability α and grade thresholds b; each item a latent quality θ. Equivalent to AGORA with one dimension and no cross-dimension correlation. **Judge weights are fixed across items.** |
| **variants 3–4** | γ on raw / unsplit confidence | intermediate ablations — **not run** |
| **variant 5** | **GRACE** — **G**raded **R**esponse with **A**daptive **C**onfidence **E**stimation | the proposed contribution. Reliability varies *per item*: `a_ij = α_i · exp(γ_i · e_ij)`, where `e_ij` is how much more confident judge *i* is on item *j* than the other judges, ranked within the grade it gave. γ = 0 recovers variant 2 exactly. |
| **variant 6** | + shared panel confidence η·u_j | **not run** |

So variant 2 is the established method and **variant 5 is ours**; the comparison that matters is
variant 5 against variant 2.

### Results — Spearman with `mean_human`, per dimension

We compare GRACE against nine label-free aggregation rules on NEWSROOM (420 summaries, five
open-weight judges, four quality dimensions), fitting every method without human labels and
reporting the Spearman correlation between each aggregate and the mean of the three human ratings
per dimension; a linear weighting of the five judges fitted on the human labels is included as a
reference ceiling.

**Headline — averaged over the four dimensions.**

| aggregator | uses labels? | **ρ (avg)** | **vs simple mean** |
|---|---|---|---|
| mean of the panel ratings | no | 0.6376 | — |
| mean of expected ratings — the simple baseline | no | 0.6482 | +0.0106 |
| Ordinal Dawid–Skene — best classical latent-truth model | no | 0.6494 | +0.0118 |
| quantile scale fix, then mean | no | **0.6524** | **+0.0148** |
| AGORA, IRT EM, γ = 0 | no | 0.6522 | +0.0146 |
| **GRACE — Graded Response with Adaptive Confidence Estimation** | no | 0.6518 | +0.0142 |
| best linear weighting of the 5 judges | **yes** | 0.6594 | +0.0218 |

Reading the whole distribution instead of the emitted digit is worth +0.011; everything
after that — latent-truth models, scale normalisation, GRACE — buys a further +0.004 in
total, and GRACE neither gains nor loses against the γ = 0 model it extends (−0.0004).
Full breakdown below.

**Per dimension.**

| aggregator | uses labels? | Relevance | Informativeness | Fluency | Coherence | **average** |
|---|---|---|---|---|---|---|
| best single judge | no | 0.5845 | 0.6744 | 0.6611 | 0.6447 | 0.6412 |
| mean of ratings | no | 0.5814 | 0.6595 | 0.6602 | 0.6494 | 0.6376 |
| mean of expected ratings (**variant 1**) | no | 0.5899 | 0.6754 | 0.6646 | 0.6630 | 0.6482 |
| Dawid–Skene | no | 0.5792 | 0.6753 | 0.6728 | 0.6411 | 0.6421 |
| Ordinal Dawid–Skene | no | 0.5970 | 0.6710 | 0.6761 | 0.6535 | 0.6494 |
| MACE | no | 0.5644 | 0.6664 | 0.6767 | 0.6480 | 0.6389 |
| GLAD | no | 0.5032 | 0.6688 | 0.6653 | 0.6500 | 0.6218 |
| ISP | no | 0.5809 | 0.6649 | 0.6659 | 0.6496 | 0.6403 |
| OW-I | no | 0.5662 | 0.6730 | 0.6664 | 0.6498 | 0.6389 |
| quantile scale fix, then mean | no | 0.5967 | **0.6787** | 0.6664 | **0.6676** | **0.6524** |
| **variant 2 — IRT EM, γ = 0** | no | **0.5976** | 0.6696 | **0.6843** | 0.6573 | 0.6522 |
| **variant 5 — GRACE (ours)** | no | 0.5929 | 0.6742 | 0.6782 | 0.6620 | 0.6518 |
| best linear weighting of the 5 judges | **yes** | 0.5990 | 0.6984 | 0.6696 | 0.6706 | 0.6594 |

Bold = best label-free result in that column. The last row uses human labels and is a reference
ceiling, not a competitor.

### What to take from it

**1. γ — the proposed contribution — does not improve ranking.** Variant 5 vs variant 2 is
**−0.0004** on average (Relevance −0.0047, Informativeness +0.0046, Fluency −0.0061,
Coherence +0.0047). The one dimension with a bootstrap interval, Coherence, gives Δρ = +0.0047,
95% CI **[−0.0030, +0.0138]** — it spans zero.

**2. But γ is real and large.** On Coherence every judge's γ is positive with a bootstrap interval
excluding zero (Phi-4 0.518, Qwen3-8B 0.379, Llama-3.1-8B 0.254, gemma-2-9b 0.177, Mistral-7B
0.152), and the **held-out log-likelihood improves on all four dimensions** (+5.9, +15.3, +20.0,
+19.7). A judge's confidence genuinely predicts how well its rating tracks the panel's consensus.
That information simply does not make the consensus closer to the humans.

This is the clean finding: **confidence tells you when a judge agrees, not when the panel is
right.**

**3. No latent-truth model beats quantile-normalise-then-average on this dataset.** The EM
(0.6522) ties the scale fix (0.6524) and costs 30 parameters per dimension plus an EM loop to do
it. Ordinal DS 0.6494, DS 0.6421, MACE 0.6389, GLAD 0.6218 are all below it. This is now a
confirmed pattern on NEWSROOM, not a one-off.

**4. The per-dimension split is more interesting than the average.** The EM and the scale fix win
two dimensions each. Variant 2 on **Fluency reaches 0.6843, higher than the supervised ceiling of
0.6696** — the only place any method beats labelled weighting, and worth a look. Reporting only
the average hides this.

**5. Everything hangs on ~0.01 of headroom.** The gap between the simple baseline (0.6482) and the
labelled ceiling (0.6594) is 0.011, so all differences discussed here are inside a range that
420 items cannot resolve confidently. The likelihood evidence is well powered; the Spearman
evidence is not.

---

## 0. Setup facts the rest depends on

Measured, 4 dimensions pooled (1680 items per judge).

**Grade usage.** Three of five judges effectively use a 3- or 4-point scale:

| rating | Qwen3-8B | Phi-4 | Mistral-7B | Llama-3.1-8B | gemma-2-9b |
|---|---|---|---|---|---|
| 1 | 23.0% | 23.1% | 17.4% | 4.3% | 17.6% |
| 2 | 14.2% | 24.2% | 19.4% | 21.3% | 15.1% |
| 3 | 25.4% | 17.6% | 27.0% | 1.3% | 37.9% |
| 4 | **0.1%** | 32.3% | 3.0% | 11.9% | 18.2% |
| 5 | 37.4% | **2.9%** | 33.2% | **61.2%** | 11.1% |

**Median confidence by grade.** Extremity ("most confident at 1 and 5") is the majority case but
not the rule — it holds for Qwen3-8B, Mistral-7B and Llama-3.1-8B, not for Phi-4 or gemma-2-9b:

| judge | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Qwen3-8B | 1.00 | 0.74 | 0.88 | — (n=1) | 1.00 |
| Phi-4 | 1.00 | 0.79 | 0.63 | 0.80 | 0.71 |
| Mistral-7B | 0.98 | 0.64 | 0.56 | 0.48 | 0.88 |
| Llama-3.1-8B | 0.51 | 0.43 | 0.30 | 0.38 | 0.58 |
| gemma-2-9b | 0.95 | 0.67 | 0.66 | 0.62 | 0.66 |

What *is* universal is that confidence depends on the grade given, with a judge-specific shape.
That is why the control must be *within the grade*, not a per-judge rescaling.

**Tied confidence.** Share of each judge's items sitting within ε = 0.001 of their own
judge × grade cell maximum — these cannot be rank-ordered, so they carry no information for γ:

| judge | tied at a cell ceiling | where |
|---|---|---|
| Qwen3-8B | **36.9%** | grade 5 (63.2% of that cell), grade 1 (56.0%) |
| Phi-4 | **10.6%** | grade 1 (44.8%) |
| Mistral-7B | 5.9% | grade 1 (18.4%), grade 5 (7.7%) |
| gemma-2-9b | 0.9% | — |
| Llama-3.1-8B | 0.4% | — |

Tied mass, not spread, is the statistic that matters: Phi-4's grade 1 has a healthy IQR (0.064) yet
44.8% of it is one tied value. An IQR < 0.01 rule catches only Qwen3-8B (37.4%) and nothing else.

Per-grade IQR medians: gemma-2-9b 0.226, Mistral-7B 0.191, Phi-4 0.188, Llama-3.1-8B 0.184,
Qwen3-8B 0.023. **Llama-3.1-8B's confidence is not flat** — it is mid-panel. What Llama lacks is
*high* confidence, which is why a global p ≥ 0.9 cut selects almost none of its items.

---

## 1. Step 0 — the premise test (no EM)

**Question.** On the *same item*, is the judge that is more confident than the other judges the one
closer to the human score? This is **not** what earlier work measured, which compared items within
one judge.

**Protocol.** `e_ij = z_ij − mean_{i'≠i} z_i'j` with the tied-mass rule applied first; error
`|r_ij − h_j|` with both sides as percentiles; per-item **Kendall τ-b** across the 5 judges
(τ-b rather than Spearman, because the tie rule puts several judges at z = 0 and τ-b is defined
under exactly those ties); plus a pooled Spearman on item-centred errors over all 5 × N pairs;
95% CI from 300 bootstraps over the 60 articles. Negative = premise holds.

**Two error definitions are required.** `expected_rating` is itself confidence-dependent: an unsure
judge spreads its mass and is pulled toward the scale centre (measured: the least-confident judge
on an item sits 0.71–0.91 from the centre, the most-confident 1.16–1.69). Under a percentile error
that **helps** the unsure judge — a judge parked at the centre scores E|0.5 − U| = 0.250, an
informative-but-independent one scores E|U₁ − U₂| = 0.333 — so the confound pushes the test
*positive*. The second definition uses the judge's **top grade** as a percentile, which is coarser
but confidence-free.

**Result** — mean per-item τ-b, pooled Spearman in brackets, averaged over the four dimensions:

| confidence | error from `expected_rating` | error from top grade |
|---|---|---|
| raw | **+0.059** [+0.064] | −0.029 [−0.052] |
| within-grade, midrank ties | **+0.051** [+0.050] | −0.033 [−0.065] |
| within-grade, §8 rule (tied → 0) | **+0.026** [+0.023] | −0.021 [−0.053] |

No item was skipped for all-tied `e` in any dimension.

Per dimension, under within-grade midrank + top-grade error:

| dimension | τ-b [95% CI] | pooled ρ [95% CI] |
|---|---|---|
| **Coherence** | **−0.054** [−0.107, −0.028] | **−0.113** [−0.161, −0.070] |
| Relevance | −0.045 [−0.082, +0.008] | −0.052 [−0.089, −0.002] |
| Fluency | −0.028 [−0.069, +0.003] | −0.059 [−0.104, −0.017] |
| Informativeness | −0.005 [−0.057, +0.031] | −0.035 [−0.084, +0.016] |

**Reading.**

1. With the confounded error the premise *reverses*, and the effect shrinks as the confidence
   measure is cleaned up (+0.059 → +0.026) — the signature of an artefact. A direct check agrees:
   under `expected_rating` the most-confident judge on an item is farther from the human than the
   least-confident on all four dimensions (+0.019 to +0.034 in percentile error), and closer under
   the top-grade error. **This column must not be reported as evidence either way.**
2. With the clean error the premise holds but **weakly** — all six cells negative, strongest under
   within-grade midrank.
3. It is **carried by Coherence**, the only dimension excluding zero on both statistics.

**Verdict: weak go.** Expect γ > 0 mainly on Coherence, γ ≈ 0 on Informativeness. The headline
cannot be "confidence predicts reliability"; it has to be the narrower, dimension-dependent claim.

**Caveat.** The clean error has only 3–5 distinct values per judge, so it is low-resolution and the
test loses power. The gap between the two error columns is part bias, part resolution, and the two
cannot be separated without a confidence-free *continuous* judge score, which the files do not
contain.

---

## 2. The EM, and whether it can be trusted

**Model.** `P(Y_ij ≥ k | θ) = σ( a_ij · (θ_j − b_ik) )`, `a_ij = α_i · exp(γ_i · e_ij)`,
θ ~ N(0,1), EM on a 150-point grid over [−4.5, 4.5] (as in AGORA and proposal §6),
item score = posterior mean. Variant 2 is γ = 0 (the standard
graded response model); variant 5 is γ fitted with within-grade `e`, midrank ties.
Preprocessing per proposal §8: collapse grades used on < 1% of items, merge confidence cells with
< 10 items, then within-grade confidence.

**Performance note.** The first implementation used numerical gradients: **111 s per fit**, which
made the full job impossible (two runs died on timeouts and, being piped into `tail`, lost their
buffered output entirely). Replaced with a hand-written analytic gradient, plus computing only the
two sigmoids bracketing the observed category (`n × G × 2` instead of `n × G × K`):
**111 s → 7.0 s per fit.** Gradient verified against `scipy.optimize.approx_fprime`:
max |analytic − numeric| ≈ 5e-4 on objectives of order 10³.

### Check 1 — γ = 0 reproduction

Variant 2 on Coherence: **ρ = 0.6573**.

The reference is the earlier standard IRT fit (simplified AGORA, one dimension, no R), whose
Coherence value was **0.659**. The difference is **0.002**, so this is a **near-equality, not
merely a result in the right range** — the reimplementation reproduces the earlier fit.

(An earlier draft of this file compared against 0.652 and read the check as a band test. 0.652 is
that same standard IRT fit *averaged over the four dimensions*, not the scale-fix-then-mean, so the
per-dimension comparison above is the correct one and it is a stronger statement.)

Insensitive to the two settings that could have driven it:

| setting | ρ |
|---|---|
| 25 EM iterations | 0.6572 |
| 15 EM iterations | 0.6573 |
| grid 101 points | 0.6573 |
| grid 150 points | 0.6573 |

**Pass.**

### Check 2A — does the fitter invent γ when there is none?

20 panels simulated *from* the model using the real `e` matrix and real category counts, n = 420,
γ_true = 0 for all five judges:

| judge | true γ | mean fitted | sd | 2.5% | 97.5% | P(γ̂ > 0) |
|---|---|---|---|---|---|---|
| Qwen3-8B | 0.00 | −0.002 | 0.089 | −0.137 | +0.130 | 0.50 |
| Phi-4 | 0.00 | −0.005 | 0.054 | −0.077 | +0.114 | 0.45 |
| Mistral-7B | 0.00 | +0.011 | 0.079 | −0.127 | +0.140 | 0.70 |
| Llama-3.1-8B | 0.00 | +0.007 | 0.072 | −0.138 | +0.113 | 0.55 |
| gemma-2-9b | 0.00 | −0.001 | 0.058 | −0.098 | +0.103 | 0.50 |

`corr(θ̂, θ_true) = 0.822` (sd 0.017). Max bias 0.011, P(γ̂ > 0) ≈ 0.5 everywhere. **Pass** — no
systematic positive pull.

**How far this null spread may be trusted.** The simulation generates judges that are independent
given θ, which is the model's own assumption and is certainly false for five LLMs rating the same
text. Correlated judges carry less independent information per item, so the real sampling spread of
γ̂ can only be **wider** than the 0.05–0.09 seen here. Treat it as a **lower bound**, never as the
interval. The intervals that count are the paired bootstrap over articles on the real data (§3).

### Check 2B — can it recover a planted γ?

Same setup, γ planted per judge including a negative and an exact zero:

| judge | true γ | mean fitted | sd | 95% range | P(γ̂ > 0) |
|---|---|---|---|---|---|
| Qwen3-8B | **+0.80** | +0.814 | 0.108 | [+0.60, +0.98] | 1.00 |
| gemma-2-9b | **+0.60** | +0.612 | 0.096 | [+0.45, +0.81] | 1.00 |
| Phi-4 | **+0.40** | +0.418 | 0.069 | [+0.32, +0.52] | 1.00 |
| Mistral-7B | **0.00** | +0.010 | 0.072 | [−0.12, +0.13] | 0.55 |
| Llama-3.1-8B | **−0.40** | −0.377 | 0.051 | [−0.47, −0.32] | 0.00 |

Max bias **0.023**; correlation between planted and fitted γ = **1.000**;
`corr(θ̂, θ_true) = 0.859`. **Pass** — recovers magnitude, keeps a planted zero at zero, and
recovers the negative judge, so it is not simply pushing everything positive.

### Check 3 — does the γ penalty distort the estimate?

Refitting Coherence with the ridge on γ removed entirely:

| | γ per judge | ρ |
|---|---|---|
| penalty γ²/2 (default) | 0.379, 0.518, 0.152, 0.254, 0.177 | 0.6620 |
| penalty 0 | 0.382, 0.525, 0.153, 0.256, 0.180 | 0.6619 |

Max change **0.0074**. **Pass** — the penalty is doing essentially nothing at this sample size.

This is what the theory predicts, and the prediction is size-independent: near the optimum the
log-likelihood is approximately ½·I·(γ − γ̂)², so adding ½γ² moves the estimate to γ̂·I/(I+1) — a
constant *relative* shrinkage, the same at γ = 0.15 as at γ = 0.80, with a *smaller* absolute
effect at small γ. With a null spread of ~0.07, I ≈ 200 and the shrinkage factor is ~0.995.
(An earlier draft of this file argued the penalty might bite harder at the smaller observed γ than
at the magnitudes planted in check 2B. That was wrong — it confused the penalty's absolute value
with its shrinkage factor.)

**All three validation checks pass. The fitter can be trusted.**

---

## 3. Variant 2 vs variant 5 — main comparison

**Run complete** (grid 150, paired bootstrap). Raw output `fit_main.out`, parameters
`plots/new_analysis/fit_irt_gamma.json`.

### Headline

| dimension | mean of ratings | variant 2 (γ=0) | variant 5 (γ) | **Δρ** | within-sys v2 | within-sys v5 | **Δ held-out LL** |
|---|---|---|---|---|---|---|---|
| Relevance | 0.5814 | 0.5976 | 0.5929 | **−0.0047** | +0.2867 | +0.2882 | +5.93 |
| Informativeness | 0.6595 | 0.6696 | 0.6742 | **+0.0046** | +0.3830 | +0.3889 | +15.28 |
| Fluency | 0.6602 | 0.6843 | 0.6782 | **−0.0061** | +0.3959 | +0.3919 | +19.97 |
| Coherence | 0.6494 | 0.6573 | 0.6620 | **+0.0047** | +0.3310 | +0.3394 | +19.67 |
| **average** | 0.6376 | **0.6522** | 0.6518 | **−0.0004** | +0.3492 | +0.3521 | **+15.21** |

Paired bootstrap, Coherence, 50 resamples of articles with both variants refitted on each:

| quantity | estimate | 95% CI | P(Δ > 0) |
|---|---|---|---|
| Δρ | +0.0047 | [−0.0030, +0.0138] | 0.82 |
| Δ within-system ρ | +0.0084 | [−0.0090, +0.0243] | 0.78 |

Fitted γ on Coherence, with bootstrap intervals from the **real data**:

| judge | γ | 95% CI | α (v2) | α (v5) |
|---|---|---|---|---|
| Phi-4 | **0.518** | [+0.316, +0.851] | 6.02 | 6.39 |
| Qwen3-8B | **0.379** | [+0.277, +0.695] | 4.93 | 5.31 |
| Llama-3.1-8B | **0.254** | [+0.097, +0.508] | 2.09 | 2.28 |
| gemma-2-9b | **0.177** | [+0.008, +0.363] | 4.33 | 4.63 |
| Mistral-7B | **0.152** | [+0.084, +0.246] | 1.83 | 1.82 |

**All five intervals exclude zero.** Mistral-7B's 0.152 survives the real interval after all — its
CI is narrow ([+0.084, +0.246]) rather than wide, so the earlier worry that it would not stand out
was unfounded. γ is positive for every judge on every dimension (ranges: Qwen 0.058–0.379,
Phi-4 0.312–0.518, Mistral 0.085–0.211, Llama 0.092–0.254, gemma 0.163–0.302).

### What this means

**1. γ is real. It does not help Spearman.** This is the central result, and it is not the outcome
either the proposal (§11) or step 0 anticipated. §11 expected the informative case to be γ > 0 and
the clean negative to be γ ≈ 0. What actually happened is the third possibility neither considered:
γ is clearly non-zero, every bootstrap interval excludes zero, held-out log-likelihood improves on
**all four** dimensions (+5.9 to +20.0, average +15.2) — and the aggregate gets no closer to the
humans, average Δρ = **−0.0004**, with two dimensions improving and two getting worse.

**2. This is "agreement, not truth", measured.** A better held-out likelihood means the model
predicts *the judges' own ratings* better once reliability varies with confidence. That is a
genuine property of the panel. It does not transfer to the ranking against human scores. Confidence
tells you when a judge agrees with the panel, not when the panel is right.

**3. The IRT machinery itself does earn its keep; γ is the part that does not.** Variant 2 beats
the mean of ratings on every dimension (+0.0162, +0.0101, +0.0241, +0.0079; average **+0.0146**).
The whole gain comes from thresholds and per-judge reliability, nothing from per-item reliability.

**4. Coherence does not reach significance.** Its Δρ of +0.0047 has a CI of [−0.0030, +0.0138] and
P(Δ > 0) = 0.82. The within-system Δ has the **same sign** (+0.0084, P = 0.78), which is the
consistency check that mattered, but it too spans zero. So Coherence is suggestive, not established
— and with 50 resamples rather than 200 the interval is wider than it needs to be.

**5. Step 0 did not predict where γ would help.** It nominated Coherence (τ-b −0.054, CI excluding
zero) and ruled out Informativeness (−0.005, CI spanning zero). Coherence and Informativeness
ended up with **identical** Δρ (+0.0047 and +0.0046). Whatever step 0 measured, it does not
forecast the fit. The premise test should be reported as a diagnostic that failed to predict, not
as support.

**6. Check 1 also passes at the average.** Variant 2 averages **0.6522** against the earlier
standard IRT fit's 0.652 across four dimensions — a second, independent reproduction beyond the
per-dimension Coherence match (0.6573 vs 0.659).

### Honest summary for the thesis

Per-item reliability driven by a judge's own log-prob confidence is **estimable without labels,
statistically clear, and practically worthless for ranking quality on NEWSROOM**. The negative is
clean and well powered on the likelihood side; it is under-powered on the Spearman side, where the
room between the mean baseline (0.648) and the labelled ceiling (0.659) is only ~0.01 to begin
with.

## 4. Open items

- **Within-system Spearman** uses system identity inferred as `(sample_id − 1) % 7` — articles are
  `(sample_id − 1) // 7`, verified as 60 groups of 7, and position within article has a consistent
  summary-length profile (16.4 / 34.2 / 81.7 / 74.2 / 43.2 / 71.1 / 52.0 words). Still inferred,
  not taken from the NEWSROOM release (proposal §13 Q4).
- ~~**The γ penalty** should be chosen on held-out log-likelihood.~~ **Settled** — see §2.
- **Sample-size sweep** (N = 50/100/200/420) not run. AGORA's margin is +0.03 at 50 items and
  +0.007 at full N, so evaluating only at N = 420 tests this family where its margin is thinnest.
- **Leave-one-judge-out panels** not run. One fixed panel means a single fitted γ is one draw.
- **Step 0 controls not run:** within-system version of the pair-concordance test (the most
  important — system identity alone recovers 0.581 of the 0.648 item-level Spearman), and
  stratification by human rank band for positional leverage.
- **Bootstrap is 50 resamples on Coherence only.** 200 resamples on all four dimensions would
  narrow the Δρ interval; at the current width Coherence cannot be called either way.
- **Not committed to git:** `fit_irt_gamma.py`, `sim_recover_gamma.py` and most analysis scripts
  are untracked.
