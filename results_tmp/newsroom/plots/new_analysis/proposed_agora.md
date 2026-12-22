# Proposed extension to an AGORA-style ordinal IRT model

**Status: provisional.** Written 2026-12-21 from a single slide of the paper (the
"four ingredients" figure). The paper has not been read yet. Expect this to change
once it has — in particular the base model's exact parameterisation, and whether θ is
per-dimension or pooled.

## Base model (as understood from the slide)

Graded-response / multidimensional ordinal IRT, fitted by EM:

```
P(y_ijd = k) = F( α_i · (θ_jd − β_{i,k−1}) ) − F( α_i · (θ_jd − β_{i,k}) )
```

| | |
|---|---|
| **θ_jd** | latent quality of item *j* on dimension *d* |
| **α_i** | judge *i*'s discrimination (reliability) |
| **β_{i,k}** | judge *i*'s thresholds (leniency) |
| **R** | correlation between the dimensions' true qualities |

## The proposed change

Make discrimination **item-specific**, driven by the judge's own confidence:

```
α_ij = α_i · exp( γ_i · z_ij )
```

`z_ij` = judge *i*'s confidence on item *j* — `p(its own argmax)`, converted to a
percentile **within that judge**, then z-scored. `γ_i` is one extra parameter per
judge (5 in total).

- `γ_i > 0` — judge is sharper on items it is confident about
- `γ_i = 0` — recovers the standard model exactly, so it is **nested** and a
  likelihood-ratio test is clean
- `γ_i < 0` — anti-calibrated judge; the model still uses its confidence, inverted

## Why confidence enters through α and not elsewhere

This follows from our measurements, not from taste. Two results together:

1. **Location is biased.** Judges differ sharply in where they sit on the scale
   (ODS bias ranges to +2.0; judge means 2.71–3.81). A pure additive leniency
   correction cannot change Spearman at all.
2. **Shape carries ranking signal.** Confidence — a property of the distribution's
   shape, not its location — predicts ranking quality within a judge across items.

So shape should enter as a reliability term (α) and location should stay where it
already is (β). Feeding the full distribution in as soft evidence would drag the
location bias back in, which is exactly what the earlier exact-match artefact was
made of.

## Why it is a contribution

IRT was built for human raters, who emit a category and nothing else. An open-weight
LLM judge emits a full distribution over the grades, so **reliability can vary per
observation rather than only per rater**. No human-rater model can express that.
This is a structural extension, not a feature addition.

## Validation the fit must pass

γ should come out clearly positive for Qwen3-8B, Phi-4, Mistral-7B and Gemma-2-9B,
and near zero for Llama-3.1-8B. That pattern was already found by a completely
different route — pairwise concordance, confident pairs minus non-confident pairs,
95% CI over items:

| judge | difference | 95% CI |
|---|---|---|
| Qwen3-8B | +0.173 | [+0.138, +0.206] |
| Phi-4 | +0.090 | [+0.043, +0.132] |
| Mistral-7B | +0.129 | [+0.098, +0.156] |
| Gemma-2-9B | +0.075 | [+0.052, +0.109] |
| Llama-3.1-8B | −0.021 | [−0.070, +0.021] |

If the fitted γs disagree with this, the fit is wrong, not the data.
(Llama's null is expected: its confidence barely varies.)

## Risks

**R has less room here than in the paper.** Their slide shows Coh–Flu 0.12 and
Rel–Flu 0.10 — Fluency nearly independent, which is what makes R informative. Our
ground truth has no such block:

| humans (`mean_human`) | Rel. | Inf. | Flu. | Coh. |
|---|---|---|---|---|
| Rel. | 1.00 | 0.79 | 0.67 | 0.70 |
| Inf. | 0.79 | 1.00 | 0.71 | 0.79 |
| Flu. | 0.67 | 0.71 | 1.00 | 0.86 |
| Coh. | 0.70 | 0.79 | 0.86 | 1.00 |

Mean off-diagonal 0.753, nothing near zero. Pooling across dimensions that already
correlate 0.75 buys little.

**And R can fail in a way that looks like success.** The judge panel's off-diagonal
mean is 0.872 — higher than the humans on all six pairs (+0.10 to +0.17). A fitted R
that lands near 0.87 has reproduced the judges' dimension collapse, and will raise
the 4-dimension *average* by making the dimensions more alike. **Always report per
dimension, never only the average, and check where R lands relative to 0.75 vs 0.87.**
See `dimension_correlation.png` in this folder.

**α and β largely re-derive what is already capped.** α is a per-judge weight, and
the best possible linear weighting of the 5 judges is 0.659. β is a monotone
per-judge transform; our quantile scale fix already reaches 0.652 and Ordinal
Dawid-Skene 0.649. γ is the genuinely new ingredient with direct evidence behind it.

**The family has not paid here.** Every latent-truth model tried lands at or below
the plain mean (ODS 0.649, MACE 0.639, GLAD 0.622, OW-I 0.639, vs plain mean 0.648),
and the best linear combination of their outputs is 0.652 — *below* the 0.659
available from the raw judges. They lose information. This model has γ and R, which
those lack, so it is not the same bet — but it is the same family.

**One point in favour.** θ is latent and estimated from the judges, never from
`mean_human`. A noisy gold therefore limits *evaluation*, not fitting — unlike every
supervised rule tried so far. Given that within-system the three human raters agree
at −0.06, that distinction matters.

## Open questions for when the paper arrives

1. Is θ per-dimension with R linking them, or pooled into one latent quality? Those
   are different models with different risks.
2. How is R estimated, and is it regularised toward independence?
3. Do they report per-dimension results or only an average?
4. What is their n, and are their items clustered the way ours are
   (60 articles × 7 systems)?

## Related files

- `dimension_correlation.png` (this folder) — the R evidence
- `confidence_vs_pair_concordance.png` + `.md` (this folder) — the γ evidence and
  its caveats
- `../../TODO_next_steps.pdf` — full open-work list
- `../../HANDOFF.md` — index of all measured results
