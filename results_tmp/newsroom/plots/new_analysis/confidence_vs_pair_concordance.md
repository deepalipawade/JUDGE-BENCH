# confidence_vs_pair_concordance.png — method and caveats

Companion to `confidence_vs_pair_concordance.png` and `confidence_vs_rank_error.png`.
Written 2026-12-21.

## The problem this solves

Earlier we measured whether judge confidence predicts correctness, where
**correct meant the judge's rating exactly equals `round(mean_human)`**
(`plots/<dimension>/new_analysis/confidence_vs_rounded_mean.png`). The answer was
that confidence is *anti*-calibrated: four of five judges were confident more often
when wrong than when right, and keeping only confident calls made four of five less
accurate.

That measurement is correct but it answers the wrong question. **Our objective is
Spearman, and Spearman ignores absolute values entirely.** A judge that is
systematically +1 on every item scores 0% "correct" under exact-match and can still
rank the 420 summaries perfectly. Exact-match punishes location bias; Spearman does
not. So an anti-calibration result on exact-match does not transfer to ranking, and
the judges with the worst ratios were the ones with the strongest scale habits —
exactly what a location artefact would look like.

Two changes were needed.

## Change 1 — "correct" is redefined

Spearman is a property of a *set* of items, not of a single item, so "was this item
Spearman-correct" has no direct meaning. Two exact ways around it:

**Approach 1 — rank error per item** (`confidence_vs_rank_error.png`).
Spearman decomposes exactly:

```
rho = 1 − 6·Σ dᵢ² / (n(n²−1))        dᵢ = rank_judge(i) − rank_human(i)
```

so `dᵢ²` *is* item i's own contribution to Spearman. "Correct" = small `|dᵢ|`.
Intuitive and directly comparable to the old figure.

*Weakness:* `mean_human` has only **12–13 distinct values** across 420 items (it is
the mean of three integers), so roughly 32 items share each human rank and `dᵢ` is
driven by which coarse band an item falls in rather than by fine ordering.

**Approach 2 — pairwise concordance** (this figure). "Correct" moves from the item
to the **pair**: for summaries a and b, did the judge order them the way the humans
did? This is what a rank correlation is actually built from — Kendall's tau is
literally (concordant − discordant) / total.

*Why this is the primary test:* ties are handled properly. Using **tau-b**, pairs
tied on the human side (or the judge side) are excluded rather than guessed at, so
the 13-distinct-values problem drops out cleanly instead of adding noise.

## Change 2 — "confident" is redefined per judge

The old threshold was a global `p ≥ 0.9`. That compares judges living on different
confidence scales: it catches **60–67% of Qwen's items and 0.2–0.5% of Llama's**.
The same word meant two different things, and Llama's apparent ratio of 2.21 rested
on about two cases out of 1680.

Here, confidence is `p(the judge's own argmax)` converted to a **per-judge
percentile**, and "confident" means **that judge's own top 25% of items**. Group
sizes are then equal by construction and the five judges are comparable for the
first time.

Pair confidence = **min** of the two items' confidence — which asks the right
question: was the judge confident about *both* things it was comparing.

## What was computed

For each judge and each of the four dimensions:

1. `p(argmax)` per item → percentile within that judge × dimension → top 25% = confident.
2. All 420 × 419 / 2 = 87,990 unordered pairs; drop pairs tied on either side (tau-b).
3. Concordance rate for three pair sets: **both items confident**, **all pairs**
   (baseline), **neither item confident**.
4. Headline statistic = both-confident minus neither-confident, averaged over the
   four dimensions.
5. 95% CI from 300 bootstrap resamples **over the 420 items**, recomputing the
   percentile threshold inside each resample.

## Result

| judge | both confident | all pairs | neither | difference | 95% CI |
|---|---|---|---|---|---|
| Qwen3-8B | 0.869 | 0.750 | 0.696 | **+0.173** | [+0.138, +0.206] |
| Phi-4 | 0.768 | 0.758 | 0.678 | **+0.090** | [+0.043, +0.132] |
| Mistral-7B | 0.767 | 0.704 | 0.638 | **+0.129** | [+0.098, +0.156] |
| Llama-3.1-8B | 0.662 | 0.709 | 0.683 | −0.021 | [−0.070, +0.021] |
| Gemma-2-9B | 0.768 | 0.737 | 0.693 | **+0.075** | [+0.052, +0.109] |

Approach 1 agrees, independently — mean |rank error| for confident items ÷ the rest:
Qwen 0.92, Phi-4 0.69, Mistral 0.89, Gemma 0.86, Llama 1.10.

**Confidence is informative about ranking, in the right direction, for four of five
judges, with bootstrap CIs excluding zero.** This reverses the exact-match
conclusion. The anti-calibration result was an artefact of a correctness definition
that punishes location bias.

Llama-3.1-8B is the exception under **both** approaches — the only judge with no
effect. It is also the judge whose confidence barely varies (it clears a global
p ≥ 0.9 on 0.2–0.5% of items) and which has the largest leniency bias (ODS +2.0).
Its percentile split is therefore slicing near-identical values, so a null result
there is expected and is not evidence against the finding.

## Caveats

1. **Pairs are not independent observations.** 88k pairs come from 420 items. All
   resampling is over items; bootstrapping over pairs would give absurdly narrow
   intervals. The CIs above already respect this.
2. **Positional leverage is not controlled.** Items near the ends of the human
   ranking cannot have large `d` in both directions, and confident items may sit
   preferentially at the scale ends. Some of the effect may be positional rather
   than informational. The planned control is to stratify by human rank band and
   recheck within strata. **This has not been done.**
3. **The 7-summarisation-system structure is ignored here.** The 420 summaries are
   60 articles × 7 systems, and system identity alone recovers 0.581 of the 0.648
   item-level Spearman. Confident pairs may be disproportionately
   *across*-system pairs, which are easy. **A within-system version of this test has
   not been run and is the most important missing control.**
4. The four dimensions share the same 420 items, so averaging over them does not
   give four independent replications.
5. Confidence here is `p(argmax)` only. Other distribution shape signals (entropy,
   bimodality) were not used.

## What this changes

- The "confidence is anti-calibrated" entry in `TODO_next_steps.pdf` is **settled on
  exact-match only** and must not be cited as a general claim.
- The two confidence ideas dropped from the priority queue — agreement-weighted
  confidence, and confidence × rating interaction — were dropped on the premise that
  confidence carries no reliability signal. On the ranking metric that premise
  fails, so they are back in scope.
- Weighting by confidence is still not automatically a win: the entropy-weighted
  mean (0.645 vs 0.648) and the product rule at T=1 (0.6443) both lost. Those
  weight *across judges within an item*. This result is about *within a judge across
  items*. The natural next rule to test is per-item, per-judge weighting using the
  judge's own confidence percentile, which is not the same thing as either.

## Reproduce

Scripts live in the session scratchpad and are **not durable**:
`conf_spearman.py` (numbers), `fig_conf_spearman.py` (both figures).
Move them into the repo if this is going into the thesis.
