"""
Fix the rating, then look at the confidence distribution.

For each judge, and each grade 1-5, the distribution of that judge's confidence
(p(argmax) = max of its 5 probabilities) over the items it gave that grade.

Panel height is proportional to how many items got that rating (with a small
floor so a near-empty rating is still visible), so a rare grade does not look
as common as a frequent one. Each panel keeps its own y-scale, so the SHAPE of
the distribution stays readable at every panel height.

4 dimensions pooled -> 1680 items per judge.
One file per judge: plots/new_analysis/confidence_by_rating_<judge>.png
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

JUDGES = {
    "Qwen/Qwen3-8B": "Qwen3-8B",
    "microsoft/Phi-4": "Phi-4",
    "mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B",
    "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "google/gemma-2-9b-it": "gemma-2-9b",
}
DIMS = ["rel", "info", "flu", "coh"]
BLUE = "#4472b0"
FLOOR = 0.07          # a rating gets at least this share of the panel height

recs = {c: json.load(open(f"logprob_judgement_{c}.json", encoding="utf-8"))["records"]
        for c in DIMS}

for judge, name in JUDGES.items():
    rat, conf = [], []
    for c in DIMS:
        for x in recs[c]:
            mo = x["model_outputs"][judge]
            rat.append(mo["rating"])
            conf.append(max(mo["p_rating"].values()))
    rat, conf = np.array(rat), np.array(conf)
    N = len(rat)

    counts = np.array([(rat == g).sum() for g in range(1, 6)])
    ratios = np.maximum(counts / N, FLOOR)

    fig, axes = plt.subplots(5, 1, figsize=(10.5, 9.4), sharex=True,
                             gridspec_kw={"height_ratios": ratios})
    bins = np.linspace(0.2, 1.0, 49)
    print(f"\n{name}  (n = {N})")

    for g, ax in zip(range(1, 6), axes):
        v = conf[rat == g]
        pct = 100 * len(v) / N
        if len(v):
            ax.hist(v, bins=bins, color=BLUE, alpha=0.85, zorder=3)
            m = np.median(v)
            ax.axvline(m, color="#b3453f", lw=2.0, zorder=4)
            right = m < 0.82
            ax.text(m + (0.008 if right else -0.008), 0.86,
                    f"median {m:.2f}", fontsize=10.5, color="#b3453f", weight="bold",
                    ha="left" if right else "right", va="top",
                    transform=ax.get_xaxis_transform())
        else:
            ax.text(0.5, 0.5, "never gives this grade", ha="center", va="center",
                    transform=ax.transAxes, fontsize=11, color="#b0b5c0", style="italic")
        # row label in the left margin, so it stays readable however short the panel is
        ax.text(-0.018, 0.5, f"rating {g}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=13.5, weight="bold", color="#1d2026")
        ax.text(-0.018, 0.5, f"n = {len(v)}   ({pct:.1f}%)", transform=ax.transAxes,
                ha="right", va="top", fontsize=10.5, color="#878ea0")
        ax.set_yticks([])
        ax.grid(axis="x", color="#eef1f6", lw=1, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        med = f"{np.median(v):.3f}" if len(v) else "  -  "
        print(f"  rating {g}: n={len(v):5d}  ({pct:5.1f}%)  median={med}")

    axes[-1].set_xlabel("confidence  =  p(argmax), the probability on the grade it picked",
                        fontsize=12.5)
    axes[-1].set_xlim(0.2, 1.0)
    fig.suptitle(f"{name}: fix the rating, then look at the confidence",
                 fontsize=15, weight="bold", y=0.975)
    fig.text(0.5, 0.942, "NEWSROOM, 4 dimensions pooled (1680 items per judge)",
             ha="center", fontsize=10.5, color="#5a6072")
    fig.text(0.5, 0.921, "panel height is proportional to how often the judge gives "
             "that rating · each panel has its own count scale",
             ha="center", fontsize=10.5, color="#878ea0")
    fig.subplots_adjust(left=0.175, right=0.975, top=0.902, bottom=0.085, hspace=0.30)
    out = f"plots/new_analysis/confidence_by_rating_{name}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("  wrote", out)
