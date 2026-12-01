"""Figure 2 of the report: accuracy versus computational cost, two panels.

Why this script exists
----------------------
The two-panel Figure 2 in the report was not produced by 08_analyze.py (which
emits single-panel plots) and its generator was not kept with the project, so
the figure could not be regenerated when the cost accounting changed. This
reproduces it from the per-question result files, so it can never go stale
again.

What changed since the submitted PDF
------------------------------------
In the submitted figure the oracle was charged ZERO encoder GFLOPs while every
relevance-based selector paid for encoding all N candidate frames. That was an
accounting bug: the oracle's candidate pool contains top-K, MMR and our
selector, so it reads the same CLIP features and must pay the same 1,549
GFLOPs. Fixing it moves the oracle markers right on the right-hand panel only.
Uniform and random still pay nothing, because they never touch the encoder.

    python scripts/10_figure2.py --results <dir with test/*.jsonl> --out Figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from afs.selectors import uses_encoder  # noqa: E402
from afs.utils import load_config, read_jsonl  # noqa: E402

# Order and styling follow the report's legend.
STYLE = [
    ("uniform", "Uniform", dict(color="0.35", marker="s", ls="-")),
    ("random", "Random", dict(color="0.6", marker="x", ls="--")),
    ("topk", "Top-K", dict(color="tab:orange", marker="v", ls="-")),
    ("mmr", "MMR", dict(color="tab:green", marker="^", ls="-")),
    ("ours", "Ours (fixed K)", dict(color="tab:blue", marker="o", ls="-", lw=2.4)),
    ("ours_adaptive", "Ours adaptive (gain)", dict(color="tab:red", marker="P", ls="-")),
    ("ours_adaptive_entropy", "Ours adaptive (entropy)",
     dict(color="tab:purple", marker="P", ls="-")),
]
ORACLES = [
    ("oracle", "Oracle (best of 8)", dict(color="k", marker="*", ms=14, ls="none")),
    ("oracle_random", "Oracle-random (8 random)",
     dict(color="k", marker="*", ms=12, ls="none", mfc="none")),
]


def load(results_dir: Path, split: str, enc_gflops_per_frame: float) -> pd.DataFrame:
    rows = []
    for f in sorted((results_dir / split).glob("*_K*.jsonl")):
        rows += read_jsonl(f)
    if not rows:
        raise SystemExit(f"no result files under {results_dir / split}")
    df = pd.DataFrame(rows)
    # Derive the encoder charge rather than trusting the stored value: older
    # runs charged it to every selector, including uniform and random, which
    # never read CLIP features.
    df["gflops_enc"] = np.where(df.selector.map(uses_encoder),
                                df.N * enc_gflops_per_frame, 0.0)
    df["gflops_total"] = df.gflops_reader + df.gflops_enc
    return df


def summarise(df: pd.DataFrame, rng) -> pd.DataFrame:
    out = []
    for (sel, K), t in df.groupby(["selector", "K"]):
        acc = t.correct.mean()
        boot = rng.choice(t.correct.values.astype(float), (2000, len(t))).mean(1)
        out.append(dict(selector=sel, K=K, acc=100 * acc,
                        lo=100 * np.percentile(boot, 2.5),
                        hi=100 * np.percentile(boot, 97.5),
                        reader=t.gflops_reader.mean(),
                        total=t.gflops_total.mean()))
    return pd.DataFrame(out)


def panel(ax, S, xcol, title):
    for sel, label, kw in STYLE:
        t = S[S.selector == sel].sort_values(xcol)
        if t.empty:
            continue
        ax.errorbar(t[xcol], t.acc, yerr=[t.acc - t.lo, t.hi - t.acc],
                    capsize=2, label=label, markersize=5, **kw)
    for sel, label, kw in ORACLES:
        t = S[S.selector == sel]
        if t.empty:
            continue
        ax.errorbar(t[xcol], t.acc, yerr=[t.acc - t.lo, t.hi - t.acc],
                    capsize=3, label=label, **kw)
    ax.set_xscale("log", base=2)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("GFLOPs per question (log scale)")
    ax.grid(alpha=0.3, lw=0.6)
    ticks = [1000, 2000, 4000, 8000]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["1k", "2k", "4k", "8k"])
    ax.minorticks_off()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="../Results",
                   help="directory containing <split>/*.jsonl")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="../Figures")
    p.add_argument("--name", default="pareto_figure2.png")
    p.add_argument("--config", default="configs/fast.yaml",
                   help="only used for encoder.gflops_per_frame")
    args = p.parse_args()

    enc_gf = load_config(args.config)["encoder"]["gflops_per_frame"]
    df = load(Path(args.results), args.split, enc_gf)
    S = summarise(df, np.random.default_rng(0))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
    panel(axes[0], S, "reader", "Reader GFLOPs only")
    panel(axes[1], S, "total", "Reader + CLIP encoder (where needed)")
    axes[0].set_ylabel("Test accuracy (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.13, 1, 1))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / args.name
    fig.savefig(dest, dpi=200, bbox_inches="tight")
    # The report includes this as a vector PDF (figures/pareto.pdf), so emit
    # both: PNG to look at, PDF to drop into LaTeX.
    pdf = dest.with_suffix(".pdf")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {dest}")
    print(f"wrote {pdf}   <- rename to figures/pareto.pdf in the LaTeX project")

    o = S[S.selector.isin(["oracle", "oracle_random"])]
    if not o.empty:
        print("\noracle cost (right panel) - now charged the encoder like every "
              "relevance-based selector:")
        print(o[["selector", "K", "reader", "total"]].to_string(index=False))


if __name__ == "__main__":
    main()
