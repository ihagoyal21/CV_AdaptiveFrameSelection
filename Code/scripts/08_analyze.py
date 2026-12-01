"""Turn result files into the report artefacts: Pareto curves, oracle headroom, per-category
table, ablation table, paired significance, 'how many frames are really needed'."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from afs.selectors import uses_encoder
from afs.utils import Paths, load_config, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--subset", required=True)
ap.add_argument("--split", default="test")
args = ap.parse_args()
cfg = load_config(args.config)
P = Paths(cfg, args.subset)
src, rep = P.split_dir(args.split), P.results / "report"
rep.mkdir(parents=True, exist_ok=True)

rows = []
for f in sorted(src.glob("*_K*.jsonl")):
    rows += read_jsonl(f)
df = pd.DataFrame(rows)
assert len(df), f"no result files in {src}"
df["latency_s"] = df.reader_latency_s + df.select_ms / 1000.0
# Recompute the encoder charge from one rule rather than trusting the stored
# value: older result files charged it to EVERY selector, including uniform and
# random, which never read CLIP features. Deriving it here keeps old and new
# runs consistent in the same table.
_enc_gf = cfg["encoder"]["gflops_per_frame"]
df["gflops_enc"] = np.where(df.selector.map(uses_encoder), df.N * _enc_gf, 0.0)
df["gflops_total"] = df.gflops_reader + df.gflops_enc
rng = np.random.default_rng(0)


def md(t: pd.DataFrame, floatfmt="{:.3f}") -> str:
    t = t.reset_index()
    head = "| " + " | ".join(map(str, t.columns)) + " |\n|" + "---|" * len(t.columns) + "\n"
    body = "".join("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |\n"
                   for r in t.itertuples(index=False))
    return head + body


def boot_ci(x, n=1000):
    x = np.asarray(x, float)
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


# ------------------------------------------------------------ main summary
g = df.groupby(["selector", "K"])
S = g.agg(n=("correct", "size"), acc=("correct", "mean"), mean_K=("K_used", "mean"),
          gflops=("gflops_reader", "mean"), gflops_total=("gflops_total", "mean"),
          latency_s=("latency_s", "mean"), select_ms=("select_ms", "mean")).reset_index()
ci = [boot_ci(df[(df.selector == s) & (df.K == k)].correct) for s, k in zip(S.selector, S.K)]
S["ci_lo"], S["ci_hi"] = zip(*ci)
S.to_csv(rep / "summary.csv", index=False)
(rep / "summary.md").write_text(md(S.set_index(["selector", "K"])))
print(S.round(3).to_string(index=False))

STYLE = {"oracle": dict(color="k", ls="--", marker="*", ms=10),
         "oracle_random": dict(color="k", ls=":", marker="*", ms=8, alpha=0.55),
         "uniform": dict(color="tab:gray", marker="o"),
         "random": dict(color="tab:brown", marker="x"), "stride": dict(color="tab:olive", marker="s"),
         "topk": dict(color="tab:orange", marker="v"), "mmr": dict(color="tab:green", marker="^"),
         "ours": dict(color="tab:blue", marker="D", lw=2.5), "ours_adaptive": dict(color="tab:red", marker="P", lw=2.5),
         "ours_adaptive_entropy": dict(color="tab:pink", marker="P"), "distilled": dict(color="tab:purple", marker="h")}


def curve_plot(xcol, xlabel, fname, logx=False, only=None):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for s, t in S.groupby("selector"):
        if only and s not in only:
            continue
        if s.startswith("ours_") and s not in STYLE:      # ablations live in their own table
            continue
        t = t.sort_values(xcol)
        ax.errorbar(t[xcol], t.acc, yerr=[t.acc - t.ci_lo, t.ci_hi - t.acc], capsize=2,
                    label=s, **STYLE.get(s, dict(marker=".")))
    # Headroom, split into the part that is an artifact and the part that is not.
    #
    # `oracle` takes the best of T candidate subsets BY CORRECT-ANSWER MARGIN, so
    # it maximises exactly the quantity that decides correctness. Taking a max
    # over T noisy reader evaluations raises accuracy even when every candidate
    # is equally good, which is why `oracle_random` (best of T RANDOM subsets)
    # exists. Anything the random control also reaches is not evidence that
    # better frames were found, so only oracle - control may be called headroom.
    sel = set(S.selector.values)
    if {"oracle", "uniform"} <= sel and xcol == "K":
        acc = lambda s: S[S.selector == s].set_index("K").acc
        o, u = acc("oracle"), acc("uniform")
        if "oracle_random" in sel:
            c = acc("oracle_random")
            common = sorted(set(o.index) & set(u.index) & set(c.index))
            if len(common) >= 2:
                ax.fill_between(common, u[common], c[common], color="tab:red", alpha=0.10,
                                label="best-of-T artifact (random control)")
                ax.fill_between(common, c[common], o[common], where=o[common] >= c[common],
                                color="k", alpha=0.14, label="control-adjusted headroom")
            elif len(common) == 1:
                # The oracle is usually run at a single budget, and fill_between
                # over one x draws a zero-width (invisible) band. Show the same
                # decomposition as a stacked bar at that budget instead, so the
                # caption's claim is actually visible.
                k = common[0]
                ax.vlines(k, u[k], c[k], color="tab:red", lw=9, alpha=0.30,
                          label="best-of-T artifact (random control)")
                if o[k] >= c[k]:
                    ax.vlines(k, c[k], o[k], color="k", lw=9, alpha=0.30,
                              label="control-adjusted headroom")
                else:
                    ax.annotate("oracle below its\nrandom control",
                                xy=(k, o[k]), xytext=(0, -26),
                                textcoords="offset points", ha="center",
                                fontsize=7, color="k")
        else:
            common = sorted(set(o.index) & set(u.index))
            ax.fill_between(common, u[common], o[common], color="k", alpha=0.07,
                            label="headroom (UNCONTROLLED - run 04 --control)")
    if logx or xcol == "K":
        ax.set_xscale("log", base=2)
    ax.set_xlabel(xlabel); ax.set_ylabel("accuracy"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(rep / fname, dpi=200); plt.close(fig)


curve_plot("K", "frames given to the reader (K; target mean K for adaptive)", "acc_vs_K.png")
curve_plot("gflops", "reader GFLOPs / question", "pareto_gflops.png", logx=True)
curve_plot("gflops_total", "reader + encoder GFLOPs / question (no caching amortisation)", "pareto_gflops_total.png", logx=True)
curve_plot("latency_s", "wall-clock latency / question (reader + selection), s", "pareto_latency.png", logx=True)

# --------------------------------------------------------- per-category table
ck = cfg["eval"]["cat_k"]
t = df[df.K == ck]
if not len(t) and len(df):
    # Don't silently emit nothing when cat_k names a budget this run never used
    # (e.g. ablations were swept at K=4 while the config still said 8) - the
    # per-category table would just be missing from the report.
    ck = df.K.value_counts().idxmax()
    print(f"[warn] eval.cat_k={cfg['eval']['cat_k']} has no rows; using K={ck} instead")
    t = df[df.K == ck]
if len(t):
    cat = t.pivot_table(index="selector", columns="qtype", values="correct", aggfunc="mean")
    cat["ALL"] = t.groupby("selector").correct.mean()
    cat.to_csv(rep / f"per_category_K{ck}.csv")
    (rep / f"per_category_K{ck}.md").write_text(md(cat))
    print(f"\nPer-category accuracy @K={ck}\n", cat.round(3).to_string())

# --------------------------------------------------------------- ablations
abl = S[S.selector.isin(["uniform", "topk", "mmr", "ours", "ours_no_div", "ours_no_time", "ours_no_rel", "ours_unweighted"])]
if len(abl):
    A = abl.pivot(index="selector", columns="K", values="acc")
    A.to_csv(rep / "ablation.csv"); (rep / "ablation.md").write_text(md(A))
    print("\nAblation (accuracy)\n", A.round(3).to_string())

# ---------------------------------- paired significance: ours - uniform (per K)
sig = []
for K in sorted(df.K.unique(), key=float):
    a = df[(df.selector == "ours") & (df.K == K)].set_index("qid").correct
    b = df[(df.selector == "uniform") & (df.K == K)].set_index("qid").correct
    common = a.index.intersection(b.index)
    if len(common) < 10:
        continue
    d = (a[common] - b[common]).values.astype(float)
    bs = rng.choice(d, (2000, len(d))).mean(1)
    sig.append(dict(K=K, delta=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                    ours_only_right=int((d > 0).sum()), uniform_only_right=int((d < 0).sum())))
if sig:
    sg = pd.DataFrame(sig).set_index("K")
    sg.to_csv(rep / "paired_ours_vs_uniform.csv")
    print("\nPaired ours - uniform\n", sg.round(3).to_string())

# -------------------------------------- oracle headroom, against its control
# The single number most likely to be over-claimed in the report. `oracle` is
# best-of-T scored by correct-answer margin, i.e. a maximum over T noisy reader
# evaluations of the very quantity that decides correctness. `oracle_random`
# runs the identical procedure over RANDOM subsets, so it measures how much of
# the gain is the maximum itself rather than better frames. Report
# oracle - control, not oracle - uniform.
def paired(a, b):
    """mean of a-b over shared qids, with a bootstrap CI."""
    common = a.index.intersection(b.index)
    if len(common) < 10:
        return None
    d = (a[common] - b[common]).values.astype(float)
    bs = rng.choice(d, (4000, len(d))).mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(common)


if "oracle" in set(df.selector):
    byq = lambda s, K: df[(df.selector == s) & (df.K == K)].set_index("qid").correct
    hr = []
    for K in sorted(df[df.selector == "oracle"].K.unique(), key=float):
        o, u = byq("oracle", K), byq("uniform", K)
        c = byq("oracle_random", K)
        row = dict(K=K, uniform=float(u.mean()) if len(u) else np.nan,
                   oracle=float(o.mean()), control=float(c.mean()) if len(c) else np.nan)
        for nm, (x, y) in {"oracle_minus_uniform": (o, u),
                           "control_minus_uniform": (c, u),
                           "oracle_minus_control": (o, c)}.items():
            r = paired(x, y) if len(x) and len(y) else None
            row[nm], row[nm + "_lo"], row[nm + "_hi"] = (r[0], r[1], r[2]) if r else (np.nan,) * 3
        hr.append(row)
    H = pd.DataFrame(hr).set_index("K")
    H.to_csv(rep / "oracle_headroom.csv")
    (rep / "oracle_headroom.md").write_text(md(H))
    print("\nOracle headroom vs its best-of-T control\n", H.round(3).to_string())
    for K, r in H.iterrows():
        if not np.isnan(r.oracle_minus_control):
            honest = "NOT distinguishable from the control" if r.oracle_minus_control_lo <= 0 \
                     else f"{r.oracle_minus_control:+.3f} above the control"
            print(f"  K={K}: raw gap over uniform {r.oracle_minus_uniform:+.3f}, but the random "
                  f"control already gets {r.control_minus_uniform:+.3f} -> oracle is {honest}.")

# ---------------- "when does adaptive selection matter?": frames really needed
#
# CAREFUL - two different quantities live here, and only one of them is a fair
# headline:
#
#   acc@K      accuracy using exactly K uniform frames. Honest.
#   solved<=K  fraction correct at ANY K' <= K. This is a MAXIMUM over several
#              noisy reader evaluations, so it is inflated even when extra
#              frames add nothing: accuracy is not monotone in K, and on 5-way
#              multiple choice a question can be right at K=1 and wrong at K=8
#              purely by luck.
#
# So we plot both, and add a CONTROL: the same solved<=K curve for `random`.
# Whatever inflation the control shows is not attributable to frame choice at
# all, and the honest "extra frames helped" signal is the gap above it.
u = df[df.selector == "uniform"]
if u.K.nunique() > 1:
    Ks = sorted(u.K.unique(), key=float)

    def solved_curve(sel):
        """fraction correct at any K' <= K, per K (None if that selector is missing)."""
        t = df[df.selector == sel]
        if t.K.nunique() < len(Ks):
            return None
        p = t.pivot_table(index="qid", columns="K", values="correct")[Ks]
        return p, [float(p[Ks[:i + 1]].max(axis=1).mean()) for i in range(len(Ks))]

    piv = u.pivot_table(index="qid", columns="K", values="correct")[Ks]
    acc_at_k = [float(piv[k].mean()) for k in Ks]
    _, solved = solved_curve("uniform")
    ctl = solved_curve("random")
    qt = u.drop_duplicates("qid").set_index("qid").qtype
    need = piv.apply(lambda r: next((float(k) for k in Ks if r[k] == 1), np.inf), axis=1)

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    x = [float(k) for k in Ks]
    ax.plot(x, acc_at_k, marker="o", lw=3, color="tab:blue", label="uniform: accuracy at exactly K")
    ax.plot(x, solved, marker="s", lw=2, ls="--", color="tab:blue",
            label="uniform: solved at any K' <= K (best-of-K)")
    if ctl is not None:
        ax.plot(x, ctl[1], marker="^", lw=2, ls=":", color="tab:brown",
                label="CONTROL - random: solved at any K' <= K")
        ax.fill_between(x, ctl[1], solved, where=[s >= c for s, c in zip(solved, ctl[1])],
                        color="tab:blue", alpha=0.08, label="gap above the control")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("K (uniform frames)")
    ax.set_ylabel("fraction of questions correct")
    ax.set_title("How many frames does a question really need?\n"
                 "(best-of-K is inflated; compare against the random control)", fontsize=10)
    ax.grid(alpha=.3); ax.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(rep / "frames_needed.png", dpi=200); plt.close(fig)

    tab = {"uniform_acc_at_K": acc_at_k, "uniform_solved_upto_K": solved}
    if ctl is not None:
        tab["random_solved_upto_K"] = ctl[1]
        tab["inflation_vs_control"] = [s - c for s, c in zip(solved, ctl[1])]
    tab["best_of_K_inflation"] = [s - a for s, a in zip(solved, acc_at_k)]
    for c in sorted(qt.unique()):                      # per-category, honest metric only
        ids = qt.index[qt == c]
        if len(ids) >= 5:
            tab[f"acc_at_K[{c}]"] = [float(piv.loc[piv.index.intersection(ids), k].mean()) for k in Ks]
    ft = pd.DataFrame(tab, index=[f"K={k}" for k in Ks])
    ft.to_csv(rep / "frames_needed.csv")
    print("\nFrames really needed (best-of-K vs its control)\n", ft.round(3).to_string())

# ----------------------------------------------- adaptive: distribution of K
ad = df[df.selector.str.contains("adaptive")]
if len(ad):
    fig, ax = plt.subplots(figsize=(6, 4))
    for (s, K), t in ad.groupby(["selector", "K"]):
        ax.hist(t.K_used, bins=range(0, int(t.K_used.max()) + 2), alpha=.5, label=f"{s} target={K}")
    ax.set_xlabel("K chosen per question"); ax.set_ylabel("# questions"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(rep / "adaptive_K_hist.png", dpi=200); plt.close(fig)

# --------------------------------------------------------------- needle plot
nf = P.results / "needle" / "needle_results.csv"
if nf.exists():
    nd = pd.read_csv(nf)
    fig, ax = plt.subplots(figsize=(6, 4))
    for s, t in nd.groupby("selector"):
        m = t.groupby("K").hit.mean()
        ax.plot(m.index, m.values, marker="o", label=s)
    ax.set_xscale("log", base=2); ax.set_xlabel("K"); ax.set_ylabel("needle-frame hit rate"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(rep / "needle_hit_rate.png", dpi=200); plt.close(fig)
print("\nreport ->", rep)
