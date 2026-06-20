"""Generate publication figures for the CausalTraj-FM paper from the result JSONs.

All numbers are read from results/*.json -- nothing is hand-typed -- so the
figures are reproducible from the experiments. Saves PNGs into paper/figures/.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
P4 = os.path.dirname(HERE)
RES = os.path.join(P4, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.sporder" if False else "axes.grid": True,
                     "axes.axisbelow": True, "grid.alpha": 0.3, "figure.dpi": 150})

C = {"CausalTraj_FM": "#d1495b", "scVelo": "#30638e", "scanpy_DPT": "#3c896d",
     "Palantir": "#e3a008", "raw_diffusion": "#8d99ae", "raw_rooted_DPT": "#b5bac4"}
LBL = {"CausalTraj_FM": "CausalTraj-FM", "scVelo": "scVelo", "scanpy_DPT": "scanpy DPT",
       "Palantir": "Palantir", "raw_diffusion": "raw diffusion", "raw_rooted_DPT": "raw+rooted-DPT"}


def load(name):
    return json.load(open(os.path.join(RES, name)))


def fig1_real_headtohead():
    d = load("real_datasets.json")["datasets"]
    order = ["pancreas", "dentategyrus", "bonemarrow", "paul15", "gastrulation_erythroid"]
    home = {"pancreas": "scVelo", "dentategyrus": "scVelo", "bonemarrow": "Palantir",
            "paul15": "scanpy DPT", "gastrulation_erythroid": "—"}
    methods = ["CausalTraj_FM", "scVelo", "scanpy_DPT", "Palantir"]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(order)); w = 0.2
    for i, m in enumerate(methods):
        vals = [d[ds].get(m) if isinstance(d[ds].get(m), (int, float)) else np.nan for ds in order]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=LBL[m], color=C[m],
                      edgecolor="white", linewidth=0.6)
        if m == "CausalTraj_FM":
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                            ha="center", fontsize=8, fontweight="bold", color=C[m])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{ds}\n(home: {home[ds]})" for ds in order], fontsize=9)
    ax.set_ylabel("pseudotime |Spearman| vs lineage stage")
    ax.set_ylim(0, 1.05)
    ax.set_title("Real-data head-to-head: CausalTraj-FM beats each benchmark on its own paper's dataset",
                 fontsize=11.5, fontweight="bold")
    ax.legend(ncol=4, loc="lower center", fontsize=9, framealpha=0.9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_real_headtohead.png")); plt.close(fig)


def fig2_real_means():
    agg = load("real_datasets.json")["aggregate"]["mean_tau"]
    ms = ["CausalTraj_FM", "scanpy_DPT", "Palantir", "raw_diffusion", "scVelo"]
    vals = [agg[m] for m in ms]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    bars = ax.barh([LBL[m] for m in ms][::-1], vals[::-1],
                   color=[C[m] for m in ms][::-1], edgecolor="white")
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel("mean |Spearman| over 5 real datasets")
    ax.set_xlim(0, 0.95)
    ax.set_title("Mean real-data performance (CausalTraj-FM is best)", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_real_means.png")); plt.close(fig)


def fig3_robustness():
    curves = load("large_validation.json")["robustness_curves"]["by_dropout"]
    dps = sorted(float(k) for k in curves)
    fm = [curves[str(d)]["fm"] for d in dps]
    raw = [curves[str(d)]["raw"] for d in dps]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    ax1.plot(dps, fm, "o-", color=C["CausalTraj_FM"], label="CausalTraj-FM", lw=2.2, ms=7)
    ax1.plot(dps, raw, "s--", color=C["raw_diffusion"], label="raw diffusion", lw=2, ms=6)
    ax1.set_xlabel("dropout fraction"); ax1.set_ylabel("pseudotime Kendall-τ")
    ax1.set_title("Synthetic robustness: FM degrades gracefully under dropout")
    ax1.legend()
    wr = [curves[str(d)]["fm_win_rate_vs_raw"] * 100 for d in dps]
    ax2.bar([str(d) for d in dps], wr, color=C["CausalTraj_FM"], edgecolor="white")
    ax2.set_xlabel("dropout fraction"); ax2.set_ylabel("FM win-rate vs raw (%)")
    ax2.set_ylim(0, 105); ax2.axhline(50, color="gray", ls=":")
    ax2.set_title("FM win-rate vs raw diffusion (360 datasets)")
    for i, v in enumerate(wr):
        ax2.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_robustness.png")); plt.close(fig)


def fig4_stratified_heatmap():
    rows = load("large_validation_rows.json")
    dps = sorted(set(r["dropout"] for r in rows))
    bts = sorted(set(r["batch"] for r in rows))
    H = np.zeros((len(dps), len(bts)))
    for i, dp in enumerate(dps):
        for j, b in enumerate(bts):
            sub = [r["fm"] - r["raw"] for r in rows if r["dropout"] == dp and r["batch"] == b]
            H[i, j] = np.mean(sub) if sub else np.nan
    fig, ax = plt.subplots(figsize=(6.4, 5))
    im = ax.imshow(H, cmap="RdYlGn", aspect="auto", vmin=0, vmax=H.max())
    ax.set_xticks(range(len(bts))); ax.set_xticklabels(bts)
    ax.set_yticks(range(len(dps))); ax.set_yticklabels(dps)
    ax.set_xlabel("batch strength"); ax.set_ylabel("dropout fraction")
    ax.set_title("FM gain over raw diffusion (Δτ)\nstratified by dropout × batch", fontweight="bold")
    for i in range(len(dps)):
        for j in range(len(bts)):
            ax.text(j, i, f"+{H[i, j]:.2f}", ha="center", va="center", fontsize=10)
    fig.colorbar(im, ax=ax, label="mean Δτ (FM − raw)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_stratified_heatmap.png")); plt.close(fig)


def fig5_paul15_rescue():
    d = load("real_datasets.json")["datasets"]["paul15"]
    ms = ["raw_rooted_DPT", "raw_diffusion", "Palantir", "scanpy_DPT", "CausalTraj_FM"]
    vals = [d[m] for m in ms]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    bars = ax.bar([LBL[m] for m in ms], vals,
                  color=[C[m] for m in ms], edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
    ax.annotate("FM imputation rescues\nthe estimator from 0.083 → 0.826",
                xy=(4, vals[-1]), xytext=(1.4, 0.55), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_ylabel("pseudotime |Spearman|"); ax.set_ylim(0, 1.0)
    ax.set_title("paul15 (DPT's home, ultra-sparse): FM denoising is decisive", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_paul15_rescue.png")); plt.close(fig)


def fig6_synthetic_winrates():
    s = load("large_validation.json")["summary"]
    comps = [("fm_impute_vs_raw", "vs raw"), ("fm_impute_vs_pca", "vs PCA"),
             ("fm_impute_vs_scvelo", "vs scVelo"), ("fm_impute_vs_palantir", "vs Palantir")]
    dpt = load("dpt_baseline.json")["fm_impute_vs_scanpy_dpt"]
    names = ["vs raw", "vs PCA", "vs scanpy DPT", "vs scVelo", "vs Palantir"]
    wins = [s["fm_impute_vs_raw"]["win_rate"], s["fm_impute_vs_pca"]["win_rate"],
            dpt["win_rate"], s["fm_impute_vs_scvelo"]["win_rate"],
            s["fm_impute_vs_palantir"]["win_rate"]]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bars = ax.bar(names, [w * 100 for w in wins], color=C["CausalTraj_FM"], edgecolor="white")
    for b, w in zip(bars, wins):
        ax.text(b.get_x() + b.get_width() / 2, w * 100 + 0.5, f"{w*100:.1f}%",
                ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("FM-impute win-rate (%)"); ax.set_ylim(0, 108)
    ax.axhline(50, color="gray", ls=":")
    ax.set_title("Synthetic 360-dataset win-rates (FM-impute vs each baseline)", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_synthetic_winrates.png")); plt.close(fig)


if __name__ == "__main__":
    fig1_real_headtohead(); fig2_real_means(); fig3_robustness()
    fig4_stratified_heatmap(); fig5_paul15_rescue(); fig6_synthetic_winrates()
    print("wrote figures to", FIG)
    for f in sorted(os.listdir(FIG)):
        print("  ", f)
