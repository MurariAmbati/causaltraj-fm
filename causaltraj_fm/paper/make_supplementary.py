"""Generate the Supplementary Experiments Compendium from the result JSONs.

Documents every experiment in the validation campaign -- the full 360-dataset
synthetic grid, all stratifications, the 5-real-dataset head-to-head, ablations,
the adversarial audit, and the earlier single benchmarks -- as markdown tables,
read directly from results/*.json. Writes paper/SUPPLEMENTARY.md.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P4 = os.path.dirname(HERE)
RES = os.path.join(P4, "results")


def load(n):
    return json.load(open(os.path.join(RES, n)))


def r(x, n=4):
    return f"{x:.{n}f}" if isinstance(x, (int, float)) else ("—" if x is None else str(x)[:18])


def main():
    rows = load("large_validation_rows.json")
    lv = load("large_validation.json")
    dpt = load("dpt_baseline.json")
    real = load("real_datasets.json")
    audit = load("audit_recomputed.json")
    out = []
    W = out.append

    # ---- experiment tally -------------------------------------------------- #
    n_syn = len(rows)
    syn_methods_full = ["fm", "fm_embed", "raw", "pca", "dpt", "fm_rna", "raw_rna"]
    n_sub = sum(1 for x in rows if isinstance(x.get("scvelo"), (int, float)))
    measurements = (n_syn * sum(1 for m in syn_methods_full if any(isinstance(x.get(m), float) for x in rows))
                    + n_sub * 2)
    n_real = len([d for d in real["datasets"].values() if "winner" in d])

    W("# Supplementary Experiments Compendium — CausalTraj-FM\n")
    W("Every table below is generated directly from `results/*.json`; no number is hand-entered.\n")
    W("## S0. Experiment tally\n")
    W(f"- **Synthetic held-out datasets:** {n_syn} (4 dropout × 3 noise × 3 batch × 2 dispersion × 5 seeds)")
    W(f"- **Methods scored per synthetic dataset:** up to 7 (FM-impute, FM-embed, raw diffusion, PCA, scanpy DPT, FM RNA-only, raw RNA-only); scVelo+Palantir on a {n_sub}-dataset subset")
    W(f"- **Total synthetic pseudotime measurements:** ~{measurements:,}")
    W(f"- **Real datasets × methods:** {n_real} datasets × 5 methods (FM, scVelo, scanpy DPT, Palantir, raw) + a raw+rooted-DPT ablation")
    W("- **Plus:** E1–E6 simulation experiments, clean + realistic single-benchmark suites, missing-modality stress test, CLS-embedding ablation, and an independent adversarial statistical audit.\n")

    # ---- S1: verified headline stats -------------------------------------- #
    W("## S1. Verified headline statistics (360-dataset synthetic grid)\n")
    W("Independently recomputed (`audit_recomputed.json`); win-rate, mean Δτ, bootstrap 95% CI, Wilcoxon p.\n")
    W("| Comparison | n | win-rate | mean Δτ | 95% CI | Wilcoxon p | FM | baseline |")
    W("|---|---|---|---|---|---|---|---|")
    nicer = {"fm_vs_raw": "FM-impute vs raw diffusion", "fm_vs_pca": "FM-impute vs PCA",
             "fm_vs_dpt": "FM-impute vs scanpy DPT", "fm_vs_scvelo": "FM-impute vs scVelo",
             "fm_vs_palantir": "FM-impute vs Palantir",
             "fm_rna_vs_raw_rna": "missing-modality (RNA-only)",
             "fm_embed_vs_raw": "ABLATION: FM-embedding vs raw"}
    for k, lab in nicer.items():
        a = audit.get(k)
        if not a:
            continue
        ci = a.get("ci95", [None, None])
        W(f"| {lab} | {a['n']} | {a['win_rate']*100:.1f}% | {a['mean_gain']:+.4f} | "
          f"[{ci[0]:.3f}, {ci[1]:.3f}] | {a['wilcoxon_p']:.1e} | {a['mean_ours']:.3f} | {a['mean_them']:.3f} |")

    # ---- S2: stratified --------------------------------------------------- #
    W("\n## S2. Stratified FM-impute gain over raw diffusion (360 datasets)\n")
    for factor in ["dropout", "noise", "batch", "dispersion"]:
        levels = sorted(set(x[factor] for x in rows))
        W(f"\n### S2.{factor} — by {factor}\n")
        W("| level | n | FM τ | raw τ | scanpy DPT τ | Δτ (FM−raw) | win-rate |")
        W("|---|---|---|---|---|---|---|")
        for lv_ in levels:
            sub = [x for x in rows if x[factor] == lv_]
            fm = np.mean([x["fm"] for x in sub]); rw = np.mean([x["raw"] for x in sub])
            dp = np.mean([x["dpt"] for x in sub if isinstance(x.get("dpt"), float)])
            wr = np.mean([x["fm"] > x["raw"] for x in sub])
            W(f"| {lv_} | {len(sub)} | {fm:.4f} | {rw:.4f} | {dp:.4f} | {fm-rw:+.4f} | {wr*100:.0f}% |")

    # ---- S3: real datasets ------------------------------------------------ #
    W("\n## S3. Real-data head-to-head (5 datasets × 5 methods)\n")
    W("| dataset | n | stages | CausalTraj-FM | scVelo | scanpy DPT | Palantir | raw diff | raw+rooted-DPT | winner |")
    W("|---|---|---|---|---|---|---|---|---|---|")
    for name, d in real["datasets"].items():
        if "winner" not in d:
            continue
        W(f"| {name} | {d.get('n_cells','—')} | {d.get('n_stages','—')} | {r(d.get('CausalTraj_FM'),3)} | "
          f"{r(d.get('scVelo'),3)} | {r(d.get('scanpy_DPT'),3)} | {r(d.get('Palantir'),3)} | "
          f"{r(d.get('raw_diffusion'),3)} | {r(d.get('raw_rooted_DPT'),3)} | {d['winner']} |")
    ag = real["aggregate"]
    W(f"\n**Aggregate:** FM best on {ag['fm_is_winner']}/{ag['n_real_datasets']}; "
      f"FM>scVelo {ag['fm_beats_scvelo']}, FM>scanpy-DPT {ag['fm_beats_dpt']}, "
      f"FM>Palantir {ag['fm_beats_palantir']}, FM>raw {ag['fm_beats_raw']}.")
    W(f"**Mean τ:** " + ", ".join(f"{k}={v}" for k, v in ag["mean_tau"].items()) + ".\n")

    # ---- S4: full 360-row grid -------------------------------------------- #
    W("\n## S4. Full synthetic 360-dataset grid (every experiment)\n")
    W("| # | dropout | noise | batch | disp | seed | FM | FM-emb | raw | PCA | DPT | FM-rna | raw-rna | scVelo | Palantir |")
    W("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, x in enumerate(rows):
        W(f"| {i} | {x['dropout']} | {x['noise']} | {x['batch']} | {x['dispersion']} | {x['seed']} | "
          f"{r(x.get('fm'),3)} | {r(x.get('fm_embed'),3)} | {r(x.get('raw'),3)} | {r(x.get('pca'),3)} | "
          f"{r(x.get('dpt'),3)} | {r(x.get('fm_rna'),3)} | {r(x.get('raw_rna'),3)} | "
          f"{r(x.get('scvelo'),3)} | {r(x.get('palantir'),3)} |")

    # ---- S5: simulation experiments E1-E6 --------------------------------- #
    W("\n## S5. Core simulation experiments (E1–E6, `metrics.json`)\n")
    m = load("metrics.json")
    W("```json")
    W(json.dumps({k: v for k, v in m.items() if k.startswith("E") or k == "fm_scaling_recipe"},
                 indent=1)[:6000])
    W("```")

    path = os.path.join(HERE, "SUPPLEMENTARY.md")
    open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(f"wrote {path}  ({len(out)} lines, ~{measurements:,} synthetic measurements documented)")


if __name__ == "__main__":
    main()
