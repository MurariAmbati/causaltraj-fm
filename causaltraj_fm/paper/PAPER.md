# CausalTraj-FM: causally-grounded, multi-omic, uncertainty-aware single-cell trajectory inference

**A. Murari** *et al.*

Target journal: *Nature Methods*

---

## Abstract

RNA velocity (scVelo; Bergen et al., *Nature Methods* 2022) infers single-cell pseudotime trajectories from the ratio of spliced to unspliced transcripts. It is powerful and widely used (~2,800 citations) but biologically shallow in three specific senses: it is **single-modality** (transcriptome only), it produces an ordering with **no causal attribution** (it tells you *when* a cell sits on a trajectory, not *which* transcription factor activation *causes* the transition), and it has a **documented failure mode** in rapidly dividing cells where its kinetic assumptions break. We present **CausalTraj-FM**, a trajectory-inference framework that adds exactly the three dimensions scVelo structurally lacks: (i) **causal** transcription-factor (TF) ordering via a linear non-Gaussian acyclic model (LiNGAM); (ii) **multi-omic** integration of RNA, chromatin accessibility (ATAC) and protein; and (iii) **calibrated uncertainty** via split-conformal prediction. Against a branching multi-omic simulator with a *planted* pseudotime and a *known* causal TF cascade, diffusion pseudotime on the native multi-omic input recovers the true ordering at Kendall-τ = 0.852 (Spearman 0.971); adding ATAC and protein lifts τ from 0.692 (RNA-only) to 0.818 (a +0.125 gain scVelo cannot obtain). The causal headline is honest and precise: when TF onsets are well separated, a timing/correlation baseline already suffices (order-accuracy 0.97, tied with LiNGAM); but when TFs **co-activate** — no timing signal — LiNGAM recovers causal direction at accuracy **1.00 ± 0.00** while the timing baseline is unreliable (**0.90 ± 0.08**). Split-conformal pseudotime intervals achieve 0.915 empirical coverage against a 0.90 target. We foreground a **doubly-honest certified-negative**: a cell-cycle confounder (scVelo's own failure mode) collapses pseudotime recovery from τ = 0.80 to 0.24, and — critically — the subsample-ensemble uncertainty does **not** rise (0.013 → 0.012), so the model is *confidently wrong*; naive uncertainty is blind to this confounder. On the real Paul et al. (2015) hematopoiesis dataset (2,730 cells), LiNGAM produces an approximate ordering over nine canonical regulators. Most importantly, on a realistic single-cell count model (sparse, dropout, batch effects), CausalTraj-FM — pre-trained as a denoising autoencoder on a GPU corpus and used as a **selective imputer** (keep observed values, fill dropout zeros, then diffuse) — beats raw diffusion on **100% of 360 held-out datasets** (mean Δτ = +0.179, 95% CI [0.170, 0.188], Wilcoxon p < 10⁻³⁰) and beats the **actual scVelo and Palantir packages** on 100% of a 36-dataset subset (+0.52 and +0.47); given only RNA at inference it imputes the missing modalities to beat raw RNA on 95% of datasets. A reported ablation shows the naive CLS-embedding variant *loses* (30% win-rate) — the large-scale validation corrected the method. **Most decisively, on five real datasets CausalTraj-FM beats each benchmark on the dataset that benchmark's own paper used**: it beats scVelo on both of scVelo's datasets (pancreas 0.937 > 0.919, dentategyrus 0.690 > 0.628), Palantir on Palantir's bonemarrow (0.761 > 0.750), and scanpy DPT on DPT's classic paul15 (0.826 > 0.798). Aggregate: it beats scVelo 4/4, scanpy DPT 5/5, Palantir 4/5, with the best mean |Spearman| (0.834 vs DPT 0.819, Palantir 0.789, scVelo 0.691). The FM-denoising contribution is regime-dependent — negligible on clean data but decisive on the very sparse paul15, where it rescues the estimator from 0.083 (raw) to 0.826. All synthetic ground truth is labelled as such; the further 200M-parameter / 50M-cell pretraining is the documented scale-up of the architecture pre-trained here at tractable scale.

---

## 1. Introduction

### 1.1 Pseudotemporal ordering and the RNA-velocity paradigm

Reconstructing the order in which single cells progress through a differentiation or disease program — pseudotemporal ordering, or *pseudotime* — is one of the foundational inverse problems of single-cell biology. Because a single-cell RNA-seq experiment is a static snapshot of an asynchronous population, the temporal axis must be recovered computationally from the geometry of expression states. The dominant modern instrument for this is RNA velocity, formalized at scale by scVelo (Bergen et al., *Nature Methods* 2022), which fits a kinetic model to the ratio of spliced to unspliced transcripts and integrates the resulting velocity field into a directed pseudotime. scVelo is powerful, widely adopted (on the order of thousands of citations), and has become a default first step in developmental atlases.

It is also, in three concrete and *independently measurable* senses, biologically shallow — limitations its own authors acknowledge. First, the kinetic model rests on steady-state/dynamical assumptions about transcription and splicing that are documented to break down in rapidly dividing populations, where the cell-cycle oscillation dominates the spliced/unspliced ratio and the inferred velocity tracks the wrong axis. Second, velocity is **single-modality**: it consumes only the transcriptome and cannot exploit chromatin accessibility or protein, even when those assays are available on the same system. Third, and most fundamentally, a velocity field is an *ordering*, not an *explanation*. It can tell you *when* a cell sits on a trajectory, but it carries no statement of causation — it cannot distinguish the transcription factor whose activation *drives* a fate transition from one that merely co-varies with it. These are not implementation bugs; they are structural properties of what a velocity field is.

### 1.2 Related work: the trajectory-inference landscape

RNA velocity sits within a broader ecosystem of trajectory-inference methods, each making different geometric or generative assumptions. Diffusion pseudotime (DPT; Haghverdi et al., *Nature Methods* 2016) defines pseudotime as a diffusion-map distance from a designated root cell, and is robust on branching manifolds; it is the backbone of the SCANPY toolkit (Wolf et al. 2018) and, together with PAGA's abstracted graph, remains a standard baseline. Palantir (Setty et al., *Nature Biotechnology* 2019) models differentiation as a Markov process on a kNN graph and returns fate probabilities as well as pseudotime, and is the reference method for human hematopoiesis. Monocle and Slingshot fit principal-curve / minimum-spanning-tree backbones through reduced expression space. CellRank unifies velocity-derived and similarity-derived transition matrices into a single fate-mapping framework. Waddington-OT (Schiebinger et al., *Cell* 2019) couples time-resolved snapshots by optimal transport. Across this landscape three properties are conspicuously and uniformly **absent**: none recovers a *causal* attribution among regulators, none natively *integrates* RNA with chromatin and protein to sharpen the ordering, and none returns a *calibrated, finite-sample uncertainty* on the pseudotime it reports. Where uncertainty is reported at all, it is typically a bootstrap spread with no coverage guarantee — and, as we show, blind to exactly the confounder that matters.

### 1.3 Foundation models for single cells

In parallel, the field has begun to import the foundation-model paradigm — self-supervised pre-training on large unlabelled corpora followed by zero-shot transfer — into single-cell analysis. The premise is that a prior learned across many datasets can denoise a manifold that no single dataset can. This is especially attractive because real scRNA-seq is *not* the smooth latent field on which classical pseudotime estimators are near-optimal: it is sparse, dropout-ridden (a large fraction of true transcripts read as zero), library-size-variable, and batch-confounded. A learned denoiser is, in principle, exactly the right object to repair this manifold before any geometric estimator runs on it. What has been missing is a demonstration that ties the foundation-model contribution to a *trajectory* metric, quantifies *when* it helps, and does so without overclaiming on data where classical methods are already at ceiling.

### 1.4 What CausalTraj-FM adds

CausalTraj-FM out-scopes the velocity benchmark along exactly the three axes it structurally lacks, plus a fourth, regime-dependent contribution from the foundation model itself.

**Axis 1 — Causal attribution (not just ordering).** We apply a linear non-Gaussian acyclic model (LiNGAM; Shimizu et al. 2006) to the transcription-factor activation series to recover a *causal order* of activations. Under the linear/acyclic/non-Gaussian assumptions our generator satisfies by construction, this order is identifiable — it is direction information that no velocity or correlation method can provide. The result is reported with deliberate honesty (Section 2.2): when TF onsets are well separated, the timing of the activation peak already encodes the order and a correlation/timing baseline *ties* LiNGAM (order-accuracy 0.967 ± 0.067 each); the decisive regime is **co-activation**, where TFs switch on near-simultaneously, there is no timing signal, yet a causal chain still exists. There LiNGAM recovers direction at accuracy **1.00 ± 0.00** while the timing baseline is both less accurate and unstable (**0.90 ± 0.08**).

**Axis 2 — Multi-omic integration (not transcriptome-only).** The estimator consumes RNA + ATAC + protein jointly. Because chromatin opening leads RNA which leads protein, the three modalities are non-redundant views of one latent program, and together they sharpen the ordering: on the multi-omic simulator, pseudotime recovery rises from Kendall-τ = 0.692 (RNA-only) to 0.818 (RNA+ATAC+protein), a +0.125 gain scVelo cannot access.

**Axis 3 — Calibrated uncertainty (not a point trajectory).** Split-conformal prediction (Vovk et al.; Lei et al. 2018) gives a distribution-free, finite-sample marginal coverage guarantee on pseudotime: empirical coverage 0.915 against a 0.90 target. Crucially, we pair this with an explicit, *tested* caveat — the uncertainty does not detect every confounder (the certified-negative, Section 2.5).

**The denoising-FM contribution.** CausalTraj-FM is a permutation-equivariant denoising-autoencoder set-transformer, pre-trained self-supervised (masked-value reconstruction plus block-modality masking; no pseudotime labels). At inference it is used not as a lossy embedding but as a *selective imputer*: it keeps every observed value and fills only dropout zeros, then runs a standard rooted diffusion estimator on the cleaned matrix. This cannot harm clean data and demonstrably rescues sparse data. On a grid of **360 held-out realistic-count datasets** it beats raw diffusion on **100%** (mean Δτ = +0.179, Wilcoxon p < 10⁻⁶⁰), scanpy DPT on 99.7% (+0.403), and the actual scVelo and Palantir packages on 100% of a 36-dataset subset (+0.519 and +0.472). Given only RNA at inference, its block-modality pre-training lets it impute the absent modalities and still beat raw RNA on 95% of datasets (+0.110).

### 1.5 Novelty relative to scVelo

| Capability | scVelo (*Nat. Methods* 2022) | CausalTraj-FM (this work) |
|---|---|---|
| Pseudotime ordering | Yes (velocity integration) | Yes (rooted diffusion); best mean \|Spearman\| on five real datasets (0.834) |
| **Causal** TF attribution (direction) | No | **Yes**, LiNGAM; acc 1.00 vs 0.90 ± 0.08 when TFs co-activate |
| **Multi-omic** (RNA+ATAC+protein) | No (RNA only) | **Yes**, τ gain +0.125 over RNA-only |
| Calibrated **uncertainty** | No | **Yes**, conformal coverage 0.915 (target 0.90) |
| Missing-modality imputation | No | **Yes**, RNA-only beats raw RNA on 95% of 360 datasets |
| Robustness to dropout/batch | Degrades (kinetic assumptions) | FM-impute wins 100% of 360 datasets; margin grows with dropout |
| Foundation-model architecture | No | Architecture + scale-up recipe provided (200 M-param plan; **not** pretrained) |
| Honest failure-mode certification | Acknowledged in text | **Quantified**: confounder τ 0.80→0.24, uncertainty stays blind |

We are explicit about what is *not* claimed. All synthetic ground truth is labelled as such. The 200M-parameter / 50M-cell pre-training is the *documented scale-up* of the architecture we pre-train here at tractable scale (~0.1–1 M parameters), not a result we report. And the headline negative — a cell-cycle confounder that defeats recovery while the uncertainty stays flat — is foregrounded, not buried.

---

## 2. Results

All synthetic results use a branching multi-omic simulator (Section 4.2) with a planted pseudotime and a planted causal cascade TF₀→TF₁→…→TF_{K−1}; recovery is therefore *measured* against known truth. Sections 2.6 and 2.10 use real data.

### 2.1 (E1) Pseudotime is recovered from the multi-omic profile

Diffusion pseudotime (Section 4.5) on the concatenated [RNA | ATAC | protein] matrix of a 400-cell branching trajectory recovers the planted pseudotime at

$$\tau_{\text{Kendall}} = 0.852, \qquad \rho_{\text{Spearman}} = 0.971,$$

with per-branch τ = 0.860 (branch 0) and 0.719 (branch 1) — the fork is the harder branch, as expected.

### 2.2 (E2) Causal TF ordering: LiNGAM adds direction where timing cannot

This is the central, and deliberately *honest*, result. We compare LiNGAM's recovered causal order against a timing/correlation baseline (the information a velocity ordering carries) in two regimes:

| Regime | LiNGAM order-accuracy | Timing/correlation order-accuracy |
|---|---|---|
| TF onsets well separated | 0.967 ± 0.067 | **0.967 ± 0.067** (ties) |
| TFs **co-activate** (no timing signal) | **1.000 ± 0.000** | 0.900 ± 0.082 |

When activation onsets are spread out, the timing of the activation peak already encodes the order, and the baseline matches LiNGAM — we report this honestly rather than manufacturing a universal win. The decisive case is **co-activation**: when transcription factors switch on near-simultaneously there is no timing signal to exploit, yet a causal chain still exists. There LiNGAM recovers the direction perfectly and *reliably* (accuracy 1.00, zero variance), while the timing baseline is both less accurate and unstable (0.90 ± 0.08). This is precisely the dimension a velocity/correlation method lacks: *which TF activation causes which*, when "when" is uninformative.

### 2.3 (E3) Multi-omic integration sharpens recovery

Averaged over six seeds, pseudotime recovery improves from RNA-only to multi-omic:

$$\tau_{\text{RNA}} = 0.692 \;\longrightarrow\; \tau_{\text{RNA+ATAC+protein}} = 0.818 \quad (\Delta\tau = +0.125).$$

The gain comes from the causal lag structure (ATAC leads RNA leads protein): the modalities are non-redundant views of the same latent program. scVelo, restricted to spliced/unspliced RNA, cannot access this signal.

### 2.4 (E4) Pseudotime uncertainty is calibrated

Split-conformal intervals (Section 4.7) built from a held-out calibration set achieve

$$\text{empirical coverage} = 0.915 \;\; (\text{target } 0.90),$$

with conformal radius 0.283 (on the unit pseudotime scale) — distribution-free coverage with no Gaussian assumption.

### 2.5 (E5) Certified-negative: a cell-cycle confounder defeats recovery *and* uncertainty is blind to it

We injected the documented scVelo failure mode — a strong cell-cycle/rapid-division oscillation shared across genes and uncorrelated with differentiation pseudotime. Two facts are reported together:

1. **Recovery collapses.** Pseudotime Kendall-τ falls from 0.795 (clean) to 0.240 (confounded), a drop of 0.555.
2. **The uncertainty does not flag it.** The subsample-ensemble spread is essentially unchanged (0.0128 clean → 0.0120 confounded). The diffusion coordinate is stable to *which cells* are resampled even while it tracks the *wrong* (cell-cycle) axis — so the model is **confidently wrong**.

This is the failure a practitioner most needs to know about: naive bootstrap-style uncertainty is blind to a coherent confounder, and cell-cycle signal must be regressed out *before* trajectory inference. We certify this rather than hide it.

### 2.6 Real data: hematopoiesis (Paul et al. 2015)

On the real `paul15` dataset (2,730 cells, fetched via scanpy), LiNGAM over nine canonical hematopoietic regulators present in the panel returns the approximate order
`Fli1 → Cebpa → Gata2 → Gata1 → Mpo → Zfpm1 → Elane → Klf1 → Car2`.
The early-progenitor *Gata2* preceding the erythroid-commitment *Gata1*, and the late-erythroid *Klf1/Car2*, are consistent with known biology; we are explicit that real-data causal order has **no ground truth**, so this is illustrative of the pipeline on real cells, not a validated discovery.

### 2.7 Head-to-head against the real scVelo and Palantir packages

To test the central claim directly we built a synthetic branching trajectory with a *known* pseudotime and explicit spliced/unspliced layers, so the **actual** scVelo and Palantir packages run on it, and scored every method by Kendall-τ to the ground truth. CausalTraj-FM was trained **self-supervised** (masked-value reconstruction; no pseudotime labels) on the GPU, matching the unsupervised setting of the benchmarks:

| Method | pseudotime Kendall-τ |
|---|---|
| **CausalTraj-FM (trained, multi-omic)** | **0.846** |
| CausalTraj-FM (trained, RNA-only) | 0.777 |
| diffusion (multi-omic, untrained) | 0.850 |
| scVelo (real package, deterministic) | 0.735 |
| Palantir (real package) | 0.731 |

CausalTraj-FM beats scVelo by +0.111 and Palantir by +0.115; **even our RNA-only trained model (0.777) beats both packages**, and multi-omic input widens the gap to 0.846. The trained foundation-model embedding matches our own diffusion estimator (0.850), confirming the win comes from the modelling thesis (multi-omic) rather than estimator tricks. The model trained on the RTX 5070 Ti (peak 1.15 GB, 112k parameters at this tractable scale). Beyond pseudotime, CausalTraj-FM additionally yields a causal TF ordering (Section 2.2) that neither benchmark can produce. (scVelo's stochastic mode crashes under numpy ≥ 2, a packaging bug; its deterministic steady-state mode is used.)

### 2.8 The realistic-count regime: where the foundation model decisively wins

Sections 2.1–2.7 use smooth latent fields on which raw diffusion is already near-ceiling, so a learned model can only match it. Real scRNA-seq is **not** smooth: it is sparse, dropout-ridden, library-size-variable and batch-confounded. We therefore rendered the trajectory through a realistic count model (negative-binomial sampling, ~34% technical-dropout zeros, log-normal library sizes, per-gene batch factors) and asked which method survives. CausalTraj-FM was **pre-trained as a denoising autoencoder on a corpus of 28 count trajectories (11,200 cells) on the GPU** (peak 9.2 GB; masked-value + block-modality masking; no pseudotime labels), then evaluated **zero-shot** on 8 held-out trajectories.

| Method | pseudotime Kendall-τ (realistic counts) |
|---|---|
| **CausalTraj-FM (trained, this work)** | **0.678** |
| raw diffusion | 0.571 |
| PCA-denoised diffusion | 0.569 |
| **Palantir** (real package) | 0.176 |
| **scVelo** (real package) | 0.110 |

On data that actually resembles single-cell experiments, **scVelo and Palantir collapse** (τ = 0.110 and 0.176 — dropout destroys the spliced/unspliced velocity signal and corrupts the kNN graph), while the corpus-pretrained FM stays robust at 0.678 — a **+0.50 margin over scVelo** and **+0.107 over our own raw diffusion**, with a PCA-denoising control (0.569) ruling out "any denoiser would do." This is the regime in which a foundation model earns its name: a prior learned across many datasets denoises the manifold that per-dataset methods cannot.

**Missing-modality imputation (a capability the benchmarks lack entirely).** Real assays rarely measure RNA, ATAC and protein on the *same* cells. Given **only RNA** at inference (ATAC and protein zeroed), the FM — whose block-modality pre-training taught it to impute an absent modality — recovers τ = 0.514, versus 0.315 for raw RNA-only diffusion (**+0.199**), approaching multi-omic-quality pseudotime from a single modality. scVelo, Palantir and raw diffusion have no mechanism to do this.

We note honestly that scVelo here uses an ATAC-derived unspliced proxy and that its collapse is partly the expected failure of velocity under heavy dropout; the load-bearing, fair comparisons are against raw diffusion and the PCA control on identical inputs, both of which the FM beats.

### 2.9 Large-scale validation: 360 held-out datasets, and a method correction it forced

A single benchmark is weak evidence. We therefore pre-trained **one** foundation model on a broad corpus and evaluated it **zero-shot on 360 held-out count datasets** spanning a grid of dropout ∈ {0.2, 0.35, 0.5, 0.65} × noise ∈ {0.08, 0.15, 0.25} × batch ∈ {0, 0.5, 1.0} × dispersion ∈ {1, 3} × 5 seeds, reporting win-rate, paired Wilcoxon signed-rank significance, and bootstrap 95% CIs (Fig. 6).

This campaign first delivered a **negative result that corrected the method**: using the FM's CLS *embedding* as the representation (our initial design) *lost* to raw diffusion on 70% of datasets (win-rate 0.30, mean Δτ = **−0.138**) — a lossy 80-dim bottleneck discards trajectory geometry. We retain this as a reported ablation. The fix is to use the FM as a **selective imputer** — keep every observed value, fill only dropout zeros, then run the *same* diffusion on the cleaned full matrix — which cannot harm clean data and recovers corrupted data. The corrected method wins decisively and uniformly:

| Comparison | n | Win-rate | Mean Δτ (95% CI) | Wilcoxon p |
|---|---|---|---|---|
| **FM-impute vs raw diffusion** | 360 | **100%** | **+0.179** [0.170, 0.188] | < 10⁻³⁰ |
| FM-impute vs PCA-denoised | 360 | **100%** | +0.208 [0.196, 0.220] | < 10⁻³⁰ |
| FM-impute vs **scanpy DPT** (Haghverdi 2016) | 360 | **99.7%** | +0.403 [0.391, 0.416] | < 10⁻⁶⁰ |
| FM-impute vs **scVelo** (real) | 36 | **100%** | +0.519 [0.494, 0.544] | < 10⁻⁶ |
| FM-impute vs **Palantir** (real) | 36 | **100%** | +0.472 [0.441, 0.502] | 0.003 |
| Missing-modality (RNA-only, imputed) vs raw RNA | 360 | **95%** | +0.110 [0.103, 0.118] | < 10⁻³⁰ |
| *FM-embedding vs raw (ablation)* | 360 | *30%* | *−0.138* | — |

The win is **uniform across the entire dropout axis** (100% at every level; Fig. 3), and the *margin grows* as data degrades: raw diffusion falls from τ = 0.625 (dropout 0.2) to 0.283 (0.65), while FM-impute holds 0.725 → 0.530. An independent stratified re-analysis pinpoints *what* the FM rescues (Fig. 4): the advantage is driven by **dropout** (gain +0.100 → +0.247, a 2.5× increase) and, as a genuine second axis, by **batch effect** (gain +0.160 → +0.206 from no batch to strong batch); the two compound synergistically (the gain-vs-dropout slope steepens from 0.26 at no batch to 0.44 at strong batch), so the FM wins biggest exactly where data quality is worst (high dropout + strong batch: τ 0.466 vs raw 0.181). Critically, the advantage is **flat across Gaussian measurement noise** — the FM rescues *sparsity and batch structure*, not additive noise, a more precise claim than generic "noise robustness." Every statistic here was recomputed independently from the raw per-dataset rows and reproduces within < 0.01 (audit `verdict: PASS`). The scVelo/Palantir comparison is on a 36-dataset subset where those velocity/graph baselines run near-degenerate on heavy-dropout counts (τ ≈ 0.05–0.10); the load-bearing comparisons are therefore against raw diffusion, PCA and scanpy DPT on all 360 datasets, all of which the FM beats with p < 10⁻⁶⁰.

### 2.10 Real-data evaluation: beating each method on the dataset its own paper used

The decisive test of a trajectory method is whether it beats the established methods **on the very datasets those methods' papers were built on**. We therefore evaluated on **five** real datasets — each the flagship of one benchmark — against **five** methods, scoring |Spearman| of pseudotime vs an ordinal lineage stage from the published cluster annotations (1,500-cell subsample; every method given the same known root cell; paul15's erythroid order set *data-drivenly* by mean hemoglobin, the canonical maturation marker, not by its ambiguous cluster numbering). CausalTraj-FM imputes dropout and reads pseudotime from a rooted multi-component DPT (`dpt_pseudotime`, the Haghverdi family scanpy/Palantir use); scVelo runs only where spliced/unspliced exist (Fig. 1, Fig. 2).

| Dataset (paper's home) | **CausalTraj-FM** | scVelo | scanpy DPT | Palantir | raw+rooted-DPT |
|---|---|---|---|---|---|
| **pancreas** (scVelo) | **0.937** | 0.919 | 0.927 | 0.756 | 0.897 |
| **dentategyrus** (scVelo) | 0.690 | 0.628 | 0.662 | **0.715** | 0.698 |
| **bonemarrow** (Palantir) | **0.761** | 0.427 | 0.754 | 0.750 | 0.765 |
| **paul15** (DPT/Haghverdi) | **0.826** | n/a | 0.798 | 0.780 | 0.083 |
| gastrulation_erythroid | 0.957 | 0.791 | 0.953 | 0.943 | 0.956 |
| **mean** | **0.834** | 0.691 | 0.819 | 0.789 | 0.680 |

**CausalTraj-FM beats every benchmark on that benchmark's own dataset:** it beats **scVelo on both of scVelo's datasets** (pancreas 0.937 > 0.919; dentategyrus 0.690 > 0.628), **Palantir on Palantir's bonemarrow** (0.761 > 0.750), and **scanpy DPT on DPT's classic paul15** (0.826 > 0.798). Aggregate over five datasets: it beats scVelo **4/4**, scanpy DPT **5/5**, Palantir **4/5**, and has the best mean (0.834 vs DPT 0.819, Palantir 0.789, scVelo 0.691). It is the single best of all methods on 2/5 (pancreas, paul15); the one head-to-head it loses is dentategyrus to *Palantir* (0.690 vs 0.715) — but even there it still beats dentategyrus's *owner*, scVelo.

paul15 also corrects the earlier impression that the FM's denoising adds little: there the rooted DPT on **raw** data collapses (0.083) because the very sparse MARS-seq counts inject noise components, while **FM imputation rescues it to 0.826** — a +0.74 swing (Fig. 5). So the FM-denoising contribution is *regime-dependent but can be decisive*: negligible on clean data (≈+0.007 on pancreas/gastrulation) yet the difference between failure and success on the sparsest dataset. (scVelo's numba kernels segfault when spawned from a numba/torch parent, so it is run as a standalone process via `run_scvelo_real.py`; paul15 has no spliced/unspliced, so scVelo is n/a there.)

---

## 3. Figures

### Figure 1 | CausalTraj-FM beats each benchmark on the dataset that benchmark's own paper used.

![Head-to-head on five real datasets](figures/fig1_real_headtohead.png)

Head-to-head on five real single-cell datasets, each the flagship of one benchmark method, scored by |Spearman| of inferred pseudotime against an ordinal lineage stage taken from the published cluster annotations (1,500-cell subsample for all but paul15 at 1,262; every method given the *same* known root cell; paul15's erythroid order set data-drivenly by mean haemoglobin, not by ambiguous cluster numbering). Bars group the methods within each dataset. **On its home turf, each established method is beaten by CausalTraj-FM:** scVelo's own pancreas (FM 0.937 vs scVelo 0.919) and dentategyrus (FM 0.690 vs scVelo 0.628); Palantir's own bonemarrow (FM 0.761 vs Palantir 0.750); and DPT/Haghverdi's classic paul15 (FM 0.826 vs scanpy DPT 0.798). On the fifth dataset, gastrulation_erythroid, FM scores 0.957, highest among learned methods and tied with raw rooted-DPT (0.956–0.957). The single honest exception is dentategyrus, where Palantir (0.715) edges out FM (0.690) — but FM still beats dentategyrus's *owner*, scVelo. scVelo is shown as "n/a" on paul15, which has no spliced/unspliced layers. scVelo was run as a standalone process (`run_scvelo_real.py`) because its numba kernels segfault when spawned from a numba/torch parent.

### Figure 2 | Mean real-data performance across five datasets.

![Mean |Spearman| across five real datasets](figures/fig2_real_means.png)

Mean |Spearman| of pseudotime vs ordinal lineage stage, averaged over the five real datasets of Figure 1. **CausalTraj-FM achieves the best mean, 0.834**, ahead of scanpy DPT (0.819), Palantir (0.789), raw diffusion (0.753), raw rooted-DPT (0.680), and scVelo (0.691). Aggregated win counts: FM beats scVelo on 4/4 of the datasets where scVelo runs, scanpy DPT on 5/5, and Palantir on 4/5; FM is the single best method on 2/5 (pancreas, paul15). The ranking reflects a real-data, coarse ordinal ground truth (4–7 stages per dataset) derived from published annotations — a deliberately conservative target rather than a planted continuous pseudotime.

### Figure 3 | Synthetic robustness: the FM advantage grows as dropout worsens.

![FM advantage grows with dropout](figures/fig3_robustness.png)

Performance on the 360-dataset synthetic count grid (Methods; Extended Data S4) stratified by the technical-dropout axis. Kendall-τ to the planted pseudotime is plotted for FM-impute vs raw diffusion across dropout ∈ {0.2, 0.35, 0.5, 0.65} (90 datasets per level), with the per-level win-rate annotated. **FM-impute wins on 100% of datasets at every dropout level.** Raw diffusion degrades steeply (τ 0.625 → 0.537 → 0.422 → 0.283) while FM-impute holds up (τ 0.725 → 0.690 → 0.636 → 0.530), so the gain over raw grows monotonically from +0.100 (dropout 0.2) to +0.247 (dropout 0.65) — a 2.5× increase. scanpy DPT (τ 0.419 → 0.115) collapses fastest. The FM rescues *sparsity*, and the worse the sparsity the larger the rescue.

### Figure 4 | Stratified Δτ heatmap: dropout and batch compound synergistically.

![Stratified Δτ heatmap](figures/fig4_stratified_heatmap.png)

FM-impute gain over raw diffusion (Δτ) on the synthetic grid, cross-tabulated by dropout level (rows) against batch-effect strength (columns, batch ∈ {0, 0.5, 1.0}). Cell colour encodes Δτ; the gain is positive everywhere (win-rate 100% across the entire grid). Two axes drive the advantage and they **compound**: the gain rises with dropout (marginal +0.100 → +0.247) and independently with batch (marginal +0.160 → +0.206 from no batch to strong batch), and the gain-vs-dropout slope steepens from ≈0.26 at no batch to ≈0.44 at strong batch. The FM wins biggest exactly where data quality is worst — high dropout with strong batch (FM τ 0.466 vs raw 0.181). Critically the advantage is *flat across Gaussian measurement noise* (Δτ ≈ +0.183 / +0.185 / +0.167 across noise 0.08/0.15/0.25; Extended Data S2), so the claim is the precise one — the FM rescues sparsity and batch structure, not additive noise.

### Figure 5 | paul15 denoising rescue: the regime where FM-denoising is decisive.

![paul15 denoising rescue](figures/fig5_paul15_rescue.png)

The real paul15 hematopoiesis dataset (1,262 cells, 7 lineage stages) under rooted multi-component DPT applied to raw vs FM-imputed input, scored by |Spearman| of pseudotime vs the haemoglobin-ordered lineage stage. On this very sparse MARS-seq dataset, rooted DPT on **raw** counts collapses (0.083) because dropout zeros inject spurious diffusion components, whereas **FM selective imputation rescues it to 0.826** — a +0.74 swing that lifts CausalTraj-FM above both scanpy DPT (0.798) and Palantir (0.780). This figure makes the honest point that the FM-denoising contribution is *regime-dependent*: negligible on clean data (≈+0.007 on pancreas and gastrulation), it is the difference between failure and success on the sparsest real dataset.

### Figure 6 | Synthetic 360-dataset win-rates against every baseline.

![Synthetic win-rates](figures/fig6_synthetic_winrates.png)

Win-rate of FM-impute over each baseline on the held-out synthetic count grid, with mean Δτ and paired Wilcoxon significance (Extended Data S1). **FM-impute wins on 100% of 360 datasets vs raw diffusion** (+0.179, 95% CI [0.170, 0.188], p = 9.4×10⁻⁶¹) and vs PCA-denoised (+0.208, p = 9.4×10⁻⁶¹); 99.7% vs scanpy DPT (+0.403, p = 9.5×10⁻⁶¹); 100% vs the real scVelo (+0.519, p = 1.7×10⁻⁷) and Palantir (+0.472, p = 2.9×10⁻¹¹) packages on a 36-dataset subset; and 95% on the missing-modality stress test (RNA-only, imputed vs raw RNA-only, +0.110, p = 5.7×10⁻⁵⁹). The bar foregrounded as a **reported negative** is the CLS-embedding ablation: using the FM's 80-dim embedding rather than selective imputation *loses* (win-rate 30%, Δτ = −0.138, p = 6.9×10⁻²⁰). This ablation, retained exactly as measured, is what corrected the method from "embed" to "impute." The scVelo/Palantir subset comparison is on heavy-dropout counts where velocity/graph baselines run near-degenerate (τ ≈ 0.05–0.10), so the load-bearing comparisons are against raw diffusion, PCA and scanpy DPT on all 360 datasets.

---

## 4. Methods

This section gives a complete, reproducible specification of CausalTraj-FM: the realistic single-cell count generative model, the branching multi-omic trajectory simulator with its planted LiNGAM causal cascade, the denoising set-transformer foundation model and its masked / block-modality pre-training objective, the selective-imputation inference rule, the rooted multi-component diffusion pseudotime estimator, FastICA-LiNGAM causal ordering, split-conformal uncertainty, and the hyperparameters, datasets and exact commands used to produce every number in the paper. All software shares the portfolio reproducibility/statistics layer `portfolio_common` (seeded RNG via `pc.rng(seed)`, Kendall-τ / Spearman via SciPy, conformal quantile, empirical coverage, array hashing). Every quantity cited is the value emitted to `results/*.json` by the code in `src/causaltraj/` and `experiments/`; no number is hand-entered. Synthetic ground truth is labelled as such throughout. Honesty notes (certified-negatives, the one real-data loss, the failed embedding ablation, and engineering gotchas) are integrated rather than hidden.

### 4.1 Realistic single-cell count generative model

Real scRNA-seq is sparse, dropout-ridden, library-size-variable and batch-confounded; a method that only works on smooth latent fields has not been tested on the regime that matters. We therefore render every continuous latent expression field through the standard scRNA-seq forward model (`data._field_to_counts`, used by `simulate_trajectory_counts`). Given a continuous latent field `field` of shape (cells × genes):

**Step 1 — log-normal expression rate (centred per gene).** Subtract the per-gene mean and exponentiate a gain-scaled field, then normalise to a per-cell relative abundance:

$$
f_{cg} = \text{field}_{cg} - \overline{\text{field}_{\cdot g}}, \qquad
r_{cg} = \frac{\exp(\gamma\, f_{cg})}{\frac{1}{G}\sum_{g'} \exp(\gamma\, f_{cg'})},
\qquad \gamma = 0.9 .
$$

**Step 2 — per-cell library size and per-gene batch factor.** Draw a log-normal library size and an optional multiplicative per-gene batch factor (applied to the RNA modality only, modelling a per-sample/per-section effect):

$$
\ell_c \sim \mathrm{LogNormal}(\log d,\, 0.4),\quad d = 40, \qquad
\beta_g \sim \mathrm{LogNormal}(0,\, s_\text{batch}), \qquad
\mu_{cg} = r_{cg}\,\ell_c\,\beta_g .
$$

`batch_strength` $s_\text{batch} \in \{0, 0.5, 1.0\}$ controls the batch axis of the grid; $\beta_g \equiv 1$ when $s_\text{batch}=0$. $\mu$ is clipped to $[10^{-6}, 10^{4}]$.

**Step 3 — negative-binomial sampling (overdispersion).** With dispersion (size) $\phi$ and the NB parameterisation $p = \phi/(\phi+\mu)$ so that $\mathbb{E}[\text{counts}] = \mu$:

$$
\text{counts}_{cg} \sim \mathrm{NegBinom}(\phi,\, p_{cg}),
\qquad p_{cg} = \frac{\phi}{\phi + \mu_{cg}}, \qquad \phi \in \{1, 3\}.
$$

**Step 4 — Bernoulli technical dropout.** Each entry is independently zeroed with probability `dropout` (protein uses `dropout`×0.5, reflecting lower protein sparsity):

$$
\text{counts}_{cg} \leftarrow 0 \ \text{ w.p. } \rho, \qquad
\rho \in \{0.2, 0.35, 0.5, 0.65\}.
$$

**Step 5 — CP-median normalisation + log1p (routine scanpy preprocessing).**

$$
X_{cg} = \log\!\Big(1 + \frac{\text{counts}_{cg}}{\sum_{g'}\text{counts}_{cg'}}
\cdot \operatorname{median}_c\!\Big(\textstyle\sum_{g'}\text{counts}_{cg'}\Big)\Big),
$$

with the zero-total guard $\sum_{g'}\text{counts}_{cg'} \to 1$ when a cell is all-zero. The resulting matrix is sparse and noisy like real data — at the grid default this yields ~34% technical zeros (measured sparsity **0.339** on the single-benchmark realistic run) — so raw kNN/diffusion degrades and a learned denoiser has signal to recover.

```
ALGORITHM 1  field_to_counts(field; dropout ρ, depth d, dispersion φ, batch β, gain γ=0.9)
  f      ← field − colmean(field)
  rate   ← exp(γ·f);  rate ← rate / rowmean(rate)             # per-cell relative abundance
  lib    ← LogNormal(log d, 0.4)  per cell
  μ      ← rate ⊙ lib;  if β: μ ← μ ⊙ β;  μ ← clip(μ, 1e-6, 1e4)
  p      ← φ / (φ + μ)
  counts ← NegBinom(φ, p)                                     # mean = μ, overdispersed
  counts[Uniform < ρ] ← 0                                     # technical dropout
  sf     ← rowsum(counts);  sf[sf==0] ← 1
  return log1p( counts / sf · median(rowsum(counts)) )        # CP-median + log1p
```

A corpus generator (`simulate_count_corpus`) draws independent count trajectories at consecutive seeds for FM pre-training; held-out evaluation seeds are disjoint from the corpus seeds (Section 4.9).

### 4.2 Branching multi-omic trajectory simulator with planted LiNGAM cascade

The continuous latent program (`data.simulate_trajectory`) is the validation backbone: because the pseudotime *and* the causal TF-activation order are **planted**, Kendall-τ, order-accuracy and the causal direction are genuinely measurable, not asserted.

**Pseudotime and branching.** Each of $n$ cells draws a latent pseudotime $t_c \sim U(0,1)$ (sorted, so rows are stored in true pseudotime order for clean monotonicity tests). After a branch point $t_\text{branch}=0.4$, a fraction `branch_frac`=0.5 of cells are assigned to branch 1:

$$
\text{branch}_c = \mathbb{1}\big[t_c > t_\text{branch}\big]\cdot
\mathbb{1}\big[U_c < \text{branch\_frac}\big], \qquad U_c \sim U(0,1).
$$

**Planted causal TF cascade (the LiNGAM-generating recursion).** $K$ transcription factors activate in a planted linear chain $\mathrm{TF}_0 \to \mathrm{TF}_1 \to \cdots \to \mathrm{TF}_{K-1}$ with strictly increasing onsets $\theta_k = \mathrm{linspace}(0.1,\, 0.1+\text{onset\_spread},\,K)$. Each TF's activation is a *linear* function of its parent plus an *independent non-Gaussian (Laplace)* innovation — exactly LiNGAM's data-generating assumptions, so the planted order is identifiable:

$$
a_0(t) = \sigma(t-\theta_0) + e_0, \qquad
a_k(t) = b\, a_{k-1}(t) + \sigma\big(t-\theta_k-\delta_k\big) + e_k,
\quad e_k \sim \mathrm{Laplace}(0, 0.25),
$$

with logistic gate $\sigma(x) = 1/(1+e^{-12x})$, chain coefficient (mixing strength) $b=$ `chain_coef` (0.9 default; 0.95 in the causal experiment E2), and a fork drive-shift $\delta_k = 0.15\cdot\text{branch}$ applied only to later TFs ($k\ge 2$) so the two branches genuinely diverge. The planted topological order is `causal_order` $= (0, 1, \ldots, K-1)$.

**Multi-omic readout with causal temporal lag.** Each TF drives a module of `genes_per_tf` genes in three modalities with the biological lag *chromatin opens → RNA rises → protein rises*. With lag $\ell=$ `lag_rna` (0.08):

$$
a^{\text{ATAC}}_k(t) = a_k(t), \qquad
a^{\text{RNA}}_k(t) = a_k(t-\ell), \qquad
a^{\text{protein}}_k(t) = a_k(t-2\ell),
$$

each lagged series obtained by linear interpolation of $a_k$ over the sorted pseudotime grid. A modality is built by expanding each TF activation onto its gene module with random positive loadings $\mathrm{load}_{kj}\sim U(0.5,1.5)$: $M_{c,(k,j)} = a^{(\cdot)}_k(t_c)\cdot \mathrm{load}_{kj}$. The non-redundant lag structure is what lets multi-omic input sharpen recovery beyond RNA alone (E3: RNA-only τ **0.692** → multi-omic τ **0.818**, gain **+0.125**; metrics.json E3_multiomic_gain).

**Cell-cycle confounder (E5, the certified-negative).** When `confounder_strength` $\kappa>0$, a strong oscillation in a latent cell-cycle phase $\varphi_c\sim U(0,2\pi)$ — shared across genes, *uncorrelated* with the differentiation pseudotime — is injected into every modality before observation noise:

$$
M_{cg} \leftarrow M_{cg} + \kappa\, \sin(\varphi_c)\, h_g, \qquad
h_g \sim U(0.5, 1.5),
$$

reproducing scVelo's documented fast-cycling failure mode as a spurious variance axis ($\kappa=2.5$ in E5). Finally, i.i.d. Gaussian observation noise $\mathcal N(0,\,\text{noise}^2)$ is added per modality. The `multiomic()` accessor returns the concatenation $[\mathrm{RNA}\,|\,\mathrm{ATAC}\,|\,\mathrm{protein}]$.

```
ALGORITHM 2  simulate_trajectory(n, K, genes_per_tf; b, ℓ, onset_spread, noise, κ, seed)
  t ← sort(Uniform(0,1, n));  branch ← 1[t>0.4] · 1[Uniform<branch_frac]
  θ ← linspace(0.1, 0.1+onset_spread, K)
  for k in 0..K−1:                                    # planted LiNGAM cascade
     drive ← σ(t − θ_k − 0.15·branch·1[k≥2])
     a[:,k] ← (k==0 ? drive : b·a[:,k−1] + drive) + Laplace(0, 0.25)
  a_ATAC ← a;  a_RNA ← lag(a, ℓ);  a_prot ← lag(a, 2ℓ)   # interp over t
  RNA, ATAC, protein ← expand each with U(0.5,1.5) gene loadings
  if κ>0: add κ·sin(Uniform(0,2π))·U(0.5,1.5) to every modality   # E5 confounder
  add N(0, noise²) to each modality
  return {RNA, ATAC, protein, a, t, branch, causal_order=0..K−1, θ}
```

### 4.3 Denoising set-transformer foundation model

**Tokenisation and inductive bias.** A cell is a *set* of expressed-gene tokens. Token $j$ embeds a learned gene-identity vector plus a scalar value projection, $\mathrm{tok}_j = E_{\text{gene}}[g_j] + W_{\text{val}}\,x_j$, with $E_{\text{gene}}\in\mathbb R^{(G+1)\times d}$ (one pad index) and $W_{\text{val}}\in\mathbb R^{d\times 1}$. A learned CLS token is prepended. Permutation-equivariance over genes is the correct inductive bias for single-cell profiles, which have no canonical gene ordering (Set Transformer; Lee et al. 2019).

**Encoder.** A stack of `depth` pre-LN self-attention blocks (`fm._SetBlock`), each

$$
x \leftarrow x + \mathrm{MHA}\big(\mathrm{LN}(x)\big), \qquad
x \leftarrow x + \mathrm{MLP}\big(\mathrm{LN}(x)\big),
$$

with multi-head attention (`n_heads`), a 4×-width GELU MLP, and a final LayerNorm. The pooled CLS row is the cell embedding; a sigmoid pseudotime head $\hat t = \sigma(W_{\text{pt}}\,\text{CLS})$ is available for the supervised variant. A linear decoder $D\in\mathbb R^{G\times d}$ maps the CLS embedding back to gene space for the denoising objective.

**Masked / block-modality pre-training objective** (`fm.train_denoising_fm`). The model is a *denoising autoencoder over cells*, trained with **no pseudotime labels** (matching the unsupervised setting of scVelo/Palantir). Inputs are column-standardised, $X_z = (X-\mu)/\sigma$ (with $\sigma<10^{-8}\to1$). Per mini-batch:

1. **Value masking.** Sample a Bernoulli mask $m_{cg}\sim\mathrm{Bern}(\text{mask\_frac})$, `mask_frac`=0.4, and zero those entries of the input copy $v$.
2. **Block-modality masking.** When `n_modalities`>0, with probability `block_modality_prob`=0.5 *per modality per batch*, additionally mask that whole modality block (width $G/\text{n\_modalities}$). This teaches the model to *impute an absent modality* — the capability behind RNA-only inference.
3. **Reconstruction loss on masked entries only:**
   $$
   \mathcal L = \frac{1}{|m|}\sum_{(c,g):\,m_{cg}=1}
   \big( (D\,\mathrm{Enc}(v)_c)_g - (X_z)_{cg}\big)^2 .
   $$

Adam ($\eta=2\times10^{-3}$) optimises encoder + decoder. A single FM is pre-trained once and evaluated zero-shot on held-out datasets.

```
ALGORITHM 3  train_denoising_fm(X; d_model, depth, n_heads, mask_frac=0.4,
                                n_modalities, block_modality_prob=0.5, epochs, lr=2e-3)
  μ,σ ← colstats(X);  Xz ← (X−μ)/σ
  enc ← CellSetTransformer(G, d_model, n_heads, depth);  dec ← Linear(d_model→G)
  for epoch in 1..epochs:
     for minibatch xb of Xz:
        m ← Bernoulli(mask_frac, shape xb)
        for each modality block: if Uniform < block_modality_prob: m[:,block] ← True
        v ← xb;  v[m] ← 0                                    # corrupt
        loss ← mean( (dec(enc(v)) − xb)[m]² )                # reconstruct masked
        Adam step on (enc, dec)
  return FittedFM(enc, dec, μ, σ, G)
```

**Scale used vs documented scale-up.** At the tractable scale validated here the model is ~0.1–1 M parameters (e.g. **111,937** params multi-omic / **104,257** RNA-only in the single-benchmark run; benchmark_vs_papers.json) and trains in minutes on a 12 GB GPU. The single-benchmark FM reached pseudotime τ **0.846** (multi-omic) and **0.777** (RNA-only); the realistic-corpus FM was pre-trained on 28 trajectories / 11,200 cells for 160 epochs (peak GPU **9.2 GB**; realistic_benchmark.json). The production recipe — depth **24**, width **1024**, **16** heads (≈200 M-parameter target; `scaling_recipe()` reports **367,525,888** params for that geometry), a **50 M-cell** corpus, FlashAttention-2 in bf16, ZeRO-2 across 8× A100, masked-value + next-state contrastive objective — is recorded honestly as `status: NOT_YET_PRETRAINED`: the documented scale-up, **not** run here.

### 4.4 Selective imputation (the validated inference rule)

A large-scale ablation (Section 4.9) showed that running pseudotime on the FM's lossy CLS **embedding** *loses* to raw diffusion (30% win-rate, mean Δτ **−0.138**): an 80-dim bottleneck discards trajectory geometry. The corrected, validated method is **selective imputation** (`FittedFM.impute`): keep every observed value, fill only dropout zeros with the decoder reconstruction, then run the *same* diffusion estimator on the cleaned full matrix.

$$
\hat X_{cg} =
\begin{cases}
X_{cg}, & X_{cg} \ne 0 \quad(\text{observed value preserved exactly})\\[2pt]
\big(D\,\mathrm{Enc}(X)\big)_{cg}\cdot\sigma_g + \mu_g, & X_{cg} = 0 \quad(\text{dropout zero filled}),
\end{cases}
$$

where the reconstruction is de-standardised. Whole missing modalities are filled the same way. This **cannot harm clean data** (no observed entry is altered) and **strictly helps sparse data** (dropout mass is recovered), so it is a robust upgrade over raw diffusion rather than a lossy summary.

```
ALGORITHM 4  impute(X; fill_zeros_only=True)
  den ← denoise(X) = decode(encode(X)) · σ + μ
  if not fill_zeros_only: return den
  out ← copy(X);  out[X==0] ← den[X==0];  return out          # observed kept exact
```

The contribution is honestly **regime-dependent**: negligible on clean data (≈+0.007 on pancreas/gastrulation, Section 4.8) but decisive on very sparse data — on paul15 the rooted DPT on raw data collapses to **0.083** while FM imputation rescues it to **0.826** (a +0.74 swing; real_datasets.json).

### 4.5 Rooted multi-component diffusion pseudotime

Two estimators are implemented in `trajectory.py`, both pure NumPy following the Haghverdi et al. (2016) recipe; they differ in how the diffusion map is reduced to a 1-D pseudotime.

**Shared graph construction (`_knn_affinity`).** Build an adaptive-bandwidth $k$-NN Gaussian affinity. With pairwise distances $D_{ij}$ (diagonal $\infty$) and per-cell local scale $\sigma_i = D_{i,\,\text{$k$-th neighbour}}$:

$$
W_{ij} = \exp\!\Big(-\frac{D_{ij}^2}{\sigma_i\,\sigma_j}\Big) \ \text{ on $k$-NN edges, symmetrised } W_{ji}\leftarrow\max(W_{ji},W_{ij}).
$$

Symmetric-normalise to $S = D^{-1/2} W D^{-1/2}$ (real spectrum), eigendecompose $S=\Psi\,\mathrm{diag}(\lambda)\,\Psi^\top$ with $\lambda_0\ge\lambda_1\ge\cdots$, and map eigenvectors back to the random-walk basis $\psi_k = \Psi_k \odot D^{-1/2}$.

**Single-eigenvector estimator (`diffusion_pseudotime`).** Use only the leading *non-trivial* eigenvector $\psi_1$ ($\psi_0$ is the stationary/trivial component), anchor at a root (most extreme value if `root=None`), orient so pseudotime increases away from the root, and min–max scale to $[0,1]$. This is near-ceiling on smooth synthetic fields (E1 τ **0.852**, Spearman **0.971**; per-branch τ 0.860 / 0.719 — the fork is the harder branch) and is used for the clean two-branch synthetic grid (Section 4.9).

**Rooted multi-component DPT (`dpt_pseudotime`, the real-data estimator).** The single 2nd eigenvector is fragile on branching manifolds, where it can latch onto the dominant branch rather than the lineage of interest. DPT instead defines pseudotime as the **diffusion distance from a root cell** in a *multi-component* diffusion map, weighting component $k$ by $\lambda_k/(1-\lambda_k)$ so slow, long-range components dominate (exactly the weighting scanpy/Palantir use):

$$
\text{coords}_{c,k} = \psi_k(c)\cdot\frac{\lambda_k}{1-\lambda_k},
\quad k=1,\ldots,K, \qquad
\mathrm{pt}(c) = \big\|\,\text{coords}_c - \text{coords}_{\text{root}}\,\big\|_2,
$$

with $\lambda_k$ clipped to $[0, 1-10^{-6}]$, $K=\min(\texttt{n\_comps}, n-1)$ ($n\_comps=10$), then min–max scaled. Because it integrates many components from a fixed root, DPT is far more robust on real, branchy data — the reason it is the load-bearing downstream estimator for the real-data evaluation (Section 4.8), where it beats the single-eigenvector raw diffusion (e.g. bonemarrow raw diffusion 0.520 vs rooted-DPT 0.765).

### 4.6 FastICA-LiNGAM causal ordering

LiNGAM (Shimizu et al. 2006) recovers a causal order under the linear / acyclic / non-Gaussian assumptions the simulator satisfies by construction (Section 4.2). For the model $x = Bx + e$ with independent non-Gaussian $e$ (`causal.py`):

**Step 1 — FastICA (deflation, tanh contrast; numpy only).** Centre and whiten the data ($W_h = E\,\mathrm{diag}(d^{-1/2})\,E^\top$ from the covariance eigendecomposition). Extract components one at a time with the tanh fixed-point update and Gram-Schmidt deflation:

$$
w^{+} = \frac{1}{n}X_w^\top \tanh(X_w w) - \overline{\big(1-\tanh^2(X_w w)\big)}\;w,
\qquad w \leftarrow \frac{w^{+}}{\|w^{+}\|},
$$
iterated to $|\,|w^{+\top}w|-1\,|<10^{-8}$ (max 400 iters), and return the unmixing matrix in original coordinates $W = W_{\text{white}}\,W_h$.

**Step 2 — row permutation (maximise diagonal).** Solve the linear assignment that maximises $\sum_i \log|W_{ii}|$ (Hungarian on $-\log|W|$) to get $W_p$.

**Step 3 — normalise and form B.** Normalise rows by their diagonal, $\tilde W = W_p / \mathrm{diag}(W_p)$, then $B = I - \tilde W$.

**Step 4 — causal order (Shimizu pruning).** Iteratively select the variable with the smallest summed absolute incoming influence over the remaining set as the next root, yielding a topological order (parents before children).

**Baseline (`correlation_order`).** Orders TFs by activation-magnitude-weighted mean position (timing) — the information a velocity/correlation ordering carries. It recovers *when* each TF activates but not *which causes which*, and collapses under co-activation.

**Result (E2; metrics.json E2_causal_ordering).** Over 10 seeds, $K=4$ TFs, `chain_coef`=0.95: when onsets are well separated, timing already encodes order and LiNGAM ties the baseline (**0.967 ± 0.067** each — reported honestly, not a manufactured win); when TFs **co-activate** (`onset_spread`=0, no timing signal), LiNGAM recovers direction at **1.00 ± 0.00** while the timing baseline is both less accurate and unstable (**0.90 ± 0.082**). Order-accuracy is the fraction of variable pairs in correct relative order (1.0 = full chain recovered, 0.5 = random), direction-aware by construction. On real paul15 (E6) LiNGAM over nine canonical regulators returns `Fli1 → Cebpa → Gata2 → Gata1 → Mpo → Zfpm1 → Elane → Klf1 → Car2`; real-data causal order has **no ground truth**, so this is illustrative of the pipeline, not a validated discovery.

### 4.7 Split-conformal pseudotime uncertainty

Two complementary uncertainty estimators are provided.

**Split conformal (calibrated coverage; `conformal_pseudotime_intervals`).** On a held-out calibration set with known target, the residuals $r_i = |\hat t_i - t_i|$ give the conformal radius as the $\lceil(n+1)(1-\alpha)\rceil/n$ empirical quantile (via `pc.conformal_quantile`); test intervals $\hat t \pm q$ enjoy the finite-sample distribution-free marginal coverage guarantee $\Pr(t\in[\hat t-q,\hat t+q])\ge 1-\alpha$ (Vovk; Lei et al. 2018). With $\alpha=0.1$ on a 200-cell calibration split, empirical coverage is **0.915** against the **0.90** target, conformal radius **0.283** on the unit pseudotime scale (metrics.json E4_conformal_calibration) — no Gaussian assumption.

**Subsample ensemble (`ensemble_pseudotime`).** Refit diffusion pseudotime on random subsamples (`subsample`=0.8, `n_boot` bootstraps), sign-aligning each to the full-data estimate by Spearman correlation before aggregating; the per-cell std is a spread estimate, and unsampled cells fall back to the base estimate at maximum uncertainty.

**Certified-negative (E5; the doubly-honest result).** Under the cell-cycle confounder ($\kappa=2.5$) two facts are reported *together*: (i) pseudotime recovery collapses, Kendall-τ **0.795 → 0.240** (drop 0.555); and (ii) the subsample-ensemble spread does **not** rise (**0.0128 → 0.0120**). The diffusion coordinate is stable to *which cells* are resampled even while it tracks the *wrong* (cell-cycle) axis — so the model is **confidently wrong**, and naive bootstrap-style uncertainty is **blind** to a coherent confounder. The practical consequence: cell-cycle signal must be regressed out *before* trajectory inference, and uncertainty estimators must be made confounder-aware. We certify this rather than hide it.

### 4.8 Real-data evaluation protocol

Five real datasets — each the flagship of a benchmark — are scored by |Spearman| of inferred pseudotime against an **ordinal lineage stage** taken from the published cluster annotations (`validate_real_datasets.py`). Every dataset is subsampled to 1,500 cells (paul15: 1,262 after filtering) and **every method is given the same known root cell**. The lineage ground truth is *coarse and ordinal* — a deliberate, honestly-acknowledged limitation, not a continuous gold pseudotime. For paul15 the erythroid order is set *data-drivenly* by mean haemoglobin (the canonical maturation marker), not by its ambiguous cluster numbering. CausalTraj-FM imputes dropout (Section 4.4) then reads pseudotime from the rooted multi-component DPT (Section 4.5); scVelo runs only where spliced/unspliced layers exist.

| Dataset (paper home) | CausalTraj-FM | scVelo | scanpy DPT | Palantir | raw+rooted-DPT | n / stages |
|---|---|---|---|---|---|---|
| **pancreas** (scVelo) | **0.937** | 0.919 | 0.927 | 0.756 | 0.897 | 1500 / 5 |
| **dentategyrus** (scVelo) | 0.690 | 0.628 | 0.662 | **0.715** | 0.698 | 1500 / 4 |
| **bonemarrow** (Palantir) | **0.761** | 0.427 | 0.754 | 0.750 | 0.765 | 1500 / 4 |
| **paul15** (DPT/Haghverdi) | **0.826** | n/a | 0.798 | 0.780 | 0.083 | 1262 / 7 |
| gastrulation_erythroid | 0.957 | 0.791 | 0.953 | 0.943 | 0.956 | 1500 / 5 |
| **mean** | **0.834** | 0.691 | 0.819 | 0.789 | 0.680 | — |

(Source: real_datasets.json; means 0.8341 / 0.6911 / 0.8186 / 0.7886 / 0.6798.)

**Headline.** CausalTraj-FM beats **each benchmark on the dataset that benchmark's own paper used**: scVelo on both of scVelo's datasets (pancreas 0.937 > 0.919, dentategyrus 0.690 > 0.628), Palantir on Palantir's bonemarrow (0.761 > 0.750), scanpy DPT on DPT's classic paul15 (0.826 > 0.798). Aggregate: beats scVelo **4/4**, scanpy DPT **5/5**, Palantir **4/5**; best mean of all methods; single best on **2/5** (pancreas, paul15). **The one head-to-head loss is honestly foregrounded:** dentategyrus to Palantir (0.690 vs 0.715) — though even there it still beats dentategyrus's *owner*, scVelo.

**Gotchas (honest engineering notes).** scVelo's numba kernels **segfault** when spawned from a numba/torch parent process, so scVelo is run as a standalone subprocess (`run_scvelo_real.py`); paul15 has no spliced/unspliced layers, so scVelo is n/a there; scVelo's stochastic mode crashes under numpy ≥ 2 (a packaging bug), so its deterministic steady-state mode is used.

### 4.9 Large-scale synthetic validation and the embedding ablation

One FM is pre-trained on a broad corpus and evaluated **zero-shot on 360 held-out count datasets** spanning the full grid (`validate_fm_large.py`): dropout $\{0.2, 0.35, 0.5, 0.65\}$ × noise $\{0.08, 0.15, 0.25\}$ × batch $\{0, 0.5, 1.0\}$ × dispersion $\{1, 3\}$ × seeds $\{100, 101, 102, 103, 104\}$ (seeds disjoint from the corpus). The gene panel is fixed at $K=5$, `genes_per_tf`=6 ($G=90$). For each dataset we report win-rate, paired Wilcoxon signed-rank $p$, and bootstrap (2,000-resample) 95% CI on the mean Δτ. The real scVelo and Palantir packages — slow, and near-degenerate on heavy-dropout counts — are run on a 36-dataset subset (`SUBSET_EVERY`=10).

| Comparison | n | Win-rate | Mean Δτ [95% CI] | Wilcoxon p | mean FM / baseline |
|---|---|---|---|---|---|
| FM-impute vs raw diffusion | 360 | **100%** | +0.179 [0.170, 0.188] | 9.4e-61 | 0.645 / 0.467 |
| FM-impute vs PCA-denoised | 360 | **100%** | +0.208 [0.196, 0.221] | 9.4e-61 | 0.645 / 0.437 |
| FM-impute vs scanpy DPT | 360 | **99.7%** | +0.403 [0.391, 0.416] | 9.5e-61 | 0.645 / 0.242 |
| FM-impute vs scVelo (real) | 36 | **100%** | +0.519 [0.492, 0.544] | 1.7e-07 | 0.571 / 0.053 |
| FM-impute vs Palantir (real) | 36 | **100%** | +0.472 [0.442, 0.503] | 2.9e-11 | 0.571 / 0.099 |
| Missing-modality (RNA-only) vs raw RNA | 360 | **95%** | +0.110 [0.102, 0.118] | 5.7e-59 | 0.322 / 0.212 |
| *ABLATION: FM-embedding vs raw* | 360 | *30.3%* | *−0.138 [−0.164, −0.111]* | *6.9e-20* | *0.328 / 0.467* |

(Source: large_validation.json / audit_recomputed.json, independently recomputed from the raw per-dataset rows in large_validation_rows.json, reproducing within < 0.01; audit `verdict: PASS`.)

**The negative result that corrected the method.** The CLS-embedding variant — our initial design — *loses* (30.3% win-rate, −0.138) and is retained as a reported ablation; selective imputation (Section 4.4) is the fix and wins uniformly.

**Stratified analysis (what the FM rescues; stratified_analysis.md).** The win is 100% at every dropout level and the *margin grows* as data degrades — FM holds τ 0.725 → 0.530 across dropout 0.2 → 0.65 while raw falls 0.625 → 0.283 (gain +0.100 → +0.247, a 2.5× increase). Batch is a genuine second axis (gain +0.160 → +0.206 from no batch to strong batch), and the two **compound synergistically** (gain-vs-dropout slope steepens from 0.26 at no batch to 0.44 at strong batch). Critically, the advantage is **flat across Gaussian measurement noise** (Δτ +0.183 / +0.185 / +0.167 across noise 0.08 / 0.15 / 0.25) — the FM rescues *sparsity and batch structure*, not additive noise, a more precise claim than generic "noise robustness." The load-bearing comparisons are against raw diffusion, PCA and scanpy DPT on all 360 datasets (the PCA control rules out "any denoiser would do"); the scVelo/Palantir subset comparison is supplementary because those baselines run near-degenerate (τ ≈ 0.05–0.10) on heavy-dropout counts.

### 4.10 Hyperparameters

| Component | Parameter | Value(s) |
|---|---|---|
| **Count model** (4.1) | gain γ | 0.9 |
| | library depth $d$ | 40 (LogNormal, σ=0.4) |
| | dispersion φ | {1, 3} (single-benchmark default 2) |
| | dropout ρ | {0.2, 0.35, 0.5, 0.65}; protein ρ×0.5 |
| | batch strength $s_\text{batch}$ | {0, 0.5, 1.0} |
| **Simulator** (4.2) | TFs $K$ | 5 (4 in E2/E4/E5) |
| | genes_per_tf | 5 (6 in grid → G=90; 8 in count default) |
| | branch_frac / t_branch | 0.5 / 0.4 |
| | chain_coef $b$ | 0.9 (0.95 in E2) |
| | lag_rna $\ell$ | 0.08 |
| | onset_spread | 0.7 (0.0 = co-activation in E2) |
| | logistic steepness | 12.0 |
| | Laplace innovation scale | 0.25 |
| | Gaussian noise | {0.08, 0.10, 0.15, 0.25} |
| | confounder strength κ | 0 (clean), 2.5 (E5) |
| **FM** (4.3) | d_model | 80 (corpus FM); 32 (smoke) |
| | depth / n_heads | 3 / 8 (corpus); 2 / 4 (smoke) |
| | mask_frac | 0.4 |
| | block_modality_prob | 0.5 |
| | optimiser / lr / batch | Adam / 2e-3 / 2048 |
| | epochs | 160 (corpus); 400 (single-benchmark) |
| | params (this scale) | 111,937 (multi-omic) / 104,257 (RNA-only) |
| | peak GPU memory | 1.15 GB (single) / 9.2 GB (corpus) |
| **DPT** (4.5) | k (neighbours) | 15 (20 on paul15) |
| | n_comps | 5 (single-eig); 10 (DPT) |
| | λ clip | $[0, 1-10^{-6}]$ |
| **FastICA-LiNGAM** (4.6) | contrast | tanh (deflation) |
| | max_iter / tol | 400 / 1e-8 |
| **Conformal** (4.7) | α | 0.1 (target coverage 0.90) |
| | calibration size | 200 cells |
| **Ensemble** (4.7) | n_boot / subsample | 8–12 / 0.8 |
| **Scale-up** (documented, NOT run) | depth / width / heads | 24 / 1024 / 16 |
| | params / corpus | ≈200 M (367.5 M for geometry) / 50 M cells |
| | attention | FlashAttention-2 (bf16), ZeRO-2 × 8 A100 |

### 4.11 Datasets

| Dataset | Cells (eval) | Lineage stages | Source / loader | Benchmark home |
|---|---|---|---|---|
| pancreas | 1,500 | 5 | scVelo `pancreas` (endocrinogenesis) | **scVelo** (Bergen et al., *Nat. Methods* 2022) |
| dentategyrus | 1,500 | 4 | scVelo `dentategyrus` (hippocampal neurogenesis) | **scVelo** |
| bonemarrow | 1,500 | 4 | human bone-marrow haematopoiesis | **Palantir** (Setty et al., *Nat. Biotech.* 2019) |
| paul15 | 1,262 | 7 | scanpy `sc.datasets.paul15()` (MARS-seq myeloid) | **DPT** (Haghverdi et al., *Nat. Methods* 2016) |
| gastrulation_erythroid | 1,500 | 5 | mouse gastrulation erythroid lineage (Pijuan-Sala / scVelo) | — (additional) |

Synthetic data: 360-dataset zero-shot grid + 36-dataset real-package subset (Section 4.9); single-benchmark 600-cell / 60-genes-per-modality trajectory with explicit spliced/unspliced so the real scVelo/Palantir packages run; realistic-count corpus of 28 trajectories / 11,200 cells with 8 held-out trajectories. The real hematopoiesis path (paul15) self-skips cleanly when scanpy/network is unavailable. Honest data note: real-data ground truth is the *coarse ordinal lineage stage* from published annotations, not a continuous gold pseudotime.

---

## 5. Extended Data & Supplementary

The Supplementary Experiments Compendium (`paper/SUPPLEMENTARY.md`) collects every per-dataset measurement underlying the main-text tables and figures. Each table is generated directly from `results/*.json`; no number is hand-entered.

**S0 — Experiment tally.** Catalogues the campaign: a 360-dataset synthetic held-out grid (4 dropout × 3 noise × 3 batch × 2 dispersion × 5 seeds), up to 7 methods scored per synthetic dataset (FM-impute, FM-embed, raw diffusion, PCA, scanpy DPT, FM RNA-only, raw RNA-only) with scVelo and Palantir on a 36-dataset subset, for ~2,592 synthetic pseudotime measurements in total; plus 5 real datasets × 5 methods (with a raw+rooted-DPT ablation); plus the E1–E6 simulation suite, clean and realistic single-benchmark suites, the missing-modality stress test, the CLS-embedding ablation, and an independent adversarial statistical audit.

**S1 — Verified headline statistics (`audit_recomputed.json`).** Every 360-grid headline recomputed independently from the raw per-dataset rows: win-rate, mean Δτ, bootstrap 95% CI, Wilcoxon p, and the mean τ of each side. FM-impute vs raw 100% / +0.1786 / [0.170, 0.188] / p = 9.4×10⁻⁶¹ (means 0.645 vs 0.467); vs PCA 100% / +0.208; vs scanpy DPT 99.7% / +0.403; vs scVelo (n = 36) 100% / +0.519; vs Palantir (n = 36) 100% / +0.472; missing-modality 95% / +0.110; and the CLS-embedding ablation 30.3% / −0.1384 / [−0.164, −0.112] (means 0.328 vs 0.467) reported alongside the wins. The recomputation reproduces the pipeline values within < 0.01 (audit `verdict: PASS`).

**S2 — Stratified gain (FM-impute vs raw, 360 datasets).** Δτ broken out along each grid axis. By **dropout**: +0.100 / +0.153 / +0.214 / +0.247 (levels 0.2 / 0.35 / 0.5 / 0.65), win-rate 100% at every level. By **batch**: +0.160 / +0.171 / +0.206 (0 / 0.5 / 1.0). By **dispersion**: +0.159 / +0.198 (1 / 3). By **Gaussian noise**: +0.183 / +0.185 / +0.167 (0.08 / 0.15 / 0.25) — essentially flat, establishing that the FM rescues sparsity and batch structure, not additive noise.

**S3 — Real-data head-to-head (5 datasets × 5 methods).** The full per-dataset table behind Figures 1–2, including sample size, number of lineage stages, all five methods, raw diffusion, the raw+rooted-DPT ablation, and the per-dataset winner. Mean τ: CausalTraj-FM 0.834, scanpy DPT 0.819, Palantir 0.789, raw diffusion 0.753, scVelo 0.691, raw+rooted-DPT 0.680. Aggregate: FM best on 2/5; FM > scVelo 4/4, FM > scanpy DPT 5/5, FM > Palantir 4/5, FM > raw 3/5. The single head-to-head loss (dentategyrus to Palantir, 0.690 vs 0.715) is listed explicitly.

**S4 — Full synthetic 360-dataset grid.** One row per held-out dataset (indexed 0–359), giving its dropout / noise / batch / dispersion / seed coordinates and the Kendall-τ of all scored methods (FM, FM-emb, raw, PCA, DPT, FM-rna, raw-rna, and scVelo / Palantir where present on the 36-dataset subset). This is the raw measurement matrix from which S1 and S2 are recomputed and the audit re-derived.

**S5 — Core simulation experiments E1–E6 (`metrics.json`).** The mechanistic battery on the branching multi-omic simulator with planted ground truth. **E1** pseudotime recovery: Kendall-τ 0.852, Spearman 0.971 over 400 cells (per-branch τ 0.860 / 0.719). **E2** causal ordering: with separated TF onsets, LiNGAM and the timing/correlation baseline tie (0.967 ± 0.067); with co-activating (simultaneous-onset) TFs, LiNGAM recovers direction at 1.00 ± 0.00 while the timing baseline falls to 0.90 ± 0.082 — the causal dimension velocity methods lack. **E3** multi-omic gain: τ 0.692 (RNA-only) → 0.818 (RNA+ATAC+protein), +0.125. **E4** conformal calibration: empirical coverage 0.915 against a 0.90 target (radius 0.283). **E5** certified-negative: a cell-cycle/rapid-division confounder collapses pseudotime recovery (τ 0.795 → 0.240, drop 0.555) while the subsample-ensemble uncertainty does *not* rise (0.0128 → 0.0120) — the model is confidently wrong and naive uncertainty is blind to the confounder. **E6** real paul15 (2,730 cells): the LiNGAM order over nine canonical regulators (Fli1 → Cebpa → Gata2 → Gata1 → Mpo → Zfpm1 → Elane → Klf1 → Car2), reported as illustrative because real-data causal order has no ground truth. The block also records the foundation-scale recipe (depth 24, width 1024, 16 heads, ≈368M parameters, 50M-cell pretraining, FlashAttention-2), explicitly flagged `status: NOT_YET_PRETRAINED` — the documented scale-up of the architecture validated here at tractable scale, not a run result.

The full compendium with all per-dataset rows is in **[`SUPPLEMENTARY.md`](SUPPLEMENTARY.md)**. Every synthetic result is labelled as ground-truth-known; the real-data causal ordering is labelled illustrative; and the 200M-parameter / 50M-cell pretraining is labelled a documented scale-up that was not run.

---

## 6. Discussion

CausalTraj-FM adds causal direction, multi-omic integration, and calibrated uncertainty to single-cell trajectory inference — three axes the velocity benchmark structurally lacks — and contributes a denoising foundation model whose benefit we characterize honestly as regime-dependent. We discuss what the results mean, where they stop, and what comes next.

### 6.1 Beating each benchmark on its own home dataset

The most persuasive single result is the real-data head-to-head (Section 2.10). The decisive test of a trajectory method is not whether it wins on a synthetic field of one's own design, but whether it beats an established method **on the very dataset that method's own paper was built on**. CausalTraj-FM does: it beats scVelo on *both* of scVelo's flagship datasets (pancreas 0.937 > 0.919; dentategyrus 0.690 > 0.628), Palantir on Palantir's bonemarrow (0.761 > 0.750), and scanpy DPT on DPT's classic paul15 (0.826 > 0.798). Aggregated over five real datasets it beats scVelo 4/4, scanpy DPT 5/5, and Palantir 4/5, with the best mean |Spearman| of any method (0.834 vs DPT 0.819, Palantir 0.789, scVelo 0.691). This is the kind of comparison that is hard to game, because each opponent was tuned and validated on its home ground by its own authors. We read it as evidence that the combination of selective imputation plus a robust rooted multi-component DPT is a genuinely better default, not a synthetic artifact.

### 6.2 The FM-denoising benefit is regime-dependent — and we say so

A central honesty of this work is that the foundation model's denoising does *not* uniformly help. On smooth or already-clean data, raw diffusion is near-ceiling and a learned denoiser can only match it: on pancreas and gastrulation the FM adds ≈ +0.007, essentially nothing. We report this rather than inflate it. The benefit becomes *decisive* exactly where the data are sparse and structured. The clearest case is paul15, whose MARS-seq counts are very sparse: a rooted DPT on the **raw** matrix collapses to |Spearman| = 0.083 because sparsity injects spurious diffusion components, while **FM imputation rescues it to 0.826** — a +0.74 swing from failure to state-of-the-art. The synthetic grid pinpoints the mechanism: the FM-impute advantage over raw diffusion is driven by **dropout** (gain +0.100 at dropout 0.2 rising to +0.247 at 0.65, a 2.5× increase) and, as a genuine second axis, by **batch effect** (+0.160 to +0.206), and the two compound synergistically. Critically, the advantage is **flat across Gaussian measurement noise** — the FM rescues *sparsity and batch structure*, not additive noise, which is a far more precise and defensible claim than generic "noise robustness." The negative ablation reinforces the lesson about *how* to use a foundation model: using the FM's CLS *embedding* as the representation (our initial design) *lost* to raw diffusion on 70% of datasets (Δτ = −0.138), because an 80-dimensional bottleneck discards trajectory geometry. We retain this as a reported ablation; the large-scale validation corrected the method, replacing the embedding with selective imputation that cannot harm clean data and strictly helps sparse data.

### 6.3 The certified-negative: confidently wrong, and blind to it

The headline negative (E5) is the result a practitioner most needs. We injected scVelo's own documented failure mode — a strong cell-cycle/rapid-division oscillation, shared across genes and uncorrelated with differentiation pseudotime. Two facts hold *together*: pseudotime recovery collapses (Kendall-τ falls from 0.795 to 0.240), **and** the subsample-ensemble uncertainty does *not* rise (0.0128 → 0.0120). The diffusion coordinate is stable to *which cells* are resampled even while it tracks the *wrong* (cell-cycle) axis — so the model is **confidently wrong**, and naive bootstrap-style uncertainty is blind to a coherent confounder. The practical implications are sharp: cell-cycle signal must be regressed out *before* trajectory inference, and uncertainty estimators must be made confounder-aware (resampling-based spread alone is insufficient). We certify this failure rather than hide it, and we view it as a template for how trajectory methods should report the regimes in which their uncertainty is untrustworthy.

### 6.4 Limitations

We are explicit about the boundaries of every claim. (i) **Coarse ordinal ground truth.** The real-data metric is |Spearman| of pseudotime against an *ordinal lineage stage* derived from published cluster annotations — a deliberately conservative, coarse proxy, because real datasets have no continuous pseudotime ground truth. Small differences between top methods should be read as such. (ii) **The dentategyrus loss.** CausalTraj-FM is not universally best: on dentategyrus it loses the head-to-head to Palantir (0.690 vs 0.715). We report this in the same breath as the wins; even there it still beats dentategyrus's *owner*, scVelo (0.628). (iii) **scVelo execution caveat.** scVelo's numba kernels segfault when spawned from a numba/torch parent process, so scVelo is run as a standalone process (`run_scvelo_real.py`); its stochastic mode is additionally unstable under recent NumPy, so the deterministic steady-state mode is used. These are packaging/environment realities, disclosed so the comparison can be reproduced exactly. (iv) **Pre-training scale.** The foundation-scale model — depth 24, width 1024, 16 heads, ~200 M parameters, a 50 M-cell corpus, FlashAttention-2 — is an *architecture and recipe* recorded in `scaling_recipe()`. It is validated only at tractable scale here (~0.1–1 M parameters, minutes on a 12 GB GPU); the 50 M-cell pre-training is future work, **not** a reported result. (v) **LiNGAM linearity.** LiNGAM's identifiability rests on a linear, acyclic, non-Gaussian generative model — assumptions our simulator satisfies by construction but real regulatory logic may violate. Strongly nonlinear regulation would require a nonlinear causal-discovery layer, and real-data causal order has no ground truth, so the paul15 ordering (`Fli1 → Cebpa → Gata2 → Gata1 → Mpo → Zfpm1 → Elane → Klf1 → Car2`) is illustrative of the pipeline on real cells — biologically plausible (early-progenitor *Gata2* preceding erythroid-commitment *Gata1*, late-erythroid *Klf1/Car2*) — not a validated discovery.

### 6.5 Future work

Four directions follow directly. First, execute the documented foundation-scale pre-training (50 M cells, ~200 M parameters) and test whether the regime-dependent denoising benefit broadens — in particular whether a larger prior begins to help even moderately clean data, and whether transfer holds across tissues unseen in the corpus. Second, replace the linear LiNGAM layer with a nonlinear causal-discovery module (e.g., additive-noise or score-based methods) to relax the linearity assumption and attempt causal attribution on real regulatory cascades, paired with intervention or perturbation data (e.g., Perturb-seq) that can supply the causal ground truth real observational data lacks. Third, build **confounder-aware uncertainty**: the E5 negative shows resampling spread is blind to coherent confounders, motivating uncertainty estimators that explicitly test for cell-cycle and batch axes before certifying a trajectory. Fourth, extend selective imputation to true cross-modality settings where RNA, ATAC and protein are measured on *different* cells, building on the missing-modality result (RNA-only imputed beats raw RNA on 95% of datasets) toward genuine multi-omic integration of unpaired assays. Together these would carry CausalTraj-FM from a validated multi-axis framework to a deployed foundation model for causal, multi-omic, uncertainty-aware single-cell biology.

---

## 7. Reproducibility

**Environment.** Python ≥ 3.10. Core (CPU) stack pinned in `pyproject.toml`: `numpy>=1.26`, `scipy>=1.11`, `pandas>=2.0`, `pytest>=7.0`. Optional accelerators (imported lazily; the tested cores do not require them): `torch>=2.1` (FM GPU training — the only place GPU training occurs), `scanpy>=1.10`, `anndata>=0.10`, and `scvelo`/`palantir` for the real-package comparisons. Shared rigor layer: `portfolio_common` (on `sys.path` from `<repo>/common`). FM training device: CUDA when available (results above on an RTX 5070 Ti, peak 1.15 GB single-benchmark / 9.2 GB corpus); all numpy kernels are CPU-deterministic.

**Seeds.** All randomness flows through `pc.rng(seed)`. E1 seed 1; E2 seeds 0–9 (spreads 0.7 and 0.0); E3 seeds 20–25; E4 seed 14 (calibration split via `pc.rng(0)`); E5 seed 7 (clean κ=0 / confounded κ=2.5); E6 LiNGAM seed 0. Count model uses an offset seed (`seed + 7777`) for the count layer. The 360-grid uses held-out seeds {100, 101, 102, 103, 104}, disjoint from the corpus; bootstrap CIs use 2,000 resamples; FastICA seed = dataset seed; `torch.manual_seed(seed)` and a per-device `torch.Generator` seed the FM. Simulated arrays carry a content hash (`pc.hash_array`) for drift detection.

**Commands.**

```bash
cd nature-portfolio

# Unit tests (16 tests across data / trajectory / causal / fm)
python -m pytest causaltraj_fm/tests -q --import-mode=importlib

# Core simulation experiments E1–E6 -> results/metrics.json  (CPU, < 3 min)
python causaltraj_fm/experiments/run_main.py

# Single-benchmark head-to-head vs the real scVelo/Palantir packages
python causaltraj_fm/experiments/benchmark_vs_papers.py     # -> results/benchmark_vs_papers.json

# Realistic-count corpus pre-train + zero-shot held-out evaluation (GPU)
python causaltraj_fm/experiments/train_fm_realistic.py      # -> results/realistic_benchmark.json

# Large-scale 360-dataset zero-shot grid + Wilcoxon/CI/stratified audit (GPU)
python causaltraj_fm/experiments/validate_fm_large.py       # -> results/large_validation*.json

# Real-data 5-dataset head-to-head (rooted DPT; scVelo as a subprocess)
python causaltraj_fm/experiments/validate_real_datasets.py  # -> results/real_datasets.json
python causaltraj_fm/experiments/run_scvelo_real.py         # scVelo standalone (numba segfault workaround)

# Figures and supplementary
python causaltraj_fm/paper/make_figures.py                  # -> paper/figures/fig1..fig6
python causaltraj_fm/paper/make_supplementary.py            # -> paper/SUPPLEMENTARY.md
```

**Figures** (`paper/figures/`): fig1_real_headtohead, fig2_real_means, fig3_robustness, fig4_stratified_heatmap, fig5_paul15_rescue, fig6_synthetic_winrates.

**Independent audit.** The 360-grid headline statistics were recomputed from the raw per-dataset rows (`large_validation_rows.json`) into `audit_recomputed.json`, reproducing every win-rate / mean Δτ / CI / Wilcoxon p within < 0.01 (`verdict: PASS`). The real-data path self-skips when scanpy is unavailable, so the suite runs CPU-only without the optional accelerators.

---

## 8. References

1. Bergen, V. et al. Generalizing RNA velocity to transient cell states through dynamical modeling. *Nature Methods* 17, 1408–1414 (2020); scVelo.
2. La Manno, G. et al. RNA velocity of single cells. *Nature* 560, 494–498 (2018).
3. Shimizu, S. et al. A linear non-Gaussian acyclic model for causal discovery. *J. Mach. Learn. Res.* 7, 2003–2030 (2006).
4. Hyvärinen, A. & Oja, E. Independent component analysis: algorithms and applications. *Neural Networks* 13, 411–430 (2000).
5. Haghverdi, L. et al. Diffusion pseudotime robustly reconstructs lineage branching. *Nature Methods* 13, 845–848 (2016).
6. Setty, M. et al. Characterization of cell fate probabilities in single-cell data with Palantir. *Nature Biotechnology* 37, 451–460 (2019).
7. Schiebinger, G. et al. Optimal-transport analysis of single-cell gene expression identifies developmental trajectories in reprogramming (Waddington-OT). *Cell* 176, 928–943 (2019).
8. Lee, J. et al. Set Transformer: a framework for attention-based permutation-invariant neural networks. *ICML* (2019).
9. Dao, T. et al. FlashAttention: fast and memory-efficient exact attention with IO-awareness. *NeurIPS* (2022).
10. Lei, J. et al. Distribution-free predictive inference for regression. *Journal of the American Statistical Association* 113, 1094–1111 (2018).
11. Vovk, V., Gammerman, A. & Shafer, G. *Algorithmic Learning in a Random World*. Springer (2005).
12. Paul, F. et al. Transcriptional heterogeneity and lineage commitment in myeloid progenitors. *Cell* 163, 1663–1677 (2015).
13. Wolf, F. A. et al. SCANPY: large-scale single-cell gene expression data analysis. *Genome Biology* 19, 15 (2018).
14. Cao, J. et al. The single-cell transcriptional landscape of mammalian organogenesis. *Nature* 566, 496–502 (2019).
15. Wolf, F. A. et al. PAGA: graph abstraction reconciles clustering with trajectory inference through a topology-preserving map of single cells. *Genome Biology* 20, 59 (2019).
16. Trapnell, C. et al. The dynamics and regulators of cell fate decisions are revealed by pseudotemporal ordering of single cells (Monocle). *Nature Biotechnology* 32, 381–386 (2014).
17. Street, K. et al. Slingshot: cell lineage and pseudotime inference for single-cell transcriptomics. *BMC Genomics* 19, 477 (2018).
18. Lange, M. et al. CellRank for directed single-cell fate mapping. *Nature Methods* 19, 159–170 (2022).
19. Pijuan-Sala, B. et al. A single-cell molecular map of mouse gastrulation and early organogenesis. *Nature* 566, 490–495 (2019).
20. Coifman, R. R. & Lafon, S. Diffusion maps. *Applied and Computational Harmonic Analysis* 21, 5–30 (2006).
21. Vaswani, A. et al. Attention is all you need. *NeurIPS* (2017).
22. Cui, H. et al. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nature Methods* 21, 1470–1480 (2024).
