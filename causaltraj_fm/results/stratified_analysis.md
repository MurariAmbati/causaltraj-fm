# CausalTraj-FM (P4) — Stratified Per-Condition Analysis

Recomputed independently from `large_validation_rows.json` (n=360 datasets;
4 dropout × 3 noise × 3 batch × 2 dispersion × 5 seeds).
Tau = |Kendall-tau| to ground-truth pseudotime (higher better).
FM-impute is the primary method; gains shown vs raw diffusion (`fm-raw`) and vs scanpy DPT (`fm-dpt`).

**Overall:** FM=0.6453, raw=0.4667, DPT=0.2422 — mean gain vs raw **+0.1786**, vs DPT **+0.4031**.
Win-rate vs raw 100% (360/360), vs DPT 99.7%. Wilcoxon p < 1e-60 for both.
(Matches claimed summary exactly: mean_ours 0.6453, mean_them 0.4667, gain 0.1786.)

## By dropout (the manuscript's noted driver — confirmed dominant)
| dropout | n  | FM tau | raw tau | fm−raw  | fm−dpt  |
|---------|----|--------|---------|---------|---------|
| 0.20    | 90 | 0.7250 | 0.6248  | +0.1002 | +0.3062 |
| 0.35    | 90 | 0.6897 | 0.5367  | +0.1530 | +0.4194 |
| 0.50    | 90 | 0.6361 | 0.4220  | +0.2141 | +0.4715 |
| 0.65    | 90 | 0.5303 | 0.2832  | +0.2471 | +0.4155 |

Gain vs raw grows monotonically with dropout (+0.100 → +0.247, 2.5×). Raw collapses
under dropout (0.625 → 0.283) while FM degrades gracefully (0.725 → 0.530).

## By noise (essentially flat — does NOT modulate the advantage)
| noise | n   | FM tau | raw tau | fm−raw  | fm−dpt  |
|-------|-----|--------|---------|---------|---------|
| 0.08  | 120 | 0.6493 | 0.4662  | +0.1832 | +0.3922 |
| 0.15  | 120 | 0.6455 | 0.4601  | +0.1854 | +0.4286 |
| 0.25  | 120 | 0.6411 | 0.4739  | +0.1672 | +0.3886 |

Gain is flat across noise (Δ ≈ 0.018). Gaussian measurement noise is not what FM rescues.

## By batch effect (second real modulator)
| batch | n   | FM tau | raw tau | fm−raw  | fm−dpt  |
|-------|-----|--------|---------|---------|---------|
| 0.0   | 120 | 0.6613 | 0.5015  | +0.1597 | +0.3967 |
| 0.5   | 120 | 0.6527 | 0.4822  | +0.1705 | +0.4149 |
| 1.0   | 120 | 0.6220 | 0.4163  | +0.2056 | +0.3977 |

Gain rises with batch severity (+0.160 → +0.206). Strong batch hurts raw (0.502 → 0.416)
more than FM (0.661 → 0.622) — FM partially absorbs batch confounding.

## By dispersion (modest modulator)
| dispersion | n   | FM tau | raw tau | fm−raw  | fm−dpt  |
|------------|-----|--------|---------|---------|---------|
| 1.0        | 180 | 0.6079 | 0.4489  | +0.1590 | +0.3847 |
| 3.0        | 180 | 0.6827 | 0.4845  | +0.1982 | +0.4215 |

Higher dispersion (more count overdispersion / structure) gives a larger FM gain
(+0.159 → +0.198) and higher absolute FM tau.

## 2-way interaction: dropout × batch (synergistic)
Mean fm−raw per cell:
| dropout \ batch | 0.0    | 0.5    | 1.0    |
|-----------------|--------|--------|--------|
| 0.20            | +0.1005| +0.0992| +0.1010|
| 0.35            | +0.1403| +0.1549| +0.1638|
| 0.50            | +0.1808| +0.1888| +0.2727|
| 0.65            | +0.2172| +0.2390| +0.2850|

The dropout slope of the gain steepens with batch: **+0.260 / unit dropout at batch=0
→ +0.440 at batch=1.0** (1.7×). Batch effects amplify the dropout advantage — the two
degradations compound, and FM rescues the compound case best.

- **Largest advantage:** high dropout (0.65) + strong batch (1.0): FM 0.466 vs raw 0.181, gain **+0.285** (n=30).
- **Smallest advantage:** low dropout (0.20) + no batch: FM 0.730 vs raw 0.629, gain **+0.101** (n=30).

## dropout × dispersion (additive, mild)
| dropout \ disp | 1.0    | 3.0    |
|----------------|--------|--------|
| 0.20           | +0.0818| +0.1186|
| 0.35           | +0.1344| +0.1716|
| 0.50           | +0.1924| +0.2358|
| 0.65           | +0.2274| +0.2668|

Dispersion shifts the gain up by a roughly constant ~+0.04 at every dropout level
(slopes 0.330 vs 0.339) — additive, not interacting.

## dropout × noise (no interaction; mild attenuation at extreme)
| dropout \ noise | 0.08   | 0.15   | 0.25   |
|-----------------|--------|--------|--------|
| 0.20            | +0.1017| +0.0992| +0.0998|
| 0.35            | +0.1501| +0.1575| +0.1515|
| 0.50            | +0.2190| +0.2204| +0.2029|
| 0.65            | +0.2620| +0.2645| +0.2147|

Only at the most extreme dropout (0.65) does the highest noise (0.25) slightly blunt the
gain (+0.262 → +0.215). Otherwise noise is inert.

## Summary
Dropout is the dominant driver of the FM advantage; **batch effect is the second real
modulator and it interacts with dropout synergistically** (slope 0.26→0.44). Dispersion
adds a small additive boost. Noise is essentially inert. The FM wins biggest exactly where
the data is worst — high dropout combined with strong batch confounding.
