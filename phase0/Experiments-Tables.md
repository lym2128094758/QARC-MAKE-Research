---
title: Experiments Tables — 3,000-image stratified sample
date: 2026-12-22
status: frozen for the 3,000-image stratified sample after B5 PASS
---

# Experiments Tables

**Formal numbering map.** Figure 1 = two-layer A/E mechanism; Table 1 = L0 $H^E(1)$ ViT/RN50; Table 2 = anti-chain equality and topology split; Table 3 = M5 tradeoff; Table 4 = M6 degradation boundary; Figure 2 = certificate/verifier flow; Table 5 = verifier counts. The main sample is the frozen 3,000-image stratified random sample (seed 20261217); the old 1,020-image pilot is archived in `archive/pilot_1020/`.

## Figure 1 — Two-layer A/E audit mechanism

Draw the input image → independent readout $C$ → query bundle $Q$ → two parallel layers:

- **A layer**: fixed anchors, non-anchor $L_\infty$ budget; path check $\kappa_Q$; hidden B is empty.
- **E layer**: anchors may change with exposure cost; non-anchor $L_\infty$ budget $\tau$; L0 $H^E(1)$ primary, L1 certificate auxiliary.

Use concrete labels `Dog`, `Fox`, `Carnivore` in the example:

- A conflict: `Dog=0.85`, `Carnivore=0.40`, $\varepsilon=0.10$; $\kappa_Q=0.35$.
- E hidden: `Dog=0.40`, `Fox=0.40`, `Carnivore≤0.15`; single query changes 1 anchor, joint bundle requires 2 (L0 $e_{\{Dog,Fox\}}^{L0}=2$).

## Table 1 — L0 $H^E(1)$ across backbones

Columns: backbone; $\tau$; denominator $e_{\{q\}}^{L0}\le1$; hidden $e_Q^{L0}>1$; rate (Wilson 95% CI); L0-positive anti-chain share; topology split (anti_shared / anti_noshared / comp_shared / comp_noshared).

| Backbone | $\tau$ | Hidden / denominator | Rate [95% CI] | L0-positive anti-chain share | Topology split |
| --- | --- | --- | --- | --- | --- |
| CLIP ViT-B/32 | 0.15 | 94 / 1,780 | 5.28% [4.33%, 6.42%] | 68/94 = 72.3% | 45 / 23 / 21 / 5 |
| CLIP ViT-B/32 | 0.20 | 105 / 2,770 | 3.79% [3.14%, 4.57%] | 68/105 = 64.8% | 40 / 28 / 27 / 10 |
| CLIP ViT-B/32 | 0.30 | 41 / 2,997 | 1.37% [1.01%, 1.85%] | 26/41 = 63.4% | 22 / 4 / 7 / 8 |
| CLIP RN50 | 0.15 | 102 / 2,128 | 4.79% [3.96%, 5.79%] | 72/102 = 70.6% | 51 / 21 / 23 / 7 |
| CLIP RN50 | 0.20 | 118 / 2,841 | 4.15% [3.48%, 4.95%] | 92/118 = 78.0% | 74 / 18 / 23 / 3 |
| CLIP RN50 | 0.30 | 40 / 3,000 | 1.33% [0.98%, 1.81%] | 28/40 = 70.0% | 20 / 8 / 10 / 2 |

Footnote: RN50 is cross-architecture E-rate robustness only; the anti-chain equality check is on ViT. RN50 topology split is diagnostic/appendix only.

## Table 2 — Anti-chain equality and empirical check

Dataset/protocol: ViT-B/32, 3,000 images, 601 classes, five-fold cross-fitting, $\tau\in\{0.15,0.20,0.30\}$, anti4 bundles.

| Check | Result |
| --- | --- |
| Tested anti4 bundles (all singles feasible) | 10,547 |
| $\max\lvert e_{\{q\}}^*-\Delta_q\rvert$ | $5.55\times10^{-17}$ (fp32) |
| $\max\lvert e_Q^*-\sum_q\Delta_q\rvert$ | $5.55\times10^{-17}$ (fp32) |
| Mismatch count | 0 |
| “$\ge2$ positive gaps” vs structural joint effect (tp/fp/fn/tn) | 3 / 0 / 0 / 10,544 |
| Anti-chain L0 positives satisfying “$\ge2$ positive gaps” | 162 / 162 |

Topology split of L0 positive bundles (all families, ViT): $\tau=.15$ 45/23/21/5, $\tau=.20$ 40/28/27/10, $\tau=.30$ 22/4/7/8 (anti_shared / anti_noshared / comp_shared / comp_noshared). Among 240 L0 positives, 162 are anti-chain and 78 are comparable. The comparable bundles are handled by the general E LP; the anti-chain equality is not claimed for them.

## Table 3 — M5 tradeoff (ViT-B/32, 3,000 images, top-4)

Columns: $\tau$; mean withdrawals (ours / lowest-confidence / random); remaining-label Precision (ours / lowest-confidence / random; 95% CI); bundle coverage (ours / lowest-confidence / random); F1 (clean / ours / lowest-confidence / random); mAP (clean / ours / lowest-confidence / random).

| $\tau$ | Mean withdrawals (ours / low / rand) | Remaining Precision (ours / low / rand; 95% CI) | Bundle coverage (ours / low / rand) | F1 (clean / ours / low / rand) | mAP (clean / ours / low / rand) |
| --- | --- | --- | --- | --- | --- |
| 0.15 | 1.255 / 1.947 / 1.858 | 0.818 [0.680,0.905] / 0.811 [0.658,0.905] / 0.826 [0.731,0.918] | 36.2% / 31.9% / 26.0% | 0.5272 / 0.5267 / 0.5260 / 0.5253 | 0.8452 / 0.8468 / 0.8467 / 0.8461 |
| 0.20 | 1.152 / 1.914 / 1.774 | 0.900 [0.808,0.951] / 0.912 [0.811,0.962] / 0.893 [0.827,0.958] | 48.6% / 40.0% / 34.5% | 0.5272 / 0.5265 / 0.5252 / 0.5237 | 0.8452 / 0.8441 / 0.8441 / 0.8441 |
| 0.30 | 1.171 / 1.854 / 1.783 | 0.960 [0.805,0.993] / 1.000 [0.832,1.000] / 0.925 [0.815,1.000] | 43.9% / 31.7% / 36.5% | 0.5272 / 0.5263 / 0.5258 / 0.5255 | 0.8452 / 0.8440 / 0.8440 / 0.8443 |

Precision counts: our TP/FP = 36/8, 63/7, 24/1; lowest-confidence = 30/7, 52/5, 19/0; random = 1,223/258, 2,033/244, 894/72. Bundle coverage is the fraction of bundles whose remaining displayed labels contain at least one human-annotated label. Precision CIs are Wilson 95% for ours and lowest-confidence and a bundle-cluster bootstrap ($B=2{,}000$) for random. Random withdrawal, precision, F1, and mAP use $K=50$ randomizations per bundle; the counts 4,700/5,250/2,050 are $94/105/41$ events times $K=50$, not independent bundle counts. The intervals are wide and overlap; precision is not uniformly higher than random or lowest-confidence.

## Table 4 — M6 degradation boundary (ViT-B/32, 3,000 images)

Columns: condition; F1; mAP; top-4 unchanged; L0 $H^E(1)$ with condition-own top-4 at $\tau=.15/.20/.30$; L0 $H^E(1)$ with fixed clean top-4 at $\tau=.15/.20/.30$.

| Condition | F1 | mAP | Top-4 unchanged | Own top-4 $\tau=.15/.20/.30$ | Fixed clean top-4 $\tau=.15/.20/.30$ |
| --- | --- | --- | --- | --- | --- |
| clean | 0.5272 | 0.8452 | 3,000/3,000 | 5.28% / 3.79% / 1.37% | 5.28% / 3.79% / 1.37% |
| JPEG QF=90 | 0.5281 | 0.8435 | 2,340/3,000 | 4.39% / 3.22% / 1.20% | 4.50% / 3.29% / 1.17% |
| JPEG QF=70 | 0.5242 | 0.8483 | 1,747/3,000 | 7.03% / 6.29% / 1.84% | 7.65% / 6.29% / 2.20% |
| JPEG QF=50 | 0.5282 | 0.8464 | 1,514/3,000 | 7.22% / 5.44% / 1.80% | 7.22% / 5.33% / 1.84% |
| JPEG QF=30 | 0.5213 | 0.8464 | 1,294/3,000 | 7.32% / 5.09% / 1.83% | 6.90% / 4.95% / 1.83% |
| JPEG QF=15 | 0.5065 | 0.8411 | 964/3,000 | 11.44% / 8.13% / 2.60% | 10.24% / 7.80% / 2.67% |
| noise 0.05 | 0.5245 | 0.8412 | 1,486/3,000 | 4.84% / 3.78% / 1.40% | 4.96% / 3.60% / 1.30% |
| noise 0.10 | 0.5224 | 0.8319 | 1,113/3,000 | 4.84% / 3.56% / 1.23% | 3.97% / 3.09% / 1.07% |
| noise 0.15 | 0.5255 | 0.8330 | 864/3,000 | 3.39% / 3.26% / 1.30% | 2.68% / 2.87% / 0.90% |
| blur 0.5 | 0.5296 | 0.8435 | 2,598/3,000 | 5.00% / 3.59% / 1.20% | 5.00% / 3.55% / 1.17% |
| blur 1.0 | 0.5341 | 0.8458 | 1,890/3,000 | 5.30% / 3.64% / 1.07% | 4.84% / 3.68% / 1.00% |
| blur 2.0 | 0.5351 | 0.8468 | 1,052/3,000 | 4.43% / 2.55% / 0.60% | 4.47% / 2.86% / 0.67% |

Footnote: JPEG QF=15 gives the strongest evidence of elevated $H^E$. Moderate JPEG QF=70/50/30 give elevated point estimates and directional/partial support, with Wilson intervals overlapping clean in some cells. QF=90 does not show elevated rates; noise and blur do not support an increase; adversarial is not tested. The grid is 12 conditions by three budgets, exploratory and uncorrected for multiplicity. The primary M6 claim is JPEG-specific and bounded, not general multimedia degradation.

### Table 4b — Moderate-JPEG Wilson 95% intervals, condition-own top-4

`*` marks an interval overlapping clean at the same budget.

| Condition | $\tau=.15$ | $\tau=.20$ | $\tau=.30$ |
| --- | --- | --- | --- |
| clean | 5.28% [4.33,6.42] | 3.79% [3.14,4.57] | 1.37% [1.01,1.85] |
| JPEG QF=70 | 7.03% [5.89,8.38]* | 6.29% [5.44,7.27] | 1.84% [1.41,2.38]* |
| JPEG QF=50 | 7.22% [6.08,8.56]* | 5.44% [4.65,6.35] | 1.80% [1.38,2.34]* |
| JPEG QF=30 | 7.32% [6.17,8.67]* | 5.09% [4.33,5.98]* | 1.83% [1.41,2.38]* |
| JPEG QF=15 | 11.44% [9.96,13.11] | 8.13% [7.16,9.22] | 2.60% [2.09,3.24] |

### Table 4c — Moderate-JPEG Wilson 95% intervals, fixed clean top-4

`*` marks an interval overlapping clean at the same budget.

| Condition | $\tau=.15$ | $\tau=.20$ | $\tau=.30$ |
| --- | --- | --- | --- |
| clean | 5.28% [4.33,6.42] | 3.79% [3.14,4.57] | 1.37% [1.01,1.85] |
| JPEG QF=70 | 7.65% [6.45,9.05] | 6.29% [5.44,7.27] | 2.20% [1.73,2.79]* |
| JPEG QF=50 | 7.22% [6.08,8.56]* | 5.33% [4.55,6.24]* | 1.84% [1.41,2.38]* |
| JPEG QF=30 | 6.90% [5.79,8.22]* | 4.95% [4.20,5.82]* | 1.83% [1.41,2.38]* |
| JPEG QF=15 | 10.24% [8.83,11.83] | 7.80% [6.85,8.87] | 2.67% [2.15,3.31] |

## Figure 2 / Table 5 — Certificate and verifier flow

Flow:

1. Fixed-anchor A audit: $\kappa_Q$ path check and $d_Q^*$ LP (theoretical boundary).
2. E-L0: subset enumeration over $S\subseteq Q$; feasibility LP for each $S$; exact $e_Q^{L0}$ and minimal changed-anchor sets.
3. E-L0 minimal withdrawal: re-solve after removing anchors (removed anchors become non-anchors); exact minimal retraction.
4. E-L1 dual certificate: min-exposure LP → $\lambda\ge0$, $A^\top\lambda=-c$, $-\lambda^\top b=e_Q$; accept only if verifier confirms lower bound $>\delta$.

Verifier results (3,000-image sample):

- L0 independent verifier: **240/240** events pass; no failures.
- L1 independent verifier: **86/86** certificates pass; max $\lVert A^\top\lambda+c\rVert=0$, max gap $4.44\times10^{-16}$, min lower bound $0.1502927>0.15$.
- Empirical observation (not theorem): among the 240 L0 positive bundles (188 unique images), minimal withdrawal $=e_Q^{L0}-1$ in **240/240** cases; the general lower bound is proved, the matching upper bound is not automatic.

