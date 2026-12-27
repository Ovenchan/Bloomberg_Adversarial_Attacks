# CW-on-CW validation

Each row is a Stage 1 detector trained and tuned on CW (known-attack setting), validated from saved features without regenerating attacks or explanations. AUC is on successful CW test attacks vs all clean test images; detection is TPR at the frozen 5% clean-calibration threshold.

## V1-V3: refit, paired bootstrap and permutation null

| Dataset | Features | CW AUC, PGD-trained | CW AUC, CW-trained | Refit = saved | AUC gain [95% CI] | Detection gain, pp [95% CI] | Null AUC 95th pct | Null p |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Imagenette | Grad-CAM | 0.591 | 0.615 | yes | +0.025 [-0.004, +0.055] | +4.9 [-1.6, +12.8] | 0.561 | 0.010 |
| Imagenette | SLICE | 0.466 | 0.558 | yes | +0.091 [+0.041, +0.143] | +2.7 [-3.5, +9.6] | 0.539 | 0.010 |
| Imagenette | BELIEF | 0.419 | 0.556 | yes | +0.137 [+0.072, +0.202] | +6.5 [+0.6, +13.0] | 0.538 | 0.020 |
| Imagenette | SLICE signed | 0.607 | 0.714 | yes | +0.107 [+0.075, +0.138] | +6.3 [-3.1, +15.9] | 0.546 | 0.010 |
| Imagenette | BELIEF signed | 0.596 | 0.708 | yes | +0.111 [+0.072, +0.152] | +9.2 [-0.9, +22.9] | 0.543 | 0.010 |
| Imagenette | Confidence baseline | 0.582 | 0.742 | yes | +0.159 [+0.113, +0.202] | +4.1 [-2.2, +11.0] | 0.749 | 0.089 |
| Imagenette | ResNet pooled | 0.726 | 0.826 | yes | +0.099 [+0.074, +0.122] | +4.4 [-7.9, +19.8] | 0.535 | 0.010 |
| Imagenette | DINOv2 | 0.585 | 0.601 | yes | +0.015 [+0.000, +0.031] | +3.1 [-2.5, +8.6] | 0.517 | 0.010 |
| CIFAR-10 | ResNet pooled | 0.645 | 0.698 | yes | +0.053 [+0.022, +0.084] | +3.7 [-6.1, +15.9] | 0.527 | 0.010 |
| CIFAR-10 | DINOv2 | 0.668 | 0.674 | yes | +0.006 [-0.013, +0.024] | +1.0 [-10.9, +10.0] | 0.532 | 0.010 |

## V4-V6: matched sources, split robustness, leakage and perturbation size

| Dataset | Features | Matched sources | Gain, all matched | Gain, 80% subsamples (mean ± sd) | CW-trained better | CV AUC mean ± sd [min, max] | Partitions disjoint | Score vs CW L2 (Spearman) | Detection, smallest vs largest L2 third |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Imagenette | Grad-CAM | 320 | +0.027 | +0.023 ± 0.009 | 100% | 0.610 ± 0.025 [0.544, 0.651] | yes | +0.25 | 10% vs 36% |
| Imagenette | SLICE | 320 | +0.088 | +0.079 ± 0.016 | 100% | 0.555 ± 0.025 [0.514, 0.603] | yes | +0.14 | 8% vs 16% |
| Imagenette | BELIEF | 320 | +0.137 | +0.124 ± 0.020 | 100% | 0.554 ± 0.026 [0.497, 0.609] | yes | +0.14 | 8% vs 17% |
| Imagenette | SLICE signed | 320 | +0.107 | +0.105 ± 0.011 | 100% | 0.712 ± 0.023 [0.651, 0.752] | yes | +0.26 | 11% vs 29% |
| Imagenette | BELIEF signed | 320 | +0.109 | +0.105 ± 0.017 | 100% | 0.704 ± 0.025 [0.634, 0.753] | yes | +0.27 | 10% vs 26% |
| Imagenette | Confidence baseline | 320 | +0.101 | +0.108 ± 0.014 | 100% | 0.745 ± 0.021 [0.699, 0.791] | yes | -0.60 | 16% vs 3% |
| Imagenette | ResNet pooled | 320 | +0.090 | +0.084 ± 0.009 | 100% | 0.835 ± 0.016 [0.803, 0.867] | yes | +0.30 | 16% vs 42% |
| Imagenette | DINOv2 | 320 | +0.015 | +0.014 ± 0.002 | 100% | 0.608 ± 0.010 [0.590, 0.625] | yes | +0.25 | 7% vs 18% |
| CIFAR-10 | ResNet pooled | 235 | +0.057 | +0.053 ± 0.005 | 100% | 0.723 ± 0.024 [0.674, 0.759] | yes | +0.21 | 8% vs 20% |
| CIFAR-10 | DINOv2 | 235 | +0.024 | +0.024 ± 0.007 | 100% | 0.698 ± 0.017 [0.651, 0.722] | yes | +0.36 | 10% vs 36% |

Settings: 2000 bootstrap replicates, 100 label permutations, 10 matched 80% subsamples, 5×5-fold source-grouped CV (C fixed at the CW-trained detector's selected value).

Files: `summary.csv` (all numbers), `matched.csv`, `cv_folds.csv`, `perturbation_size.csv`, `run.json`.
