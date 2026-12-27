# Main results

Results from the shared fixed-1,000-image corpus. All TPRs below use the
5% clean-calibration target; actual test false-alarm rates can differ.

## Stage 1: PGD-only training

| Test attack | AUC | Detection rate | Clean false alarms | Mean noise false alarms |
| --- | ---: | ---: | ---: | ---: |
| pgd | 0.9480 | 68.95% | 4.24% | 24.75% |
| apgd | 0.9500 | 70.76% | 4.24% | 24.75% |
| cw | 0.5907 | 6.22% | 4.24% | 24.75% |
| patch | 0.5809 | 8.14% | 4.24% | 24.75% |
| fgsm | 0.9646 | 79.44% | 4.24% | 24.75% |

## Stage 2: held-out attack detection

Means over three seeds; compare arms within the same held-out attack.

| Held out | Training arm | N clean + N attacked | AUC | Detection rate | Clean false alarms | Mean noise false alarms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| apgd | mixture | 769 + 769 | 0.8977 | 57.70% | 6.16% | 18.50% |
| apgd | pgd_only | 769 + 769 | 0.9465 | 69.21% | 3.88% | 22.50% |
| cw | mixture | 770 + 770 | 0.5731 | 9.05% | 6.47% | 23.33% |
| cw | pgd_only | 770 + 770 | 0.5862 | 6.45% | 3.88% | 22.50% |
| patch | mixture | 1000 + 1000 | 0.5845 | 11.10% | 5.54% | 29.17% |
| patch | pgd_only | 1000 + 1000 | 0.5856 | 11.66% | 5.32% | 27.75% |

## Interpretation

- apgd: mixture minus matched PGD-only changes AUC by -0.0489, detection by -11.51 percentage points, and clean false alarms by +2.28 percentage points.
- cw: mixture minus matched PGD-only changes AUC by -0.0132, detection by +2.59 percentage points, and clean false alarms by +2.59 percentage points.
- patch: mixture minus matched PGD-only changes AUC by -0.0012, detection by -0.57 percentage points, and clean false alarms by +0.22 percentage points.

Stage 2 PGD-only is retrained on the matched pool; it is not a copy of Stage 1.
These means alone do not establish statistical significance. Review the primary-seed
paired-bootstrap intervals separately. The recorded cross-machine prediction differences
remain an audit limitation; original cohort membership is preserved.

See [setup](SETUP.md) and [combined results](combined_results.csv).
