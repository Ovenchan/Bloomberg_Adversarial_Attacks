# Main results

Results from the shared fixed-1,000-image corpus. All TPRs below use the
5% clean-calibration target; actual test false-alarm rates can differ.

## Stage 1: PGD-only training

| Test attack | AUC | Detection rate | Clean false alarms | Mean noise false alarms |
| --- | ---: | ---: | ---: | ---: |
| pgd | 1.0000 | 100.00% | 4.60% | 4.00% |
| apgd | 0.9998 | 99.84% | 4.60% | 4.00% |
| cw | 0.7399 | 27.45% | 4.60% | 4.00% |
| patch | 0.9810 | 91.13% | 4.60% | 4.00% |
| fgsm | 0.9375 | 67.99% | 4.60% | 4.00% |

## Stage 2: held-out attack detection

Means over three seeds; compare arms within the same held-out attack.

| Held out | Training arm | N clean + N attacked | AUC | Detection rate | Clean false alarms | Mean noise false alarms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| apgd | mixture | 769 + 769 | 0.9994 | 99.71% | 4.68% | 9.25% |
| apgd | pgd_only | 769 + 769 | 0.9999 | 99.92% | 4.03% | 5.50% |
| cw | mixture | 770 + 770 | 0.7280 | 29.34% | 6.31% | 8.83% |
| cw | pgd_only | 770 + 770 | 0.7783 | 26.44% | 4.53% | 7.00% |
| patch | mixture | 1000 + 1000 | 0.9598 | 72.82% | 3.62% | 6.67% |
| patch | pgd_only | 1000 + 1000 | 0.9745 | 86.39% | 4.60% | 7.00% |

## Interpretation

- apgd: mixture minus matched PGD-only changes AUC by -0.0005, detection by -0.21 percentage points, and clean false alarms by +0.65 percentage points.
- cw: mixture minus matched PGD-only changes AUC by -0.0503, detection by +2.90 percentage points, and clean false alarms by +1.77 percentage points.
- patch: mixture minus matched PGD-only changes AUC by -0.0147, detection by -13.57 percentage points, and clean false alarms by -0.98 percentage points.

Stage 2 PGD-only is retrained on the matched pool; it is not a copy of Stage 1.
These means alone do not establish statistical significance. Review the primary-seed
paired-bootstrap intervals separately. The recorded cross-machine prediction differences
remain an audit limitation; original cohort membership is preserved.

See [setup](SETUP.md) and [combined results](combined_results.csv).
