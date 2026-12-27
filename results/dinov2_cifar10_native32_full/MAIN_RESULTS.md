# Main results

Results from the shared fixed-1,000-image corpus. All TPRs below use the
5% clean-calibration target; actual test false-alarm rates can differ.

## Stage 1: PGD-only training

| Test attack | AUC | Detection rate | Clean false alarms | Mean noise false alarms |
| --- | ---: | ---: | ---: | ---: |
| pgd | 0.9984 | 99.63% | 4.66% | 85.25% |
| apgd | 0.9982 | 99.44% | 4.66% | 85.25% |
| cw | 0.7128 | 25.67% | 4.66% | 85.25% |
| patch | 0.5676 | 6.96% | 4.66% | 85.25% |
| fgsm | 0.9996 | 99.96% | 4.66% | 85.25% |

## Stage 2: held-out attack detection

Means over three seeds; compare arms within the same held-out attack.

| Held out | Training arm | N clean + N attacked | AUC | Detection rate | Clean false alarms | Mean noise false alarms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| apgd | mixture | 1000 + 1000 | 0.9874 | 93.33% | 4.55% | 70.83% |
| apgd | pgd_only | 1000 + 1000 | 0.9966 | 98.39% | 4.86% | 79.75% |
| cw | mixture | 1000 + 1000 | 0.6588 | 16.55% | 4.85% | 70.42% |
| cw | pgd_only | 1000 + 1000 | 0.6895 | 21.93% | 4.69% | 82.25% |
| patch | mixture | 1000 + 1000 | 0.5275 | 4.42% | 4.79% | 77.58% |
| patch | pgd_only | 1000 + 1000 | 0.5153 | 3.98% | 4.57% | 79.25% |

## Interpretation

- apgd: mixture minus matched PGD-only changes AUC by -0.0092, detection by -5.06 percentage points, and clean false alarms by -0.30 percentage points.
- cw: mixture minus matched PGD-only changes AUC by -0.0308, detection by -5.39 percentage points, and clean false alarms by +0.16 percentage points.
- patch: mixture minus matched PGD-only changes AUC by +0.0122, detection by +0.43 percentage points, and clean false alarms by +0.22 percentage points.

Stage 2 PGD-only is retrained on the matched pool; it is not a copy of Stage 1.
These means alone do not establish statistical significance. Review the primary-seed
paired-bootstrap intervals separately. The recorded cross-machine prediction differences
remain an audit limitation; original cohort membership is preserved.

See [setup](SETUP.md) and [combined results](combined_results.csv).
