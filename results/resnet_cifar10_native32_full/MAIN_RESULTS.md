# Main results

Results from the shared fixed-1,000-image corpus. All TPRs below use the
5% clean-calibration target; actual test false-alarm rates can differ.

## Stage 1: PGD-only training

| Test attack | AUC | Detection rate | Clean false alarms | Mean noise false alarms |
| --- | ---: | ---: | ---: | ---: |
| pgd | 1.0000 | 100.00% | 4.86% | 46.50% |
| apgd | 1.0000 | 100.00% | 4.86% | 46.50% |
| cw | 0.6670 | 18.63% | 4.86% | 46.50% |
| patch | 0.9019 | 63.70% | 4.86% | 46.50% |
| fgsm | 0.9361 | 67.93% | 4.86% | 46.50% |

## Stage 2: held-out attack detection

Means over three seeds; compare arms within the same held-out attack.

| Held out | Training arm | N clean + N attacked | AUC | Detection rate | Clean false alarms | Mean noise false alarms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| apgd | mixture | 1000 + 1000 | 0.9946 | 97.69% | 4.48% | 27.25% |
| apgd | pgd_only | 1000 + 1000 | 0.9999 | 99.97% | 4.54% | 32.50% |
| cw | mixture | 1000 + 1000 | 0.6378 | 13.65% | 4.93% | 20.83% |
| cw | pgd_only | 1000 + 1000 | 0.6634 | 17.10% | 5.11% | 39.00% |
| patch | mixture | 1000 + 1000 | 0.8628 | 50.66% | 4.10% | 31.75% |
| patch | pgd_only | 1000 + 1000 | 0.9447 | 75.54% | 5.09% | 34.00% |

## Interpretation

- apgd: mixture minus matched PGD-only changes AUC by -0.0053, detection by -2.28 percentage points, and clean false alarms by -0.07 percentage points.
- cw: mixture minus matched PGD-only changes AUC by -0.0255, detection by -3.45 percentage points, and clean false alarms by -0.18 percentage points.
- patch: mixture minus matched PGD-only changes AUC by -0.0819, detection by -24.88 percentage points, and clean false alarms by -0.98 percentage points.

Stage 2 PGD-only is retrained on the matched pool; it is not a copy of Stage 1.
These means alone do not establish statistical significance. Review the primary-seed
paired-bootstrap intervals separately. The recorded cross-machine prediction differences
remain an audit limitation; original cohort membership is preserved.

See [setup](SETUP.md) and [combined results](combined_results.csv).
