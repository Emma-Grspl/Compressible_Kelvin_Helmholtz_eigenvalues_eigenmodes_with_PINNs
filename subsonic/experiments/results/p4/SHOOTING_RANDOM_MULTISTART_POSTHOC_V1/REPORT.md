# Retrospective random-shooting multi-start analysis — subsonic KH

## Scope and selection policy

This is a post-hoc analysis of the three frozen random-seeded shooting campaigns (seeds 1234, 2345 and 3456) on the same TEST2000 coordinates. No solver, PINN or classical reference calculation was rerun.

For each order and budget, selection stops at the first archived attempt with `numerical_success=True`. This flag is equivalent to `stage1_certified=True` in all 6,000 source rows. The selection step does not read `ci_ref`, spectral errors, modal errors or scientific success. Original and post-hoc-corrected scientific classes are applied only after selection.

Original numerical certification required a finite stage-1 mismatch below `1e-4`, a root in `[0.001,1.0]`, a successful finite stage-2 amplitude mismatch below `1e-2`, and successful modal reconstruction. In these frozen rows, the stage-1 and full numerical-success flags coincide exactly.

## Source campaign audit

| Seed | Rows | Numerically certified | Original joint success | Rescored | Final joint success |
|---:|---:|---:|---:|---:|---:|
| 1234 | 2000 | 1800 | 1733 | 66 | 1799 |
| 2345 | 2000 | 1774 | 1706 | 68 | 1774 |
| 3456 | 2000 | 1791 | 1719 | 71 | 1790 |

The three campaigns contain identical TEST IDs, coordinates and labels in identical order. Their `ci0` values are distinct for every TEST point. The source totals are 5,158 original joint successes and 5,363 corrected joint successes over 6,000 attempts.

## Eighteen order–budget combinations

| Order | Budget | Certified | No root | Selected at 1/2/3 | Original joint | Corrected joint | Mean attempts | Estimated solve time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234-2345-3456 | 1 | 1800 | 200 | 1800/0/0 | 1733 (86.650%) | 1799 (89.950%) | 1.0000 | 6544.64 |
| 1234-2345-3456 | 2 | 1900 | 100 | 1800/100/0 | 1830 (91.500%) | 1899 (94.950%) | 1.1000 | 7094.34 |
| 1234-2345-3456 | 3 | 1942 | 58 | 1800/100/42 | 1872 (93.600%) | 1941 (97.050%) | 1.1500 | 7377.84 |
| 1234-3456-2345 | 1 | 1800 | 200 | 1800/0/0 | 1733 (86.650%) | 1799 (89.950%) | 1.0000 | 6544.64 |
| 1234-3456-2345 | 2 | 1904 | 96 | 1800/104/0 | 1833 (91.650%) | 1903 (95.150%) | 1.1000 | 7116.18 |
| 1234-3456-2345 | 3 | 1942 | 58 | 1800/104/38 | 1871 (93.550%) | 1941 (97.050%) | 1.1480 | 7375.23 |
| 2345-1234-3456 | 1 | 1774 | 226 | 1774/0/0 | 1706 (85.300%) | 1774 (88.700%) | 1.0000 | 6507.55 |
| 2345-1234-3456 | 2 | 1900 | 100 | 1774/126/0 | 1829 (91.450%) | 1900 (95.000%) | 1.1130 | 7172.10 |
| 2345-1234-3456 | 3 | 1942 | 58 | 1774/126/42 | 1871 (93.550%) | 1942 (97.100%) | 1.1630 | 7455.60 |
| 2345-3456-1234 | 1 | 1774 | 226 | 1774/0/0 | 1706 (85.300%) | 1774 (88.700%) | 1.0000 | 6507.55 |
| 2345-3456-1234 | 2 | 1898 | 102 | 1774/124/0 | 1829 (91.450%) | 1898 (94.900%) | 1.1130 | 7192.31 |
| 2345-3456-1234 | 3 | 1942 | 58 | 1774/124/44 | 1871 (93.550%) | 1942 (97.100%) | 1.1640 | 7469.18 |
| 3456-1234-2345 | 1 | 1791 | 209 | 1791/0/0 | 1719 (85.950%) | 1790 (89.500%) | 1.0000 | 6638.52 |
| 3456-1234-2345 | 2 | 1904 | 96 | 1791/113/0 | 1829 (91.450%) | 1903 (95.150%) | 1.1045 | 7250.70 |
| 3456-1234-2345 | 3 | 1942 | 58 | 1791/113/38 | 1867 (93.350%) | 1941 (97.050%) | 1.1525 | 7509.75 |
| 3456-2345-1234 | 1 | 1791 | 209 | 1791/0/0 | 1719 (85.950%) | 1790 (89.500%) | 1.0000 | 6638.52 |
| 3456-2345-1234 | 2 | 1898 | 102 | 1791/107/0 | 1825 (91.250%) | 1897 (94.850%) | 1.1045 | 7237.67 |
| 3456-2345-1234 | 3 | 1942 | 58 | 1791/107/44 | 1867 (93.350%) | 1941 (97.050%) | 1.1555 | 7514.54 |

The estimated solve time is the sum of archived `solve_total_s` values for the attempts that would have been executed before stopping. It is not a measured multi-start benchmark.

## Errors of the selected solutions

Modal counts can increase after rescoring because the correction supplies an extended reconstruction at the already selected, unchanged spectral root.

| Order | Budget | CI abs. median/P95 | Modal n original/corrected | Corrected Ep median/P95 | Corrected Eq median/P95 |
|---|---:|---:|---:|---:|---:|
| 1234-2345-3456 | 1 | 9.5220e-06 / 2.8037e-05 | 1734 / 1800 | 1.8853e-06 / 1.1878e-05 | 6.7780e-06 / 2.8326e-05 |
| 1234-2345-3456 | 2 | 9.4119e-06 / 2.7832e-05 | 1831 / 1900 | 1.9445e-06 / 1.2186e-05 | 6.7921e-06 / 2.8656e-05 |
| 1234-2345-3456 | 3 | 9.4035e-06 / 2.7699e-05 | 1873 / 1942 | 1.9674e-06 / 1.2196e-05 | 6.7935e-06 / 2.9218e-05 |
| 1234-3456-2345 | 1 | 9.5220e-06 / 2.8037e-05 | 1734 / 1800 | 1.8853e-06 / 1.1878e-05 | 6.7780e-06 / 2.8326e-05 |
| 1234-3456-2345 | 2 | 9.5309e-06 / 2.8129e-05 | 1834 / 1904 | 1.9445e-06 / 1.2217e-05 | 6.7914e-06 / 2.9311e-05 |
| 1234-3456-2345 | 3 | 9.4772e-06 / 2.8024e-05 | 1872 / 1942 | 1.9776e-06 / 1.2436e-05 | 6.7935e-06 / 2.9314e-05 |
| 2345-1234-3456 | 1 | 9.0548e-06 / 2.8070e-05 | 1706 / 1774 | 1.8524e-06 / 1.1777e-05 | 6.4634e-06 / 2.8475e-05 |
| 2345-1234-3456 | 2 | 9.0996e-06 / 2.7601e-05 | 1829 / 1900 | 1.9124e-06 / 1.2218e-05 | 6.6043e-06 / 2.8778e-05 |
| 2345-1234-3456 | 3 | 9.0978e-06 / 2.7511e-05 | 1871 / 1942 | 1.9242e-06 / 1.2251e-05 | 6.6497e-06 / 2.9137e-05 |
| 2345-3456-1234 | 1 | 9.0548e-06 / 2.8070e-05 | 1706 / 1774 | 1.8524e-06 / 1.1777e-05 | 6.4634e-06 / 2.8475e-05 |
| 2345-3456-1234 | 2 | 9.0333e-06 / 2.7677e-05 | 1829 / 1898 | 1.9105e-06 / 1.1957e-05 | 6.5865e-06 / 2.8469e-05 |
| 2345-3456-1234 | 3 | 9.0507e-06 / 2.7588e-05 | 1871 / 1942 | 1.9251e-06 / 1.2215e-05 | 6.6544e-06 / 2.8491e-05 |
| 3456-1234-2345 | 1 | 9.1809e-06 / 2.8809e-05 | 1720 / 1791 | 1.8812e-06 / 1.1968e-05 | 6.3012e-06 / 2.8485e-05 |
| 3456-1234-2345 | 2 | 9.2004e-06 / 2.8811e-05 | 1830 / 1904 | 1.9300e-06 / 1.2721e-05 | 6.4773e-06 / 2.9463e-05 |
| 3456-1234-2345 | 3 | 9.1761e-06 / 2.8772e-05 | 1868 / 1942 | 1.9424e-06 / 1.2722e-05 | 6.5123e-06 / 2.9483e-05 |
| 3456-2345-1234 | 1 | 9.1809e-06 / 2.8809e-05 | 1720 / 1791 | 1.8812e-06 / 1.1968e-05 | 6.3012e-06 / 2.8485e-05 |
| 3456-2345-1234 | 2 | 9.1621e-06 / 2.8589e-05 | 1826 / 1898 | 1.9211e-06 / 1.2412e-05 | 6.3962e-06 / 2.9319e-05 |
| 3456-2345-1234 | 3 | 9.1761e-06 / 2.7926e-05 | 1868 / 1942 | 1.9424e-06 / 1.2607e-05 | 6.4872e-06 / 2.9483e-05 |

## Summary by maximum budget

| Budget | Numerical certification rate min/mean/max (%) | Original joint rate min/mean/max (%) | Corrected joint rate min/mean/max (%) |
|---:|---:|---:|---:|
| 1 | 88.700 / 89.417 / 90.000 | 85.300 / 85.967 / 86.650 | 88.700 / 89.383 / 89.950 |
| 2 | 94.900 / 95.033 / 95.200 | 91.250 / 91.458 / 91.650 | 94.850 / 95.000 / 95.150 |
| 3 | 97.100 / 97.100 / 97.100 | 93.350 / 93.492 / 93.600 | 97.050 / 97.067 / 97.100 |

## Scientific interpretation

Allowing three archived starts raises numerical root availability from 88.700–90.000% at one start to 97.100% at three starts. The corrected joint success rate rises from 88.700–89.950% to 97.050–97.100%. The residual order dependence at budget three is expected because the protocol retains the first numerically certified root even when it later fails the reference-based scientific criteria.

The supersonic analysis used the same retrospective first-certified-stop principle, but its numerical certification, modal corrections, seeds and solver protocol are different. Its archived three-start joint rate was 85.70–85.75%; this value is a protocol comparison only and is not directly interchangeable with the subsonic rate.

## Academic wording

**Methods.** We retrospectively combined three independently seeded random-shooting campaigns on the same 2,000 test coordinates. For each of the six seed orders and budgets of one to three starts, evaluation stopped at the first numerically certified root; the classical reference and scientific acceptance metrics were applied only after selection.

**Results.** Increasing the budget from one to three starts raised the corrected joint success rate from 88.700–89.950% to 97.050–97.100% across seed orders, while retaining the first certified root irrespective of its subsequent spectral or modal accuracy.

## Limitations

- The analysis reorders stored outcomes; it is not a newly executed multi-start campaign.
- The six orders are deterministic permutations, not independent statistical replicates.
- The cost estimate combines archived per-attempt CPU timings and excludes orchestration overhead.
- Modal rescoring changes only the post-selection scientific class and never the selected seed or root.
