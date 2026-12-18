# Tables numerical validation

| ID | Table | Placement | Source/hash checked | Recount | Units/rounding | Missing-data rule | CSV/MD/TeX concordance | Status |
|---|---|---|---|---|---|---|---|---|
| T01 | T01_PHYSICAL_PROBLEMS | main | yes, manifest | passed | explicit | never zero-filled | generated from one row object | PASS |
| T02 | T02_ARCHITECTURES_ATLASES | main | yes, manifest | passed | explicit | never zero-filled | generated from one row object | PASS |
| T03 | T03_NUMERICAL_PROTOCOLS | main | yes, manifest | passed | explicit | never zero-filled | generated from one row object | PASS |
| T04 | T04_SCIENTIFIC_METRICS | main | yes, manifest | passed | explicit | never zero-filled | generated from one row object | PASS |
| T05 | T05_SUBSONIC_RESULTS | main | yes, manifest | passed | explicit | never zero-filled | generated from one row object | PASS |
| T06 | T06_SUPERSONIC_RESULTS | main | yes, manifest | passed | explicit | never zero-filled | generated from one row object | PASS |
| T07 | T07_METHOD_COMPARISON | main | yes, manifest | passed | explicit | never zero-filled | generated from one row object | PASS |
| S08 | S08_RANDOM_MULTISTART | supplementary | yes, manifest | passed | explicit | never zero-filled | generated from one row object | PASS |
| S09 | S09_COSTS_TIMINGS | supplementary | yes, manifest | passed | explicit | never zero-filled | generated from one row object | PASS_WITH_NOT_CLOSED_STATUS |
| S10 | S10_PAIRED_TRANSITIONS | supplementary | yes, manifest | passed | explicit | never zero-filled | generated from one row object | PASS |
| S11 | S11_SUBSONIC_DIRECT_BY_CHART | supplementary | yes, manifest | passed | explicit | never zero-filled | generated from one row object | PASS |
| S12 | S12_SUPERSONIC_DIRECT_BY_EXPERT | supplementary | yes, manifest | passed | explicit | never zero-filled | generated from one row object | PASS |

Headline counts, keyed transitions, per-chart totals, per-expert totals, atlas coordinate counts and multistart budget-3 constraints are guarded by assertions in `FIGURE_SOURCES/scripts/build_kh_v2.py`.
