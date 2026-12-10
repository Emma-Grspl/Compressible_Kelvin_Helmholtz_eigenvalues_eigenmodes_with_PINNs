# Source and generator audit

| Asset group | Historical generator inspected | New status | Canonical performance source |
|---|---|---|---|
| F01 | `generate_f01_classical_fix1.py` | verified unchanged | classical FIX1 only |
| F02, F03, F05, F06, F07, T02, T03 | `generate_section3_assets.py` | regenerated through a read-only visual import | nearest-anchor release and benchmark |
| F04 | `export_f04_neural_fields.py`; `generate_f04_complex_eigenmodes.py` | regenerated with inference-only adapters | nearest-anchor REFERENCE plus FIX1 modes |
| F08 | `generate_f08_training_pipeline.py` | verified unchanged | training protocol only |
| S02A–D | `generate_section4_supplementary_tables.py` | S02A unchanged; S02B–D regenerated | nearest-anchor release and benchmark |

Hard-coded historical totals and references to `FIXED_ROUTING_2000.csv`, the old `04_RESULTS` pointwise tables, and the old shooting/timing directories were not carried into regenerated assets. The historical drawing code is imported only for layout and styling. Exact source and checkpoint verification evidence is in `SOURCE_AND_GENERATOR_AUDIT.json`.
