# P3 versus classical TEST profiles

The two 2,000-point collections are both present but remain separate:

- classical P0: `data/classical/test/SEALED_TEST_2000`;
- sealed P3: `data/p3/sealed_test2000_v1/labels`.

Each P3 JSON identifies its classical source by `test_id`,
`adapter.source_npz`, and `adapter.source_npz_sha256`. The 2,000 source hashes
were checked against the local P0 files before comparing arrays. This provides
an explicit point mapping rather than relying on sort order or archive size.

The exhaustive comparison covers 12,000 field pairs (2,000 points times
`p`, `q`, `rho`, `u`, `v`, `y`). Every corresponding `.npy` member is exactly
byte-for-byte equal, including dtype, shape, header, and data bytes. Therefore:

- exact representation equalities: 12,000;
- numeric-only representation differences: 0;
- physical value differences in common fields: 0.

This does not make P0 and P3 interchangeable by default. P0 contains the six
physical fields only, while P3 also contains `Mach`, `alpha`, `ci`, `eta`, and
`test_id`; P3 additionally carries its sealed-evaluation labels and provenance.
Consumers must select the collection by scientific role and expected schema.

Evidence: `validation/scientific/p0_p3_reference_comparison/SUMMARY.json` and
`P0_P3_COMMON_FIELDS_12000.csv` in the same directory.

Status: `AVAILABLE_SEPARATE_SCHEMA_COMMON_FIELDS_EXACT`.
