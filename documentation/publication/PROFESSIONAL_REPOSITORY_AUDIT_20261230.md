# Professional repository audit — final lightweight verification — 2026-12-30

## Executive status

The authorized lightweight reproducibility verification is complete and passed.
The repository status remains **PARTIAL**, because the task explicitly excluded a
full LFS fetch, full archive/checkpoint/figure execution, historical campaign
replay, remote CI observation and publication release actions.

The work continues on local branch `codex/professional-audit-20261230`, starting
from `3ad78088f36d9cbc8413249def0e453dfe09d9e8`. No push, tag, release, licence
change or remote CI run was performed.

## Newly executed checks

### Isolated environment

A new environment was created outside the scientific repository at
`/private/tmp/kh_repo_verify_20261230` with Python 3.11.14 on
`macOS-26.6.2-arm64-arm-64bit`. The installed versions were:

- pytest 9.2.0 and Pillow 13.0.0;
- PyTorch 2.1.1 and NumPy 1.26.4;
- SciPy 1.17.1, pandas 3.0.6, Matplotlib 3.11.2;
- PyYAML 6.0.4 and h5py 3.16.0;
- pip 26.3.1, Git 2.52.0 and Git LFS 3.8.1.

No historical environment was modified. The requirements were installed only in
this isolated temporary environment.

### Metadata tier in the source checkout

Command:

```text
PYTEST_ADDOPTS=-p no:cacheprovider python scripts/verify/verify_tiers.py --mode metadata
```

Exit code: `0`; result: **8 passed, 12 deselected**.

The earlier cache warning is avoided by disabling pytest's cache provider; no
repository cache is needed for this tier.

### Clean checkout without LFS smudging

A clean checkout was created at `/private/tmp/kh_repo_clean_20261230` from the
local branch with `GIT_LFS_SKIP_SMUDGE=1`, a private local LFS directory at
`/private/tmp/kh_repo_clean_20261230/.git/lfs`, and no shared LFS cache.

The same metadata command passed in that checkout with exit code `0` and
**8 passed, 12 deselected** while the local LFS object count was exactly zero.
This verifies that the metadata tier does not require scientific LFS
materialization. For the canary phase, only the four exact OID objects were
copied from the source repository's existing local LFS cache into the private
checkout cache and materialized with `git lfs checkout`; no shared cache or
additional object was used.

### Canary materialization and input integrity

The current canary allowlist is
[`CANARY_LFS_ALLOWLIST.csv`](../../scripts/verify/CANARY_LFS_ALLOWLIST.csv).
It contains four objects totaling exactly **14,248,077 bytes (13.588025 MiB)**:

1. subsonic checkpoint `HM2_NEUTRAL2/joint/model_state.pt`, OID
   `1559159e16fc755887ac28c061e0d3c365bceeca273040108792d3b843265d94`;
2. subsonic label `T2000_0000.npz`, OID
   `53755ad48870dc3e8ca6e03e14ddc3974990d624a60296cb56aa710c7a88ef25`;
3. supersonic checkpoint `PINN_09/selected_checkpoint.pt`, OID
   `6ffb47513d4e84c3169d36ebbe921b4aca9f4f9a4997b6e54717c7420881d940`;
4. the classical supersonic reference mode consumed by the runner through the
   `REF2000_FIX1` symlink, OID
   `356f9632231a17d60c9b10f338014d31e96490f26a1565222b4d97894f2807ca`.

Command:

```text
python scripts/verify/verify_tiers.py --mode canary --check-inputs
```

Exit code: `0`; all four objects were materialized and each actual SHA-256
matched its committed LFS OID. The four-object set was the only LFS content
materialized in the clean checkout (four local LFS objects).

This verification exposed and corrected an active documentation/tooling
mismatch: the previous allowlist named a similarly named runtime-results mode
(OID `d330...`, 364,964 bytes), while the preserved supersonic canary actually
reads the classical reference mode at the `references/CLASSICAL_REF2000...`
path (OID `356f...`, 310,203 bytes). The active allowlist and instructions now
match the actual runner. No scientific artifact or historical record was
modified; the old historical finishing report was left untouched.

### Frozen CPU canaries

Command:

```text
python scripts/verify/run_cpu_canaries.py --regime all --output /private/tmp/kh_cpu_canaries_20261230.json
```

Exit code: `0`; both existing read-only validators passed. No training,
optimization, shooting, classical solve, timing measurement or Slurm job ran.

Subsonic `T2000_0000`:

- route: `HM2_NEUTRAL2`;
- mask: 1,938 points;
- maximum absolute numerical difference between archived and reproduced
  metrics: `1.1102230246251565e-15`;
- historical six-threshold gate: passed.

Supersonic REFERENCE target 667:

- route: `PINN_09`, representation: Riccati `(kappa, q, centered log-amplitude)`;
- mask/grid: 241 points, grid check passed;
- spectral maximum absolute difference:
  `2.9802322387695312e-08` against the preserved tolerance `5e-5`;
- modal metric absolute differences: `p_rel_l2 = 3.430073362495345e-08`,
  `p_overlap = 3.773716894528434e-10`,
  `dp_overlap = 1.4654033542171874e-10`;
- checkpoint SHA, mode SHA, spectral reproduction, modal reproduction,
  classification, mask, grid, and the single complex alignment factor shared by
  pressure and derivative all passed.

The only runtime warning was PyTorch's historical `TypedStorage` deprecation
warning. It did not affect the numerical result.

### Claim/evidence register

The fixed generator was replayed in the clean checkout:

```text
python scripts/verify/build_claim_evidence_register.py
```

Exit code: `0`. It produced 19 rows. The generated CSV and JSON were each
byte-identical to the committed outputs. A separate frozen hash check passed for
19 unique claims and 36 source/scoring/output paths. No scoring definition,
threshold or mask was changed.

### Active documentation and commands

A static check over 12 active README/guide documents passed with exit code `0`:
59 local Markdown links resolved, 54 unique paths were inspected, and 7
reproduction command paths existed. The active docs no longer advertise the
runtime-results mode as the supersonic canary dependency and no longer contain
the obsolete 14,302,838-byte total.

The metadata workflow was parsed locally with PyYAML. The local contract check
passed with exit code `0`: `pull_request` and `workflow_dispatch` triggers,
read-only contents permission, checkout `lfs: false`, five steps, pinned metadata
requirements, and metadata pytest command were present. The workflow was not
pushed or observed in GitHub Actions.

The active generator modules were syntax-compiled with Python 3.11 after the
single invalid P9 f-string was corrected in
`scripts/verify/build_claim_evidence_register.py`. This was a non-scientific
verification-tool fix required to replay the frozen register.

## Baseline and protected scientific snapshot

The baseline receipt remains in
[`REPOSITORY_BASELINE_20261230`](../reproducibility/REPOSITORY_BASELINE_20261230/):

- 62,360 tracked paths;
- 59,819 protected scientific paths;
- 11,647 LFS pointer paths;
- 11,647 materialized LFS paths in the source checkout;
- zero missing tracked paths.

The protected comparison was repeated after verification. The scopes
`subsonic/`, `supersonic/`, `archives/`,
`documentation/complementary_scientific_validation/` and `data/figure_sources/`
show zero changed tracked paths and zero untracked paths relative to baseline.
The unrelated untracked user file `phasediagram (2).jpg` remains untouched.

## Historical evidence versus newly executed checks

Historical release rows, previous migration receipts, prior figure attestations
and existing benchmark reports remain historical evidence. They were not
recomputed here. The newly executed evidence in this turn is limited to the
isolated metadata checks, the four-object canary input hash check, the two
frozen CPU inference canaries, the frozen claim-register replay/hash comparison,
active documentation path checks and local workflow parsing.

The two canaries do not certify full training, all atlas points, shooting
populations, classical reconstruction, timing, complete LFS availability,
archive integrity, figure integrity or cross-platform reproducibility.

## Failed, blocked and unexecuted scopes

No authorized check failed after the tooling correction. The following scopes
remain deliberately unexecuted rather than being presented as passes:

- full LFS fetch and full fresh-clone materialization;
- result-table, figure, checkpoint-integrity and archive-integrity pytest tiers;
- historical execution, training, shooting, classical solver, Slurm and timing;
- remote GitHub Actions execution;
- LaTeX manuscript import or compilation;
- publication tag, release, licence, citation/DOI or push.

## Exact changes made

- corrected the active canary allowlist and `verify_tiers.py` to use the actual
  classical reference mode consumed by the supersonic canary;
- corrected active README/reproducibility instructions and the canary byte total;
- fixed the invalid P9 f-string in the claim-register generator;
- updated this report and `AUDIT_STATUS.json` with commands, exit codes,
  environment versions, artifact counts, numerical differences and limitations.

No scientific checkpoint, reference mode, result table, figure, manifest,
archive, historical report or untracked user file was altered.

## Readiness for publication

The repository is ready for author review of the lightweight reproducibility
surface, not for an unconditional reproducibility claim. The metadata tier and
two bounded frozen CPU canaries are reproducible in the isolated local
environment. Publication should remain conditional on author decisions about
licensing/citation/DOI/release and on whether the authors want to authorize any
broader archive, figure or historical-execution verification.

The machine-readable status is in
[`AUDIT_STATUS.json`](AUDIT_STATUS.json). It intentionally remains `PARTIAL`.
