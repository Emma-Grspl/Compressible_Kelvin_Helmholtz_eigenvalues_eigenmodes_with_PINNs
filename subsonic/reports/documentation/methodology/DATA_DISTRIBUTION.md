# Data distribution and GitHub preparation

No individual file currently exceeds GitHub's 100 MB hard limit; the largest is
about 37 MB. The repository nevertheless contains roughly 1.0 GB of classical
NPZ profiles and 629 MB of model weights, which is unsuitable for ordinary Git
history.

Recommended release policy:

1. Publish source, lightweight tables, manifests, and documentation in Git.
2. Store `*.pt` and, if kept in GitHub, `*.npz` through Git LFS.
3. Prefer a versioned scientific archive (for example Zenodo or an institutional
   repository) for the full immutable datasets and weights, with real DOI and
   SHA256 manifest added only after deposit.
4. Keep small metadata and download/verification scripts in Git so every
   external object has an expected size, SHA256, scientific role, and origin.

Git LFS has not been activated automatically, because storage quotas and the
external archive choice require an author decision.
