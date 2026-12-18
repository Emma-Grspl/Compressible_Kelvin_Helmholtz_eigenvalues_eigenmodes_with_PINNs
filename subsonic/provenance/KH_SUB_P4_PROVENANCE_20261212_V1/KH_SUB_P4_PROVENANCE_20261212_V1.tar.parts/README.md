# Lossless multipart archive

The original archive is preserved in this repository as three ordered Git LFS
chunks because its monolithic size exceeds GitHub's 2 GiB per-object LFS limit.
This changes only the transport representation; concatenating the chunks
reproduces the original archive byte for byte.

## Original archive

- Relative path: `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/KH_SUB_P4_PROVENANCE_20261212_V1.tar`
- Size: `5255772160` bytes
- SHA-256: `b30841cb6a9549502c58192366b32837f0b9a85f00da2b5354644eb040f8a874`

## Ordered chunks

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `part-aaa` | 1992294400 | `0d73810bdd0eecec41e84eae2a72e2ebd0fe2f9e379b219daff087c8366483e3` |
| `part-aab` | 1992294400 | `96248356865e211d21a8c601713b4d61e9f8478ba1be1c00ae3236ad73969af5` |
| `part-aac` | 1271183360 | `529193a6dc92e41d2c7124e6fcd9f1a809d00a9c6de699b1f34354d1d2d86490` |

## Reconstruction and verification

From the repository root:

```bash
cat subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/KH_SUB_P4_PROVENANCE_20261212_V1.tar.parts/part-* \
  > subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/KH_SUB_P4_PROVENANCE_20261212_V1.tar

shasum -a 256 \
  subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/KH_SUB_P4_PROVENANCE_20261212_V1.tar
```

The verification output must equal the original SHA-256 above.
