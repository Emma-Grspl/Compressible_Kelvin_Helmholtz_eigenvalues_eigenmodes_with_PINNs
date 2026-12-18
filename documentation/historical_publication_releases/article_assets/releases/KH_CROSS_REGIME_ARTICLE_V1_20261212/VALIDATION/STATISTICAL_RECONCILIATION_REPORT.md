# Statistical reconciliation

All headline results were recomputed from canonical pointwise CSV files and guarded by assertions in `build_release_data.py`.

| Result | Frozen value |
|---|---:|
| Subsonic direct | 17,878/18,000 |
| Subsonic PINN-seeded | 17,991/18,000 |
| Subsonic random | 4,580/6,000 |
| Supersonic direct nearest-anchor | 5,602/6,000 |
| Supersonic PINN-seeded nearest-anchor | 5,847/6,000 |
| Supersonic random | 3,079/6,000 |

Nearest-anchor direct-to-hybrid transitions are 5,548 both, 54 direct only, 299 hybrid only and 99 neither (net +245). Historical FIX1 transitions are 5,582, 77, 272 and 69 (net +195). They are stored as distinct rows and never merged.
