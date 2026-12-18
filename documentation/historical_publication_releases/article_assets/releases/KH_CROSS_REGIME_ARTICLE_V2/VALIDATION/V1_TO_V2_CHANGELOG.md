# V1 to V2 changelog

- Corrected subsonic paired transitions from `17,878 / 0 / 0 / 9` to `17,878 both / 0 direct only / 113 hybrid only / 9 neither` using a true keyed join.
- Replaced the CF04 categorical bar display by exact success rates and two 2x2 transition matrices.
- Renamed CF01 as evaluation supports, stated `alpha = eta sqrt(1-M^2)`, retained all 2,000 points, and removed any suggestion of continuity through `M=1`.
- Replotted every one of the 720 subsonic anchors in CF02; documented 864 local allocations. Supersonic counts remain 246 unique coordinates and 358 allocations.
- Redrew CF03 so random shooting bypasses expert routing and PINN inference; the hybrid receives only the neural eigenvalue. Removed the P1-P4 timeline.
- Split V1 CF05 into CF05A configuration sensitivity and CF05B random multistart; added the canonical supersonic sequential multistart archive.
- Withdrew V1 SF01 from scientific figure status. V2 contains only a timing template/specification and marks computational closure `NOT_CLOSED`.
- Rebuilt and audited all 12 tables; S08 covers both regimes, S09 is scope-only, and S10 is corrected.
- Standardized figures to Helvetica and regenerated vector PDF, SVG and 320-dpi PNG exports.
