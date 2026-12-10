# Repository organization proposal

The current numbered structure is suitable and should not be reorganized before publication. Moving historical files would create path breakage with little scientific benefit.

Recommended improvements are additive only: retain canonical indexes in `06_MANIFESTS`; create maintained, portable verification entry points in a future `scripts/verify/`; keep final figure builders in `09_ARTICLE_ASSETS/GENERATION_SCRIPTS`; and reserve `10_MANUSCRIPT/main` and `10_MANUSCRIPT/supplementary` for approved text. If storage reduction is needed later, replace byte-identical historical checkpoint copies with a separately validated link/content-addressed scheme while preserving every historical path.
