# Repository hardening implementation plan

"
        "This plan is derived from the read-only baseline at `BASELINE.json`.

"
        "1. Correct active population labels without changing numerical counts.
"
        "2. Reconcile active supersession/path documentation while leaving historical records byte-identical.
"
        "3. Add a claim/evidence register populated only from existing releases and explicit NOT_RUN/UNRESOLVED states.
"
        "4. Split verification into metadata, canary, result-table, figure, checkpoint, archive and historical-execution tiers.
"
        "5. Add bounded negative tests and a metadata-only workflow draft; do not trigger remote CI.
"
        "6. Re-run local static checks and compare the protected snapshot before stopping.

"
        "No training, shooting, timing rerun, full LFS fetch, scientific recalculation, push, tag, release or licence change is in scope.
