#!/usr/bin/env bash
set -euo pipefail
: "${WORK:?WORK undefined}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 -B "$HERE/audit_readonly.py"
printf '\n===== SLURM: final 18K =====\n'
sacct -X -j 1707742 --format=JobID,State,ExitCode,Elapsed
printf '\n===== WORK QUOTA (non-modifying) =====\n'
lfs quota -u "$USER" "$WORK" 2>/dev/null || true
