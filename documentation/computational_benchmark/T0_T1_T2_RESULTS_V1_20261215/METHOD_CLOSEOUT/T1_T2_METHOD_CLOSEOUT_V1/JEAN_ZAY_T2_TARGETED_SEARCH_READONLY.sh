#!/usr/bin/env bash
set -u
[ "$#" -eq 4 ] && [ "$1" = '--hybrid-root' ] && [ "$3" = '--random-root' ] || { echo "usage: $0 --hybrid-root PATH --random-root PATH" >&2; exit 2; }
for root in "$2" "$4"; do
 [ -d "$root" ] || { echo "ABSENT $root"; continue; }
 echo "ROOT $root"
 find "$root" -type f \( -name SPECTRAL_RESULTS.jsonl -o -name MODAL_DIAGNOSTICS.json -o -name COMPLETE.json \) -print | LC_ALL=C sort | head -n 1000
done
