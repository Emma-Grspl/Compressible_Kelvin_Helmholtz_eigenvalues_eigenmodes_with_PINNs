# KH subsonic P4 — last read-only protocol/evidence audit

One small, login-node, read-only script. It does not submit Slurm jobs, load neural nets, compute modes, regenerate references, touch models, mutate project files, or edit the archive. It verifies the 18K common241 direct report, all nine result CSVs and their declared SHA256 values, per-configuration counts, same TEST2000 IDs when recorded, derived reference existence, C1 scoring and independent checks reports, and prints the relevant closeout reports. It explicitly labels protocol items requiring review (numeric certification, exact mask/formula implementation, random multistart stopping, CPU end-to-end timing). No implicit full-protocol PASS. If any hard checks FAIL, do not freeze.

Mac: `scp "$HOME/Downloads/KH_SUB_P4_FINAL_AUDIT_20261211.zip" jeanzay:~/`.

Jean Zay:

```bash
unzip -n "$HOME/KH_SUB_P4_FINAL_AUDIT_20261211.zip" -d "$HOME"
bash "$HOME/KH_SUB_P4_FINAL_AUDIT_20261211/run_on_jeanzay.sh"
```

Share the full output before freezing and repatriating the P4 artifacts. `REVIEW` means the source files or full raw data must be checked before scientific certification; it is not a computational failure.
