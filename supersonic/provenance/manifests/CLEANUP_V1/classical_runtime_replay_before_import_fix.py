#!/usr/bin/env python3
import os
import sys
import csv
import runpy
from pathlib import Path

import numpy as np
import shooting_modal_fix1 as sm

def runtime():

    plan = sm.getplan()
    identity = plan["runtime"]

    paths = {
        name: sm.verify(identity[name])
        for name in ("v2", "audit", "modal")
    }

    for p in paths.values():

        directory = str(p.parent)

        if directory not in sys.path:
            sys.path.insert(0, directory)

    v2 = sm.module(
        paths["v2"],
        "standalone_frozen_classical_certifier"
    )

    audit = sm.module(
        paths["audit"],
        "standalone_frozen_classical_audit"
    )

    modal = sm.module(
        paths["modal"],
        "standalone_frozen_classical_modal"
    )

    config = identity["audit_config"]
    prod = identity["production_config"]

    sm.req(
        callable(v2.classical_mode),
        "Missing classical certifier"
    )

    sm.req(
        callable(audit.modal_errors),
        "Missing nominal/strict comparator"
    )

    sm.req(
        callable(modal.reconstruct_mode),
        "Missing modal reconstructor"
    )

    settings = [
        s for s in config["modal_settings"]
        if s["id"] in ("modal_nominal", "modal_strict")
    ]

    sm.req(
        sm.canonical(settings)
        == sm.canonical(identity["modal_settings"]),
        "Modal settings drift"
    )

    science = (config, audit, modal, prod)

    return v2, science, identity

def replay_test():

    v2, science, identity = runtime()

    root = sm.OUT / "full"

    # Select a previously certified mode from the final
    # campaign. No new root search is performed.

    selected = None

    for folder in sorted(root.glob("TASK_*")):

        certificate = sm.load(folder / "COMPLETE.json")

        if certificate["n_evaluated"] == 0:
            continue

        modepath = sm.verify(certificate["modes"])
        pointpath = sm.verify(certificate["pointwise"])

        with np.load(modepath, allow_pickle=False) as z:

            tid = str(z["target_id"][0])
            p_old = z["p"][0].copy()
            dp_old = z["pprime"][0].copy()

        with pointpath.open() as f:

            row = next(
                r for r in csv.DictReader(f)
                if r["target_id"] == tid
            )

        sm.req(row["modal_status"] == "EVALUATED",
               "Unexpected replay target status")

        selected = row
        break

    sm.req(selected is not None, "No replay target")

    # Reconstruct the existing frozen eigenvalue.
    # This is a reproducibility check, not a new experiment.

    pp, dp, discrepancy = sm.reconstruct(
        v2, science, selected
    )

    ep = float(
        np.linalg.norm(pp-p_old)
        / np.linalg.norm(p_old)
    )

    ed = float(
        np.linalg.norm(dp-dp_old)
        / np.linalg.norm(dp_old)
    )

    print("REPLAY_CONFIGURATION", selected["configuration"])
    print("REPLAY_TARGET", selected["target_id"])
    print("PRESSURE_RELATIVE_DIFFERENCE", ep)
    print("DERIVATIVE_RELATIVE_DIFFERENCE", ed)

    sm.req(ep <= 1e-10, "Pressure replay drift")
    sm.req(ed <= 1e-10, "Derivative replay drift")

    print("CLASSICAL_MODE_REPLAY_PASS")
    print("NO_NEW_ROOT_SEARCH")

if __name__ == "__main__":

    if len(sys.argv) > 1 and sys.argv[1] == "cleanup-smoke":

        replay_test()

        # Keep the original root-solver checks, but use
        # the independently verified classical loader.

        sm.runtime = runtime

        smoke = Path(os.environ["KH_CLEAN"]) / "smoke.py"

        sys.argv = [str(smoke), "shooting"]

        runpy.run_path(str(smoke), run_name="__main__")

    else:

        sm.runtime = runtime
        sm.main()
