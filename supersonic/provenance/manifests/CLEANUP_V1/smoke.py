import os
import sys
import copy
from pathlib import Path

C = Path(os.environ["KH_CLEAN"])

if sys.argv[1] == "shooting":

    import shooting_roots as sr
    import shooting_modal_fix1 as sm

    plan = sr.getplan()

    sys.path.insert(0, plan["package"])

    hist = sr.module(
        sr.verify(
            plan["sources"]["s4ab_final_4methods_v1_1.py"]
        ),
        "cleanup_historical_runner"
    )

    solver = sr.module(
        sr.verify(
            plan["sources"]["p1_riccati_physical_v1.py"]
        ),
        "cleanup_historical_solver"
    )

    sr.req(
        hist.ROOTCFG == plan["root_config"],
        "Root configuration drift"
    )

    sr.req(
        Path(solver.base.__file__).resolve()
        == sr.verify(plan["boundary_helper"]).resolve(),
        "Boundary helper drift"
    )

    modal_plan = sm.getplan()

    _, _, identity = sm.runtime()

    sr.req(
        sm.canonical(identity)
        == sm.canonical(modal_plan["runtime"]),
        "Classical reconstruction runtime drift"
    )

    with (C / "SHOOTING_RUNTIME_PASS.txt").open("x") as f:
        f.write("SHOOTING_RUNTIME_PASS\n")

    print("SHOOTING_RUNTIME_PASS")

else:

    import time_direct_pinn as dt

    index = int(sys.argv[1])

    original_getplan = dt.getplan

    def smoke_plan():

        p = copy.deepcopy(original_getplan())

        job = p["jobs"][index]

        job["targets"] = [
            job["targets"][len(job["targets"])//2]
        ]

        return p

    dt.getplan = smoke_plan

    # Preserve all original timing results.
    dt.OUT = C / "SMOKE"

    dt.worker(index)

    print("CLEANUP_SMOKE_PASS", index)
