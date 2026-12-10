
import os
import sys
import math
import json
import importlib.util
from pathlib import Path

import torch

out = Path(os.environ["KH_ATLAS17_EVAL_OUT"])
raw_plan = json.loads((out / "PLAN.json").read_text())

index = int(sys.argv[1])

source = Path(raw_plan["script"]["path"])

spec = importlib.util.spec_from_file_location(
    "atlas17_original_evaluator", source
)

ev = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ev
spec.loader.exec_module(ev)

print("SMOKE_START", index, flush=True)

# Exact original input validation.
plan = ev.getplan(out)

parent = plan["parents"][index]
selection = plan["models"][parent]

print("GETPLAN_PASS", parent, flush=True)
print("CANDIDATE", selection["candidate"], flush=True)

work = Path(os.environ["WORK"])

_, refroot, _, groups = ev.routing_and_ref(work)

print("ROUTING_PASS", parent, len(groups[parent]), flush=True)

# Exact original architecture loader.
model, scorer, fn, loader = ev.build_model(parent, plan)

model.cpu().eval()

dtype = next(model.parameters()).dtype

print("MODEL_LOAD_PASS", parent, loader, dtype, flush=True)

# Deterministic target selection.
c, r = min(
    groups[parent],
    key=lambda item: int(item[0]["target_id"])
)

tid = c["target_id"]

alpha = float(r["alpha"])
mach = float(r["Mach"])

refpath = refroot / r["mode_file"]

ev.req(
    ev.sha(refpath) == r["mode_sha256"],
    "FIX1 mode SHA mismatch"
)

print("TARGET", tid, "M", mach, "ALPHA", alpha, flush=True)
print("REFERENCE_MODE_SHA_PASS", flush=True)

a = torch.tensor([[alpha]], dtype=dtype)
m = torch.tensor([[mach]], dtype=dtype)

with torch.no_grad():
    cr, ci = model.get_spectrum(a, m)

ev.req(cr.numel() == ci.numel() == 1, "Spectrum shape")

cr = float(cr.detach().cpu().item())
ci = float(ci.detach().cpu().item())

ev.req(
    math.isfinite(cr) and math.isfinite(ci),
    "Nonfinite spectral prediction"
)

spectral_ok = ev.s5_pass(cr, ci, r)

print("SPECTRAL_INFERENCE_PASS", parent, flush=True)

print(
    "SPECTRAL_VALUES",
    "cr_pred", cr,
    "ci_pred", ci,
    "cr_ref", r["cr"],
    "ci_ref", r["ci"],
    "S5", spectral_ok,
    flush=True
)

# Exact historical modal scorer, with gradients available.
scored = scorer(model, refpath, alpha, mach, fn)

ev.req(isinstance(scored, dict), "Invalid scorer output")

print("MODAL_RAW_RESULT", repr(scored), flush=True)

ev.req(
    scored.get("modal_status") == "EVALUATED",
    "Modal result not evaluated"
)

for key in ("p_rel_l2", "p_overlap", "dp_overlap", "mask_n"):
    ev.req(key in scored, "Missing modal metric " + key)
    ev.req(
        math.isfinite(float(scored[key])),
        "Nonfinite metric " + key
    )

flag = str(scored.get("modal_pass", "")).strip()

ev.req(
    flag in ("0", "1", "False", "True", "false", "true"),
    "Unrecognized modal_pass flag"
)

modal_ok = flag in ("1", "True", "true")

print("MODAL_INFERENCE_PASS", parent, flush=True)
print("S8", modal_ok, flush=True)
print("JOINT", spectral_ok and modal_ok, flush=True)

print(
    "SMOKE_PASS",
    parent,
    selection["candidate"],
    "TARGET", tid,
    flush=True
)
