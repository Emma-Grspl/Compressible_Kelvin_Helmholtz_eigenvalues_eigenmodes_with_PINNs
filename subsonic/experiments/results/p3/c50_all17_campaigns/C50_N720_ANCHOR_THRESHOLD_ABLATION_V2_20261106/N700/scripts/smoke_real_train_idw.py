#!/usr/bin/env python3
import math
import torch
from common import read_rows, get_config, geometry, BASE
from preflight import ready
from train_stage import training_dataframe, modules

report, labels = ready()
_, mapping, _ = geometry()
by = {a['anchor_id']: a for a in labels}
passed = 0

for row in read_rows(BASE / 'configs/INDEX.tsv'):
    chart = row['chart']
    cfg = get_config(chart)
    ids = [a['anchor_id'] for a in mapping[chart]]
    df = training_dataframe(by, ids)
    mod, _ = modules(cfg['family'])
    p = cfg['primary']

    net = mod.CiGridIDW(
        df,
        eta_scale=p['ci_idw_eta_scale'],
        mach_scale=p['ci_idw_mach_scale'],
        power=p['ci_idw_power']
    )

    r = df.iloc[0]
    alpha = torch.tensor([[float(r['alpha'])]], dtype=torch.float64)
    mach = torch.tensor([[float(r['Mach'])]], dtype=torch.float64)
    predicted = net(alpha, mach)

    assert bool(torch.isfinite(predicted).all())
    assert math.isclose(
        float(predicted.item()), float(r['ci']),
        rel_tol=1e-8, abs_tol=1e-8
    ), chart
    passed += 1

print(f"[PASS] Real TRAIN labels and IDW: {passed}/50 experts")
