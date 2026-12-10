#!/usr/bin/env python3
from common import *
from preflight import ready
from train_stage import make_field, modules
from source.runtime.modal_supervision import ModalReferenceBatch
import torch
report,labels=ready()
_,mapping,_=geometry()
conf=load(BASE/'configs/global/modal_supervision.json')
assert len(labels)==720
for index,r in enumerate(read_rows(BASE/'configs/INDEX.tsv')):
    chart=r['chart'];cfg=get_config(chart)
    ids=[a['anchor_id'] for a in mapping[chart]]
    batch=ModalReferenceBatch(labels,ids,profiles_per_step=1,y_per_profile=16,central_ymax=conf['central_ymax'])
    field=make_field(cfg,'primary','cpu')
    field.train();field.zero_grad(set_to_none=True)
    lp,lq=batch.loss(field,cfg['family'],'cpu')
    (lp+lq).backward()
    assert torch.isfinite(lp) and torch.isfinite(lq),chart
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm().item()>0 for p in field.parameters()),chart
    print(f'[PASS] {index+1}/50 {chart} {len(ids)} anchors modal p={lp.item():.4g} q={lq.item():.4g}',flush=True)
print('[PASS] 50/50 real accepted TRAIN modal forward/backward; no TEST used')
