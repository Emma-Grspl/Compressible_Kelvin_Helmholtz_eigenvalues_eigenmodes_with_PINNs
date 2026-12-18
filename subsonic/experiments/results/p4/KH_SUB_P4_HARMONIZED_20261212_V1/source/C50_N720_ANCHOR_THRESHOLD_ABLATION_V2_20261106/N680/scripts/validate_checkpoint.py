#!/usr/bin/env python3
"""Audit same-campaign stage hashes, configuration, tensor shapes and finite weights."""
from common import *
import argparse

def validate(campaign,chart,stage):
    import torch
    from train_stage import safe_stage_load,make_field,modules
    cfg=get_config(chart);chart=cfg['chart'];value,receipt=safe_stage_load(campaign,chart,stage,'cpu')
    model=make_field(cfg,'primary' if stage=='primary' else 'joint','cpu');model.load_state_dict(value['field_state_dict'],strict=True)
    _,mapping,_=geometry();require(set(value['anchor_ids'])=={a['anchor_id'] for a in mapping[chart]},'Checkpoint training IDs mismatch')
    for group in ['field_state_dict','ci_state_dict']:
        if value[group] is not None:require(all(bool(torch.isfinite(t).all()) for t in value[group].values()),'Nonfinite checkpoint tensor')
    if stage!='primary':
        _,j=modules(cfg['family']);p=cfg['joint'];ci=j.CiAtlasNet(**cfg['domain'],ci_init=1.,width=p['ci_width'],depth=p['ci_depth']).double();ci.load_state_dict(value['ci_state_dict'],strict=True)
        parent='primary' if stage=='prefit' else 'prefit';_,r=verify_stage(campaign,chart,parent)
        require(receipt['predecessor']=={'stage':parent,'sha256':r['checkpoint_sha256']},'Broken stage predecessor SHA')
    else:require(value['ci_state_dict'] is None and receipt['predecessor'] is None,'PRIMARY must start fresh')
    return {'chart':chart,'stage':stage,'status':'PASS','checkpoint_sha256':receipt['checkpoint_sha256'],'tensor_validation':True,'epochs':receipt['epochs'],'best_epoch':receipt['best_epoch']}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',required=True);ap.add_argument('--chart',required=True);ap.add_argument('--stage',choices=['primary','prefit','joint'],required=True);a=ap.parse_args();print(json.dumps(validate(a.campaign,a.chart,a.stage),indent=2))
if __name__=='__main__':main()
