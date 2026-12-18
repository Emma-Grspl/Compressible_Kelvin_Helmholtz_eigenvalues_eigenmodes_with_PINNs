#!/usr/bin/env python3
"""Read only the fixed training source; produce an immutable provisional snapshot."""
from common import *
from reference_adapter_core import adapt_bundle
import argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--snapshot',required=True);ap.add_argument('--pilots',action='store_true');a=ap.parse_args()
    require(a.snapshot and all(c.isalnum() or c in '-_' for c in a.snapshot),'Invalid snapshot name')
    root=train_root();g=load(BASE/'configs/global/training.json');geometry(root/g['coordinates'])
    source=contained(root,'classical/PILOT_5_UNVALIDATED_v1' if a.pilots else g['classical'])
    scope='PILOT_UNVALIDATED' if a.pilots else 'TRAIN_CANDIDATE'
    out=BASE/'adapted_references'/('PILOTS' if a.pilots else 'TRAIN')/a.snapshot
    report=adapt_bundle(source,root/g['coordinates'],g['coordinate_sha256'],720,'anchor_id',out,purpose=scope)
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
