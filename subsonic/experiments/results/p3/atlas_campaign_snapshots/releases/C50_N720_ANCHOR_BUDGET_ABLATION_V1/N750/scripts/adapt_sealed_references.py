#!/usr/bin/env python3
"""Separate sealed-reference adapter: never imported by training. Requires frozen final atlas."""
from common import *
from reference_adapter_core import adapt_bundle
import argparse
TEST_SHA='2d9d334d9a166ba4bc4ca1d1320e054ee5d2123bf1350a8525969bddb347c2f5'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',required=True);ap.add_argument('--snapshot',required=True);a=ap.parse_args()
    require(a.snapshot and all(c.isalnum() or c in '-_' for c in a.snapshot),'Invalid snapshot name')
    root=campaign_dir(a.campaign);atlas=load(root/'atlas/ATLAS.json');require(atlas['package_lock_sha256']==verify_source_lock(),'Atlas package mismatch')
    require(atlas['campaign_manifest_sha256']==sha(root/'CAMPAIGN.json'),'Atlas campaign changed')
    require(len(atlas['models'])==50,'Complete final atlas required before sealed references')
    require({x['chart'] for x in atlas['models']}=={x['chart'] for x in read_rows(BASE/'configs/INDEX.tsv')},'Wrong chart set')
    for c in atlas['models']:
        p,_=verify_stage(a.campaign,c['chart'],'joint');require(sha(p)==c['sha256'],'Frozen atlas checkpoint changed')
    work=Path(os.environ['WORK']);sealed=work/'KH_C50_N720_DATASETS_v1/TEST';require(sealed.resolve()==sealed.absolute(),'Sealed root redirect')
    report=adapt_bundle(contained(sealed,'classical/SEALED_TEST_2000'),sealed/'TEST_2000_SEALED_COORDINATES.csv',TEST_SHA,2000,'test_id',root/'sealed_references'/a.snapshot,purpose='SEALED_FINAL_EVALUATION')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
