#!/usr/bin/env python3
"""Freeze all 50 TRAIN-selected JOINT models before any final evaluation."""
from common import *
from validate_checkpoint import validate
import argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',required=True);a=ap.parse_args();root=campaign_dir(a.campaign);entries=[]
    for row in read_rows(BASE/'configs/INDEX.tsv'):
        n=row['chart'];cfg=get_config(n)
        for stage in ['primary','prefit','joint']:validate(a.campaign,n,stage)
        p,r=verify_stage(a.campaign,n,'joint');entries.append({'chart':n,'family':cfg['family'],**cfg['domain'],'checkpoint':str(p.relative_to(root)),'sha256':r['checkpoint_sha256'],'config_sha256':r['config_sha256'],'best_epoch':r['best_epoch']})
    out=new_dir(root/'atlas');dump_new(out/'ATLAS.json',{'campaign':a.campaign,'campaign_manifest_sha256':sha(root/'CAMPAIGN.json'),'package_lock_sha256':verify_source_lock(),'models':entries,'routing':'minimum area, normalized squared center distance, chart_id; tolerance 5e-10','selection':'TRAIN losses only; 50 joint selected models; immutable before final evaluation'})
    write_rows_new(out/'EXPERT_SUMMARY_50.tsv',entries);print(out)
if __name__=='__main__':main()
