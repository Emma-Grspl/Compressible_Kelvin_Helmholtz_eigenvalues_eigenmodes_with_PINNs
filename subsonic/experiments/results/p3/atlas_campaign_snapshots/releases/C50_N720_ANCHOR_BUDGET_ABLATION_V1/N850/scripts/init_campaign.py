#!/usr/bin/env python3
from common import *
from preflight import ready
import argparse,platform,datetime

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',required=True);a=ap.parse_args()
    report,labels=ready();root=new_dir(campaign_dir(a.campaign))
    dump_new(root/'CAMPAIGN.json',{'campaign':a.campaign,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'package_lock_sha256':report['package_lock_sha256'],'accepted_manifest_sha256':report['accepted_manifest_sha256'],'coordinate_sha256':load(BASE/'configs/global/training.json')['coordinate_sha256'],'configs':{r['chart']:sha(BASE/r['config']) for r in read_rows(BASE/'configs/INDEX.tsv')},'runtime_versions':report['runtime_versions'],'platform':platform.platform(),'initialization':'random PRIMARY only; no imported checkpoints','selection_data':'TRAIN loss only'})
    write_rows_new(root/'ACCEPTED_TRAIN_SNAPSHOT.csv',labels);dump_new(root/'PREFLIGHT.json',report)
    print(root)
if __name__=='__main__':main()
