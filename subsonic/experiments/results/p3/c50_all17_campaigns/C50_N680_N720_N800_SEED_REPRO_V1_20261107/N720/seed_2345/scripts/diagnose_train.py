#!/usr/bin/env python3
"""Post-training TRAIN-only diagnostics. Cannot select/replace a checkpoint."""
from common import *
from preflight import ready
from evaluation_core import predictor,metrics
import argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',required=True);ap.add_argument('--chart',required=True);a=ap.parse_args();_,labels=ready();cfg=get_config(a.chart);chart=cfg['chart'];verify_stage(a.campaign,chart,'joint');_,mapping,_=geometry();ids={x['anchor_id'] for x in mapping[chart]};predict=predictor(a.campaign,chart);out=new_dir(campaign_dir(a.campaign)/chart/'diagnostics');rr=[]
    for label in labels:
        if label['anchor_id'] in ids:rr.append({'anchor_id':label['anchor_id'],'chart':chart,**metrics(predict,label,cfg)})
    write_rows_new(out/'TRAIN_METRICS.csv',rr);dump_new(out/'SUMMARY.json',{'scope':'TRAIN diagnostics, not generalization and never checkpoint selection','n':len(rr),'chart':chart})
if __name__=='__main__':main()
