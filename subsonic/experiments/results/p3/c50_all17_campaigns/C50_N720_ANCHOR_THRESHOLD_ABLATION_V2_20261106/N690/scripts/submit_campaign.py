#!/usr/bin/env python3
"""Explicit future submission entrypoint, gated by full preflight. Not executed during delivery."""
from common import *
from preflight import ready
import argparse,subprocess

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',required=True);ap.add_argument('--submit',action='store_true');a=ap.parse_args();report,_=ready();root=campaign_dir(a.campaign);cm=load(root/'CAMPAIGN.json')
    require(cm['package_lock_sha256']==report['package_lock_sha256'],'Campaign package mismatch')
    require(not any((root/r['chart']/s).exists() for r in read_rows(BASE/'configs/INDEX.tsv') for s in ['primary','prefit','joint']),'Existing stage results prevent campaign submission')
    if not a.submit:print('READY: no submission performed. Explicit --submit required.');return
    out=new_dir(root/'submission');env=dict(os.environ,BASELINE_DIR=str(BASE),CAMPAIGN_ID=a.campaign);jobs=[];previous=None
    try:
        for stage in ['primary','prefit','joint']:
            cmd=['sbatch','--parsable',f'--output={out}/{stage}_%A_%a.out',f'--error={out}/{stage}_%A_%a.err']
            if previous:cmd.append('--dependency=afterok:'+previous)
            cmd.append(str(BASE/'slurm'/f'{stage}.slurm'));result=subprocess.run(cmd,env=env,text=True,capture_output=True,check=True);job=result.stdout.strip().split(';')[0];require(job.isdigit(),'Unparseable Slurm job ID');jobs.append({'stage':stage,'job_id':job,'argv':cmd});dump_new(out/f'{stage}.json',jobs[-1]);previous=job
    finally:dump_new(out/'SUBMISSIONS.json',jobs)
if __name__=='__main__':main()
