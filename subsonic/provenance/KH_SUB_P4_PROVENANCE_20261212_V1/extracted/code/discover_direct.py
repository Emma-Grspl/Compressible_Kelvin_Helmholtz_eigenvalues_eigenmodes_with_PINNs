#!/usr/bin/env python3
"""Read-only inventory of legacy direct-PINN modal-profile candidates, subsonic only.
This inventory is NOT independent rescoring and must not be interpreted as such.
"""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();base=a.base.resolve();out=a.out.resolve()
    if not out.is_relative_to(base) or out.exists():raise RuntimeError('Output outside subsonic tree or already exists')
    historic=base/'03_HISTORIC/C50_FINAL_PINN_VS_SHOOTING_V1_20261109'
    frozen=base/'01_FROZEN/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01/final_evaluation'
    scan=[historic,frozen]; recs=[];counts=Counter()
    for root in scan:
        if not root.is_dir():continue
        for f in root.rglob('*'):
            if not f.is_file() or f.is_symlink():continue
            # Source discovery only; a candidate is NOT proof of a neural mode.
            if f.suffix.lower() not in ('.npz','.npy','.csv','.parquet','.json'):continue
            name=f.name.lower();rel=str(f.relative_to(root))
            if not any(w in name for w in ('mode','modal','direct','pred','sealed_results','full_')):continue
            rec={'path':str(f),'size_bytes':f.stat().st_size,'suffix':f.suffix.lower(),
                 'candidate_only':True,'source_root':str(root),'columns':''}
            if f.suffix.lower()=='.csv':
                try:
                    with f.open(newline='',encoding='utf-8-sig') as h:
                        rec['columns']=';'.join(next(csv.reader(h)))[:1200]
                except Exception as e:rec['columns']=str(type(e).__name__)
            recs.append(rec);counts[f.suffix.lower()]+=1
    out.mkdir(parents=True,exist_ok=False)
    with (out/'CANDIDATES.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','size_bytes','suffix','candidate_only','source_root','columns']);w.writeheader();w.writerows(recs)
    with (out/'REPORT.json').open('x') as f:
        json.dump({'status':'CANDIDATE_INVENTORY_ONLY','candidate_count':len(recs),
          'counts_by_suffix':dict(counts), 'confirmed_18000_direct_profiles_on_common_grid':False,
          'note':'If no per-network per-TEST pressure and derivative modes can be found, a new frozen-checkpoint inference of direct modes is required before claiming strict common modal scoring. Never infer profiles from success flags.'},f,indent=2)
    print('DIRECT_MODE_CANDIDATES',len(recs),'OUTPUT',out)
if __name__=='__main__':main()
