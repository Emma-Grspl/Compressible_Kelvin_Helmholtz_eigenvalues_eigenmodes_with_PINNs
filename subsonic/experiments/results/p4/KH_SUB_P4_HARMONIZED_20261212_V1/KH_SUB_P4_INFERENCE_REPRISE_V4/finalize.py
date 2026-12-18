#!/usr/bin/env python3
"""Consolidate nine immutable direct-modal inference reports; refuse partial outputs."""
import argparse, csv, hashlib, json
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args()
 out=Path(a.out);summaries=[]
 for n in (680,720,800):
  for s in (1234,2345,3456):
   ident=f'N{n}_seed{s}';p=out/f'{ident}.COMPLETE.json';f=out/f'{ident}.csv'
   if not p.is_file() or not f.is_file():raise RuntimeError('Missing config '+ident)
   d=json.loads(p.read_text())
   if d.get('status')!='DIRECT_COMMON241_COMPLETED' or d.get('n_points')!=2000 or sha(f)!=d['results_sha256']:
    raise RuntimeError('Incomplete/checksum failed '+ident)
   with f.open(newline='') as h: rows=list(csv.DictReader(h))
   if len(rows)!=2000 or len({r['test_id'] for r in rows})!=2000:
    raise RuntimeError('Wrong TEST2000 cardinality '+ident)
   summaries.append(d)
 old_total=17878
 new_total=sum(int(x['joint_success']) for x in summaries)
 changed=sum(int(x['joint_changed_vs_historical']) for x in summaries)
 summary={'status':'NINE_DIRECT_PINN_COMMON241_REEVALUATED','n_networks':9,
  'n_direct_point_evaluations':18000,'n_joint_pass_common':new_total,
  'joint_percent_common':new_total/180,'n_historical_direct_pass':old_total,
  'changed_pointwise_classifications':changed,
  'unchanged_original_training':True,'unchanged_original_test_references':True,
  'seed1234_separate_historical_provenance_used':True,
  'derived_fixedroot_reference_tails_used_for_890_points':True,
  'timing_scope':'NO_FULL_END_TO_END_TIMES_MEASURED',
  'per_config':summaries}
 p=out/'DIRECT_COMMON241_CONSOLIDATED.json'
 if p.exists():raise RuntimeError('Consolidated summary already exists')
 p.write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
 print('DIRECT_COMMON241_COMPLETE',json.dumps({'joint':new_total,'changed':changed,'n':18000}),flush=True)
if __name__=='__main__':main()
