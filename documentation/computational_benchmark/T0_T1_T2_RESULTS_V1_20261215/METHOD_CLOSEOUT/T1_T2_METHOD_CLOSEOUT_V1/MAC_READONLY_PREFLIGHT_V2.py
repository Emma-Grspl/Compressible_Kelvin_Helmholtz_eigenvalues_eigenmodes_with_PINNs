#!/usr/bin/env python3
"""Read-only documentary preflight. Never imports scientific modules or Torch."""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json
from pathlib import Path

ALLOWED={'PASS','FAIL','BLOCKED','PARTIAL','UNVERIFIED','NOT_APPLICABLE'}
SUB_REG='documentation/cross_regime_audit/MISSING_CANONICAL_CHECKPOINTS.csv'
SUP_REG='supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/MODEL_REGISTRY.csv'
WRAPPER_SHA='fefbf474f222635e292111a18d5709cb2960922fc3691b243e3f04a6116f4105'
HYBRID_CSV='subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/PINN_SEEDED_SHOOTING_BY_POINT.csv'
RANDOM_CSV='subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/RANDOM_SEEDED_SHOOTING_BY_POINT.csv'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''): h.update(b)
 return h.hexdigest()

def rows(p):
 with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def evaluate(root, wrapper=None, hybrid_root=None, random_root=None):
 root=Path(root); anomalies=[]; details={}
 def add(code,path,msg): anomalies.append({'code':code,'path':str(path),'message':msg})
 sr=root/SUB_REG; ur=root/SUP_REG
 checkpoints_ok=configs_ok=True
 if not sr.is_file(): add('MISSING_SUB_REGISTRY',sr,'required 450-row registry absent'); checkpoints_ok=configs_ok=False; sub=[]
 else:
  sub=rows(sr)
  if len(sub)!=450:add('SUB_REGISTRY_COUNT',sr,f'expected 450 got {len(sub)}');checkpoints_ok=configs_ok=False
  ids=[(r.get('configuration'),r.get('expert')) for r in sub]
  if len(ids)!=len(set(ids)):add('DUPLICATE_SUB_ID',sr,'duplicate configuration/expert');checkpoints_ok=False
  for r in sub:
   cp=root/r.get('verified_local_path','');cfg=root/r.get('config_path','')
   if not cp.is_file():add('MISSING_CHECKPOINT',cp,'sub checkpoint missing');checkpoints_ok=False
   elif sha(cp)!=r.get('expected_checkpoint_sha256'):add('CHECKPOINT_SHA',cp,'sub checkpoint hash mismatch');checkpoints_ok=False
   if not cfg.is_file():add('MISSING_CONFIG',cfg,'sub config missing');configs_ok=False
   elif sha(cfg)!=r.get('expected_config_sha256'):add('CONFIG_SHA',cfg,'sub config hash mismatch');configs_ok=False
 if not ur.is_file():add('MISSING_SUP_REGISTRY',ur,'required 51-row registry absent');checkpoints_ok=configs_ok=False; sup=[]
 else:
  sup=rows(ur)
  if len(sup)!=51:add('SUP_REGISTRY_COUNT',ur,f'expected 51 got {len(sup)}');checkpoints_ok=configs_ok=False
  ids=[(r.get('atlas'),r.get('parent')) for r in sup]
  if len(ids)!=len(set(ids)):add('DUPLICATE_SUP_ID',ur,'duplicate atlas/parent');checkpoints_ok=False
  for r in sup:
   cp=root/f"supersonic/atlas/checkpoints/{r.get('atlas')}/{r.get('parent')}/selected_checkpoint.pt"
   cfg=root/f"supersonic/scripts/pipelines/{r.get('atlas')}/{r.get('parent')}/resolved_config.json"
   if not cp.is_file():add('MISSING_CHECKPOINT',cp,'sup checkpoint missing');checkpoints_ok=False
   elif sha(cp)!=r.get('checkpoint_sha256'):add('CHECKPOINT_SHA',cp,'sup checkpoint hash mismatch');checkpoints_ok=False
   if not cfg.is_file():add('MISSING_CONFIG',cfg,'sup config missing');configs_ok=False
 wrapper_ok=False
 if wrapper:
  wp=Path(wrapper)
  if not wp.is_file():add('MISSING_WRAPPER',wp,'exact sup wrapper absent')
  elif sha(wp)!=WRAPPER_SHA:add('WRAPPER_SHA',wp,'exact sup wrapper hash mismatch')
  else:wrapper_ok=True
 else:add('MISSING_WRAPPER','<not supplied>','exact sup wrapper path not supplied')
 missing_packages=[name for name in ('numpy','scipy','pandas','torch') if importlib.util.find_spec(name) is None]
 for name in missing_packages:add('MISSING_PYTHON_PACKAGE',name,'required scientific runtime package absent from active Python')
 condensed=[]
 for label,rel,expect in [('hybrid',HYBRID_CSV,18000),('random',RANDOM_CSV,6000)]:
  p=root/rel
  if not p.is_file():add('MISSING_CONDENSED_ROOT_TABLE',p,'condensed root evidence absent');continue
  rr=rows(p);condensed.extend(rr)
  if len(rr)!=expect:add('CONDENSED_ROOT_COUNT',p,f'expected {expect} got {len(rr)}')
 ids=[(r.get('method'),r.get('config'),r.get('test_id')) for r in condensed]
 if len(ids)!=len(set(ids)):add('DUPLICATE_ROOT_ID','condensed-tables','duplicate method/config/test_id')
 condensed_complete=(len(condensed)==24000 and len(ids)==len(set(ids)) and sum(r.get('root_certified','').lower() in ('true','1') for r in condensed)==22581)
 if condensed and not condensed_complete:add('CONDENSED_ROOT_POPULATION','condensed-tables','expected 24000 attempts and 22581 certified roots')
 expected_chunks={'hybrid':180,'random':60}; chunk_counts={}
 for name,p in [('hybrid',hybrid_root),('random',random_root)]:
  if not p:chunk_counts[name]=0;add('ROOT_PACKET_PATH_UNSET',name,'root path not supplied');continue
  q=Path(p); files=list(q.glob('chunks/*/chunk_*/SPECTRAL_RESULTS.jsonl')) if q.is_dir() else []
  chunk_counts[name]=len(files)
  if len(files)!=expected_chunks[name]:add('ROOT_PACKET_PARTIAL',q,f"expected {expected_chunks[name]} chunks got {len(files)}")
 root_complete=chunk_counts==expected_chunks
 verdicts={
  'T1_CHECKPOINT_INTEGRITY':'PASS' if checkpoints_ok else 'FAIL',
  'T1_DRIVER_PROVENANCE':'PASS' if wrapper_ok else 'PARTIAL',
  'T1_ENVIRONMENT_READINESS':'PASS' if checkpoints_ok and configs_ok and wrapper_ok and not missing_packages else 'BLOCKED',
  'T1_COMPUTE_NODE_VALIDATION':'UNVERIFIED',
  'T1_PILOT_READINESS':'PARTIAL' if checkpoints_ok and configs_ok and wrapper_ok else 'BLOCKED',
  'T2_ROOT_PACKET_AVAILABILITY':'PASS' if root_complete else ('PARTIAL' if condensed_complete or any(chunk_counts.values()) else 'BLOCKED'),
  'T2_ROOT_PACKET_INTEGRITY':'UNVERIFIED' if not root_complete else 'PARTIAL',
  'T2_ROOT_PACKET_COVERAGE':'PASS' if root_complete else 'PARTIAL',
  'T2_FIXED_ROOT_REPLAY_FEASIBILITY':'PARTIAL' if root_complete else 'BLOCKED',
  'T2_PILOT_READINESS':'BLOCKED',
 }
 assert set(verdicts.values())<=ALLOWED
 details.update({'sub_rows':len(sub),'sup_rows':len(sup),'condensed_root_rows':len(condensed),'condensed_certified_roots':sum(r.get('root_certified','').lower() in ('true','1') for r in condensed),'missing_python_packages':missing_packages,'root_chunk_counts':chunk_counts})
 return {'schema_version':'2.0','read_only':True,'verdicts':verdicts,'details':details,'anomalies':anomalies,'anomaly_count':len(anomalies)}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--repo-root',required=True);ap.add_argument('--sup-wrapper');ap.add_argument('--hybrid-root');ap.add_argument('--random-root');a=ap.parse_args()
 print(json.dumps(evaluate(a.repo_root,a.sup_wrapper,a.hybrid_root,a.random_root),indent=2,sort_keys=True))
if __name__=='__main__':main()
