#!/usr/bin/env python3
"""Qualify 14 Stage-4 off-grid KH anchor proposals, reusing frozen Stage-3 P1/P3 runner.

This module NEVER uses REF2000 cr/ci as labels or solver seeds. It imports the
immutable Stage-3 classical runner and delegates all spectral/modal numerical
work to its exact task_run algorithm, with an independently checked task list.

Numeric/modal convergence != independent/global physical branch certification.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from collections import Counter

VERSION = 'KH_SUP_S4_AB_CLASSICAL_14_V1'
FROZEN3_MANIFEST_SHA = '8c063b25f6f668b46dbffa0e93722e2f84c3f40d7dcf0e8ada6d978a2a8441e4'
EXPECTED_REGION = {'S4_A_LOW_M': 8, 'S4_B_HIGH_M': 6}
REQUIRED_THRESHOLDS = {
    'MAX_RES': 1e-8, 'MAX_DELTA': 1e-7, 'MAX_REL_CI': .005,
    'MAX_MODAL_MATCH': 1e-6, 'MAX_MODAL_L2': 1e-3, 'MAX_TAIL': 1e-5,
}

def die(msg):
    raise RuntimeError('[STOP] '+msg)

def require(cond,msg):
    if not cond:die(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def getjson(path):
    with Path(path).open(encoding='utf-8') as f:return json.load(f)

def getcsv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def output(path,obj):
    data=(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    with Path(path).open('xb') as f:f.write(data)

def coord(r):return (round(float(r['Mach']),9),round(float(r['alpha']),9))

def frozen_check(stage3,proposals,baseline):
    require(stage3.name=='new_baseline_complete_frozen','Stage3 must be immutable freeze')
    marker=getjson(stage3/'FROZEN_OK.json')
    require(marker.get('complete') is True,'Stage3 freeze marker incomplete')
    require(marker.get('manifest_sha256')==FROZEN3_MANIFEST_SHA,'Unknown Stage3 freeze provenance')
    require(sha(stage3/'FILE_MANIFEST.json')==FROZEN3_MANIFEST_SHA,'Frozen Stage3 manifest hash mismatch')
    require(marker.get('stage3_coverage',{}).get('ref2000')==2000,'Frozen Stage3 REF2000 coverage invalid')
    require(marker.get('stage3_coverage',{}).get('anchors')==85,'Frozen Stage3 anchor number invalid')
    require(marker.get('stage3_coverage',{}).get('charts')==14,'Frozen Stage3 chart number invalid')
    plan=getjson(proposals/'00_SUMMARY.json')
    require(plan.get('source_stage3_manifest_sha256')==FROZEN3_MANIFEST_SHA,'Plan does not match frozen Stage3')
    require(plan.get('n_hard')==114 and plan.get('n_off_grid_proposals')==14 and plan.get('n_new_numerical_eigenpairs')==0,'Unexpected targeting plan')
    ref=stage3/'upstream_frozen_B/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv'
    require(sha(ref)==plan['source_ref2000_sha256'],'REF2000 reference modified since targeting')
    require(len(getcsv(ref))==2000,'Bad REF2000 file')
    old_idx=getcsv(stage3/'experiment/payload/assets/MODAL_REFERENCE_INDEX_85.csv')
    require(len(old_idx)==85 and len({coord(r) for r in old_idx})==85,'Invalid Stage3 N85 index')
    proposal=getcsv(proposals/'03_OFF_GRID_ANCHOR_PROPOSALS_UNQUALIFIED.csv')
    require(len(proposal)==14,'Expected exactly fourteen proposals')
    require(Counter(r['region'] for r in proposal)==EXPECTED_REGION,'Expected eight low / six high')
    occupied={coord(r) for r in getcsv(ref)} | {coord(r) for r in old_idx}
    occupied_all=set(occupied)
    for row in proposal:
        require(row['classification']=='PROPOSED_UNQUALIFIED_NO_TRAINING','Unexpected proposal qualification status')
        m,a=float(row['Mach']),float(row['alpha'])
        require(math.isfinite(m) and math.isfinite(a) and a>0 and 1.0<=m<=2.0,'Invalid proposal coordinate')
        require(coord(row) not in occupied,'Proposal overlaps reference or existing anchor: '+row['proposal_id'])
        occupied.add(coord(row))
        require(all(c in {'C00','C01'} if row['region']=='S4_A_LOW_M' else c in {'C40','C41'} for c in row['eligible_charts'].split(';')),
                'Unexpected targeted charts on '+row['proposal_id'])
        require('V3' not in row['source_of_nearby_failure'] and 'UNCONFIRMED' not in row['source_of_nearby_failure'],
                'Proposed coordinate seeded by unconfirmed diagnostic branch')
    require(len(occupied)==len(occupied_all)+14,'Proposal coordinates duplicated')
    # All prior numerical seed references are strictly classical, never REF2000 labels.
    seed_files=[]
    seeds=[]
    for i in range(76):
        path=baseline/'campaign/atlas_n76_anchors_rebuild_v2/results'/f'task_{i:03d}'/'RESULT.json'
        require(path.is_file(),'Missing prior N76 classical result: '+str(path))
        r=getjson(path);s=r.get('selected_spectral')
        if s is None:continue
        cr,ci=float(s['cr']),float(s['ci'])
        if not (math.isfinite(cr) and math.isfinite(ci) and ci>0):continue
        # Explicit errors/branch flags reject seeds, but lack of such fields in historical artifacts is permitted.
        if r.get('errors') or r.get('branch_review_flags') or r.get('provisional_numeric_modal_pass') is False:continue
        seeds.append({'id':i, 'Mach':float(r['Mach']),'alpha':float(r['alpha']),
                      'cr':cr,'ci':ci,'result_sha256':sha(path), 'source':'N76_CLASSICAL'})
        seed_files.append([str(path),sha(path)])
    require(len(seeds)>=12,'Insufficient qualified historical classical N76 seeds')
    for i in range(9):
        path=stage3/'experiment/classical_new9_v1/results'/f'task_{i:02d}'/'RESULT.json'
        require(path.is_file(),'Missing immutable Stage3 classical result: '+str(path))
        r=getjson(path);s=r.get('selected_spectral')
        require(r.get('provisional_numeric_modal_pass') is True and not r.get('errors') and not r.get('branch_review_flags') and s is not None,
                'Stage3 numerical seed not accepted: '+str(path))
        cr,ci=float(s['cr']),float(s['ci'])
        require(math.isfinite(cr) and math.isfinite(ci) and ci>0,'Stage3 seed nonpositive/nonfinite')
        seeds.append({'id':76+i, 'Mach':float(r['Mach']),'alpha':float(r['alpha']),
                      'cr':cr,'ci':ci,'result_sha256':sha(path), 'source':'STAGE3_CLASSICAL'})
        seed_files.append([str(path),sha(path)])
    require(len(seeds)>=21,'Not enough seed candidates from N76 + Stage3')
    runner_path=stage3/'experiment/tools/compute_new9_v1.py'
    require(runner_path.is_file(),'Frozen Stage3 validated P1/P3 classical runner absent')
    tasks=[]
    for i,row in enumerate(proposal):
        m,a=float(row['Mach']),float(row['alpha'])
        pool=[s for s in seeds if s['source']=='N76_CLASSICAL' or row['region']=='S4_B_HIGH_M']
        pool.sort(key=lambda s:(((s['Mach']-m)/.16)**2+((s['alpha']-a)/.09)**2, s['id']))
        nearest=pool[:3]
        require(len(nearest)==3,'Fewer than 3 classical seeds at '+row['proposal_id'])
        # S4 low Mach must *never* seed from old Stage3 high-Mach anchors.
        if row['region']=='S4_A_LOW_M':
            require(all(s['source']=='N76_CLASSICAL' for s in nearest),'Low-Mach seed leakage')
        # Frozen Stage3 task_run formats integer seed IDs with :03d.
        require(all(isinstance(s['id'],int) for s in nearest),'P1/P3 runner requires integer seed IDs')
        # This matches the frozen Stage3 task_run input schema exactly.
        tasks.append({'index':i,'anchor_id':row['proposal_id'], 'Mach':m,'alpha':a,
                      'seeds':nearest,'region':row['region'], 'eligible_charts':row['eligible_charts'],
                      'source':'independent classical N76 / Stage3 eigenpairs only',
                      'no_REF2000_label_use':True, 'status':'PENDING'})
    fingerprints={'version':VERSION,'frozen_stage3_marker_sha256':sha(stage3/'FROZEN_OK.json'),
      'frozen_stage3_manifest_sha256':FROZEN3_MANIFEST_SHA,
      'source_proposal_csv_sha256':sha(proposals/'03_OFF_GRID_ANCHOR_PROPOSALS_UNQUALIFIED.csv'),
      'source_targeting_summary_sha256':sha(proposals/'00_SUMMARY.json'),
      'source_ref2000_sha256':sha(ref), 'source_modal_index_85_sha256':sha(stage3/'experiment/payload/assets/MODAL_REFERENCE_INDEX_85.csv'),
      'classical_runner_sha256':sha(runner_path),
      'classical_seed_files':seed_files,
      'n_proposals':14,'n_seed_candidates':len(seeds),
      'no_ref2000_eigenvalues_modes_as_labels_or_seeds':True,
      'science':'Reuses frozen stage3 compute_new9_v1.task_run and unchanged P1/V5/P3 solver thresholds. Numeric readiness != global branch certificate.',
      'critical':'No training or tuning is authorized until all candidate eigenpairs/modes pass local checks and branch concerns have been examined.'}
    return tasks,fingerprints,runner_path

def prepare(stage3,proposals,baseline,out):
    require(not out.exists(),'Output already exists: '+str(out))
    require(out.parent.is_dir(),'Create Stage4 experiment parent first')
    tasks,source,_=frozen_check(stage3,proposals,baseline)
    out.mkdir(exist_ok=False)
    output(out/'01_TASKS.json',tasks)
    source['task_manifest_sha256']=sha(out/'01_TASKS.json')
    output(out/'00_INPUTS.json',source)
    (out/'results').mkdir()
    print('[PREPARED] 14 genuinely off-REF2000 pilot proposals; 8 low Mach / 6 high Mach')
    print('[SOURCES] 76 historical N76 and 9 Stage3 classical anchor results checked')
    print('[NO TRAINING LABELS] Proposed positions only; no REF2000 eigenpairs used')

def validate(stage3,proposals,baseline,out):
    tasks,inputs,runner=frozen_check(stage3,proposals,baseline)
    require(out.is_dir(),'Output not prepared')
    old=getjson(out/'00_INPUTS.json')
    require(sha(out/'01_TASKS.json')==old['task_manifest_sha256'],'Frozen S4 tasks file changed')
    require(getjson(out/'01_TASKS.json')==tasks,'S4 task manifest differs from classical seeds/proposals')
    source=dict(inputs)
    source['task_manifest_sha256']=old['task_manifest_sha256']
    require(source==old,'Stage4 source fingerprints or coordinates changed')
    return tasks,runner

def run_task(i,stage3,proposals,baseline,out):
    tasks,runner=validate(stage3,proposals,baseline,out)
    require(0<=i<14,'Invalid task index: '+str(i))
    dest=out/'results'/f'task_{i:02d}'
    require(not dest.exists(),'Task already executed: '+str(dest))
    spec=importlib.util.spec_from_file_location('s4_frozen_stage3_p3_numeric_runner',runner)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    for name,value in REQUIRED_THRESHOLDS.items():
        require(getattr(mod,name,None)==value,'Unexpected frozen P1/P3 tolerance: '+name)
    mod.VERSION=VERSION
    # Only its task lookup is redirected. The spectral/modal solver and all gates are
    # precisely those of the immutable Stage3 runner, already used for 9 new points.
    mod.validate=lambda g,b,o:tasks
    print('[S4 CLASSICAL TASK]',i,tasks[i]['anchor_id'],tasks[i]['region'],
          'M=',tasks[i]['Mach'],'alpha=',tasks[i]['alpha'],flush=True)
    mod.task_run(i,proposals,baseline,out)

def summarize(stage3,proposals,baseline,out):
    tasks,_=validate(stage3,proposals,baseline,out)
    rows=[]
    for t in tasks:
        i=t['index'];pth=out/'results'/f'task_{i:02d}'/'RESULT.json'
        if not pth.exists():
            rows.append({'index':i,'anchor_id':t['anchor_id'],'region':t['region'],'status':'MISSING'})
            continue
        r=getjson(pth);m=out/'results'/f'task_{i:02d}'/'modal_arrays.npz'
        exact=bool(abs(float(r['Mach'])-t['Mach'])<1e-12 and abs(float(r['alpha'])-t['alpha'])<1e-12 and r.get('anchor_id')==t['anchor_id'])
        good=(exact and r.get('provisional_numeric_modal_pass') is True and bool(r.get('selected_spectral'))
              and not r.get('errors') and not r.get('branch_review_flags') and m.is_file())
        rows.append({'index':i,'anchor_id':t['anchor_id'],'region':t['region'],
            'Mach':t['Mach'],'alpha':t['alpha'],
            'cr':None if r.get('selected_spectral') is None else r['selected_spectral']['cr'],
            'ci':None if r.get('selected_spectral') is None else r['selected_spectral']['ci'],
            'status':'NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED' if good else 'REVIEW',
            'modal_npz_sha256':sha(m) if m.is_file() else None,
            'result_sha256':sha(pth),'errors':r.get('errors'),'branch_review_flags':r.get('branch_review_flags'),
            'same_exact_coordinate':exact})
    status=Counter(r['status'] for r in rows)
    report={'version':VERSION,'source_input_sha256':sha(out/'00_INPUTS.json'),
            'tasks_sha256':sha(out/'01_TASKS.json'),
            'counts':{k:status.get(k,0) for k in ('MISSING','REVIEW','NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED')},
            'points':rows,'all_14_numerically_ready':status.get('NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED')==14,
            'full_global_branch_certification':False,'REF2000_diagnostic_not_used_as_training_labels':True}
    require(not (out/'02_NUMERICAL_REPORT.json').exists(),'Report exists; no overwrite')
    output(out/'02_NUMERICAL_REPORT.json',report)
    print('[REPORT]',report['counts'],'->',out/'02_NUMERICAL_REPORT.json')
    print('[BRANCH] Local numerical checks only. Global physical branch identity not certified.')
    if not report['all_14_numerically_ready']:raise SystemExit(2)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('frozen3','proposals','baseline','out'):
        ap.add_argument('--'+name,required=True,type=Path)
    act=ap.add_mutually_exclusive_group(required=True)
    act.add_argument('--prepare',action='store_true')
    act.add_argument('--preflight',action='store_true')
    act.add_argument('--task',type=int)
    act.add_argument('--summarize',action='store_true')
    a=ap.parse_args()
    frozen3,proposals,baseline,out=(getattr(a,n).resolve() for n in ('frozen3','proposals','baseline','out'))
    require(frozen3!=out and frozen3 not in out.parents and out not in frozen3.parents,'Cannot write under frozen Stage3')
    require(baseline!=out and baseline not in out.parents and out not in baseline.parents,'Cannot write into baseline')
    require(proposals!=out and proposals not in out.parents and out not in proposals.parents,'Cannot write into proposal audit')
    if a.prepare:prepare(frozen3,proposals,baseline,out)
    elif a.preflight:
        tasks,runner=validate(frozen3,proposals,baseline,out)
        print('[PREFLIGHT PASS]',len(tasks),'proposals; pinned frozen runner',sha(runner),
              '; exact P1/P3 stringent modal+spectral checks',flush=True)
    elif a.task is not None:run_task(a.task,frozen3,proposals,baseline,out)
    else:summarize(frozen3,proposals,baseline,out)
if __name__=='__main__':main()
