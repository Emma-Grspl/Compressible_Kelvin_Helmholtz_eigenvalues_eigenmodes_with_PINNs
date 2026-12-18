#!/usr/bin/env python3
"""Read-only evidence audit of the frozen subsonic KH P4 harmonisation.

Does not submit jobs, load PINNs, recompute eigenmodes, change source files,
restore archives, write to $WORK/$SCRATCH/$STORE, or declare absent evidence passed.
Reports only to stdout; the shell wrapper may write a log under $HOME.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

EXPECTED = {
    'N680_seed1234':1984, 'N680_seed2345':1984,'N680_seed3456':1984,
    'N720_seed1234':1984, 'N720_seed2345':1987,'N720_seed3456':1988,
    'N800_seed1234':1991, 'N800_seed2345':1989,'N800_seed3456':1987,
}
REF_SHA='8e46d320b897152035df77a7d71e5bd204f3942cc3e661710abe413e857f7ed5'
TOTAL_DIRECT=17878
class Audit:
    def __init__(self):self.entries=[]
    def mark(self,label,status,detail):
        self.entries.append((status,label,detail))
        print(f'{status:6s} | {label:47s} | {detail}',flush=True)
    def check(self,label,ok,detail):self.mark(label,'PASS' if ok else 'FAIL',detail)
    def review(self,label,detail):self.mark(label,'REVIEW',detail)
    def tally(self):
        c=Counter(x[0] for x in self.entries)
        print('\nAUDIT_TOTALS',json.dumps(c,sort_keys=True),flush=True)
        if c['FAIL']:
            print('VERDICT=DO_NOT_FREEZE_YET : failed source-integrity checks',flush=True)
            return 2
        print('VERDICT=PRECISION_HARMONISATION_SUPPORTED; FULL_PROTOCOL_REQUIRES_EVIDENCE_REVIEW',flush=True)
        return 0

def load_json(p):
    try:
        with p.open('r',encoding='utf-8') as f:return json.load(f)
    except (OSError,ValueError) as e:raise ValueError(f'{p}: {e}') from e

def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def leaf_paths(j,prefix='',limit=4000):
    """For human audit of foreign report schemas, not for ungrounded assertions."""
    todo=[(prefix,j)]; n=0
    while todo and n<limit:
        p,v=todo.pop();n+=1
        if isinstance(v,dict):
            for k,x in v.items():todo.append((f'{p}.{k}' if p else k,x))
        elif isinstance(v,list):
            for i,x in enumerate(v[:50]):todo.append((f'{p}[{i}]',x))
        else:yield p,v

def list_reports(d,max_files=40):
    """Limited inventory; do not recurse into 24k per-point outputs."""
    if not d.is_dir():return []
    found=[]
    # only reports near top and precisely named summaries in immediate subdirs
    for pat in ('*.json','*/*.json','*/*/REPORT.json','*/*/SUMMARY.json','*/*/FINAL_REPORT.json'):
        for p in d.glob(pat):
            if p.is_file() and p.stat().st_size<=5_000_000:
                found.append(p)
    return sorted(set(found))[:max_files]

def audit():
    a=Audit()
    work=os.environ.get('WORK')
    if not work:
        a.mark('Environment WORK','FAIL','WORK not set');return a.tally()
    root=Path(work)/'KH_SUBSONIC'/'02_P4'
    direct=root/'P4_DIRECT_MODAL_COMMON_FINAL_V1_20261211'
    report=direct/'DIRECT_COMMON241_CONSOLIDATED.json'
    print('=== READ-ONLY KH SUBSONIC P4 FINAL HARMONISATION ===')
    print('ROOT',root)
    print('DIRECT_REPORT',report)
    a.check('P4 direct consolidated report exists',report.is_file(),str(report))
    if not report.is_file():return a.tally()
    try:d=load_json(report)
    except Exception as e:
        a.mark('Direct report JSON syntax','FAIL',str(e));return a.tally()
    a.check('Direct report scientific status',d.get('status')=='NINE_DIRECT_PINN_COMMON241_REEVALUATED',str(d.get('status')))
    a.check('Direct 9 atlases',d.get('n_networks')==9,str(d.get('n_networks')))
    a.check('Direct 18,000 evaluations',d.get('n_direct_point_evaluations')==18000,str(d.get('n_direct_point_evaluations')))
    a.check('Direct 17,878 joint passes',d.get('n_joint_pass_common')==TOTAL_DIRECT,str(d.get('n_joint_pass_common')))
    a.check('No point classification change',d.get('changed_pointwise_classifications')==0,str(d.get('changed_pointwise_classifications')))
    a.check('Historical/new joint agreement',d.get('n_historical_direct_pass')==TOTAL_DIRECT,str(d.get('n_historical_direct_pass')))
    a.check('Fixed-root classical extension used',d.get('derived_fixedroot_reference_tails_used_for_890_points') is True,str(d.get('derived_fixedroot_reference_tails_used_for_890_points')))
    a.check('Original TEST2000 unchanged',d.get('unchanged_original_test_references') is True,str(d.get('unchanged_original_test_references')))
    a.check('Original training unchanged',d.get('unchanged_original_training') is True,str(d.get('unchanged_original_training')))
    entries=d.get('per_config',[])
    a.check('Per-config nine unique entries',len(entries)==9 and len(set(x.get('configuration') for x in entries))==9,f'{len(entries)} entries')
    got={x.get('configuration'):x for x in entries if isinstance(x,dict)}
    a.check('Expected 3 budgets × 3 seeds',set(got)==set(EXPECTED),'missing='+','.join(sorted(set(EXPECTED)-set(got)))+' extra='+','.join(sorted(set(got)-set(EXPECTED))))
    total=0
    ids_shared=None
    for name in EXPECTED:
        rec=got.get(name)
        if rec is None:continue
        n=rec.get('n_points');jp=rec.get('joint_success');total+=int(jp or 0)
        a.check('Config '+name+' count & joint',n==2000 and jp==EXPECTED[name],f'n={n} joint={jp} expected={EXPECTED[name]}')
        a.check('Config '+name+' consistency',all((rec.get('status')=='DIRECT_COMMON241_COMPLETED',rec.get('joint_changed_vs_historical')==0,rec.get('reference_extension_sha256')==REF_SHA,rec.get('original_frozen_checkpoints_used') is True,rec.get('no_retraining') is True,rec.get('no_shooting') is True)),f"status={rec.get('status')}, changed={rec.get('joint_changed_vs_historical')}, fixedroot_sha={str(rec.get('reference_extension_sha256'))[:12]}")
        receipt_path=direct/(name+'.COMPLETE.json')
        a.check('Config '+name+' completion receipt',receipt_path.is_file(),str(receipt_path))
        if receipt_path.is_file():
            try:
                receipt=load_json(receipt_path)
                a.check('Config '+name+' receipt matches consolidated',
                        receipt.get('results_sha256')==rec.get('results_sha256') and
                        receipt.get('joint_success')==jp and
                        receipt.get('n_points')==2000,
                        f"sha={str(receipt.get('results_sha256'))[:12]} n={receipt.get('n_points')} joint={receipt.get('joint_success')}")
            except Exception as e:a.mark('Config '+name+' receipt parse','FAIL',str(e))
        p=direct/(name+'.csv')
        a.check('Config '+name+' pointwise CSV',p.is_file(),str(p))
        if not p.is_file():continue
        try:
            digest=hash_file(p)
            a.check('Config '+name+' CSV SHA256',digest==rec.get('results_sha256'),digest)
            with p.open('r',newline='',encoding='utf-8-sig') as f:
                r=csv.DictReader(f)
                fields=r.fieldnames or []
                point_rows=list(r)
            a.check('Config '+name+' CSV rows',len(point_rows)==2000,f'{len(point_rows)} rows')
            idcol=next((x for x in ('test_id','point_id','TEST_ID','id') if x in fields),None)
            if idcol:
                idset={x[idcol] for x in point_rows}
                a.check('Config '+name+' unique TEST IDs',len(idset)==2000,f'unique={len(idset)}')
                if not all(re.fullmatch(r'T2000_[0-9]{4}',tid) for tid in idset):
                    a.review('Config '+name+' TEST naming convention','Not all TEST IDs match canonical T2000_XXXX')
                if ids_shared is None:ids_shared=idset
                else:a.check('Config '+name+' same TEST ID set',idset==ids_shared,f'overlap={len(idset & ids_shared)}')
            else:a.review('Config '+name+' TEST key',f'No identifiable TEST id column in {fields}')
            statuscol=next((x for x in ('joint_success','joint_pass_common','joint_pass','success_joint','scientific_joint_pass','joint_ok') if x in fields),None)
            if statuscol:
                values=[str(x[statuscol]).strip().lower() for x in point_rows]
                if set(values)<=set(('0','1','true','false','yes','no')):
                    success=sum(v in ('1','true','yes') for v in values)
                    a.check('Config '+name+' independently counted',success==jp,f'sum({statuscol})={success}')
                else:a.review('Config '+name+' joint CSV encoding',f'column {statuscol} has values {sorted(set(values))[:12]}')
            else:a.review('Config '+name+' schema for joint re-count',','.join(fields[:24]))
        except Exception as e:
            a.mark('Config '+name+' CSV inspect','FAIL',str(e))
    a.check('Nine configs sum jointly',total==TOTAL_DIRECT,f'{total}/{18000}')
    a.check('Direct final joint percent',abs(float(d.get('joint_percent_common',-100))-TOTAL_DIRECT/18000*100)<1e-8,str(d.get('joint_percent_common')))
    refroot=root/'P4_REFERENCE_FIXEDROOT_EXTEND_V1_20261211'/'FULL'
    ref_file=refroot/'DERIVED_REFERENCE_FULLGRID_890.npz'
    a.check('Derived 890 reference dataset present',ref_file.is_file(),str(ref_file))
    if ref_file.is_file():
        try:
            import numpy as np
            with np.load(ref_file,allow_pickle=False) as ff:
                preview={k:list(ff[k].shape) for k in ff.files[:12]}
            print('DERIVED_REF_ARRAYS_SAMPLE',json.dumps(preview,sort_keys=True))
        except Exception as e:a.review('Read derived NPZ structure',str(e))
    # These are independent historical campaigns; existence is not acceptance of
    # their numerical claims. No metrics are guessed from keys or matching numbers.
    other=[
        ('C1 harmonized method scoring',root/'P4_SCIENTIFIC_SCORING_C1_V1_20261210'/'REPORT.json'),
        ('Independent P4 checks',root/'P4_FINAL_THREE_CHECKS_V1_20261210'/'FINAL_CHECKS_REPORT.json'),
    ]
    for label,p in other:
        a.check(label+' report exists',p.is_file(),str(p))
        if p.is_file():
            try:
                j=load_json(p)
                vals=[]
                for path,v in leaf_paths(j):
                    if isinstance(v,(int,float)) and not isinstance(v,bool) and (v in (17878,17991,4580,6000,18000,890,10257,12324)):
                        vals.append((path,v))
                print('EVIDENCE_VALUES '+label, json.dumps(vals[:30],ensure_ascii=False))
                print('REPORT_KEYS '+label,json.dumps(list(j)[:35] if isinstance(j,dict) else type(j).__name__,ensure_ascii=False))
            except Exception as e:a.mark(label+' JSON parse','FAIL',str(e))
    close=root/'P4_PROTOCOL_CLOSEOUT_V1_20261211'
    a.check('Common modal protocol closeout present',close.is_dir(),str(close))
    if close.is_dir():
        reports=list_reports(close)
        print('CLOSEOUT_REPORTS',len(reports))
        for p in reports[:40]:
            print('  ',p.relative_to(root),p.stat().st_size)
    # Spec-required scientific distinctions not concluded by a 18K direct report.
    a.review('Solver numerical certification','Confirm shared DOP853/TRF, c_r=0, root residual ≤1e-8, strict modal reconstruction on original certification manifests')
    a.review('Common scientific thresholds','Confirm spectral 0.01 / 0.10 / 0.002, modal L2<=0.35, overlaps>=0.90/0.80, 241 grid, 2% ref mask and >=32 points in evaluation source')
    a.review('Paired method counts','Cross-check independent C1 report: PINN-seeded 17991/18000, random 4580/6000; no repeated random baseline')
    a.review('Random multistart','Post-hoc OR 1953/2000 does NOT certify protocol first-numerically-certified stopping or its cost; inspect multistart source')
    timing=d.get('timing_scope')
    a.review('Common CPU end-to-end timing','Direct report timing_scope='+repr(timing)+'; never claim matched end-to-end speedup without matched timing evidence')
    a.review('Direct mode archival extent','The 18,000 raw p(y),q(y) profiles were not persisted; pointwise classifications and results were persisted')
    return a.tally()

if __name__=='__main__':
    sys.exit(audit())
