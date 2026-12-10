#!/usr/bin/env python3
"""Read-only REF2000-V2 + V3 numerical-candidate continuity audit.

Consumes the frozen 2000 V2 target/results and 22 V3 recovery results.
Creates new, independent diagnostic files; DOES NOT certify Blumen branch identity,
or rewrite any original, modal, or solver artifacts.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

VERSION = 'REF2000_BRANCH_CONTINUITY_AUDIT_V1'
EXPECTED = Counter({'SCREEN_PASS':1978,'UNRESOLVED_SPECTRAL':21,'REVIEW_SPECTRAL':1})

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def dump(v):
    return json.dumps(v,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n'

def csv_text(rows,fields):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=fields,extrasaction='ignore',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()

def write_frozen(path,content):
    # Never rewrite any existing output, except to verify bitwise equality for idempotent calls.
    if path.exists():
        if path.read_text(encoding='utf-8') != content:
            raise RuntimeError('Existing audit output differs. Refusing overwrite: '+str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('x',encoding='utf-8') as f:f.write(content)
    except FileExistsError:
        if path.read_text(encoding='utf-8') != content:raise

def as_float(v):
    x=float(v)
    if not math.isfinite(x):raise ValueError('Nonfinite numerical data')
    return x

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ref',type=Path,required=True)
    p.add_argument('--recovery',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    ref,recovery,out=(x.expanduser().resolve() for x in (args.ref,args.recovery,args.out))
    if not ref.is_dir() or not recovery.is_dir():raise RuntimeError('Missing input folder')
    if ref==recovery or any(out==x or out in x.parents or x in out.parents for x in (ref,recovery)):
        raise RuntimeError('Audit output must be in independent sibling directory (not inside source)')

    targets_path=ref/'TARGETS_2000.json'
    blocks_path=ref/'BLOCKS_205.json'
    rec_tasks_path=recovery/'V3_TASKS_22.json'
    rec_summary_path=recovery/'V3_RECOVERY_SUMMARY_COMPLETE_22.json'
    if not rec_summary_path.is_file():raise RuntimeError('Missing complete 22-task summary')
    rec_summary=load(rec_summary_path)
    for key,value in [('finished_tasks',22),('recovered_targets_numeric_only',22),('candidate_numeric_modal_pass',22),('blumen_branch_newly_certified',0)]:
        if rec_summary.get(key)!=value:raise RuntimeError(f'Unexpected V3 summary {key}={rec_summary.get(key)}')
    targets=load(targets_path);blocks=load(blocks_path);tasks=load(rec_tasks_path)
    if len(targets)!=2000 or len(blocks)!=205 or len(tasks)!=22:
        raise RuntimeError('Unexpected target/block/recovery task count')
    mapping={int(tid):int(b['task_index']) for b in blocks for tid in b['target_ids']}
    if set(mapping)!=set(range(2000)):raise RuntimeError('Noncanonical block mapping')
    to_rec={int(t['target_id']):t for t in tasks}
    if len(to_rec)!=22:raise RuntimeError('Duplicate recovery target')

    table=[];source_states=Counter();num_sources=Counter();blumen=Counter();review=[]
    for idx,t in enumerate(targets):
        tid=int(t['target_id'])
        if tid!=idx:raise RuntimeError('Target index mismatch')
        old_path=ref/f'results/block_{mapping[tid]:03d}/target_{tid:04d}/RESULT.json'
        old=load(old_path);source_states[old['status']]+=1
        if int(old['target_id'])!=tid:raise RuntimeError('V2 result target mismatch: '+str(tid))
        m,a=as_float(t['Mach']),as_float(t['alpha'])
        if abs(m-as_float(old['Mach']))>1e-10 or abs(a-as_float(old['alpha']))>1e-10:
            raise RuntimeError('V2 target coordinate mismatch: '+str(tid))
        if old['status']=='SCREEN_PASS':
            if tid in to_rec:raise RuntimeError('Recovered an existing V2 SCREEN_PASS')
            root=old.get('root')
            if not root:raise RuntimeError('V2 SCREEN_PASS without root '+str(tid))
            z=complex(as_float(root['cr']),as_float(root['ci']))
            source='V2_SCREEN_PASS'
            selected_path=old_path
            bcr='NOT_CHECKED_IN_V3';bci='NOT_CHECKED_IN_V3';dci=None;dcr=None
        else:
            if tid not in to_rec:raise RuntimeError('Unrecovered V2 review '+str(tid))
            task=to_rec[tid]
            f=recovery/f"results/task_{int(task['task_index']):03d}"
            if not (f/'DONE.json').is_file():raise RuntimeError('Missing V3 DONE '+str(tid))
            result=load(f/'RESULT.json')
            if int(result['target_id'])!=tid or int(result['numerical_modal_screen_pass'])!=1 or int(result['candidate_count'])!=1:
                raise RuntimeError('Unexpected recovery result '+str(tid))
            selected_path=f/'candidate_00/CANDIDATE_RESULT.json'
            candidate=load(selected_path)
            if candidate['numerical_modal_status']!='SCREEN_PASS' or candidate.get('physically_identified_as_Blumen_branch') is not False:
                raise RuntimeError('Recovery candidate not provisional numeric pass '+str(tid))
            root=candidate['local_result'].get('root')
            if root is None:raise RuntimeError('Missing V3 root '+str(tid))
            z=complex(as_float(root['cr']),as_float(root['ci']))
            source='V3_NUMERIC_BRANCH_UNCONFIRMED'
            bcr=candidate['blumen']['cr']['physical_agreement']
            bci=candidate['blumen']['ci']['physical_agreement']
            dcr=candidate['blumen']['cr']['absolute_error']
            dci=candidate['blumen']['ci']['absolute_error']
            if bcr=='REVIEW_DISCREPANCY' or bci=='REVIEW_DISCREPANCY':
                review.append({'target_id':tid,'Mach':m,'alpha':a,'cr':z.real,'ci':z.imag,
                  'cr_blumen':candidate['blumen']['cr'], 'ci_blumen':candidate['blumen']['ci']})
            blumen.update((bcr,bci))
        if z.imag<=0:raise RuntimeError('Nonpositive numerical growth '+str(tid))
        num_sources[source]+=1
        table.append({'target_id':tid,'Mach':m,'alpha':a,'cr':z.real,'ci':z.imag,
                      'source':source,'v2_original_status':old['status'],
                      'blumen_cr_v3':bcr,'blumen_ci_v3':bci,
                      'blumen_abs_error_cr_v3':dcr,'blumen_abs_error_ci_v3':dci,
                      'source_result':str(selected_path), 'source_result_sha256':sha(selected_path)})
    if source_states!=EXPECTED or num_sources!=Counter({'V2_SCREEN_PASS':1978,'V3_NUMERIC_BRANCH_UNCONFIRMED':22}):
        raise RuntimeError('Unexpected frozen baseline counts '+str(dict(source_states)))

    by_m=defaultdict(list)
    for r in table:by_m[r['Mach']].append(r)
    if len(by_m)!=41:raise RuntimeError('Expected 41 Mach levels')
    segments=[];interp=[];boundary=[]
    for m,rows in sorted(by_m.items()):
        rows.sort(key=lambda r:r['alpha'])
        for left,right in zip(rows,rows[1:]):
            da=right['alpha']-left['alpha']
            if da<=0:raise RuntimeError('Bad alpha ordering')
            dc=complex(right['cr']-left['cr'],right['ci']-left['ci'])
            segments.append({'Mach':m,'alpha_left':left['alpha'],'alpha_right':right['alpha'],
                    'target_left':left['target_id'],'target_right':right['target_id'],
                    'source_left':left['source'],'source_right':right['source'],
                    'delta_alpha':da,'delta_cr':dc.real,'delta_ci':dc.imag,'abs_delta_c':abs(dc),
                    'slope_abs_dc_dalpha':abs(dc)/da})
        for i,r in enumerate(rows):
            if r['source']!='V3_NUMERIC_BRANCH_UNCONFIRMED':continue
            left=rows[i-1] if i>0 else None;right=rows[i+1] if i+1<len(rows) else None
            z=complex(r['cr'],r['ci'])
            rec={'target_id':r['target_id'],'Mach':m,'alpha':r['alpha'],'cr':r['cr'],'ci':r['ci'],
                 'left_id':left['target_id'] if left else None,'right_id':right['target_id'] if right else None,
                 'left_source':left['source'] if left else None,'right_source':right['source'] if right else None,
                 'left_abs_delta_c':abs(z-complex(left['cr'],left['ci'])) if left else None,
                 'right_abs_delta_c':abs(complex(right['cr'],right['ci'])-z) if right else None,
                 'linear_interp_delta_cr':None,'linear_interp_delta_ci':None,'linear_interp_abs_delta_c':None,
                 'blumen_ci_review':r['blumen_ci_v3']=='REVIEW_DISCREPANCY',
                 'blumen_cr_review':r['blumen_cr_v3']=='REVIEW_DISCREPANCY'}
            if left and right:
                frac=(r['alpha']-left['alpha'])/(right['alpha']-left['alpha'])
                iz=(1-frac)*complex(left['cr'],left['ci'])+frac*complex(right['cr'],right['ci'])
                rec.update({'linear_interp_delta_cr':abs(z.real-iz.real),
                            'linear_interp_delta_ci':abs(z.imag-iz.imag),
                            'linear_interp_abs_delta_c':abs(z-iz)})
            interp.append(rec)
    if len(interp)!=22:raise RuntimeError('Recovery continuity count wrong')
    # Flag large variations as leads, not failures: real branch transitions may be sharp.
    maxseg=sorted(segments,key=lambda x:x['abs_delta_c'],reverse=True)[:30]
    suspicious=sorted(interp,key=lambda x:(x['linear_interp_abs_delta_c'] if x['linear_interp_abs_delta_c'] is not None else -1),reverse=True)

    summary={
     'version':VERSION,'status':'DIAGNOSTIC_ONLY_NOT_BRANCH_CERTIFICATE',
     'expected_targets':2000,'all_numeric_and_modal_screen_pass':2000,
     'source_counts':dict(num_sources),'v2_original_status_counts':dict(source_states),
     'v3_blumen_comparison_counts':dict(blumen),
     'v3_physical_discrepancy_targets':[r['target_id'] for r in review],
     'v3_newly_blumen_branch_certified':0,
     'input_sha256':{'V2_TARGETS_2000.json':sha(targets_path),'V2_BLOCKS_205.json':sha(blocks_path),
              'V3_TASKS_22.json':sha(rec_tasks_path),'V3_RECOVERY_SUMMARY_COMPLETE_22.json':sha(rec_summary_path)},
     'limitations':['Local alpha interpolation is only a branch-continuity diagnostic, not a proof.',
                    'A steep gradient may be physical; a smooth field can still follow the wrong branch.',
                    'Recovered roots remain branch-unconfirmed even when numerically converged.',
                    'The one >1e-2 Blumen comparison warrants physical geometric review; missing comparison is not an error.',
                    'No independent eigensolver, branch topology certificate or eight-setting spectral audit.']}
    out.mkdir(parents=True,exist_ok=True)
    fields=['target_id','Mach','alpha','cr','ci','source','v2_original_status','blumen_cr_v3','blumen_ci_v3','blumen_abs_error_cr_v3','blumen_abs_error_ci_v3','source_result','source_result_sha256']
    nfields=['target_id','Mach','alpha','cr','ci','left_id','right_id','left_source','right_source',
            'left_abs_delta_c','right_abs_delta_c','linear_interp_delta_cr','linear_interp_delta_ci','linear_interp_abs_delta_c',
            'blumen_ci_review','blumen_cr_review']
    sfields=['Mach','alpha_left','alpha_right','target_left','target_right','source_left','source_right','delta_alpha','delta_cr','delta_ci','abs_delta_c','slope_abs_dc_dalpha']
    write_frozen(out/'00_AUDIT_SUMMARY.json',dump(summary))
    write_frozen(out/'01_ALL_2000_NUMERIC_CANDIDATES.csv',csv_text(table,fields))
    write_frozen(out/'02_V3_22_LOCAL_CONTINUITY.csv',csv_text(interp,nfields))
    write_frozen(out/'03_TOP_30_ALPHA_JUMPS.csv',csv_text(maxseg,sfields))
    write_frozen(out/'04_BLUMEN_PHYSICAL_REVIEW.json',dump(review))
    print('AUDIT:',VERSION)
    print('Numerical+modal passes: 2000/2000 (1978 V2 + 22 V3)')
    print('Branch-certified by this audit: 0 (diagnostic only)')
    print('V3 physical discrepancies:',[r['target_id'] for r in review])
    for r in review:
        print('  M={:.3f} alpha={:.9f} ci={:.9f} Blumen-ci={} |delta|={}'.format(
            r['Mach'],r['alpha'],r['ci'],r['ci_blumen'].get('estimate'),r['ci_blumen'].get('absolute_error')))
    print('\nTOP 12 V3 nearest-neighbor interpolation deviations (NOT automatic failures):')
    for r in suspicious[:12]:
        print(' id={:4d} M={:.3f} alpha={:.8f} interp_abs={} left={} right={} Blumen_review={}'.format(
            r['target_id'],r['Mach'],r['alpha'],r['linear_interp_abs_delta_c'],r['left_id'],r['right_id'],r['blumen_ci_review'] or r['blumen_cr_review']))
    print('\nTOP 8 alpha-adjacent jumps across all 2000 points (NOT automatic failures):')
    for r in maxseg[:8]:
        print(' M={:.3f} alpha=[{:.7f},{:.7f}] ids=[{},{}] |delta_c|={:.6g}'.format(
            r['Mach'],r['alpha_left'],r['alpha_right'],r['target_left'],r['target_right'],r['abs_delta_c']))
    print('OUTPUT:',out)

if __name__=='__main__':
    try:main()
    except Exception as e:
        print('[ERROR]',type(e).__name__,str(e),file=sys.stderr)
        sys.exit(1)
