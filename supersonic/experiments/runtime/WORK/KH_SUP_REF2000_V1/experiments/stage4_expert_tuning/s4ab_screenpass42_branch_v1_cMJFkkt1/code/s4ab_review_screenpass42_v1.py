#!/usr/bin/env python3
"""Only S4_AB (new_baseline_complete): Blumen-anchored review of 42 historically
SCREEN_PASS but still >5% errors on fixed scale. No reference/model edits.

Reuses the proven V2 Engine from its immutable Stage4 run snapshot, but does NOT
reject valid numerical continuations merely for graphical Blumen mismatch.
Each array task inspects exactly one coordinate. Unresolved != incorrect.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback

S4_REL = Path('KH_SUP_REF2000_V1/experiments/stage4_expert_tuning')
GROUP = 's4ab_unconfirmed_11_v1_6fikpgFt'
FIXED = 'blumen_ref2000_196_198_S4AB_v1_3fxI3pAI'
V2 = 's4ab_blumen_branch_11_v2_5T0UD9wf'
KNOWN_UNCONFIRMED = {66,67,68,69,70,150,151,152,157,158,159}
KNOWN_CORRECTED = {196,197,198}
REUSED_BLUMEN_ID = 195
NORMALIZATION = {'cr':0.5303116409469731,'ci':0.1832481158506915}
TWO_PATH_TOL=1.e-5
REFERENCE_TOL=1.e-4
MODE_TOL=.95


def need(ok,msg):
    if not ok: raise RuntimeError('STOP: '+msg)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def readj(p):return json.loads(Path(p).read_text())


def newj(p,obj):
    with Path(p).open('x',encoding='utf8') as f:
        json.dump(obj,f,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def readcsv(p):
    with Path(p).open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))


def newcsv(p,rows,cols):
    with Path(p).open('x',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def finite(x):return math.isfinite(float(x))


def val(r):return complex(float(r['cr']),float(r['ci']))


def canonical(root,out):
    root=root.expanduser().resolve()
    s4=(root/S4_REL).resolve()
    need(s4.is_dir(),'Stage4 does not exist')
    need(out.parent.resolve()==s4 and out.is_dir() and not out.is_symlink(),
         'output must be a newly-created direct Stage4 child')
    return root,s4


def files(s4):
    paths={
        'screen42':s4/GROUP/'03_SCREEN_PASS_NOT_CORRECTED.csv',
        'screen_summary':s4/GROUP/'00_SUMMARY.json',
        'fixed56':s4/FIXED/'10_FAILURES_GT5_FIXED_NORMALIZATION.csv',
        'fixedmetrics':s4/FIXED/'09_METRICS_FIXED_NORMALIZATION.json',
        'references2000':s4/FIXED/'03_REF2000_CORRECTED_ID196_198.csv',
        'v2code':s4/V2/'code/s4ab_blumen_branch_11_v2.py',
        'v2summary':s4/V2/'02_BRANCH_SUMMARY_11.json',
        'id195_receipt':s4/'ref2000_blumen_patch_ID195_Z5BmROJV/CORRECTION_ID195.json',
    }
    for key,p in paths.items():need(p.is_file(),f'missing {key}: {p}')
    return paths


def load_inputs(s4):
    p=files(s4)
    summary=readj(p['screen_summary'])
    group=summary['screen_pass_not_already_corrected']
    need(int(group['count'])==42,'source audit screen-pass count differs from 42')
    need(int(summary['n_fail'])==56 and int(summary['n_training_anchors'])==0,
         'the source is not the validated 56 failures / 0 anchors')
    need(all(abs(float(summary['normalization_ranges'][k])-v)<1e-12 for k,v in NORMALIZATION.items()),
         'normalization drift')
    fixed=readj(p['fixedmetrics'])
    need(int(fixed['after_fixed_scale']['hard_no_chart_passes'])==56,
         'fixed audit count drift')
    rows=readcsv(p['screen42'])
    need(len(rows)==42,'42 source rows required')
    ids=[int(r['target_id']) for r in rows]
    need(len(set(ids))==42 and not (set(ids)&(KNOWN_UNCONFIRMED|KNOWN_CORRECTED)),
         'screen-pass target identities invalid')
    for r in rows:
        need(str(r['v2_original_status']).strip().upper()=='SCREEN_PASS',
             'target not SCREEN_PASS')
        for k in ['Mach','alpha','cr','ci','cr_pct','ci_pct','max_pct']:
            need(finite(r[k]),'nonfinite target '+k)
        need(float(r['max_pct'])>=5.,'target not a >5% failure')
    all56=readcsv(p['fixed56'])
    need(len(all56)==56 and len(set(int(r['target_id']) for r in all56))==56,
         'not 56 unique pointwise failures')
    need(set(ids).issubset({int(r['target_id']) for r in all56}),
         '42 target ID outside original failures')
    # This 11-point solver run is a PROVENANCE source for the V2 engine only;
    # 42 SCREEN_PASS checks must not depend on another model variant.
    v2=readj(p['v2summary'])
    need(int(v2['n'])==11,'V2 engine reference run not from 11-point study')
    # ID195 is historically SCREEN_PASS but was already corrected and strictly
    # qualified in Blumen V1. Reuse its signed correction receipt rather than
    # spend another CPU job requalifying the same classical reference.
    need(REUSED_BLUMEN_ID in ids, 'ID195 absent: update the scope before submission')
    receipt=readj(p['id195_receipt'])
    need(int(receipt['target_id'])==195 and receipt['spectral']['pass'] and
         receipt['modal']['pass'], 'ID195 prior Blumen receipt is not validated')
    corrected=readcsv(p['references2000'])
    original195=[z for z in corrected if int(z['target_id'])==195]
    need(len(original195)==1,'ID195 absent or duplicate from 2000 references')
    r195=original195[0]
    need(abs(float(r195['cr'])-float(receipt['new_blumen_v1']['cr']))<1e-10 and
         abs(float(r195['ci'])-float(receipt['new_blumen_v1']['ci']))<1e-10,
         'ID195 corrected values differ from validated receipt')
    need(sha(Path(receipt['classical_source']))==receipt['classical_source_sha256'],
         'historical Blumen V1 source hash drift')
    return sorted(rows,key=lambda r:int(r['target_id'])),all56,p


def make_manifest(root,out):
    root,s4=canonical(root,out)
    rows,all56,p=load_inputs(s4)
    return {
        'scope':'new_baseline_complete / S4_AB_combined only',
        'protocol':'42 historical SCREEN_PASS unresolved PINN failures, fixed normalization',
        'ids':[int(r['target_id']) for r in rows],
        'n_test':2000,'train_anchor_overlap':0,'total_original_failures':56,
        'reuse_without_new_shooting':[195],'n_new_classical_reviews':41,
        'normalization_ranges':NORMALIZATION,
        'input_paths':{k:str(v) for k,v in p.items()},
        'input_sha256':{k:sha(v) for k,v in p.items()},
        'script_sha256':sha(Path(__file__)),
        'no_reference_edits':True,'no_training':True,
        'scientific_cautions':[
            'A converged local root alone does not prove Blumen branch identity.',
            'Digitized contours are an imperfect graphic comparator, not a veto.',
            'Mirror-symmetry and failure of reverse closure require review.',
            'An unchanged checkpoint with no passing chart cannot be fixed by rerouting among those charts.',
        ]
    }


def checked(root,out):
    m=readj(out/'00_MANIFEST.json')
    current=make_manifest(root,out)
    need(m==current,'source changed since preflight (sha256 or schema mismatch)')
    rows,all56,p=load_inputs((root/S4_REL).resolve())
    return rows,all56,p


def load_engine(path):
    spec=importlib.util.spec_from_file_location('s4ab_v2_reuse_for_42',path)
    need(spec and spec.loader,'cannot load historical V2 solver')
    m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m
    spec.loader.exec_module(m)
    return m


def rownode(r):
    return {'M':float(r['Mach']),'alpha':float(r['alpha']),
            'cr':float(r['cr']),'ci':float(r['ci']),'residual':0.}


def route_one(eng,mod,seed,M,a,order):
    eng._maxsteps=0
    tr,q=eng.route(seed,M,a,order)
    return tr,{
        'end':mod.cdict(val(tr[-1])),
        'n_steps':len(tr)-1,
        'min_step_modal_overlap':float(min(float(q['overlap_prev']) for q in tr[1:])),
        'max_abs_complex_step':float(max(float(q['abs_delta_c']) for q in tr[1:])),
        'endpoint_spectral_modal_validated':bool(q['spectral']['pass'] and q['modal']['pass']),
        # Save a compact trajectory for any failures/branch crossings.
        'trajectory':[{k:float(row[k]) for k in ('M','alpha','cr','ci')} for row in tr],
    }


def classify_checks(result):
    routes=result['routes']
    a=routes.get('M_FIRST',{})
    b=routes.get('ALPHA_FIRST',{})
    if a.get('error') or b.get('error') or not (a.get('end') and b.get('end')):
        return 'UNRESOLVED_CONTINUATION'
    da=float(a['distance_to_original']); db=float(b['distance_to_original'])
    ma=float(a['distance_to_mirror']); mb=float(b['distance_to_mirror'])
    cross=result['cross_route']
    if cross['eigenvalue_abs_difference']>TWO_PATH_TOL or cross['modal_overlap']<MODE_TOL:
        return 'PATH_DEPENDENT_BRANCH_AMBIGUITY'
    if da<=REFERENCE_TOL and db<=REFERENCE_TOL:
        if not result['reference_endpoint_qualified']:
            return 'REFERENCE_MATCHES_TRACKED_BUT_LOCAL_GATE_FAILED'
        if result['modal_overlap_with_reference']<MODE_TOL:
            return 'REFERENCE_MATCHES_TRACKED_BUT_MODE_MISMATCH'
        if result['reverse'].get('pass'):
            return 'ORIGINAL_SUPPORTED_BY_BLUMEN_CONTINUATION'
        return 'ORIGINAL_SUPPORTED_REVERSE_UNRESOLVED'
    if ma<=REFERENCE_TOL and mb<=REFERENCE_TOL:
        return 'MIRROR_SYMMETRY_REQUIRES_MODAL_CHECK'
    return 'ORIGINAL_DIFFERENT_FROM_TRACKED_BRANCH_CANDIDATE'


def inspect(eng,mod,r):
    M=float(r['Mach']);alpha=float(r['alpha']);orig=rownode(r)
    old=val(orig)
    seedrow=min(eng.old,key=lambda z:abs(float(z['alpha'])-alpha))
    seed={'M':1.1,'alpha':float(seedrow['alpha']),
          'cr':float(seedrow['cr']),'ci':float(seedrow['ci']),'residual':0.}
    res={'target_id':int(r['target_id']),'Mach':M,'alpha':alpha,
         'original':mod.cdict(old),'seed_from_validated_v1':seed,
         'pin_error_fixed_scale':{'cr_pct':float(r['cr_pct']),
                                  'ci_pct':float(r['ci_pct']),
                                  'max_pct':float(r['max_pct']),
                                  'best_chart':str(r.get('chart',''))},
         'routes':{},'reverse':{'pass':False,'reason':'not attempted'},
         'reference_endpoint_qualified':False,
         'modal_overlap_with_reference':None,
         'blumen_graphical_contour':'NOT_USED_AS_NUMERICAL_VETO',
         'reference_modified':False,'pinn_retrained':False}
    trajectory={}
    for order in ('M_FIRST','ALPHA_FIRST'):
        try:
            tr,d=route_one(eng,mod,seed,M,alpha,order)
            z=val(d['end'])
            d['distance_to_original']=float(abs(z-old))
            d['distance_to_mirror']=float(abs(z+old.conjugate()))
            res['routes'][order]=d
            trajectory[order]=tr
        except (KeyError,AttributeError,TypeError,NameError,ImportError):
            raise
        except Exception as ex:
            res['routes'][order]={'error':type(ex).__name__+': '+str(ex)[:1000]}
    a=res['routes'].get('M_FIRST',{})
    b=res['routes'].get('ALPHA_FIRST',{})
    if a.get('end') and b.get('end'):
        z1=val(a['end']);z2=val(b['end'])
        res['cross_route']={
            'eigenvalue_abs_difference':float(abs(z1-z2)),
            'modal_overlap':float(eng.overlap(trajectory['M_FIRST'][-1],trajectory['ALPHA_FIRST'][-1])),
        }
        if abs(z1-z2)<=TWO_PATH_TOL:
            try:
                refq=eng.endpoint_check(orig)
                res['reference_endpoint_qualified']=bool(refq['spectral']['pass'] and refq['modal']['pass'])
                res['modal_overlap_with_reference']=float(eng.overlap(trajectory['M_FIRST'][-1],orig))
            except (KeyError,AttributeError,TypeError,NameError,ImportError):
                raise
            except Exception as ex:
                res['local_endpoint_check_error']=type(ex).__name__+': '+str(ex)[:1000]
            try:
                rev=eng.reverse(trajectory['M_FIRST'])
                res['reverse']={'pass':True,**rev}
            except (KeyError,AttributeError,TypeError,NameError,ImportError):
                raise
            except Exception as ex:
                res['reverse']={'pass':False,'reason':type(ex).__name__+': '+str(ex)[:1000]}
    else:
        res['cross_route']={}
    res['status']=classify_checks(res)
    return res


def preflight(root,out):
    m=make_manifest(root,out)
    need(not (out/'00_MANIFEST.json').exists(),'manifest already exists')
    newj(out/'00_MANIFEST.json',m)
    print('PREFLIGHT_42_READY=YES')
    r=[r for r in readcsv((root/S4_REL/GROUP/'03_SCREEN_PASS_NOT_CORRECTED.csv')) if int(r['target_id'])==195][0]
    prior={
        'target_id':195, 'Mach':float(r['Mach']),'alpha':float(r['alpha']),
        'original':{'cr':float(r['cr']),'ci':float(r['ci'])},
        'status':'REUSED_VALIDATED_BLUMEN_V1_ID195',
        'pin_error_fixed_scale':{'cr_pct':float(r['cr_pct']),'ci_pct':float(r['ci_pct']),
                                 'max_pct':float(r['max_pct']),'best_chart':r.get('chart','')},
        'reference_modified':False,'pinn_retrained':False,
        'source':'validated ID195 Blumen V1 classical receipt, hash-verified in preflight',
    }
    newj(out/'targets/ID0195_BLUMEN_REVIEW.json',prior)
    print('TARGETS_IN_CSV=42; REUSED_PREVIOUSLY_VALIDATED=1 (ID195); NEW_JOBS=41')
    print('ID_LIST=',','.join(map(str,m['ids'])))
    print('NO_CHANGES_TO_FROZEN_REFERENCE_OR_MODEL=YES')


def smoke(root,out):
    rows,_,p=checked(root,out)
    mod=load_engine(p['v2code'])
    eng=mod.Engine(root,out)
    a=eng.old[0];b=eng.old[1]
    x={'M':1.1,'alpha':float(a['alpha']),'cr':float(a['cr']),'ci':float(a['ci'])}
    y={'M':1.1,'alpha':float(b['alpha']),'cr':float(b['cr']),'ci':float(b['ci'])}
    o=eng.overlap(x,y)
    need(o>=.95,'V2 modal interface smoke overlap below .95')
    need(eng.overlap(x,y)>=.95,'cached modal interface regression')
    print('SMOKE_OK=YES; modal overlap=',format(o,'.10g'))


def one(root,out,index):
    rows,_,p=checked(root,out)
    queue=[r for r in rows if int(r['target_id'])!=REUSED_BLUMEN_ID]
    need(len(queue)==41,'41 jobs expected')
    need(0<=index<len(queue),'array index out of range')
    r=queue[index]
    dest=out/'targets'/f'ID{int(r["target_id"]):04d}_BLUMEN_REVIEW.json'
    need(not dest.exists(),'refusing to overwrite an existing result')
    mod=load_engine(p['v2code'])
    eng=mod.Engine(root,out)
    print(f'[REVIEW {index+1}/{len(queue)}] ID{r["target_id"]} M={r["Mach"]} alpha={r["alpha"]}',flush=True)
    res=inspect(eng,mod,r)
    res['input_sha256']={k:sha(v) for k,v in p.items()}
    newj(dest,res)
    print('STATUS=',res['status'],flush=True)
    print('MAX_PINN_ERROR_PCT=',r['max_pct'],flush=True)
    print('RESULT=',dest,flush=True)
    if res['status'] in ('ORIGINAL_SUPPORTED_BY_BLUMEN_CONTINUATION',
                         'ORIGINAL_SUPPORTED_REVERSE_UNRESOLVED'):
        print('IMPORTANT: this point demonstrates a PINN/chart approximation error',flush=True)
    if res['status']=='ORIGINAL_DIFFERENT_FROM_TRACKED_BRANCH_CANDIDATE':
        print('IMPORTANT: DIFFERENT != CORRECTION AUTHORIZED; examine modal/symmetry/route',flush=True)


def report(root,out):
    rows,all56,p=checked(root,out)
    result=[]
    for r in rows:
        path=out/'targets'/f'ID{int(r["target_id"]):04d}_BLUMEN_REVIEW.json'
        need(path.is_file(),'missing point result '+str(path))
        x=readj(path)
        need(int(x['target_id'])==int(r['target_id']),f'ID mismatched {path}')
        need(abs(float(x['Mach'])-float(r['Mach']))<1e-12 and
             abs(float(x['alpha'])-float(r['alpha']))<1e-12,
             'coordinate drift '+str(path))
        result.append(x)
    counts=collections.Counter(x['status'] for x in result)
    outrows=[]
    byid={int(x['target_id']):x for x in result}
    for r in sorted(all56,key=lambda z:-float(z['max_pct'])):
        tid=int(r['target_id'])
        if tid in KNOWN_UNCONFIRMED:
            status='PREVIOUS_NUMERIC_AND_CONTINUATION_REVIEW' # NOT a fully proven strict certificate
        elif tid in KNOWN_CORRECTED:
            status='PREVIOUS_BLUMEN_CLASSICAL_CORRECTION'
        elif tid in byid:
            status=byid[tid]['status']
        else:
            raise RuntimeError('STOP: unexpected failure ID '+str(tid))
        extra=byid.get(tid,{})
        cross=extra.get('cross_route',{})
        outrows.append({
            'target_id':tid, 'Mach':r['Mach'],'alpha':r['alpha'],
            'best_chart':r.get('chart',''),'n_charts':r.get('n_charts',''),
            'cr_pct':r['cr_pct'],'ci_pct':r['ci_pct'],'max_pct':r['max_pct'],
            'historical_v2_original_status':r.get('v2_original_status',''),
            'review_status':status,
            'cross_route_distance':cross.get('eigenvalue_abs_difference',''),
            'cross_route_modal_overlap':cross.get('modal_overlap',''),
            'reverse_closure_pass':extra.get('reverse',{}).get('pass',''),
            'reference_endpoint_qualified':extra.get('reference_endpoint_qualified',''),
        })
    newcsv(out/'02_ALL_56_POST_REVIEW.csv',outrows,list(outrows[0]))
    dedicated=[r for r in outrows if r['target_id'] not in KNOWN_UNCONFIRMED|KNOWN_CORRECTED]
    newcsv(out/'01_SCREEN_PASS_42_BLUMEN_REVIEW.csv',dedicated,list(outrows[0]))
    strong={'ORIGINAL_SUPPORTED_BY_BLUMEN_CONTINUATION'}
    provisional={'ORIGINAL_SUPPORTED_REVERSE_UNRESOLVED'}
    summary={
        'model':'new_baseline_complete / S4_AB_combined ONLY',
        'n_test':2000,'anchor_overlap':0,'fixed_gt5_failures':56,
        'n_reviewed_screen_pass':42,'n_reused_validated':1,
        'n_new_checks':41,'review_counts':dict(counts),
        'n_new_strongly_supported':sum(counts[k] for k in strong),
        'n_new_supported_reverse_unresolved':sum(counts[k] for k in provisional),
        'n_new_inconclusive':41-sum(counts[k] for k in strong|provisional),
        'screen_pass_mean_max_pct':sum(float(r['max_pct']) for r in rows)/42,
        'screen_pass_max_pct':max(float(r['max_pct']) for r in rows),
        'n_historical_unconfirmed_previously_studied':11,
        'n_historical_screen_pass_already_corrected':3,
        'note':'Not a sealed independent test; historical SCREEN_PASS alone does not certify the Blumen branch. Any newly supported reference makes that point an observed PINN failure under existing charts. No rerouting can fix a point if every evaluated chart fails.',
        'reference_corrections_written':0,'pinn_models_modified':0,'new_shooting_for_only_41_ids':True,'reuse_id195_v1':True,
    }
    newj(out/'03_REVIEW_SUMMARY.json',summary)
    print('================ FINAL S4_AB REVIEW 42 ================')
    print('POINTS:',42,'(41 new + ID195 reused)','SUCCESSFULLY READ: YES','TEST=2000','ANCHORS=0','GT5=56')
    for k,v in sorted(counts.items()):print(' ',k,':',v)
    print('CERTIFIED_OR_SUPPORTED:',summary['n_new_strongly_supported'])
    print('SUPPORTED_WITH_REVERSE_RESERVATION:',summary['n_new_supported_reverse_unresolved'])
    print('STILL_INCONCLUSIVE:',summary['n_new_inconclusive'])
    print('REPORT=',out/'03_REVIEW_SUMMARY.json')
    print('ALL_56=',out/'02_ALL_56_POST_REVIEW.csv')
    print('NO_REFERENCE_CHANGES=YES NO_PINN_TRAINING=YES')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=('preflight','smoke','one','report'))
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--index',type=int)
    args=p.parse_args()
    root=args.work.expanduser().resolve();out=args.out.expanduser().resolve()
    if args.stage=='preflight':preflight(root,out)
    elif args.stage=='smoke':smoke(root,out)
    elif args.stage=='one':
        need(args.index is not None,'index required')
        one(root,out,args.index)
    else:report(root,out)

if __name__=='__main__': main()
