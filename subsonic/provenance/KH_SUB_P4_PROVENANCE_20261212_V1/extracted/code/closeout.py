#!/usr/bin/env python3
"""Read-only scientific closeout for Kelvin-Helmholtz SUBSONIC P4.

Stages: preflight, modal-common, random-orders, uncertainty, targeted, verdict.
No PINN inference, root shooting, numerical modal reconstruction, or TEST modification.
Never writes outside --out, never overwrites stage outputs.
"""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math, statistics, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

RSEEDS=(11939,24471,39077)
NSEEDS=(1234,2345,3456)
BUDGETS=(680,720,800)
EXPECTED_COORD_SHA='2d9d334d9a166ba4bc4ca1d1320e054ee5d2123bf1350a8525969bddb347c2f5'
SPECTRAL={'abs':.01,'rel':.1,'omega':.002}
MODAL={'p_rel':.35,'p_overlap':.9,'q_overlap':.8}
STAGES=('preflight','modal-common','random-orders','uncertainty','targeted','verdict')


def need(ok,msg):
    if not ok: raise RuntimeError('STOP: '+str(msg))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(2*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def jload(path):
    p=Path(path);need(p.is_file(),f'Missing {p}')
    return json.loads(p.read_text(encoding='utf-8'))

def rows(path,needed=()):
    p=Path(path);need(p.is_file(),f'Missing {p}')
    with p.open('r',newline='',encoding='utf-8-sig') as f:
        rdr=csv.DictReader(f);need(rdr.fieldnames and set(needed).issubset(rdr.fieldnames),f'Columns {set(needed)-set(rdr.fieldnames or [])} missing in {p}')
        return list(rdr)

def write_csv(path,data,fieldnames=None):
    data=list(data)
    fields=fieldnames or list(dict.fromkeys(k for r in data for k in r.keys()))
    need(fields,f'No CSV columns {path}')
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(data)

def wjson(path,obj):
    with path.open('x',encoding='utf-8') as f: json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')

def yes(v):
    if v in (True,'True','true','1',1):return True
    if v in (False,'False','false','0',0):return False
    raise ValueError(f'Unrecognized bool {v!r}')

def fnum(v,ctx=''):
    x=float(v);need(math.isfinite(x),f'Nonfinite float {ctx}: {v}');return x

def calcstats(data):
    z=sorted(float(x) for x in data)
    if not z:return {'count':0,'mean':None,'median':None,'p95':None}
    i=.95*(len(z)-1);lo=math.floor(i);hi=math.ceil(i)
    return {'count':len(z),'mean':statistics.fmean(z),'median':statistics.median(z),'p95':z[lo]+(i-lo)*(z[hi]-z[lo])}

class Source:
    def __init__(self, base):
        self.base=Path(base)
        self.score=self.base/'02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210'
        self.check=self.base/'02_P4/P4_FINAL_THREE_CHECKS_V1_20261210'
        self.report=jload(self.score/'REPORT.json')
        need(self.report['counts']=={'direct':18000,'pinn_seeded_shooting':18000,'random_seeded_shooting':6000,'total':42000},'Unexpected 42k cardinalities')
        self.s={k:Path(v) for k,v in self.report['sources'].items()}
        self.pinn=self.score/'PINN_SEEDED_SHOOTING_BY_POINT.csv'
        self.rand=self.score/'RANDOM_SEEDED_SHOOTING_BY_POINT.csv'
        self.direct=self.score/'PINN_DIRECT_FROZEN_BY_POINT.csv'
    def verify_score(self):
        manifest=jload(self.score/'OUTPUT_SHA256.json')
        for p,h in manifest.items():
            if p=='OUTPUT_SHA256.json':continue
            file=self.score/p
            need(file.is_file() and sha(file)==h,f'Score output changed {file}')
        need(sha(self.s['coords'])==EXPECTED_COORD_SHA,'TEST2000 coordinate source SHA changed')
        need(sha(self.s['paired'])==self.report['direct_paired_sha256'],'Frozen direct source SHA changed')
        return len(manifest)
    def allrows(self):
        dr=rows(self.direct,['test_id','ci_pred','joint_success'])
        pn=rows(self.pinn,['test_id','config','ci_pred','ci_ref','root_certified','modal_numeric_C1_pass','modal_threshold_pass','spectral_threshold_pass','joint_success','solve_total_s'])
        rr=rows(self.rand,['test_id','config','ci_pred','ci_ref','root_certified','modal_numeric_C1_pass','modal_threshold_pass','spectral_threshold_pass','joint_success','solve_total_s'])
        need((len(dr),len(pn),len(rr))==(18000,18000,6000),'Incorrect pointwise lengths')
        for label,group,nconfigs in [('direct',dr,9),('pinn',pn,9),('random',rr,3)]:
            ids=defaultdict(set)
            for r in group:
                c=r.get('config') or f"N{r['budget']}_seed{r['seed']}"
                need(r['test_id'] not in ids[c],f'Duplicate {label} {c}/{r["test_id"]}')
                ids[c].add(r['test_id'])
            need(len(ids)==nconfigs and all(len(q)==2000 for q in ids.values()),f'Missing {label} IDs')
            need(all(v=={f'T2000_{i:04d}' for i in range(2000)} for v in ids.values()),f'Wrong TEST IDs in {label}')
        return dr,pn,rr

def done(out,stage,result,files=()):
    sdir=out/stage
    wjson(sdir/'REPORT.json',result)
    wjson(sdir/'OUTPUT_HASHES.json',{p.name:sha(p) for p in sdir.iterdir() if p.is_file() and p.name!='OUTPUT_HASHES.json'})
    print(f'{stage.upper()} COMPLETE',json.dumps(result,ensure_ascii=False)[:1200],flush=True)

def preflight(src,out):
    nfiles=src.verify_score()
    dr,pn,rr=src.allrows()
    rplan=src.base/'02_P4/KH_SUB_P4_RANDOM_LOG_INPUTS_V1_20261210/PLAN_MANIFEST.json'
    plan=jload(rplan)
    need(plan['coordinates_sha256']==EXPECTED_COORD_SHA,'Random source coordinates changed')
    need(plan['campaign_seeds']==list(RSEEDS),'Random campaign seeds changed')
    need(plan['random_family']=='S4AB_4METHODS_V1|random_seeded|seed|integer_row_index','Random seed derivation not original numeric TEST index')
    need(plan['reference_used_for_root_selection'] is False if 'reference_used_for_root_selection' in plan else plan['test_reference_values_read'] is False,'Random plan uses reference')
    starts={(int(r['config']),r['test_id']):r for r in rr}
    for item in plan['files']:
        seed=item['seed'];f=rplan.parent/item['file']
        need(sha(f)==item['sha256'],f'Random starts CSV drift: {f}')
        for r in rows(f,['point_id','Mach','alpha','seed_ci']):
            key=seed,r['point_id'];need(key in starts,f'Random start missing {key}')
            need(abs(float(r['seed_ci'])-float(starts[key]['seed_ci']))<1e-12,f'Random start mismatch: {key}')
    solver=src.base/'02_P4/KH_SUB_P4_HARMONIZED_SHOOTING_C1_V1'
    code_paths=[solver/'kh_sub_shooting_1d.py', solver/'kh_sub_modal_fixedroot_v1_1.py',
       solver/'p1_riccati_physical_v1.py', solver/'ROOT_PLAN_V1.json',solver/'MODAL_PLAN_V1.json',
       solver/'scripts/evaluation/solve_reconstruct_dense_supersonic_modes.py',
       Path(__file__),Path(__file__).with_name('witness.py'),Path(__file__).with_name('discover_direct.py')]
    need(all(p.is_file() for p in code_paths),'Missing one of the pinned local solver/closeout sources')
    write_code={str(p):sha(p) for p in code_paths}
    wjson(out/'01_PREFLIGHT'/'INPUT_CODE_SHA256.json',write_code)
    c1=jload(src.check/'FINAL_CHECKS_REPORT.json')
    need(c1['direct_checks']['neural_initializations_matching_frozen_direct_at_1e_12']==18000 and c1['direct_checks']['neural_initializations_differing_from_frozen_direct_at_1e_12']==0,'PINN starts not reconciled')
    need(c1['modal_checks']['n_certified_modes_rechecked']==22581,'Expected 22581 certified mode records')
    verdict={'status':'PREFLIGHT_PASS', 'pointwise':{'direct':len(dr),'pinn_seeded':len(pn),'random':len(rr)},
      'score_output_files_verified':nfiles,'score_report_sha256':sha(src.score/'REPORT.json'),
      'random_plan_sha256':sha(rplan),'code_files_sha256_recorded':len(write_code),'random_generator_is_numeric_TEST_index_SHA':True,
      'alternate_point_id_textual_seed_generator':'NOT_USED',
      'random_initializations_match_all_6000':True,'pinn_initializations_match_all_18000':True,
      'legacy_modal_direct_recomputed':False,
      'note':'Checkpoint, frozen references, raw modes, and shooting outputs are never modified.'}
    done(out,'01_PREFLIGHT',verdict)


def compare_modal(grid,pp,qq,reference):
    yr,pr,qr=reference
    if not (len(yr)>1 and np.all(np.diff(yr)>0) and np.isfinite(yr).all() and np.isfinite(pr).all() and np.isfinite(qr).all()):
        return {'status':'INVALID_REF_GRID','mask_n':None}
    if yr[0]>-12+1e-8 or yr[-1]<12-1e-8:
        return {'status':'REF_WINDOW_NOT_COVERED','mask_n':None}
    P=np.interp(grid,yr,pr.real)+1j*np.interp(grid,yr,pr.imag)
    Q=np.interp(grid,yr,qr.real)+1j*np.interp(grid,yr,qr.imag)
    mask=(np.abs(P)>=.02*np.max(np.abs(pr)))
    n=int(mask.sum())
    if n<32:return {'status':'MASK_LT32','mask_n':n}
    a,b,c,d=pp[mask],P[mask],qq[mask],Q[mask]
    norms=[np.linalg.norm(x) for x in (a,b,c,d)]
    if min(norms)<=0 or not np.isfinite(norms).all():return {'status':'DEGENERATE_MODE','mask_n':n}
    al=np.vdot(a,b)/np.vdot(a,a)
    e=float(np.linalg.norm(al*a-b)/np.linalg.norm(b))
    op=float(abs(np.vdot(a,b))/(norms[0]*norms[1]))
    oq=float(abs(np.vdot(c,d))/(norms[2]*norms[3]))
    if not all(map(math.isfinite,(e,op,oq))):return {'status':'NONFINITE_METRIC','mask_n':n}
    return {'status':'SCORED','mask_n':n,'p_rel_common':e,'p_overlap_common':op,'q_overlap_common':oq,
       'modal_threshold_common':e<=.35 and op>=.9 and oq>=.8}


def modal_common(src,out):
    src.verify_score()
    _,pin,rand=src.allrows()
    refcache={};modcache={}
    grid=np.linspace(-12,12,241)
    result=[];cnt=Counter();differences=[];invalid=[]
    for idx,r in enumerate(pin+rand):
        if idx%1000==0:print('MODAL_COMMON',idx,'/24000',flush=True)
        test=r['test_id'];config=r['config'];i=int(test[6:]);need(test==f'T2000_{i:04d}',f'Bad test id: {test}')
        old_joint=yes(r['joint_success']);rc=yes(r['root_certified'])
        rec={'method':r['method'],'config':config,'test_id':test,'root_certified':rc,
             'previous_joint_success':old_joint,'previous_modal_threshold':yes(r['modal_threshold_pass']),
             'numeric_modal_pass':yes(r['modal_numeric_C1_pass']),
             'spectral_threshold_pass':yes(r['spectral_threshold_pass'])}
        if not rc:
            need(not old_joint,f'Uncertified root marked joint PASS {config} {test}')
            rec.update(status='NO_CERTIFIED_ROOT',joint_common=False,modal_threshold_common=False)
        else:
            mroot=src.s['pinn_mod'] if config.startswith('N') else src.s['rand_mod']
            chunk=mroot/'chunks'/config/f'chunk_{i//100:02d}'
            if chunk not in modcache:
                md=jload(chunk/'MODAL_DIAGNOSTICS.json')
                need(len(md)==100,f'Wrong modal chunk: {chunk}')
                modcache[chunk]=md
            item=modcache[chunk][i%100]
            need(item['point_id']==test,f'Wrong modal source point {chunk}/{i}')
            if item['status']!='MODAL_DIAGNOSTIC_COMPUTED':
                rec.update(status='MODE_NOT_COMPUTED',joint_common=False,modal_threshold_common=False)
                need(not old_joint,f'Unexpected previous success on failed mode {config} {test}')
            else:
                mode=chunk/'modes'/f'fixedroot_{i%100:05d}.npz'
                need(sha(mode)==item['mode_sha256'],f'Mode bytes changed: {mode}')
                with np.load(mode,allow_pickle=False) as z:
                    y=np.asarray(z['y'],float)
                    pp=np.asarray(z['p_real'],float)+1j*np.asarray(z['p_imag'],float)
                    qq=np.asarray(z['dp_real'],float)+1j*np.asarray(z['dp_imag'],float)
                need(len(y)==241 and np.allclose(y,grid,rtol=0,atol=1e-10),'Predicted grid changed')
                need(np.isfinite(pp).all() and np.isfinite(qq).all(),'Predicted mode has nonfinite values')
                if test not in refcache:
                    with np.load(src.s['refdir']/(test+'.npz'),allow_pickle=False) as z:
                        refcache[test]=tuple(np.asarray(z[k]).copy() for k in ('y','p','q'))
                metrics=compare_modal(grid,pp,qq,refcache[test])
                rec.update(metrics)
                if metrics['status']=='SCORED':
                    rec['joint_common']=bool(rec['numeric_modal_pass'] and rec['spectral_threshold_pass'] and metrics['modal_threshold_common'])
                else:
                    rec['joint_common']=None
                    invalid.append({'config':config,'test_id':test,'reason':metrics['status']})
        if rec.get('joint_common') is not None and rec['joint_common']!=old_joint:
            differences.append({'config':config,'test_id':test,'old_joint':old_joint,'new_joint':rec['joint_common'],
              'status':rec['status']})
        cnt[(config,rec['status'])]+=1
        result.append(rec)
    need(len(result)==24000,'Incomplete modal comparison')
    write_csv(out/'02_MODAL_COMMON'/'COMMON_MODE_METRICS_24000.csv',result)
    write_csv(out/'02_MODAL_COMMON'/'CHANGED_CLASSIFICATIONS.csv',differences,
              ['config','test_id','old_joint','new_joint','status'])
    write_csv(out/'02_MODAL_COMMON'/'UNSCORABLE_MODES.csv',invalid,['config','test_id','reason'])
    per=[]
    for c in sorted({r['config'] for r in result}):
        rs=[r for r in result if r['config']==c]
        per.append({'configuration':c,'n_points':2000,'previous_joint':sum(x['previous_joint_success'] for x in rs),
          'joint_common':sum(x['joint_common'] is True for x in rs),
          'unscorable':sum(x['joint_common'] is None for x in rs),
          'changes':sum(x['joint_common'] is not None and x['joint_common']!=x['previous_joint_success'] for x in rs)})
    write_csv(out/'02_MODAL_COMMON'/'PER_CONFIGURATION.csv',per)
    done(out,'02_MODAL_COMMON',{'status':'COMMON_MODAL_RESCORING_COMPLETE' if not invalid else 'UNSCORABLE_REFERENCE_OR_MODE_CASES',
      'n_attempts':len(result),'n_differences':len(differences),'n_unscorable':len(invalid),
      'n_scored_modes':sum(r['status']=='SCORED' for r in result),
      'definition':'241 equispaced points [-12,12]; pressure amplitude reference mask 2% of full native p maximum, >=32 points; numpy vdot/L2 unweighted, reference q=physical derivative',
      'direct_pinn_modes_rescored':False,
      'interpretation':'New joint scores use saved C1 numeric flags. This does not independently replay all boundary certifier checks.',
      'per_config':per})


def random_orders(src,out):
    src.verify_score();r=rows(src.rand,['config','test_id','joint_success','root_certified','solve_total_s','objective_calls'])
    index={(int(x['config']),x['test_id']):x for x in r}
    need(len(index)==6000,'Duplicate random point')
    one=[];summary=[]
    for perm in itertools.permutations(RSEEDS):
        label='-'.join(map(str,perm))
        for k in (1,2,3):
            costs=[];calls=[];wins=0;certs=0
            for i in range(2000):
                tid=f'T2000_{i:04d}';rr=[index[(seed,tid)] for seed in perm[:k]]
                success=any(yes(x['joint_success']) for x in rr)
                root=any(yes(x['root_certified']) for x in rr)
                elapsed=sum(fnum(x['solve_total_s']) for x in rr)
                ncalls=sum(int(x['objective_calls']) for x in rr)
                wins+=success;certs+=root;costs.append(elapsed);calls.append(ncalls)
                one.append({'order':label,'budget':k,'test_id':tid,'any_joint_success_posthoc':success,
                  'any_certified_root':root,'cost_spectral_s_all_budgeted_starts':elapsed,'objective_calls_all_budgeted_starts':ncalls})
            summary.append({'order':label,'budget':k,'success':wins,'n_points':2000,
              'success_pct':100*wins/2000,'n_at_least_one_certified_root':certs,
              'spectral_time_mean_s':statistics.fmean(costs),
              'spectral_time_median_s':statistics.median(costs),'objective_calls_mean':statistics.fmean(calls)})
    need(len(one)==36000 and len(summary)==18,'Wrong multi-start expansion')
    need(len({x['success'] for x in summary if x['budget']==3})==1,'OR3 depends on order!')
    need(next(x['success'] for x in summary if x['budget']==3)==1953,'Unexpected existing OR3 figure')
    write_csv(out/'03_MULTISTART'/'SIX_ORDERS_POINTWISE.csv',one)
    write_csv(out/'03_MULTISTART'/'SIX_ORDERS_SUMMARY.csv',summary)
    done(out,'03_MULTISTART',{'status':'COMPLETE','summary':summary,
      'selection_policy':'POSTHOC OR on frozen TEST labels: not a deployable online stop/selection rule',
      'cost_policy':'Always count all k starts in spectral time; no reference-based early-stop discount.'})


def ref_input(src):
    bases=[]
    # The earlier subsonic refinement freeze used one known SCRATCH run location.
    candidates=[Path(src.base.parent)/'KH_SUB_FINAL_V1_wBqD1X9g',
        Path('/lustre/fsn1/projects/rech/fdb')/src.base.parent.name/'KH_SUB_FINAL_V1_wBqD1X9g']
    import os
    if os.environ.get('SCRATCH'):candidates.insert(0,Path(os.environ['SCRATCH'])/'KH_SUB_FINAL_V1_wBqD1X9g')
    return [b/'CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL/CLASSICAL_REFINEMENT_ALL_2012.csv' for b in candidates]

def find_refinement(src):
    candidates=ref_input(src)
    for p in candidates:
        if p.is_file():return p,candidates
    return None,candidates

def uncertainty(src,out):
    src.verify_score();dr,pn,rr=src.allrows()
    path,candidates=find_refinement(src)
    if path is None:
        done(out,'04_UNCERTAINTY',{'status':'BLOCKED_CLASSICAL_REFINEMENT_SOURCE_MISSING',
           'searched':[str(x) for x in candidates],'note':'No classical reference recomputation authorized.'})
        return
    refs=rows(path,['kind','point_id','ci_R0','err_ci_reference_est','pass_ci_and_all_fields','alpha'])
    matched={r['point_id']:r for r in refs if r['kind'].strip().upper()=='TEST'}
    need(len(matched)==2000,'Expected 2000 unique classical TEST refinement rows')
    need(all(f'T2000_{i:04d}' in matched for i in range(2000)),'Missing TEST ids in classical refinement')
    need(all(yes(r['pass_ci_and_all_fields']) for r in matched.values()),'Uncertified classical TEST refinement')
    allrows=dr+pn+rr;records=[];summary=defaultdict(Counter)
    for r in allrows:
        tid=r['test_id'];t=matched[tid];c=fnum(t['ci_R0']);delta=fnum(t['err_ci_reference_est'])
        need(delta>=0 and delta<1e-4,f'Bad frozen classical uncertainty {tid}: {delta}')
        cref=fnum(r['ci_ref']);need(abs(cref-c)<=1e-8,f'Frozen classical ref mismatch {tid}')
        a=fnum(t['alpha']);sourceci=r.get('ci_pred')
        method=r['method'];config=r.get('config') or f"N{r['budget']}_seed{r['seed']}"
        outrow={'method':method,'configuration':config,'test_id':tid,'ci_R0':c,
          'reference_error_estimate':delta,'source_joint_success':yes(r['joint_success']),
          'modal_uncertainty_comparable':'NOT_ESTABLISHED_DUE_TO_MODAL_NORM_DIFFERENCES',
          'ci_pred':sourceci}
        if sourceci in ('',None):
            need(method=='RANDOM_SEEDED_SHOOTING' and not yes(r['root_certified']),f'Missing predicted eigenvalue {method}/{config}/{tid}')
            outrow.update(numerical_prediction=False,spectral_robustness='NO_NUMERICAL_PREDICTION',
              joint_robustness='FAIL_NO_ROOT')
        else:
            pred=fnum(sourceci);E=abs(pred-c);Elo=max(0.,E-delta);Ehi=E+delta
            denmin=max(.05,max(0.,abs(c)-delta));denmax=max(.05,abs(c)+delta)
            # Three criteria, evaluated on the same error bounds as frozen six-threshold scoring.
            metrics=[(Elo,Ehi,.01),(Elo/denmax,Ehi/denmin,.1),(a*Elo,a*Ehi,.002)]
            status='ROBUST_PASS' if all(hi<=th for lo,hi,th in metrics) else ('ROBUST_FAIL' if any(lo>th for lo,hi,th in metrics) else 'THRESHOLD_SENSITIVE')
            outrow.update(numerical_prediction=True,ci_error_nominal=E,
              ci_error_lower_est=Elo,ci_error_upper_est=Ehi,spectral_robustness=status)
            if method=='PINN_DIRECT_FROZEN':
                outrow['joint_robustness']='DIRECT_MODAL_NOT_RECOMPUTED'
            else:
                mode_ok=yes(r['modal_numeric_C1_pass']) and yes(r['modal_threshold_pass'])
                outrow['joint_robustness']='FAIL_MODAL' if not mode_ok else ('ROBUST_PASS' if status=='ROBUST_PASS' else ('ROBUST_FAIL' if status=='ROBUST_FAIL' else 'THRESHOLD_SENSITIVE'))
        summary[(method,config)]['count']+=1
        summary[(method,config)][outrow['spectral_robustness']]+=1
        summary[(method,config)][outrow['joint_robustness']]+=1
        records.append(outrow)
    need(len(records)==42000,'Wrong propagated uncertainty denominator')
    write_csv(out/'04_UNCERTAINTY'/'P4_SPECTRAL_CLASSICAL_REFINEMENT_42000.csv',records)
    write_csv(out/'04_UNCERTAINTY'/'SUMMARY.csv',[{'method':k[0],'configuration':k[1],**v} for k,v in sorted(summary.items())])
    done(out,'04_UNCERTAINTY',{'status':'COMPLETE', 'source_refinement_file':str(path),
      'source_refinement_sha256':sha(path),'n_test_references':2000,'n_predictions':42000,
      'n_spectral_threshold_sensitive':sum(r['spectral_robustness']=='THRESHOLD_SENSITIVE' for r in records),
      'note':'Empirical refinement errors, not statistical confidence intervals or rigorous bounds. Modal margins not propagated.'})


def targeted(src,out):
    src.verify_score();dr,pn,rr=src.allrows();test='T2000_0159'
    records=[r for r in dr+pn+rr if r['test_id']==test]
    need(len(records)==21,'Expected 21 paired records for target TEST point')
    write_csv(out/'05_TARGET_POINT'/'T2000_0159_ALL21.csv',records)
    p,pcs=find_refinement(src)
    refrows=[]
    if p:
        refrows=[r for r in rows(p,['kind','point_id','ci_R0','ci_R1','ci_R2','err_ci_reference_est']) if r['kind'].strip().upper()=='TEST' and r['point_id']==test]
        need(len(refrows)==1,'Refinement point missing/duplicate')
        write_csv(out/'05_TARGET_POINT'/'T2000_0159_CLASSICAL_R012.csv',refrows)
    # Search known continuity report, not any unrelated project.
    cs=[]
    import os
    if os.environ.get('SCRATCH'):
        cs.append(Path(os.environ['SCRATCH'])/'KH_SUB_FINAL_V1_wBqD1X9g/CLASSICAL_CONTINUITY_V1/RESULTS/TEST_LOCAL_CONTINUITY_2000.csv')
    continuity_summary={'status':'SOURCE_MISSING','searched':list(map(str,cs))}
    for cp in cs:
        if cp.is_file():
            records_c=rows(cp)
            if records_c and 'test_id' in records_c[0]:
                hit=[r for r in records_c if r['test_id']==test]
                write_csv(out/'05_TARGET_POINT'/'T2000_0159_LOCAL_CONTINUITY.csv',hit,
                          list(records_c[0].keys()))
                continuity_summary={'status':'FOUND','path':str(cp),'sha256':sha(cp),'n_matching':len(hit)}
            else: continuity_summary={'status':'SCHEMA_NEEDS_REVIEW','path':str(cp)}
            break
    done(out,'05_TARGET_POINT',{'status':'TARGET_RECORDS_COLLECTED_BRANCH_INTERPRETATION_PENDING',
      'test_id':test,'n_method_records':len(records),'classical_refinement_rows':len(refrows),
      'continuity':continuity_summary,'note':'Distinct certified root ≠ automatically wrong or physically spurious branch. Do not select by TEST.'})


def verdict(src,out):
    fields={}
    for folder in ('01_PREFLIGHT','02_MODAL_COMMON','03_MULTISTART','04_UNCERTAINTY','05_TARGET_POINT','07_NUMERIC_WITNESSES'):
        p=out/folder/'REPORT.json'
        fields[folder]=jload(p) if p.is_file() else {'status':'NOT_RUN'}
    essential={'01_PREFLIGHT':'PREFLIGHT_PASS','02_MODAL_COMMON':'COMMON_MODAL_RESCORING_COMPLETE',
               '03_MULTISTART':'COMPLETE','04_UNCERTAINTY':'COMPLETE',
               '05_TARGET_POINT':'TARGET_RECORDS_COLLECTED_BRANCH_INTERPRETATION_PENDING',
               '07_NUMERIC_WITNESSES':'SAMPLE_PASS'}
    blockers=[]
    for folder,expected in essential.items():
        if fields[folder]['status']!=expected:blockers.append(folder+': '+fields[folder]['status'])
    n_changes=fields['02_MODAL_COMMON'].get('n_differences')
    if n_changes not in (0,None):blockers.append('COMMON_MODAL_RECLASSIFICATION_CHANGES='+str(n_changes)+' (tables and figures must be updated)')
    strict_qualifications=[
      'PINN_DIRECT_MODES_NOT_INDEPENDENTLY_RESCORED_ON_COMMON_GRID',
      'C1_FAR_FIELD_AND_DECAY_RAW_NUMERIC_VALUES_NOT_RETAINED_FOR_ALL_MODES',
      'HISTORICAL_FULL_NUMERIC_MODAL_CERTIFIER_NOT_REPLAYED',
      'FULL_END_TO_END_TIMING_NOT_MEASURED: restrict timing claims to spectral phase',
      'POINT_T2000_0159_OTHER_CERTIFIED_ROOT_BRANCH_IDENTITY_NOT_PROVEN',
    ]
    report={'subsonic_historical_six_results_freezeable':not blockers,
      'strict_cross_regime_metric_and_certifier_parity_proven':False,
      'status':'REVIEW_REQUIRED' if blockers else 'SUBSONIC_HISTORICAL_PROTOCOL_FREEZEABLE_WITH_DECLARED_LIMITS',
      'blocking_findings':blockers,'strict_protocol_limitations':strict_qualifications,
      'completed_stages':{k:v['status'] for k,v in fields.items()},
      'recommended_next_action':'If new common modal classifications differ, revise the shooting comparative tables. For full strict parity, locate/re-evaluate direct PINN modes and independently reconcile full numerical modal checks. No new spectral shooting.',
      'safe_now':'Preserve original C1 subsonic tables and outputs; never silently replace the historical six-test protocol with the common-grid scores.'}
    done(out,'06_VERDICT',report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',required=True,type=Path,help='$WORK/KH_SUBSONIC')
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--stage',required=True,choices=STAGES)
    a=parser.parse_args()
    a.base=a.base.resolve();need(a.base.is_dir(),'Missing subsonic base')
    out=a.out.resolve();need(out.is_relative_to(a.base),f'Output must remain inside subsonic tree: {out}')
    src=Source(a.base)
    stagedir=out/ {'preflight':'01_PREFLIGHT','modal-common':'02_MODAL_COMMON','random-orders':'03_MULTISTART',
                   'uncertainty':'04_UNCERTAINTY','targeted':'05_TARGET_POINT','verdict':'06_VERDICT'}[a.stage]
    need(not stagedir.exists(),f'Stage already exists; no overwrite: {stagedir}')
    stagedir.mkdir(parents=True,exist_ok=False)
    funcs={'preflight':preflight,'modal-common':modal_common,'random-orders':random_orders,
           'uncertainty':uncertainty,'targeted':targeted,'verdict':verdict}
    try:funcs[a.stage](src,out)
    except BaseException:
        print('STAGE_FAILED_PARTIAL_OUTPUT_REMAINS',stagedir,file=sys.stderr,flush=True)
        raise

if __name__=='__main__':main()
