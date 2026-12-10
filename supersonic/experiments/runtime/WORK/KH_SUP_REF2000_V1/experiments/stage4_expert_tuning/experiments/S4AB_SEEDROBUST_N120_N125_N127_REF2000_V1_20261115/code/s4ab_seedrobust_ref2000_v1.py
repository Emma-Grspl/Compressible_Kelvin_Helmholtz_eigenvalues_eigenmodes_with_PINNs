#!/usr/bin/env python3
"""Fixed-router REF2000 evaluation of nine distinct seed-robust supersonic atlases.

Read-only source campaigns. All new files are written to one versioned evaluation dir.
Numerical spectrum and modal functions are imported, unchanged and SHA pinned, from
previously completed N130 REF2000 evaluator and its frozen scientific module.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SRC_S4AB='S4AB_N120_N125_N127_SEEDROBUST_V1_1_20261113'
OUT_NAME='S4AB_SEEDROBUST_N120_N125_N127_REF2000_V1_20261115'
SOURCE_EVALUATOR_SHA='75f7d88334cfd39fe3cd275196cd9d17ee3ae6c723de7297defd7082253f7524'
SCIENCE_SHA='d725aeaae8d5576d7ca2a8619e2257e41bc542d923b9e90509712eeeda9f55e9'
ROUTER_SHA='196ebe693b47c5bf3d24361de6d2cf295d831a1b978e0db54c983921c49b8478'
TR_CKS={'PINN_02','PINN_04','PINN_05'}
PINS={f'PINN_{i:02d}' for i in range(1,18)}
BUDGETS=(120,125,127)
SEEDS=(1,2,3)
REPEATS=(1,2,3)
N_POINTS=2000
CHUNK=50
N_CHUNKS=40
SOURCES={
    's4ab_ablation_eval_n130_v1.py':SOURCE_EVALUATOR_SHA,
    'n130_s4ab_joint_ref2000_v2.py':SCIENCE_SHA,
    'n130_router_s4ab_k3_plus5_v1.py':ROUTER_SHA,
}


def need(ok,msg):
    if not ok: raise RuntimeError('STOP: '+str(msg))


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def readj(p):return json.loads(Path(p).read_text())


def writej(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,str(path))
    need(spec is not None and spec.loader is not None,'unable to import source '+str(path))
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    return m


def paths():
    need(os.getenv('WORK'),'WORK environment variable required')
    exp=Path(os.environ['WORK'])/'KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments'
    return {'exp':exp,'study':exp/SRC_S4AB,'out':exp/OUT_NAME}


def codepath(prepared):
    return Path(__file__).resolve().parent if not prepared else paths()['out']/'code'


def validate_code(prepared):
    d=codepath(prepared)
    for fn,expected in SOURCES.items():
        f=d/fn
        need(f.is_file() and sha(f)==expected,'frozen evaluator/source hash drift: '+str(f))
    m=module(d/'s4ab_ablation_eval_n130_v1.py','s4ab_ref2000_eval_frozen_'+('prepared' if prepared else 'original'))
    need(m.SCIENCE_SHA==SCIENCE_SHA and m.ROUTER_SHA==ROUTER_SHA and
         m.TR_CKS==TR_CKS and m.BUDGETS==(130,), 'unexpected historical source interface')
    return m


def source_runs(study):
    need((study/'RUNS.json').is_file(),'robustness RUNS.json absent')
    runs=readj(study/'RUNS.json')
    need(len(runs)==27,'expected 27 trained atlases')
    by={}
    for x in runs:
        n=int(x['budget']);s=int(x['seed_group']);r=int(x['repeat'])
        token=f'N{n}_S{s}_R{r}'
        need((n in BUDGETS and s in SEEDS and r in REPEATS and x['token']==token
              and (n,s,r) not in by),'invalid/duplicate run entry '+str(x))
        folder=Path(x['root'])
        need(folder.resolve()==(study/'experiments'/token).resolve(),
             'unexpected robustness atlas path '+token)
        by[(n,s,r)]=x
    need(len(by)==27,'missing robustness atlas')
    return by


def check_study(study, full=False):
    need((study/'REPORT_27_TRAININGS_SHA_VERIFIED.json').is_file(),
         '459 training verified report missing')
    summary=readj(study/'REPORT_27_TRAININGS_SHA_VERIFIED.json')
    need(summary.get('status')=='ALL_27_ATLASES_TRAINED' and
         summary.get('n_expert_training_runs')==459,'459 source trainings not certified')
    runs=source_runs(study)
    mapping={};details={}
    for (n,s,r),run in sorted(runs.items()):
        folder=Path(run['root']);ts=readj(folder/'TASKS.json')
        report=readj(folder/'reports/ALL_17_TRAINED_SHA_VERIFIED.json')
        need(len(ts)==17 and len(report)==17,'incomplete run '+run['token'])
        tmap={t['pinn_id']:t for t in ts}
        need(set(tmap)==PINS,'incomplete expert mapping '+run['token'])
        done={(int(z['task']),z['pinn_id']):z for z in report}
        need(len(done)==17,'duplicate trained checkpoint report '+run['token'])
        for t in ts:
            pid=t['pinn_id'];tid=int(t['task_id'])
            need((tid,pid) in done and int(t['N'])==n,'task identity drift '+run['token'])
            record=done[(tid,pid)]
            need(int(t['seed'])==int(readj(t['config'])['seed']), 'seed/config mismatch '+run['token']+'/'+pid)
            folderpt=folder/'runs'/f'N{n}'/pid
            final=folderpt/'final_checkpoint.pt'
            need(final.is_file(),'missing training checkpoint '+str(final))
            if full:
                need(sha(final)==record['final_checkpoint_sha256'],
                     'trained final checkpoint SHA mismatch '+str(final))
            policy='BEST_JOINT' if pid in TR_CKS else 'FINAL'
            ckpt=folderpt/('best_joint_checkpoint.pt' if pid in TR_CKS else 'final_checkpoint.pt')
            need(ckpt.is_file(),'missing selected checkpoint '+str(ckpt))
            key=(n,s,r,pid)
            details[key]={'path':str(ckpt),'policy':policy,'seed':int(t['seed']),
                          'task_id':tid,'final_sha256':record['final_checkpoint_sha256']}
        if r==1:
            mapping[(n,s)]=run['token']
    need(len(mapping)==9 and len(details)==459,'incomplete atlas/selected checkpoint set')
    # The *same* expert seed vector is used across R1, R2, R3, with three
    # different seed vectors (same offsets) for each budget.
    for n in BUDGETS:
        for s in SEEDS:
            for pid in PINS:
                vec={details[n,s,r,pid]['seed'] for r in REPEATS}
                need(len(vec)==1,'repeat seed drift '+str((n,s,pid)))
        for pid in PINS:
            seeds={details[n,s,1,pid]['seed'] for s in SEEDS}
            need(len(seeds)==3,'not three distinct seeds '+str((n,pid)))
    return runs,mapping,details


def compare_selected_weights(details):
    import torch
    comparisons=[]
    for n in BUDGETS:
        for s in SEEDS:
            for pid in sorted(PINS):
                states=[]
                for r in REPEATS:
                    ckpt=torch.load(details[n,s,r,pid]['path'],map_location='cpu',weights_only=False)
                    need(isinstance(ckpt,dict) and isinstance(ckpt.get('model_state_dict'),dict),
                         'unexpected model checkpoint schema '+str((n,s,r,pid)))
                    states.append(ckpt['model_state_dict'])
                a,b,c=states
                need(set(a)==set(b)==set(c),'model parameter keys differ '+str((n,s,pid)))
                match=all(torch.is_tensor(a[k]) and torch.is_tensor(b[k]) and
                          torch.is_tensor(c[k]) and torch.equal(a[k],b[k]) and
                          torch.equal(a[k],c[k]) for k in a)
                need(match,'selected checkpoint WEIGHTS differ at fixed seed '+str((n,s,pid)))
                comparisons.append({'budget':n,'seed_group':s,'pinn_id':pid,
                                    'policy':details[n,s,1,pid]['policy'],
                                    'R1_R2_R3_tensor_equal':True})
                del a,b,c,states
    need(len(comparisons)==153,'153 selected expert weight comparisons expected')
    print('R1_R2_R3_SELECTED_WEIGHTS_EQUAL_153_OF_153_PASS',flush=True)
    return comparisons


def plan(prepared=False, deep=False):
    p=paths()
    original=validate_code(prepared)
    oldp=original.paths()
    old=original.plan(oldp,copied=prepared)
    runs,mapping,details=check_study(p['study'],full=deep)
    selected={}
    for n in BUDGETS:
        for s in SEEDS:
            for pid in sorted(PINS):
                row=details[n,s,1,pid]
                ckpt=Path(row['path'])
                selected[f'N{n}_S{s}/{pid}']={**row,'sha256':sha(ckpt) if deep else None}
    checks=compare_selected_weights(details) if deep else None
    print('SEEDROBUST_REF2000_PRECHECK_PASS 9 distinct atlases; 27 full training reports;',
          '17 experts per atlas; original ROUTER+SCIENCE SHA PASS',flush=True)
    return p,oldp,old,mapping,selected,checks


def prepare():
    p,_,_,mapping,selected,checks=plan(deep=True)
    out=p['out']
    need(not out.exists(),'evaluation directory already exists: '+str(out))
    out.mkdir(mode=0o750)
    for folder in ('code','logs','results','jobs'):(out/folder).mkdir()
    try:
        d=codepath(False)
        for fn in (*SOURCES,'s4ab_seedrobust_ref2000_v1.py'):
            shutil.copy2(d/fn,out/'code'/fn)
        (out/'MANIFEST.json').write_text(json.dumps({
            'status':'PREPARED','protocol':'9 seeds x 2000; 3 exact-weight repeats certified',
            'n_atlases_evaluated':9,'original_training_atlases':27,
            'training_root':str(p['study']),'frozen_n130_evaluator_root':str(paths()['exp']/'S4AB_ABLATION_N130_JOINT_REF2000_V1_20261113'),
            'source_sha256':SOURCES,'script_sha256':sha(out/'code/s4ab_seedrobust_ref2000_v1.py'),
            'checkpoint_policy':'BEST_JOINT PINN_02/04/05; FINAL other 14',
            'budget_seed_to_atlas':{f'N{n}_S{s}':mapping[n,s] for n,s in mapping},
            'checkpoints':selected,'selected_repeat_weights_equal':len(checks)==153,
            'reproducibility_check_count':len(checks),
            'thresholds_point_pct':{'cr':5,'ci':5,'modal':7},
            'thresholds_mean_pct':{'cr':2,'ci':2,'modal':5},
            'min_joint_accepted_n':1980,
            'routing':'frozen K3+5; no TEST-aware selection of seed/checkpoints',
            'statistical_limitation':'router corrections previously selected with REF2000; in-sample router ablation, not external validation'
        },indent=2)+'\n')
        pd.DataFrame(checks).to_csv(out/'results/00_REPEAT_WEIGHTS_CHECK.csv',index=False)
    except BaseException:
        shutil.rmtree(out)
        raise
    print('SEEDROBUST_REF2000_PREPARE_PASS 9 atlases; 153 selected weights checked R1/R2/R3;',out)


def runtime():
    p=paths()
    out=p['out'];man=readj(out/'MANIFEST.json')
    need(man['status']=='PREPARED' and len(man['checkpoints'])==153,'invalid prepared manifest')
    need(sha(out/'code/s4ab_seedrobust_ref2000_v1.py')==man['script_sha256'],
         'evaluation code changed since prepare')
    frozen=validate_code(True)
    oldp=frozen.paths()
    original=frozen.plan(oldp,copied=True)
    need(man['source_sha256']==SOURCES,'source manifest changed')
    return p,oldp,frozen,original,man


def load_selected(ckpt_path,trainers,pid):
    import torch
    fam=('c00' if pid=='PINN_02' else 'c01' if pid in ('PINN_04','PINN_05') else 'base')
    ckpt=torch.load(ckpt_path,map_location='cpu',weights_only=False)
    need('model_state_dict' in ckpt and isinstance(ckpt.get('config'),dict),
         'unexpected selected checkpoint structure '+str(ckpt_path))
    model=trainers[fam].build_model(ckpt['config']).cpu().eval()
    model.load_state_dict(ckpt['model_state_dict'],strict=True)
    return model,ckpt['config']


def make_references(ids,original,v2,science):
    route=original['routed'].set_index('target_id')
    ref=original['ref'].set_index('target_id')
    refs=[]
    for t in ids:
        r=ref.loc[int(t)];rr=route.loc[int(t)]
        y,pressure,delta=v2.classical_mode(r,science)
        refs.append((int(t),r,rr,y,pressure,delta))
    return refs


def compute_group(refs,group,man,v2,trainers,check_sha=True):
    n,s,rep=group
    models={};result=[]
    for t,r,rr,y,pressure,delta in refs:
        pid=str(rr['pinn_id']);key=f'N{n}_S{s}/{pid}'
        if pid not in models:
            chosen=man['checkpoints'][key]
            expected='BEST_JOINT' if pid in TR_CKS else 'FINAL'
            need(chosen['policy']==expected,'checkpoint policy changed '+key)
            path=Path(chosen['path'])
            if rep!=1:
                path=path.parents[3].parent/f'N{n}_S{s}_R{rep}'/'runs'/f'N{n}'/pid/path.name
            need(path.is_file(),'selected checkpoint missing '+str(path))
            if check_sha and rep==1:
                need(sha(path)==chosen['sha256'],'selected checkpoint SHA drift '+key)
            models[pid]=load_selected(path,trainers,pid)
        model,cfg=models[pid]
        M=float(r['Mach']);alpha=float(r['alpha'])
        cr,ci=v2.predict_spectrum(model,M,alpha)
        ecr=100*abs(cr-float(r['cr']))/v2.CR_RANGE
        eci=100*abs(ci-float(r['ci']))/v2.CI_RANGE
        em,ov=v2.modal_error(model,cfg,M,alpha,y,pressure)
        need(np.isfinite([cr,ci,ecr,eci,em,ov,delta]).all(),
             'nonfinite evaluation '+str(group)+' '+str(t))
        result.append({'budget':n,'seed_group':s,'atlas_token':f'N{n}_S{s}_R{rep}',
            'target_id':t,'Mach':M,'alpha':alpha,'pinn_id':pid,
            'chart':rr['chart'],'checkpoint_kind':rr['checkpoint_kind'],
            'checkpoint_policy':man['checkpoints'][key]['policy'],
            'cr_pred':cr,'ci_pred':ci,'cr_abs_pct':ecr,'ci_abs_pct':eci,
            'modal_rel_l2_pct':em,'modal_overlap':ov,'nominal_strict_rel_l2':delta,
            'spectral_pass':bool(ecr<5 and eci<5),'modal_pass':bool(em<7),
            'joint_pass':bool(ecr<5 and eci<5 and em<7)})
    return pd.DataFrame(result)


def build_context():
    p,oldp,frozen,original,man=runtime()
    v2,science,trainers=frozen.science_and_trainers(oldp,original)
    return p,oldp,frozen,original,man,v2,science,trainers


def pilot():
    p,oldp,frozen,original,man,v2,science,trainers=build_context()
    route=original['routed']
    ids=sorted({int(g.iloc[0]['target_id']) for _,g in route.groupby('pinn_id')}
               | {21,22,114,117,158,159,202,203,314,315,318,319,892,1334,1853})
    # Same scientific baseline reproduction check as the completed N130 pilot.
    _,baseline=frozen.evaluate_rows(oldp,original,ids,pilot=True)
    need(len(baseline)==len(ids),'historical baseline replication failed')
    refs=make_references(ids,original,v2,science)
    df=pd.concat([compute_group(refs,(n,s,1),man,v2,trainers)
                  for n in BUDGETS for s in SEEDS],ignore_index=True)
    need(len(df)==9*len(ids) and set(df.pinn_id)==PINS,'nine seed pilot incomplete')
    # Verify identical predictions at the *same* 17 test points for all 27 atlas
    # repetitions. Numerical comparators match modal+spectral quantities only.
    one={pid:next(x for x in refs if str(x[2]['pinn_id'])==pid) for pid in sorted(PINS)}
    reps=list(one.values())
    maxdiff=0.0
    fields=('cr_pred','ci_pred','cr_abs_pct','ci_abs_pct','modal_rel_l2_pct','modal_overlap')
    for n in BUDGETS:
        for s in SEEDS:
            reference=compute_group(reps,(n,s,1),man,v2,trainers).set_index('target_id')
            for rr in (2,3):
                new=compute_group(reps,(n,s,rr),man,v2,trainers,check_sha=False).set_index('target_id')
                need(list(reference.index)==list(new.index),'repeat pilot point routing drift')
                diff=np.abs(reference[list(fields)].to_numpy(dtype=float)
                            -new[list(fields)].to_numpy(dtype=float))
                d=float(np.max(diff));maxdiff=max(maxdiff,d)
                need(d<=1e-8, f'repeat prediction drift N{n} S{s} R{rr} maxdiff={d:.3e}')
    file=p['out']/'results/PILOT_PASS.json'
    need(not file.exists(),'pilot pass marker already exists; no silent overwrite')
    writej(file,{'status':'PILOT_PASS','n_reference_points':len(ids),
        'n_seed_atlases':9,'n_selected_experts':153,'baseline_reproduction':True,
        'all_17_experts_included':True,
        'repeat_inference_points_per_group':17,
        'repeat_inference_max_abs_diff':maxdiff,
        'all_27_repeat_inferences_match_on_sample':True})
    print('SEEDROBUST_REF2000_PILOT_PASS',len(ids),'reference points; 9 distinct atlas models;'
          ' R2/R3 reproducibility max_diff',maxdiff,flush=True)


def worker(idx):
    p,_,_,original,man,v2,science,trainers=build_context()
    need((p['out']/'results/PILOT_PASS.json').is_file(),'real CPU pilot not passed')
    need(0<=idx<N_CHUNKS,'chunk index must be 0..39')
    q=p['out']/'results'/f'chunk_{idx:03d}.csv'
    need(not q.exists(),'worker chunk already exists; no overwrite '+str(q))
    ids=sorted(int(x) for x in original['routed'].target_id)[idx*CHUNK:(idx+1)*CHUNK]
    need(len(ids)==CHUNK,'50 reference points expected')
    refs=make_references(ids,original,v2,science)
    data=pd.concat([compute_group(refs,(n,s,1),man,v2,trainers)
                    for n in BUDGETS for s in SEEDS],ignore_index=True)
    need(len(data)==9*CHUNK and len(data.drop_duplicates(['budget','seed_group','target_id']))==9*CHUNK,
         'incomplete worker rows')
    temp=q.with_name('.'+q.name+'.tmp.'+str(os.getpid()))
    data.to_csv(temp,index=False)
    os.replace(temp,q)
    print('SEEDROBUST_REF2000_CHUNK_PASS',idx,CHUNK,'targets x 9 atlases =',len(data),'predictions',flush=True)


def report():
    p,_,_,original,man=runtime()
    dest=p['out']/'results'
    files=[dest/f'chunk_{i:03d}.csv' for i in range(N_CHUNKS)]
    need(all(x.is_file() for x in files),'missing workers: '+repr([x.name for x in files if not x.is_file()]))
    out=pd.concat([pd.read_csv(z) for z in files],ignore_index=True)
    need(len(out)==18000 and not out.duplicated(['budget','seed_group','target_id']).any(),
         'expected 18,000 unique inferences')
    refids=set(original['ref'].target_id.astype(int))
    routed=original['routed'][['target_id','pinn_id']]
    check=out.merge(routed,on='target_id',suffixes=('_result','_ref'),validate='many_to_one')
    need(len(check)==len(out) and (check.pinn_id_result==check.pinn_id_ref).all(),
         'router changed during REF2000 evaluation')
    results=[];summary=[];stability=[]
    for n in BUDGETS:
        for s in SEEDS:
            f=out[(out.budget==n)&(out.seed_group==s)].copy()
            need(len(f)==N_POINTS and set(f.target_id.astype(int))==refids,
                 'incomplete TEST coverage '+str((n,s)))
            for k in ('spectral_pass','modal_pass','joint_pass'):
                f[k]=f[k].astype(str).str.lower().eq('true')
            accepted=f[f.joint_pass]
            rec={'budget':n,'seed_group':s,'atlas_token':f'N{n}_S{s}_R1',
                'n_test':N_POINTS,'joint_n':len(accepted),
                'joint_pct':100*len(accepted)/N_POINTS,
                'spectral_n':int(f.spectral_pass.sum()),
                'modal_n':int(f.modal_pass.sum()),
                'failed_ids':sorted(f.loc[~f.joint_pass,'target_id'].astype(int).tolist()),
                'mean_cr_pct':float(f.cr_abs_pct.mean()),
                'mean_ci_pct':float(f.ci_abs_pct.mean()),
                'mean_modal_pct':float(f.modal_rel_l2_pct.mean()),
                'max_cr_pct_all':float(f.cr_abs_pct.max()),
                'max_ci_pct_all':float(f.ci_abs_pct.max()),
                'max_modal_pct_all':float(f.modal_rel_l2_pct.max()),
                'max_cr_pct_accepted':float(accepted.cr_abs_pct.max()) if len(accepted) else None,
                'max_ci_pct_accepted':float(accepted.ci_abs_pct.max()) if len(accepted) else None,
                'max_modal_pct_accepted':float(accepted.modal_rel_l2_pct.max()) if len(accepted) else None,
                'means_ok':bool(f.cr_abs_pct.mean()<2 and f.ci_abs_pct.mean()<2
                                and f.modal_rel_l2_pct.mean()<5),
                'pointwise_99_ok':bool(len(accepted)>=1980)}
            rec['joint_acceptance_ok']=bool(rec['means_ok'] and rec['pointwise_99_ok'])
            results.append(rec)
            summary.append({k:v for k,v in rec.items() if k!='failed_ids'})
        part=out[out.budget==n].copy()
        part['joint_pass']=part.joint_pass.astype(str).str.lower().eq('true')
        count=part.groupby('target_id')['joint_pass'].sum()
        need(len(count)==2000 and count.between(0,3).all(),'per-point seed result invalid')
        stability.extend({'budget':n,'target_id':int(t),'n_seeds_joint_pass':int(cnt),
                          'pass_fraction':float(cnt)/3} for t,cnt in count.items())
    aggregate=[]
    for n in BUDGETS:
        a=[z for z in results if z['budget']==n]
        vals=np.asarray([x['joint_pct'] for x in a],dtype=float)
        aggregate.append({'budget':n,'n_independent_seed_vectors':3,
            'n_weight_identical_repeats_per_seed':3,'joint_pct_mean':float(vals.mean()),
            'joint_pct_std_sample':float(vals.std(ddof=1)),
            'joint_pct_min':float(vals.min()),'joint_pct_max':float(vals.max()),
            'seeds_passing_99':sum(x['joint_acceptance_ok'] for x in a),
            'means_pass_count':sum(x['means_ok'] for x in a),
            'seeds_reaching_99_pointwise':sum(x['pointwise_99_ok'] for x in a)})
    names=('01_ALL9_POINTWISE.csv','02_ALL9_SUMMARY.csv','03_SEED_ROBUSTNESS_REPORT.json',
           '04_ALL9_FAILURES.csv','05_BUDGET_SEED_STATISTICS.csv','06_POINTWISE_SEED_STABILITY.csv')
    need(all(not (dest/x).exists() for x in names),'refuse overwrite existing final report')
    out.to_csv(dest/names[0],index=False)
    pd.DataFrame(summary).to_csv(dest/names[1],index=False)
    writej(dest/names[2],{'status':'COMPLETE','n_independent_atlases':9,
        'n_training_repetitions':27,'n_predictions':len(out),
        'fixed_reference':'REF2000','router_sha256':ROUTER_SHA,
        'science_sha256':SCIENCE_SHA,
        'selected_repeat_weights_equal':True,
        'thresholds_pointwise_pct':{'cr':5,'ci':5,'modal':7},
        'thresholds_means_pct':{'cr':2,'ci':2,'modal':5},
        'acceptance':'at least 1980/2000 jointly accepted + all 3 means below thresholds',
        'limitations':'Router previously adjusted on REF2000; cannot claim independent generalization.',
        'seed_results':results,'budget_statistics':aggregate})
    mask=out.joint_pass.astype(str).str.lower().eq('true')
    out.loc[~mask].to_csv(dest/names[3],index=False)
    pd.DataFrame(aggregate).to_csv(dest/names[4],index=False)
    pd.DataFrame(stability).to_csv(dest/names[5],index=False)
    print('SEEDROBUST_REF2000_REPORT_COMPLETE',dest/names[2]);
    print(pd.DataFrame(summary)[['budget','seed_group','joint_n','joint_pct','mean_cr_pct',
          'mean_ci_pct','mean_modal_pct','joint_acceptance_ok']].to_string(index=False))
    print('\nAGGREGATES (n=3 independent seed vectors per budget)')
    print(pd.DataFrame(aggregate).to_string(index=False))


def main():
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=('plan','prepare','pilot','worker','report'))
    a.add_argument('--index',type=int,default=-1)
    args=a.parse_args()
    if args.stage=='plan':plan(deep=False)
    elif args.stage=='prepare':prepare()
    elif args.stage=='pilot':pilot()
    elif args.stage=='worker':worker(args.index)
    else:report()

if __name__=='__main__':
    try:main()
    except Exception as exc:print(type(exc).__name__+': '+str(exc),file=sys.stderr);sys.exit(2)
