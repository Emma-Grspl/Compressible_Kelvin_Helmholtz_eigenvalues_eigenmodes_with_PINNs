#!/usr/bin/env python3
"""Append-only SHA-verified provisional S8 rescoring of exactly 10 recovered nonanchor modes.

The 10 previously unknown modes have local classic modal numerical validation,
not global Blumen-branch certification. This script NEVER modifies baseline,
reference labels, trained checkpoints, classical arrays, or original composite.
It only invokes frozen historical S8 scoring functions and checkpoint builders.

Stages: selftest; prepare; worker --index 0..6; status; report.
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

NAME = 'KH_SUP_RECOVERED10_S8_RESCORE_V1'
RECOVERY_NAME = 'KH_SUP_NONANCHOR_MODAL_RECOVER_V1'
CORRECTED_SHA = '6416310026857048601eb17a12f0eee4919be87ad76737dbf3c081b9e4473ead'
S8_SOURCE_SHA = '9307c878db0c3b228f8f173036d6fc127be0787cd8a651b5a38505ac57b2344d'
TARGETS = [2000] + list(range(2002, 2011))
TASKS = [
    ('PINN_02','P02_DIRECT_P_SCALED','direct',[2000]),
    ('PINN_05','P05_LR_HALF','lastday',[2002]),
    ('PINN_07','P07_LR_075','lastday',[2003,2004,2005]),
    ('PINN_08','D_PINN_08','mega',[2006]),
    ('PINN_10','D_PINN_10','mega',[2007]),
    ('PINN_13','D_PINN_13','mega',[2008,2009]),
    ('PINN_14','D_PINN_14','mega',[2010]),
]


def need(ok,what):
    if not ok: raise RuntimeError('STOP: '+str(what))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def pin(path, expected=None):
    p=Path(path).resolve()
    need(p.is_file(),f'missing input {p}')
    h=sha(p)
    if expected is not None:need(h==expected,f'source SHA drift {p}: {h} != {expected}')
    return {'path':str(p),'sha256':h}

def verify(x, what):
    need(isinstance(x,dict) and {'path','sha256'}<=set(x),f'bad pin {what}')
    return Path(pin(x['path'],x['sha256'])['path'])

def jread(path):return json.loads(Path(path).read_text())

def rows(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def indexed(rs,label):
    d={}
    for r in rs:
        tid=int(r['target_id'])
        need(tid not in d,f'duplicate ID {tid} {label}')
        d[tid]=r
    return d

def jwritenew(path,data):
    with Path(path).open('x') as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

def csvwritenew(path,records):
    need(records,'empty CSV output '+str(path))
    keys=list(records[0]);need(all(set(r)==set(keys) for r in records),'row schema drift')
    with Path(path).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(records)

def imported(path,name):
    spec=importlib.util.spec_from_file_location(name,str(path))
    need(spec is not None and spec.loader is not None,'module import failed '+str(path))
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

def s5bool(value):
    x=str(value).strip().lower()
    need(x in {'0','1','true','false','1.0','0.0','yes','no'},'bad pass bool '+repr(value))
    return x in {'1','true','1.0','yes'}

def floatnear(a,b,abs_tol=1e-8,rel_tol=0):
    x=float(a);y=float(b)
    return math.isfinite(x) and math.isfinite(y) and math.isclose(x,y,abs_tol=abs_tol,rel_tol=rel_tol)

def archived_modal_class(row, kind):
    """Normalize frozen worker schemas without rewriting any archived CSV.

    - Mega S8 V2 writes ``new_modal_class``.
    - Lastday S5/S8 and H2A direct evaluations write ``new_joint_class``.
    Cross-check each class against independent stored S5/modal pass fields.
    """
    field = {'mega': 'new_modal_class', 'lastday': 'new_joint_class',
             'direct': 'new_joint_class'}.get(kind)
    need(field is not None, f'unsupported modal archive kind {kind}')
    need(field in row, f'archived {kind} modal classification field missing: {field}')
    actual = row[field]
    need(actual in {'JOINT_PASS','SPECTRAL_ONLY_FAIL','MODAL_ONLY_FAIL',
                    'BOTH_FAIL','MODAL_NOT_EVALUATED'},
         f'bad archived modal classification {kind}: {actual!r}')
    status = row['new_modal_status']
    if status != 'EVALUATED':
        expected = 'MODAL_NOT_EVALUATED'
    else:
        sp = s5bool(row['new_s5_pass'])
        mp = s5bool(row['new_modal_pass'])
        expected = ('JOINT_PASS' if sp and mp else
                    'MODAL_ONLY_FAIL' if sp else
                    'SPECTRAL_ONLY_FAIL' if mp else 'BOTH_FAIL')
    need(actual == expected,
         f'archived {kind} S5/modal/class mismatch at target {row.get("target_id")}: '
         f'{actual} vs {expected}')
    if 'new_joint_pass' in row:
        need(s5bool(row['new_joint_pass']) == (actual == 'JOINT_PASS'),
             f'archived {kind} joint-pass drift at target {row.get("target_id")}')
    if 'new_joint_class' in row and 'new_modal_class' in row:
        need(row['new_joint_class'] == row['new_modal_class'],
             f'conflicting joint/modal classes at {row.get("target_id")}')
    return actual


def archived_worker(kind,root,candidate,s8man):
    """Existing scored worker, checkpoint pins and spectral pointwise storage."""
    if kind=='direct':
        eval_plan_pin=pin(root/'EVAL_PLAN.json')
        ep=jread(eval_plan_pin['path'])
        need(ep['protocol']=='KH_SUP_SUB2SUP_DIRECT_H2A_EVAL_V1','wrong direct eval')
        ck=ep['sources']['checkpoint_'+candidate]
        ckpath=verify(ck,'direct checkpoint')
        run=root/'workers'/candidate
        result_pin=pin(run/'RESULT.json')
        result=jread(result_pin['path'])
        need(result['checkpoint_sha256']==ck['sha256'],'direct checkpoint mismatch')
        pts_pin=pin(run/'POINTWISE_S5_S8.csv',result['pointwise_sha256'])
        need(result['eval_plan_sha256']==eval_plan_pin['sha256'],'direct eval plan drift')
        spectral_pin=pts_pin
        modal_pin=pts_pin
        kind_report='direct'
        camp=Path(ep['campaign'])
        extra={'eval_plan':eval_plan_pin,'campaign_plan':ep['sources']['campaign_plan'],
               'train_source':ep['sources']['direct_training_source'],
               's8_adapter':ep['sources']['direct_s8_scoring'],
               'model_checkpoint':ck,
               'model_config':pin(camp/'tasks'/candidate/'config.json'),
               'model_builder':pin(camp/'source'/'train_direct_v1.py')}
        # The original direct evaluator imports train_direct_v1 from the campaign source dir.
        need((camp/'source'/'train_direct_v1.py').is_file(),
             f'missing direct builder in archived source {camp}/source/train_direct_v1.py')
        extra['model_builder']=pin(camp/'source'/'train_direct_v1.py')
        for key in ('benchmark','baseline','choices','s8_historical_source'):
            verify(ep['sources'][key],key)
        need(ep['sources']['s8_historical_source']['sha256']==S8_SOURCE_SHA,'original S8 SHA drift')
        return {'model_source_kind':kind_report,'eval':str(root), 'campaign':str(camp),
                'checkpoint':ck,'result':result_pin,'spectral':spectral_pin,
                'modal':modal_pin,'extra':extra}
    if kind=='lastday':
        eval_plan_pin=pin(root/'EVAL_PLAN.json')
        ep=jread(eval_plan_pin['path'])
        need(ep['protocol']=='KH_SUP_LASTDAY_S5S8_EVAL_V1','wrong lastday eval')
        tasks=[t for t in ep['tasks'] if t['name']==candidate]
        need(len(tasks)==1,f'lastday task missing: {candidate}')
        task=tasks[0];ck=task['checkpoint'];verify(ck,'lastday checkpoint')
        run=root/'workers'/candidate
        result_pin=pin(run/'RESULT.json');result=jread(result_pin['path'])
        need(result['checkpoint_sha256']==ck['sha256'],'lastday checkpoint drift')
        spec_pin=pin(run/'S5_POINTWISE.csv',result['s5_csv_sha256'])
        mod_pin=pin(run/'S8_POINTWISE.csv',result['s8_csv_sha256'])
        extra={'eval_plan':eval_plan_pin,'campaign_source':ep['sources']['campaign_source'],
               'model_checkpoint':ck,'model_trainer':task['trainer'],
               'model_config':task['config'],'mega_source':ep['sources']['s8_mega_source'],
               's8_source':ep['sources']['s8_scoring']}
        for k in ('campaign_source','s8_source','mega_source'):verify(extra[k],k)
        need(extra['s8_source']['sha256']==S8_SOURCE_SHA,'lastday S8 source drift')
        return {'model_source_kind':kind,'eval':str(root),'campaign':ep['campaign'],
                'checkpoint':ck,'result':result_pin,'spectral':spec_pin,
                'modal':mod_pin,'extra':extra}
    if kind=='mega':
        s8src=Path(s8man['s8_dir'])
        task=[t for t in s8man['tasks'] if t['name']==candidate]
        need(len(task)==1,f'mega task missing {candidate}')
        t=task[0]
        ck=pin(t['checkpoint'],t['checkpoint_sha256'])
        run=s8src/'workers'/candidate
        result_pin=pin(run/'RESULT_S8.json');result=jread(result_pin['path'])
        need(result['checkpoint_sha256']==ck['sha256'],'mega checkpoint drift')
        mod_pin=pin(run/'S8_POINTWISE.csv',result['pointwise_sha256'])
        sm=jread(s8man['s5_manifest']['path'])
        s5run=Path(s8man['s5_dir'])/'workers'/candidate
        s5result_pin=pin(s5run/'RESULT_S5.json')
        s5result=jread(s5result_pin['path'])
        need(s5result['checkpoint_sha256']==ck['sha256'],'mega S5/S8 checkpoint drift')
        spec_pin=pin(s5run/'S5_POINTWISE.csv',s5result['pointwise_sha256'])
        extra={'s8_original_plan':s8man['s8_pin'],
               's5_original_plan':s8man['s5_manifest'],
               's5_worker_result':s5result_pin,
               'model_checkpoint':ck,
               'model_task':pin(t['task_path']),
               'mega_source':s8man['mega_source'],
               's8_source':s8man['s8_source']}
        verify(extra['mega_source'],'mega source');verify(extra['s8_source'],'S8 source')
        need(extra['s8_source']['sha256']==S8_SOURCE_SHA,'mega S8 source drift')
        return {'model_source_kind':kind,'eval':str(s8src),
                'campaign_root':t['campaign_root'],'checkpoint':ck,
                'result':result_pin,'spectral':spec_pin,'modal':mod_pin,'extra':extra}
    raise RuntimeError('unknown source kind '+str(kind))

def validated_inputs(a):
    import numpy as np
    comp=a.composite.resolve();recovered=a.recovered.resolve();s8=a.s8.resolve()
    ld=a.lastday_eval.resolve();direct=a.direct_eval.resolve()
    cr=pin(comp/'REPORT_1912_DEV_V3.json');rep=jread(cr['path'])
    need(rep['protocol']=='KH_SUP_COMPOSITE_1912_AUDIT_V3' and rep['current_joint']==1912 and rep['modal_unknown']==16,
         'original 1912 composite status changed')
    point=pin(comp/'POINTWISE_2000_DEV_COMPOSITE_1912_V3.csv',rep['output_sha256']['pointwise'])
    existing=indexed(rows(point['path']),'current selected composite')
    need(len(existing)==2000 and sum(int(v['selected_joint_pass']) for v in existing.values())==1912,'composite count drift')
    need(sum(v['selected_joint_class']=='MODAL_NOT_EVALUATED' for v in existing.values())==16,
         'baseline modal unknown count drift')
    s8pin=pin(s8/'MANIFEST_S8.json');original=jread(s8pin['path'])
    need(original['protocol']=='KH_SUP_MEGA_24_PROVISIONAL_MODAL_S8_V1','original S8 protocol mismatch')
    need(original['s8_source']['sha256']==S8_SOURCE_SHA,'original S8 source SHA mismatch')
    for name in ('s5_manifest','prior_pointwise','benchmark','s8_source','mega_source'):
        verify(original[name],name)
    s8man={**original,'s8_dir':str(s8),'s8_pin':s8pin}
    s5man=jread(original['s5_manifest']['path'])
    need(s5man['worker_source_sha256']==sha(s5man['worker_source']),'original S5 source drift')
    bench=indexed(rows(original['benchmark']['path']),'frozen REF2000')
    need(len(bench)==2000 and set(bench)==set(existing),'frozen 2000 ref IDs changed')
    read_root=Path(os.environ.get('WORK','/no-work'))/'KH_SUP_REF2000_V1'
    corrected=read_root/'experiments/stage4_expert_tuning/blumen_ref2000_196_198_S4AB_v1_3fxI3pAI/03_REF2000_CORRECTED_ID196_198.csv'
    correctedpin=pin(corrected,CORRECTED_SHA)
    source_ref=indexed(rows(corrected),'historical corrected REF2000')
    need(len(source_ref)==2000,'corrected reference not 2000')
    for tid in TARGETS:
        x=source_ref[tid];b=bench[tid]
        for a1,b1 in [('Mach','Mach'),('alpha','alpha'),('cr','cr_ref'),('ci','ci_ref')]:
            need(floatnear(x[a1],b[b1],abs_tol=1e-12),f'benchmark corrected label mismatch {tid}/{a1}')
    # All recovered files already certified by original recovery tool; independently
    # audit each SHA, exact coordinate, local-only caveat, native array schema.
    candidates={}
    recs=[]
    for tid in TARGETS:
        folder=recovered/f'ID{tid:04d}';certpin=pin(folder/'RECONSTRUCTION_CERTIFICATE.json')
        c=jread(certpin['path'])
        need(c['protocol']==RECOVERY_NAME and int(c['target_id'])==tid,
             f'wrong recovery certificate {tid}')
        need(c['original_modal_validated'] is True and
             c['not_global_Blumen_branch_certificate'] is True,
             f'local-vs-global historical caveat drift {tid}')
        need(c['frozen_corrected_ref2000_sha256']==CORRECTED_SHA,
             f'corrected original ref SHA mismatch {tid}')
        modalpin=pin(folder/'mode_strict.npz',c['mode_strict_sha256'])
        need(int(c['n_y'])==8601 and int(c['s8_2pct_grid_mask_n'])>=32,
             f'recovery coverage failed {tid}')
        for k,col in [('Mach','Mach'),('alpha','alpha'),('cr','cr_ref'),('ci','ci_ref')]:
            need(floatnear(c['coordinate'][k],bench[tid][col],abs_tol=1e-12),
                 f'recovered coordinate/root does not match frozen benchmark {tid}/{k}')
        with np.load(modalpin['path'],allow_pickle=False) as z:
            required={'y','p_real','p_imag','kappa','q'}
            need(set(z.files)==required,f'recovered mode schema {tid}')
            y=z['y'];need(len(y)==8601 and np.isfinite(y).all() and
                 (np.diff(y)>0).all() and y[0]<=-12 and y[-1]>=12,
                 f'recovered y invalid {tid}')
            need(all(np.isfinite(z[k]).all() for k in required),f'nonfinite recovered mode {tid}')
        row=existing[tid]
        need(row['selected_joint_class']=='MODAL_NOT_EVALUATED' and int(row['selected_joint_pass'])==0,
             f'cannot rescore point already classified {tid}')
        ref=bench[tid]
        need(floatnear(row['Mach'],ref['Mach'],1e-8) and
             floatnear(row['alpha'],ref['alpha'],1e-8),f'composite routed coordinate drift {tid}')
        candidates[tid]={'certificate':certpin,'modal_file':modalpin,'parent':row['parent'],
                         'selected_checkpoint_name':row['selected_checkpoint_name']}
        recs.append((tid,c['s8_2pct_grid_mask_n']))
    need(len(candidates)==10,'ten recovered modes required')
    available=[]
    for i,(parent,candidate,kind,ids) in enumerate(TASKS):
        need(all(candidates[tid]['parent']==parent and
                 candidates[tid]['selected_checkpoint_name']==candidate for tid in ids),
             f'composite chosen checkpoint drift {parent}/{candidate}')
        if kind=='direct':source=archived_worker(kind,direct,candidate,s8man)
        elif kind=='lastday':source=archived_worker(kind,ld,candidate,s8man)
        else:source=archived_worker(kind,s8,candidate,s8man)
        original_s5=indexed(rows(source['spectral']['path']),candidate+' original spectral')
        original_mod=indexed(rows(source['modal']['path']),candidate+' original modal')
        need(len(original_s5)==len(original_mod) and set(original_s5)==set(original_mod),
             f'candidate score routes changed {candidate}')
        need(set(ids).issubset(original_s5),f'candidate routes exclude recovered point {candidate}')
        for tid in ids:
            x=original_s5[tid]
            need(s5bool(x['new_s5_pass']),f'recovered point not S5 PASS {candidate}/{tid}')
            need(archived_modal_class(original_mod[tid], kind)=='MODAL_NOT_EVALUATED',
                 f'recovered modal unexpectedly evaluated in archived worker {candidate}/{tid}')
        # Known evaluated modal comparison point, with its historically pinned ref SHA.
        control=[r for r in original_mod.values() if r.get('new_modal_status')=='EVALUATED' and
                 r.get('new_p_rel_l2','')!='' and r.get('new_dp_overlap','')!='']
        need(control,f'no existing evaluated S8 control for {candidate}')
        chosen=sorted(control,key=lambda r:int(r['target_id']))[0]
        controlid=int(chosen['target_id'])
        selection=original_mod[controlid]
        # Original reference selection (matches SHA across all workers).
        source['control_id']=controlid
        source['control_metrics']={k:selection[k] for k in ('new_p_rel_l2','new_p_overlap','new_dp_overlap','new_modal_pass','new_mask_n')}
        source['ids']=ids;source['parent']=parent;source['candidate']=candidate;source['index']=i
        # All existing evaluation workers use known frozen reference choices, but we need
        # to rehydrate a known control reference path using the frozen choices index.
        available.append(source)
    choices_pin=original['reference_choices'];verify(choices_pin,'original S8 ref choices')
    choices=indexed(rows(choices_pin['path']),'historical modal ref choices')
    for src in available:
        cid=src['control_id']
        need(cid in choices and bool(choices[cid]['mode_file']),
             f'missing original known reference control {src["candidate"]}/{cid}')
        choice=choices[cid]
        need(choice['old_modal_status']=='EVALUATED',f'bad ref control status {cid}')
        f=pin(choice['mode_file'],choice['mode_sha256'])
        control_row=indexed(rows(src['modal']['path']),src['candidate']+' modal control')[cid]
        need(control_row['ref_modal_sha256']==f['sha256'],
             f'control mode SHA differs from archived scoring {src["candidate"]}/{cid}')
        src['control_mode']=f
    return {'composite_report':cr,'composite_pointwise':point,'s8_manifest':s8pin,
            'corrected_ref':correctedpin,'benchmark':original['benchmark'],
            's8_scoring':original['s8_source'], 's8_mega':original['mega_source'],
            's5_manifest':original['s5_manifest'],'s8_reference_choices':original['reference_choices']},\
           candidates, available

def prepare(a):
    need(not a.out.exists(),f'output already exists {a.out}')
    sources,refs,tasks=validated_inputs(a)
    # No output directory creation before all SHA and selected-model checks pass.
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'workers').mkdir()
    m={'protocol':NAME,'status':'PROVISIONAL_REF2000_DEVELOPMENT_LOCALLY_VALIDATED_NO_GLOBAL_BLUMEN_BRANCH_CERT',
       'input_paths':{k:str(getattr(a,k)) for k in ('composite','recovered','s8','lastday_eval','direct_eval')},
       'sources':sources,'references':{str(k):v for k,v in refs.items()},
       'tasks':tasks,'baseline_composite_joint':1912,'initial_unknown':16,
       'recovered_target_ids':TARGETS,
       'warnings':['The locally validated classical nonanchor modes are not globally Blumen-branch certified.',
                   'The development data REF2000 were used for model selection.',
                   'S8 thresholds and modal scoring are provisional, not independently validated.',
                   'Scoring never changes original 2000-row composite or classical sources.']}
    jwritenew(out/'EVAL_PLAN.json',m)
    print('RECOVERED10_S8_PREPARE_PASS 10 MODES 7 MODELS ALL_S5_PASS; OLD_SCORE 1912',flush=True)
    print('NEXT CPU ARRAY 0-6%3',flush=True)

def checkplan(out):
    plan=jread(out/'EVAL_PLAN.json')
    need(plan['protocol']==NAME and len(plan['tasks'])==7,'wrong recovered10 evaluation plan')
    for name,x in plan['sources'].items():verify(x,name)
    for tid,x in plan['references'].items():
        for key in ('certificate','modal_file'):verify(x[key],f'{tid} {key}')
    for task in plan['tasks']:
        for key in ('checkpoint','result','spectral','modal','control_mode'):
            verify(task[key],task['candidate']+' '+key)
        for name,x in task['extra'].items():verify(x,task['candidate']+' '+name)
    return plan

def build_model(task,plan,index):
    import torch
    kind=task['model_source_kind'];candidate=task['candidate']
    ckpath=verify(task['checkpoint'],candidate+' ck')
    if kind=='direct':
        campaign=Path(task['campaign'])
        sys.path.insert(0,str(campaign/'source'))
        direct=imported(verify(task['extra']['model_builder'],'direct builder'),'recovered10_direct_model_'+str(index))
        config=jread(verify(task['extra']['model_config'],'direct config'))
        ck=torch.load(ckpath,map_location='cpu',weights_only=False)
        need(ck.get('stage')=='joint' and ck['config']['modal_representation']=='p_scaled',
             'direct pressure checkpoint stage/representation mismatch')
        model=direct.build_model(config)
        model.load_state_dict(ck['model_state_dict'],strict=True)
        model.cpu().eval()
        from src.physics.kh_supersonic_riccati_residual import y_to_xi
        evalsrc=imported(verify(task['extra']['s8_adapter'],'direct scoring'),'recovered10_direct_scoring_'+str(index))
        return model,evalsrc.score_mode_direct,y_to_xi
    if kind=='lastday':
        camp=imported(verify(task['extra']['campaign_source'],'lastday camp source'),'recovered10_camp_'+str(index))
        campaign=Path(task['campaign'])
        t,control,cfg=camp.checktask(campaign,candidate)
        need(t['name']==candidate and t['parent']==task['parent'],'lastday task source drift')
        trainer,hist,pkg,source_root,n160=camp.runtime(campaign,t,control)
        ck=torch.load(ckpath,map_location='cpu',weights_only=False)
        need(ck.get('stage')=='joint' and 'model_state_dict' in ck,'lastday checkpoint stage drift')
        model=trainer.build_model(cfg);model.load_state_dict(ck['model_state_dict'],strict=True)
        model.cpu().eval()
        mega=imported(verify(task['extra']['mega_source'],'lastday mega'),'recovered10_mega_map_'+str(index))
        s8src=imported(verify(task['extra']['s8_source'],'lastday s8'),'recovered10_s8_'+str(index))
        fn=s8src.y_to_xi_fn(Path(mega.check(source_root)['root']))
        return model,s8src.score_mode,fn
    if kind=='mega':
        mega=imported(verify(task['extra']['mega_source'],'mega source'),'recovered10_mega_'+str(index))
        root=Path(task['campaign_root'])
        mega.check(root);mega.check_task(root,candidate)
        need(mega.completed(root,candidate,'train'),'candidate not complete '+candidate)
        t=mega.load(verify(task['extra']['model_task'],'mega task'))
        _adapter,hist,_pkg=mega.runtime(root,t)
        trainer=hist.get_module(t['inputs']['trainer']['path'],'recovered10_trainer_'+str(index))
        cfg=mega.load(t['inputs']['config']['path'])
        ck=torch.load(ckpath,map_location='cpu',weights_only=False)
        need(ck.get('stage')=='joint' and 'model_state_dict' in ck,'mega checkpoint stage drift')
        model=trainer.build_model(cfg);model.load_state_dict(ck['model_state_dict'],strict=True)
        model.cpu().eval()
        s8src=imported(verify(task['extra']['s8_source'],'S8 score'),'recovered10_s8_'+str(index))
        fn=s8src.y_to_xi_fn(Path(mega.check(root)['root']))
        return model,s8src.score_mode,fn
    raise RuntimeError('unsupported scored model kind '+str(kind))

def worker(a):
    import torch
    plan=checkplan(a.out)
    need(a.index is not None and 0<=a.index<len(TASKS),'index must be 0..6')
    task=plan['tasks'][a.index];candidate=task['candidate']
    dest=a.out/'workers'/candidate
    need(not dest.exists(),f'refusing overwrite {dest}')
    model,scorer,fn=build_model(task,plan,a.index)
    spectral=indexed(rows(task['spectral']['path']),candidate+' archived S5')
    modal=indexed(rows(task['modal']['path']),candidate+' archived S8')
    dtype=next(model.parameters()).dtype
    maxdelta=0.0
    # Reproduce all archived S5 predictions, including the ten selected points.
    allrows=[spectral[i] for i in sorted(spectral)]
    for i in range(0,len(allrows),64):
        batch=allrows[i:i+64]
        aa=torch.tensor([[float(r['alpha'])] for r in batch],dtype=dtype)
        mm=torch.tensor([[float(r['Mach'])] for r in batch],dtype=dtype)
        with torch.no_grad():pr,pi=model.get_spectrum(aa,mm)
        for r,cr,ci in zip(batch,pr.reshape(-1),pi.reshape(-1)):
            delta=max(abs(float(cr)-float(r['cr_pred'])),abs(float(ci)-float(r['ci_pred'])))
            need(math.isfinite(delta),f'nonfinite spectral reproduction {candidate}')
            maxdelta=max(maxdelta,delta)
    need(maxdelta<=5e-5,f'checkpoint spectral reproduction failed {candidate}: max {maxdelta}')
    # Reproduce a known modal score, using the SHA-frozen original reference.
    cid=task['control_id'];old=task['control_metrics'];ctl=spectral[cid]
    result=scorer(model,Path(task['control_mode']['path']),float(ctl['alpha']),float(ctl['Mach']),fn)
    need(result['modal_status']=='EVALUATED',f'known modal control no longer evaluated {candidate}/{cid}')
    for field,reported in [('p_rel_l2','new_p_rel_l2'),('p_overlap','new_p_overlap'),('dp_overlap','new_dp_overlap')]:
        oldv=float(old[reported]);newv=float(result[field])
        need(floatnear(oldv,newv,abs_tol=1e-5,rel_tol=2e-5),
             f'modal control drift {candidate}/{cid}/{field}: old {oldv} now {newv}')
    need(s5bool(old['new_modal_pass'])==s5bool(result['modal_pass']),
         f'known modal pass classification changed {candidate}/{cid}')
    need(int(old['new_mask_n'])==int(result['mask_n']),f'mask drift at known control {candidate}/{cid}')
    out=[]
    for tid in task['ids']:
        src=plan['references'][str(tid)]
        orig=spectral[tid]
        need(s5bool(orig['new_s5_pass']),f'point no longer S5 success {candidate}/{tid}')
        vals=scorer(model,Path(src['modal_file']['path']),float(orig['alpha']),float(orig['Mach']),fn)
        need(vals['modal_status']=='EVALUATED' and int(vals['mask_n'])>=32,
             f'recovered point S8 not evaluated {candidate}/{tid}: {vals}')
        passed=s5bool(vals['modal_pass'])
        out.append({'target_id':tid,'parent':task['parent'],'candidate':candidate,
                    'Mach':orig['Mach'],'alpha':orig['alpha'],
                    's5_pass':1,'modal_status':vals['modal_status'],'modal_pass':int(passed),
                    'joint_category_provisional':'JOINT_PASS' if passed else 'MODAL_ONLY_FAIL',
                    'p_rel_l2':vals['p_rel_l2'],'p_overlap':vals['p_overlap'],
                    'dp_overlap':vals['dp_overlap'],'mask_n':int(vals['mask_n']),
                    'modal_sha256':src['modal_file']['sha256'],
                    'reference_scope':'LOCAL_NUMERIC_MODAL_VALIDATED_NO_GLOBAL_BLUMEN_BRANCH_CERT'})
    dest.mkdir()
    f=dest/'POINTWISE_RECOVERED.csv'
    csvwritenew(f,out)
    jwritenew(dest/'RESULT.json',{'protocol':NAME,'candidate':candidate,'parent':task['parent'],
        'pointwise_sha256':sha(f),'n':len(out),'joint_pass':sum(r['modal_pass'] for r in out),
        's5_reproduction_max_abs':maxdelta,'known_modal_replay_target_id':cid,
        'known_modal_replay_pass':True,'checkpoint_sha256':task['checkpoint']['sha256'],
        'eval_plan_sha256':sha(a.out/'EVAL_PLAN.json'),'worker_source_sha256':sha(__file__)})
    print('RECOVERED10_S8_WORKER_PASS',candidate,'N',len(out),'JOINT',sum(r['modal_pass'] for r in out),
          'S5_REPLAY_MAX_ABS',maxdelta,'KNOWN_MODAL_REPLAY_PASS',cid,flush=True)

def status(a):
    plan=checkplan(a.out)
    for task in plan['tasks']:
        dest=a.out/'workers'/task['candidate']
        cert=dest/'RESULT.json';f=dest/'POINTWISE_RECOVERED.csv'
        if not cert.is_file():status='PENDING'
        else:
            c=jread(cert)
            status='PASS' if (f.is_file() and sha(f)==c['pointwise_sha256'] and
                    c['eval_plan_sha256']==sha(a.out/'EVAL_PLAN.json') and
                    c['checkpoint_sha256']==task['checkpoint']['sha256'] and
                    c['worker_source_sha256']==sha(__file__)) else 'SHA_FAIL'
        print('RECOVERED10_S8_STATUS',task['candidate'],status,flush=True)

def report(a):
    plan=checkplan(a.out)
    need(not (a.out/'REPORT_RECOVERED10.json').exists(),'report already exists; no overwrite')
    inputs=indexed(rows(plan['sources']['composite_pointwise']['path']),'composite')
    need(len(inputs)==2000,'original composite not 2000')
    result=[]
    for task in plan['tasks']:
        dest=a.out/'workers'/task['candidate']
        done=jread(dest/'RESULT.json');f=dest/'POINTWISE_RECOVERED.csv'
        need(done['protocol']==NAME and done['candidate']==task['candidate'] and
             done['eval_plan_sha256']==sha(a.out/'EVAL_PLAN.json') and
             done['checkpoint_sha256']==task['checkpoint']['sha256'] and
             done['worker_source_sha256']==sha(__file__) and
             done['known_modal_replay_pass'] is True and
             sha(f)==done['pointwise_sha256'],'worker provenance failed '+task['candidate'])
        rs=rows(f)
        need(len(rs)==len(task['ids'])==done['n'] and
             {int(r['target_id']) for r in rs}==set(task['ids']),
             f'worker point coverage failed {task["candidate"]}')
        need(sum(int(r['modal_pass']) for r in rs)==done['joint_pass'],
             'worker joint count mismatch')
        result.extend(rs)
    mapping=indexed(result,'recovered predictions')
    need(set(mapping)==set(TARGETS),'recovered 10 point IDs missing')
    up=[]
    for tid,old in sorted(inputs.items()):
        r=dict(old)
        if tid in mapping:
            m=mapping[tid]
            need(r['selected_joint_class']=='MODAL_NOT_EVALUATED' and
                 r['selected_checkpoint_name']==m['candidate'] and
                 r['parent']==m['parent'],f'not an eligible prior unknown {tid}')
            r['selected_joint_class']=m['joint_category_provisional']
            r['selected_joint_pass']=int(m['modal_pass'])
        up.append(r)
    joints=sum(int(r['selected_joint_pass']) for r in up)
    need(joints==1912+sum(int(r['modal_pass']) for r in result),
         'composite joint score arithmetic drift')
    remain=sum(r['selected_joint_class']=='MODAL_NOT_EVALUATED' for r in up)
    need(remain==6,'expected six prior unknowns to remain, including 343 and 195..198 and 2001')
    csvwritenew(a.out/'RECOVERED10_POINTWISE.csv',result)
    csvwritenew(a.out/'POINTWISE_2000_PROVISIONAL_RESCORING.csv',up)
    jsonrep={'protocol':NAME,'status':'REF2000_DEVELOPMENT_S8_PROVISIONAL_LOCAL_NUMERIC_ONLY_NOT_GLOBAL_BLUMEN_BRANCH_CERT',
        'n':2000,'old_joint':1912,'new_joint_provisional':joints,
        'newly_evaluated':10,'new_joint_pass':sum(int(r['modal_pass']) for r in result),
        'modal_unknown_remaining':remain,'not_independent_validation':True,
        'new_references_have_global_blumen_branch_certificate':False,
        'input_manifest_sha256':sha(a.out/'EVAL_PLAN.json'),
        'pointwise_recovered_sha256':sha(a.out/'RECOVERED10_POINTWISE.csv'),
        'pointwise_2000_sha256':sha(a.out/'POINTWISE_2000_PROVISIONAL_RESCORING.csv')}
    jwritenew(a.out/'REPORT_RECOVERED10.json',jsonrep)
    for r in sorted(result,key=lambda r:int(r['target_id'])):
        print('NEW_S8',r['target_id'],r['parent'],r['candidate'],
              'MODAL_PASS',r['modal_pass'],'P_REL_L2',r['p_rel_l2'],
              'P_OVERLAP',r['p_overlap'],'DP_OVERLAP',r['dp_overlap'])
    print('RECOVERED10_S8_REPORT_PASS 10/10 JOINT',joints,'/2000 MODAL_UNKNOWN_REMAIN',remain)
    print('WARNING PROVISIONAL DEVELOPMENT; LOCAL MODAL VALIDATION ONLY; NOT GLOBAL BLUMEN BRANCH CERT')

def selftest():
    need(len(TASKS)==7 and [i for _,_,_,ids in TASKS for i in ids]==TARGETS,
         'wrong task layout / target count')
    need(s5bool('1') and not s5bool('0') and floatnear(0.1,0.1),
         'boolean / numeric helpers rejected')
    try:s5bool('unknown')
    except RuntimeError as err:need('bad pass bool' in str(err),'wrong selftest rejection')
    else:raise RuntimeError('STOP: selftest bad bool accepted')
    # Regression: the frozen Mega S8 V2 schema is NOT the Lastday schema.
    for kind in ('mega','lastday','direct'):
        fld = 'new_modal_class' if kind=='mega' else 'new_joint_class'
        unknown = {'target_id':'2006','new_s5_pass':'1',
                   'new_modal_status':'PRIOR_UNASSESSED','new_modal_pass':'',
                   'new_joint_pass':'0', fld:'MODAL_NOT_EVALUATED'}
        need(archived_modal_class(unknown,kind)=='MODAL_NOT_EVALUATED',
             'archived unknown schema selftest failed '+kind)
        passed = {'target_id':'22','new_s5_pass':'1',
                  'new_modal_status':'EVALUATED','new_modal_pass':'1',
                  'new_joint_pass':'1',fld:'JOINT_PASS'}
        need(archived_modal_class(passed,kind)=='JOINT_PASS',
             'archived evaluated schema selftest failed '+kind)
        failed = dict(passed);failed[fld]='MODAL_ONLY_FAIL'
        try:archived_modal_class(failed,kind)
        except RuntimeError as err:
            need('S5/modal/class mismatch' in str(err),'wrong schema mismatch rejection '+kind)
        else:raise RuntimeError('STOP: archived class mismatch accepted '+kind)
        failed2 = dict(unknown);failed2.pop(fld)
        try:archived_modal_class(failed2,kind)
        except RuntimeError as err:
            need('classification field missing' in str(err),'wrong schema absence rejection '+kind)
        else:raise RuntimeError('STOP: missing archived class accepted '+kind)
    print('RECOVERED10_S8_ARCHIVE_SCHEMA_SELFTEST_PASS MEGA LASTDAY DIRECT',flush=True)
    print('RECOVERED10_S8_SELFTEST_PASS 7 TASKS 10 TARGETS',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=('selftest','prepare','worker','status','report'))
    p.add_argument('--composite',type=Path)
    p.add_argument('--recovered',type=Path)
    p.add_argument('--s8',type=Path)
    p.add_argument('--lastday-eval',type=Path)
    p.add_argument('--direct-eval',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--index',type=int)
    a=p.parse_args()
    if a.stage=='selftest':selftest();return
    need(a.out is not None,'missing --out');a.out=a.out.expanduser().resolve()
    if a.stage=='prepare':
        need(all(getattr(a,k) is not None for k in ('composite','recovered','s8','lastday_eval','direct_eval')),
             'prepare needs all five source paths')
        prepare(a)
    elif a.stage=='worker':worker(a)
    elif a.stage=='status':status(a)
    else:report(a)

if __name__=='__main__':main()
