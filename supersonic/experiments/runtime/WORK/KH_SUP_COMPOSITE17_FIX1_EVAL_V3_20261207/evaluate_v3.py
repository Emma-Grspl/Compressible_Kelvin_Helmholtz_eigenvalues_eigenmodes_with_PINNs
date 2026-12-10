#!/usr/bin/env python3
"""Evaluate the 17 *selected* supersonic PINNs on all 2,000 REF2000 FIX1 targets.

This is a POST-HOC DEVELOPMENT composite, NOT a held-out atlas/independent route.
Use exact historic per-target parent routing from the archived composite, never
select the winner after seeing test targets. No training, no classical solve,
no file writes to any source. Only writes to a new dedicated WORK result dir.

  --stage prepare --out $WORK/...
  --stage worker  --out $WORK/... --index 0..16
  --stage report  --out $WORK/...

Historical S5 thresholds taken from KH_SUP_N160_DIRECT_S5 evaluation code.
Historical modal S8 scorer from kh_sup_n120_composite_modal_s8_v1.py.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, sys, time, traceback
from collections import Counter, defaultdict
from pathlib import Path

NAME = 'KH_SUP_COMPOSITE17_FIX1_EVAL_V1'
REF_SHA = 'c582927eadcf6c66dac6bcfb4c6476aa18683a656a9ec1578a7ace3f0f65fdcf'
EXPECTED = {
 'PINN_01':('P01_WIDTH_X1P5',38),
 'PINN_02':('P02_DIRECT_P_SCALED',32),
 'PINN_03':('D_PINN_03',6),
 'PINN_04':('L04_N120_A',27),
 'PINN_05':('P05_LR_HALF',49),
 'PINN_06':('D_PINN_06',176),
 'PINN_07':('P07_LR_075',178),
 'PINN_08':('D_PINN_08',153),
 'PINN_09':('D_PINN_09',231),
 'PINN_10':('D_PINN_10',61),
 'PINN_11':('D_PINN_11',56),
 'PINN_12':('D_PINN_12',115),
 'PINN_13':('D_PINN_13',271),
 'PINN_14':('D_PINN_14',235),
 'PINN_15':('D_PINN_15',153),
 'PINN_16':('BASELINE',107),
 'PINN_17':('D_PINN_17',112)
}
RECOVERED={'P02_DIRECT_P_SCALED','P05_LR_HALF','P07_LR_075',
           'D_PINN_08','D_PINN_10','D_PINN_13','D_PINN_14'}
COLS = ['target_id','parent','selected_checkpoint_name','Mach','alpha',
        'cr_ref','ci_ref','cr_pred','ci_pred','cr_abs_error','ci_abs_error',
        'cr_relative_error','ci_relative_error','omega_i_abs_error',
        's5_pass','modal_status','modal_pass','p_rel_l2','p_overlap','dp_overlap',
        'mask_n','joint_pass','joint_category','mode_sha256','checkpoint_sha256',
        'spectral_time_s','modal_time_s','error_detail']

def req(test, why):
    if not test: raise RuntimeError('STOP: '+str(why))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''): h.update(chunk)
    return h.hexdigest()

def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def read(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def write_json_x(p, data):
    p=Path(p)
    with p.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,sort_keys=True,ensure_ascii=False);f.write('\n')

def write_csv_x(p, items):
    p=Path(p)
    with p.open('x',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f, fieldnames=COLS, extrasaction='raise');out.writeheader();out.writerows(items)

def imported(path, module_name):
    path=Path(path)
    req(path.is_file(),'missing Python code: '+str(path))
    sp=importlib.util.spec_from_file_location(module_name,str(path))
    req(sp is not None and sp.loader is not None,'not importable '+str(path))
    mod=importlib.util.module_from_spec(sp);sys.modules[module_name]=mod
    sp.loader.exec_module(mod)
    return mod

def coord(row):return (float(row['Mach']),float(row['alpha']))

def s5_pass(cr,ci,rr):
    # Exact historical five-part criterion from frozen direct S5 source.
    crref=float(rr['cr']);ciref=float(rr['ci']);a=float(rr['alpha'])
    if not all(map(math.isfinite,(cr,ci,crref,ciref,a))):return False
    ec,ei=abs(cr-crref),abs(ci-ciref)
    return (ec<=.01 and ec/max(abs(crref),.05)<=.10 and
            ei<=.01 and ei/max(abs(ciref),.05)<=.10 and a*ei<=.002)

def routing_and_ref(work):
    comp=work/'KH_SUP_COMPOSITE_1912_DEV_V3_20261201/POINTWISE_2000_DEV_COMPOSITE_1912_V3.csv'
    refroot=work/'KH_SUP_REF2000_V1/references/CLASSICAL_REF2000_REBUILD_FIX1_20261205'
    rp=refroot/'REF2000_CLASSICAL_2000.csv'
    req(comp.is_file(),'missing original 2000-point selected route CSV')
    req(sha(rp)==REF_SHA,'FIX1 classical CSV SHA differs')
    routed=read(comp);rr=read(rp)
    req(len(routed)==len(rr)==2000,'expected 2000 selected/reference rows')
    C={r['target_id']:r for r in routed};R={r['target_id']:r for r in rr}
    req(len(C)==len(R)==2000 and set(C)==set(R),'target_ids mismatch/duplicate')
    groups=defaultdict(list)
    for tid,c in C.items():
        r=R[tid];p=c['parent']
        req(p in EXPECTED,'unexpected parent '+p)
        req(c['selected_checkpoint_name']==EXPECTED[p][0], 'selected model changed '+p)
        req(max(abs(float(c[x])-float(r[x])) for x in ('Mach','alpha'))<=1e-10,
            'coordinate mismatch '+tid)
        req(r['mode_file'] and len(r['mode_sha256'])==64,'FIX1 mode reference missing '+tid)
        mode=(refroot/r['mode_file'])
        req(mode.is_file() and mode.resolve().is_relative_to(refroot.resolve()),
            'FIX1 modal array missing/escaped '+tid)
        groups[p].append((c,r))
    for p,(_,n) in EXPECTED.items():req(len(groups[p])==n,'route count drift '+p)
    return comp,refroot,rp,groups

def checkpoint_plan(work, store):
    vault=store/'KH_SUP_CHECKPOINTS_CENTRAL_20261207_V1'
    manifest=vault/'ckpt_atlas/CKPT_ATLAS_MANIFEST.json'
    req(manifest.is_file(),'missing 17-checkpoint verified manifest')
    data=load(manifest)
    req(data.get('status')=='17_SELECTED_CKPTS_SHA_VERIFIED' and data.get('n_models')==17,
        'selected 17 checkpoint manifest not certified')
    ckpts={}
    for entry in data['ckpts']:
        p=entry['pinn']; req(p in EXPECTED and p not in ckpts,'unknown/duplicate pinned checkpoint')
        req(entry['candidate']==EXPECTED[p][0], 'model selection drift '+p)
        central=Path(entry['copied_checkpoint']);original=Path(entry['original_work_checkpoint'])
        req(central.is_file() and original.is_file(), 'selected weight absent '+p)
        req(sha(central)==sha(original)==entry['sha256'], 'central/WORK SHA drift '+p)
        req(original.resolve().is_relative_to(work.resolve()),'non-WORK original '+p)
        ckpts[p]={'candidate':entry['candidate'],'path':str(original),
                  'sha256':entry['sha256'],'n':EXPECTED[p][1]}
    req(set(ckpts)==set(EXPECTED),'missing selected checkpoint')
    return ckpts,manifest

def source_manifest(work, home):
    s8path=work/'KH_SUP_MEGA_EVAL_V1_20261130/S8_24_CHECKPOINTS_V2/MANIFEST_S8.json'
    recpath=work/'KH_SUP_RECOVERED10_S8_RESCORE_V1_FIX2_20261203/EVAL_PLAN.json'
    recsource=home/'KH_SUP_RECOVERED10_S8_RESCORE_V1_FIX2/kh_sup_recovered10_s8_rescore_v1.py'
    modal=home/'kh_sup_n120_composite_modal_s8_v1.py'
    req(s8path.is_file() and recpath.is_file() and recsource.is_file() and modal.is_file(),
        'missing pinned S8/recovered10 evaluation source')
    s8=load(s8path); rec=load(recpath)
    req(sha(s8['s8_source']['path'])==s8['s8_source']['sha256'], 'S8 source SHA drift')
    req(sha(s8['worker_source']['path'])==s8['worker_source']['sha256'], 'S8 worker SHA drift')
    req(Path(s8['s8_source']['path']).resolve()==modal.resolve(), 'S8 source path mismatch')
    tasks={t['candidate']:t for t in rec['tasks']}
    req(set(tasks)==RECOVERED and len(rec['tasks'])==7,'RECOVERED10 tasks drift')
    need={ 's8_manifest':s8path, 'recovered_plan':recpath, 'recovered_source':recsource,
           'modal_scorer':modal }
    code={str(k):{'path':str(v),'sha256':sha(v)} for k,v in need.items()}
    code['mega_source']=s8['mega_source']
    return s8,rec,code

def prepare(a):
    work=Path(os.environ['WORK']);store=Path(os.environ['STORE']);home=Path.home()
    req(work.is_dir() and store.is_dir(),'missing WORK/STORE')
    comp,refroot,rp,groups=routing_and_ref(work)
    cp,manifest=checkpoint_plan(work,store)
    s8,rec,code=source_manifest(work,home)
    req(not a.out.exists(), 'output already exists: '+str(a.out))
    # Anchor every object before publishing the plan. No reference data copied.
    selfsha=sha(Path(__file__))
    p={'protocol':NAME,'scientific_scope':'POSTHOC_DEVELOPMENT_NOT_HELDOUT',
       'pointwise_route':{'path':str(comp),'sha256':sha(comp)},
       'fix1_csv':{'path':str(rp),'sha256':REF_SHA},
       'fix1_root':str(refroot),
       'checkpoint_manifest':{'path':str(manifest),'sha256':sha(manifest)},
       'code':code,
       'script':{'path':str(Path(__file__).resolve()),'sha256':selfsha},
       'models':cp,
       'parents':list(EXPECTED),
       'count_per_parent':{p:len(group) for p,group in groups.items()},
       'n_points':2000,
       's5_criteria':'abs_dcr<=0.01; rel_dcr<=0.10 floor0.05; abs_dci<=0.01; rel_dci<=0.10 floor0.05; alpha*abs_dci<=0.002',
       's8_criteria':'historical modal scorer; p relative L2<=0.35, overlaps>=0.9 and >=0.8, mask>=32',
       'note':'FIX1 numerical validation; no independently certified global Blumen branch; route selected post-hoc using prior REF2000'}
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'workers').mkdir()
    write_json_x(a.out/'PLAN.json',p)
    print('PREPARE_PASS 17 MODELS 2000 ROUTED POINTS')
    print('RUN_DIR',a.out)
    print('SCIENCE_POSTHOC_DEVELOPMENT_NOT_HELDOUT')
    print('WORK_REFERENCES_UNCHANGED')

def getplan(out):
    p=load(out/'PLAN.json')
    req(p['protocol']==NAME and p['n_points']==2000 and len(p['models'])==17,'wrong plan')
    for key in ('script','pointwise_route','fix1_csv'):
        item=p[key];req(sha(item['path'])==item['sha256'],key+' SHA drift')
    req(sha(p['checkpoint_manifest']['path'])==p['checkpoint_manifest']['sha256'],
        'selected CKPT manifest drift')
    for label,entry in p['code'].items():
        req(sha(entry['path'])==entry['sha256'],label+' source SHA drift')
    return p

def build_model(parent, plan):
    import torch
    work=Path(os.environ['WORK']);home=Path.home()
    c=plan['models'][parent];candidate=c['candidate']
    ckpath=Path(c['path'])
    req(ckpath.is_file() and sha(ckpath)==c['sha256'], parent+' checkpoint SHA drift')
    root=work/'KH_SUP_REF2000_V1'
    s8=imported(plan['code']['modal_scorer']['path'],'modal_fix1_'+parent)
    if candidate in RECOVERED:
        rm=imported(plan['code']['recovered_source']['path'],'recovered_fix1_'+parent)
        orig=load(plan['code']['recovered_plan']['path'])
        idx=next((i for i,t in enumerate(orig['tasks']) if t.get('candidate')==candidate),None)
        req(idx is not None,'not found in 7-task RECOVERED10 plan '+candidate)
        t=orig['tasks'][idx]
        linked=t['checkpoint']
        actual=Path(linked['path'] if isinstance(linked,dict) else linked)
        req(actual.resolve()==ckpath.resolve(),parent+' RECOVERED10 checkpoint path disagrees')
        model,scorer,fn=rm.build_model(t,orig,idx)
        return model,scorer,fn,'RECOVERED10_VERIFIED_LOADER'
    if candidate == 'BASELINE':
        study=s8.base_run(root)
        tasks=load(study/'TASKS.json')
        tt=[t for t in tasks if t.get('pinn_id')==parent and int(t.get('N',0))==120]
        req(len(tt)==1,'historical BASELINE task not unique '+parent)
        cfg=load(tt[0]['config'])
        model=s8.load_model_for_task(root,tt[0],cfg,ckpath,expected_sha=c['sha256'])
        return model,s8.score_mode,s8.y_to_xi_fn(root),'N120_ORIGINAL_VERIFIED_LOADER'
    if candidate.startswith('D_PINN_') or candidate=='L04_N120_A':
        s8man=load(plan['code']['s8_manifest']['path'])
        t=next((t for t in s8man['tasks'] if t['name']==candidate),None)
        req(t is not None,'MEGA task absent from S8 manifest '+candidate)
        req(t['checkpoint_sha256']==c['sha256'] and Path(t['checkpoint']).resolve()==ckpath.resolve(),
            'MEGA pinned checkpoint conflict '+candidate)
        mega=imported(plan['code']['mega_source']['path'],'mega_fix1_'+parent)
        mroot=Path(t['campaign_root'])
        mega.check(mroot);mega.check_task(mroot,candidate)
        req(mega.completed(mroot,candidate,'train'),'MEGA task not completed '+candidate)
        task=mega.load(t['task_path'])
        _adapter,hist,_pkg=mega.runtime(mroot,task)
        trainer=hist.get_module(task['inputs']['trainer']['path'],'mega_trainer_fix1_'+parent)
        cfg=mega.load(task['inputs']['config']['path'])
        model=trainer.build_model(cfg)
        checkpoint=torch.load(ckpath,map_location='cpu',weights_only=False)
        req(checkpoint.get('stage')=='joint' and 'model_state_dict' in checkpoint,
            'invalid MEGA checkpoint stage '+parent)
        model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        model.cpu().eval()
        physical_root=Path(mega.check(mroot)['root'])
        return model,s8.score_mode,s8.y_to_xi_fn(physical_root),'MEGA_VERIFIED_LOADER'
    if candidate=='P01_WIDTH_X1P5':
        campaign=work/'KH_SUP_FOCUS5_ABLATIONS_V1_20261130'

        camp=imported(
            plan['code']['focus_campaign']['path'],
            'focus_campaign_fix1_'+parent
        )

        # Reuse the actual historical FOCUS5 evaluation runtime.
        t,control,cfg=camp.checktask(campaign,candidate)

        req(t['name']==candidate and t['parent']==parent,
            'FOCUS5 task identity mismatch')

        req(cfg==load(plan['code']['focus_config']['path']),
            'FOCUS5 effective config mismatch')

        req(cfg['model']['spectral_width']==144,
            'FOCUS5 effective spectral width mismatch')

        req(sha(t['inputs']['trainer']['path'])==
            plan['code']['focus_trainer']['sha256'],
            'FOCUS5 trainer SHA drift')

        trainer,hist,pkg,source_root,n160=camp.runtime(
            campaign,t,control
        )

        model=trainer.build_model(cfg)

        ck=torch.load(
            ckpath,map_location='cpu',weights_only=False
        )

        req(ck.get('stage')=='joint' and 'model_state_dict' in ck,
            'FOCUS5 invalid joint checkpoint')

        model.load_state_dict(ck['model_state_dict'],strict=True)
        model.cpu().eval()

        mega=imported(
            plan['code']['mega_source']['path'],
            'focus_mega_fix1_'+parent
        )

        physical_root=Path(mega.check(source_root)['root'])

        return (
            model,s8.score_mode,s8.y_to_xi_fn(physical_root),
            'FOCUS5_HISTORICAL_RUNTIME_VERIFIED'
        )
    raise RuntimeError('STOP: unsupported candidate '+candidate)

def worker(a):
    import torch
    plan=getplan(a.out)
    req(a.index is not None and 0<=a.index<17,'worker index 0..16 required')
    p=plan['parents'][a.index];sel=plan['models'][p]
    dest=a.out/'workers'/(p+'.csv')
    req(not dest.exists() and not (a.out/'workers'/(p+'.json')).exists(),
        'refusing overwrite completed worker '+p)
    work=Path(os.environ['WORK'])
    comp, refroot, _, groups=routing_and_ref(work)
    model,scorer,fn,loader=build_model(p,plan)
    model.cpu().eval()
    dtype=next(model.parameters()).dtype
    records=sorted(groups[p],key=lambda item:int(item[0]['target_id']))
    rows=[];tstart=time.perf_counter()
    for blockstart in range(0,len(records),64):
        chunk=records[blockstart:blockstart+64]
        alpha=torch.tensor([[float(r['alpha'])] for _,r in chunk],dtype=dtype)
        mach=torch.tensor([[float(r['Mach'])] for _,r in chunk],dtype=dtype)
        t0=time.perf_counter()
        with torch.no_grad():cr,ci=model.get_spectrum(alpha,mach)
        cr=cr.reshape(-1).cpu().tolist();ci=ci.reshape(-1).cpu().tolist()
        dt=(time.perf_counter()-t0)/len(chunk)
        req(len(cr)==len(ci)==len(chunk),'spectral tensor count mismatch')
        for (c,r),pr,pi in zip(chunk,cr,ci):
            tid=c['target_id'];refpath=refroot/r['mode_file']
            req(sha(refpath)==r['mode_sha256'],'FIX1 mode file SHA differs '+tid)
            spectral_ok=s5_pass(float(pr),float(pi),r)
            spectral_time=dt
            modal_start=time.perf_counter()
            try:
                scored=scorer(model,refpath,float(r['alpha']),float(r['Mach']),fn)
                req(isinstance(scored,dict),'modal scorer returned non-dict')
                mode_status=scored.get('modal_status','UNSPECIFIED')
                mode_pass=(str(scored.get('modal_pass','')).strip() in ('1','True','true')) if mode_status=='EVALUATED' else False
                err=''
            except Exception as e:
                scored={};mode_status='EVAL_ERROR_'+type(e).__name__;mode_pass=False
                err=str(e)[:600]
            modal_time=time.perf_counter()-modal_start
            joint=spectral_ok and mode_pass and mode_status=='EVALUATED'
            if mode_status!='EVALUATED': cat='MODAL_UNASSESSED'
            elif joint:cat='JOINT_PASS'
            elif spectral_ok:cat='MODAL_ONLY_FAIL'
            elif mode_pass:cat='SPECTRAL_ONLY_FAIL'
            else:cat='BOTH_FAIL'
            crref=float(r['cr']);ciref=float(r['ci'])
            ecr=abs(float(pr)-crref);eci=abs(float(pi)-ciref)
            rows.append({'target_id':tid,'parent':p,'selected_checkpoint_name':sel['candidate'],
                'Mach':r['Mach'],'alpha':r['alpha'],'cr_ref':r['cr'],'ci_ref':r['ci'],
                'cr_pred':pr,'ci_pred':pi,'cr_abs_error':ecr,'ci_abs_error':eci,
                'cr_relative_error':ecr/max(abs(crref),.05),
                'ci_relative_error':eci/max(abs(ciref),.05),
                'omega_i_abs_error':float(r['alpha'])*eci,
                's5_pass':int(spectral_ok),'modal_status':mode_status,
                'modal_pass':int(mode_pass) if mode_status=='EVALUATED' else '',
                'p_rel_l2':scored.get('p_rel_l2',''),'p_overlap':scored.get('p_overlap',''),
                'dp_overlap':scored.get('dp_overlap',''),'mask_n':scored.get('mask_n',''),
                'joint_pass':int(joint),'joint_category':cat,'mode_sha256':r['mode_sha256'],
                'checkpoint_sha256':sel['sha256'],
                'spectral_time_s':spectral_time,'modal_time_s':modal_time,'error_detail':err})
    req(len(rows)==sel['n'],'worker routing count mismatch '+p)
    # Write worker data only after all computations completed.
    write_csv_x(dest,rows)
    done={'parent':p,'candidate':sel['candidate'],'n':len(rows),
          's5_pass':sum(int(r['s5_pass']) for r in rows),
          'modal_evaluated':sum(r['modal_status']=='EVALUATED' for r in rows),
          'modal_unassessed':sum(r['modal_status']!='EVALUATED' for r in rows),
          'joint_pass':sum(int(r['joint_pass']) for r in rows),
          'checkpoint_sha256':sel['sha256'],'pointwise_sha256':sha(dest),
          'loader':loader,'elapsed_seconds':time.perf_counter()-tstart,
          'scientific_scope':'POSTHOC_DEVELOPMENT_NOT_HELDOUT'}
    write_json_x(a.out/'workers'/(p+'.json'),done)
    print('WORKER_PASS',p,'N',len(rows),'S5',done['s5_pass'],
          'MODAL_EVALUATED',done['modal_evaluated'],'JOINT',done['joint_pass'],flush=True)

def report(a):
    plan=getplan(a.out)
    req(not (a.out/'POINTWISE_FIX1_2000.csv').exists(),'report already exists; refusing overwrite')
    allrows=[];summaries=[]
    for p in plan['parents']:
        file=a.out/'workers'/(p+'.csv'); done=a.out/'workers'/(p+'.json')
        req(file.is_file() and done.is_file(),'missing worker '+p)
        meta=load(done);req(meta['pointwise_sha256']==sha(file),'worker CSV SHA drift '+p)
        data=read(file)
        req(len(data)==plan['count_per_parent'][p] and all(x['parent']==p for x in data),
            'worker result routing mismatch '+p)
        req(all(x['checkpoint_sha256']==plan['models'][p]['sha256'] for x in data),
            'worker checkpoint provenance mismatch '+p)
        allrows.extend(data);summaries.append(meta)
    ids=[int(x['target_id']) for x in allrows]
    req(len(set(ids))==len(ids)==2000,'not exactly 2000 unique evaluated points')
    allrows.sort(key=lambda r:int(r['target_id']))
    # Validate that the exact original fixed routing was respected.
    _,_,_,groups=routing_and_ref(Path(os.environ['WORK']))
    expected={c['target_id']:p for p,rr in groups.items() for c,_ in rr}
    req(all(expected[x['target_id']]==x['parent'] for x in allrows),'pointwise router drift')
    counts=Counter(r['joint_category'] for r in allrows)
    unevaluated=sum(r['modal_status']!='EVALUATED' for r in allrows)
    success=sum(r['joint_pass']=='1' for r in allrows)
    s5=sum(r['s5_pass']=='1' for r in allrows)
    output=a.out/'POINTWISE_FIX1_2000.csv'
    write_csv_x(output,allrows)
    rep={'protocol':NAME,'n':2000,'n_models':17,
         'joint_pass':success,'joint_pct':success/20,
         'spectral_pass':s5,'modal_unassessed':unevaluated,
         'joint_categories':dict(counts),
         'status':'COMPLETE_ALL_MODAL_EVALUATED' if unevaluated==0 else 'COMPLETE_WITH_MODAL_UNASSESSED',
         'per_parent':summaries,'pointwise_sha256':sha(output),
         'plan_sha256':sha(a.out/'PLAN.json'),
         'reference_scope':'NUMERIC_VALIDATED_FIX1_NO_NEW_GLOBAL_BLUMEN_BRANCH_PROOF',
         'router_scope':'POSTHOC_DEVELOPMENT_ONLY_NOT_HELDOUT',
         'historical_1922_of_2000':'not reused; results recomputed from checkpoints and FIX1 modes'}
    write_json_x(a.out/'REPORT.json',rep)
    print('REPORT_CREATED',output)
    print('FIX1_S5',s5,'/ 2000')
    print('FIX1_S8_EVALUATED',2000-unevaluated,'/ 2000')
    print('FIX1_JOINT',success,'/ 2000',f'({success/20:.2f}%)')
    print('SCIENTIFIC_STATUS',rep['status'],rep['router_scope'])


def selftest():
    req(len(EXPECTED)==17 and sum(n for _,n in EXPECTED.values())==2000,'fixed route sum')
    x={'cr':.4,'ci':.02,'alpha':.1}
    req(s5_pass(.4,.02,x),'S5 equal prediction')
    req(not s5_pass(.6,.02,x),'S5 cr fail')
    req(not s5_pass(.4,.09,x),'S5 ci fail')
    print('SELFTEST_PASS 17 2000 S5')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['selftest','prepare','worker','report'],required=True)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--index',type=int)
    a=ap.parse_args()
    if a.stage=='selftest':return selftest()
    req(a.out is not None,'--out required')
    a.out=a.out.expanduser().absolute()
    req(a.out.is_relative_to(Path(os.environ['WORK']).resolve()),'output must be on WORK')
    return {'prepare':prepare,'worker':worker,'report':report}[a.stage](a)

if __name__=='__main__':
    try:main()
    except Exception:
        print('FAILED: see traceback; inputs and existing results are not overwritten',file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
