#!/usr/bin/env python3
"""Read-only-input REF2000 spectral + strict modal evaluation of the N130 17-PINN atlas.

All routing decisions computed using the SHA-frozen K3+5 router and independently
compared to the certified routed table, without using REF2000 errors to select a PINN.
Reconstructs classical pressure *at already frozen eigenvalues*, not eigenvalue solves.
Writes new evaluation outputs only. Never changes trained/frozen artefacts.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, os, shutil, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

REF_SHA='6416310026857048601eb17a12f0eee4919be87ad76737dbf3c081b9e4473ead'
SCIENCE_SHA='d725aeaae8d5576d7ca2a8619e2257e41bc542d923b9e90509712eeeda9f55e9'
HISTORY_SHA='cc7c0dcfa5e7454cd332faf5473837cbeb7e1a0cd59b0259c9aac2f0d638e286'
HISTORICAL_EVALUATOR_SHA='45432ce5a262bd074bb22b0eeeba15c7264ab2051d36c296ba94bdb915301c3a'
ROUTER_SHA='196ebe693b47c5bf3d24361de6d2cf295d831a1b978e0db54c983921c49b8478'
BUDGETS=(130,)
TR_CKS={'PINN_02','PINN_04','PINN_05'}
AB='S4AB_ABLATION_TRAIN_N130_V1_6_20261112'
EX='S4AB_ACTIVE_PINN17_TRAIN127_V1_20261107'
OUT='S4AB_ABLATION_N130_JOINT_REF2000_V1_20261113'
SEALED='S4AB_K3_PLUS5_JOINT99_BASELINE_V2_20261106'
MANIFEST_SHA='4caf4a206dc82a2d7d2261f04a751cc0bd5f4dcad9732f3b5b89b4c4af588f35'
V2='S4AB_JOINT_REF2000_V2_VIdwI64o'


def require(ok,msg):
    if not ok: raise RuntimeError('STOP: '+str(msg))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(2**20),b''):h.update(part)
    return h.hexdigest()

def read_json(path):return json.loads(Path(path).read_text())

def load_py(path,name):
    spec=importlib.util.spec_from_file_location(name,str(path))
    require(spec is not None and spec.loader is not None,'cannot load Python: '+str(path))
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod

def paths():
    require(os.environ.get('WORK') and os.environ.get('STORE'),'WORK and STORE required')
    root=Path(os.environ['WORK'])/'KH_SUP_REF2000_V1'
    s4=root/'experiments/stage4_expert_tuning'
    exp=s4/'experiments'
    out=exp/OUT
    store_seal=Path(os.environ['STORE'])/'KH_SUP_REF2000_BASELINES'/SEALED
    local_seal=out/'code'/'sealed_metadata'
    earlier_seal=exp/'S4AB_ABLATION_N120_N125_JOINT_REF2000_V1_20261109/code/sealed_metadata'
    seal_path=(local_seal if (local_seal/'SEALED.json').is_file() else
               earlier_seal if (earlier_seal/'SEALED.json').is_file() else store_seal)
    return {'root':root,'s4':s4,'exp':exp,'ab':exp/AB,'ex':exp/EX,
            'out':out,'base':exp/'S4_AB_ANCHOR_DENSITY_V1/payload',
            'ref':s4/'blumen_ref2000_196_198_S4AB_v1_3fxI3pAI/03_REF2000_CORRECTED_ID196_198.csv',
            'seal':seal_path,
            'v2':Path(__file__).resolve().parent/'n130_s4ab_joint_ref2000_v2.py',
            'router':Path(__file__).resolve().parent/'n130_router_s4ab_k3_plus5_v1.py'}

def get_all(p, use_copied=False):
    a=p['ab']; x=p['ex']; src=p['out']/'code'
    rr=src/'router_s4ab_k3_plus5_v1.py' if use_copied else p['router']
    v2code=p['out']/'code/s4ab_joint_ref2000_v2.py' if use_copied else p['v2']
    require((a/'reports/ALL_17_TRAINED_SHA_VERIFIED.json').is_file(), 'N130 training report 17 not present')
    require(p['seal'].joinpath('SEALED.json').is_file(),
            'sealed metadata missing at '+str(p['seal'])+'; prepare on login node with STORE mounted')
    seal=read_json(p['seal']/'SEALED.json')
    manifest=p['seal']/'manifest.json'
    require(manifest.is_file() and sha(manifest)==MANIFEST_SHA==seal.get('manifest_sha256'),
            'SEALED manifest SHA256 mismatch or source absent')
    require(seal.get('status')=='SEALED_VERIFIED' and seal.get('n_test')==2000 and
            seal.get('file_count')==6302 and seal.get('n_joint')==1985 and
            seal.get('router_hash')==ROUTER_SHA,'baseline sealed identity mismatch')
    require(p['ref'].is_file() and sha(p['ref'])==REF_SHA,'reference SHA mismatch')
    require(rr.is_file() and sha(rr)==ROUTER_SHA,'router SHA mismatch: '+str(rr))
    require(v2code.is_file() and sha(v2code)==SCIENCE_SHA,
            'frozen modal evaluation source differs: '+str(v2code))
    require((a/'TASKS.json').is_file(),'ablation tasks missing')
    tasks=read_json(a/'TASKS.json')
    require(len(tasks)==17,'not 17 N130 tasks')
    verify=read_json(a/'reports/ALL_17_TRAINED_SHA_VERIFIED.json')
    require(len(verify)==17,'not 17 validated completed jobs')
    done={(int(z['N']),str(z['pinn_id'])):z for z in verify}
    require(len(done)==17,'duplicate completed tasks')
    models=pd.read_csv(x/'PINN_MAP_17.csv')
    routed=pd.read_csv(x/'REF2000_ROUTAGE_PINN17.csv')
    ref=pd.read_csv(p['ref'])
    require(len(models)==17 and len(routed)==len(ref)==2000,'model/routing/reference count mismatch')
    require(routed.target_id.is_unique and ref.target_id.is_unique,'duplicate TEST points')
    require(set(routed.target_id)==set(ref.target_id),'TEST IDs mismatch')
    for q in ('Mach','alpha'):
        merged=routed[['target_id',q]].merge(ref[['target_id',q]],on='target_id',suffixes=('_route','_ref'))
        require(np.allclose(merged[q+'_route'],merged[q+'_ref'],atol=1e-9,rtol=0),q+' TEST coord mismatch')
    require(set(routed.pinn_id)==set(models.pinn_id),'not all 17 PINNs represented by routing')
    require(int(routed.joint_pass.astype(str).str.lower().eq('true').sum())==1985,
            'baseline routing joint 1985 changed')
    router=load_py(rr,'frozen_s4ab_router_for_abl_eval')
    r=router.Router(p['base']/'reference_configs')
    for row in routed.itertuples(index=False):
        choice=r.select(row.Mach,row.alpha)
        require(choice['chart']==str(row.chart) and choice['checkpoint_kind'].lower()==str(row.checkpoint_kind).lower(),
                'router/SEALED REF2000 selection differs at id '+str(row.target_id))
    require(sha(v2code),'v2 source hash failed')
    # The 34 final checkpoints were verified by the training report. For the
    # specialist checkpoints preserve the original baseline's BEST_JOINT policy.
    meta={}; pins=set(models.pinn_id)
    require(pins=={'PINN_%02d'%i for i in range(1,18)},'PINN names differ')
    task_ids=set()
    for task in tasks:
        n=int(task['N']);pid=str(task['pinn_id']);k=(n,pid)
        require(n in BUDGETS and pid in pins and k not in task_ids,'duplicate/unknown task '+str(k))
        task_ids.add(k)
        require(k in done,'task not completed '+str(k))
        folder=a/'runs'/f'N{n}'/pid
        final=folder/'final_checkpoint.pt'
        require(final.is_file() and sha(final)==done[k]['final_checkpoint_sha256'],
                'final checkpoint SHA differs '+str(k))
        require(Path(task['config']).is_file() and Path(task['dataset']).is_file(),
                'missing task inputs '+str(k))
        best=folder/'best_joint_checkpoint.pt'
        if pid in TR_CKS:
            require(best.is_file(),f'{pid} needs BEST_JOINT checkpoint for matched baseline policy: {best}')
            checkpoint=best
        else:checkpoint=final
        require(checkpoint.is_file(), 'selected checkpoint missing '+str(k))
        fam=('c00' if pid=='PINN_02' else
             'c01' if pid in ('PINN_04','PINN_05') else 'base')
        require(task['family']==fam,'N130 trainer family drift '+str(k))
        for f,h in [('trainer','trainer_sha256'),('config','config_sha256'),
                    ('dataset','dataset_sha256'),('mode_index','mode_index_sha256')]:
            path=Path(task[f]);require(path.is_file() and sha(path)==task[h],
                'trained task input changed '+str(k)+' '+f)
        loader=a/'code'/('modal_'+fam+'_abl_v1.py')
        require(loader.is_file() and sha(loader)==task['modal_loader_sha256'],
                'N130 modal loader SHA drift '+str(k))
        meta[k]={'ckpt':str(checkpoint),'ckpt_sha':sha(checkpoint),
                 'trainer':task['trainer'],'trainer_sha':task['trainer_sha256'],
                 'config':task['config'],'dataset':task['dataset'],
                 'n_train':int(task['n_train']),
                 'checkpoint_policy':'BEST_JOINT' if pid in TR_CKS else 'FINAL'}
    require(len(meta)==17,'incomplete N130 checkpoint map')
    for mo in models.itertuples(index=False):
        f=Path(mo.checkpoint_pt)
        require(f.is_file() and sha(f)==mo.checkpoint_sha256,
                'original baseline checkpoint SHA differs '+mo.pinn_id)
    return {'meta':meta,'models':models,'ref':ref,'routed':routed,
            'v2code':v2code,'router_path':rr,'seal':seal}

def plan(p, copied=False):
    allv=get_all(p,use_copied=copied)
    policy=Counter(v['checkpoint_policy'] for v in allv['meta'].values())
    history_source=(p['out']/'code/historical_N120_N125_report.json' if copied else
                    Path(__file__).resolve().parent/'n130_historical_N120_N125_report.json')
    require(history_source.is_file() and sha(history_source)==HISTORY_SHA,
            'historical comparison source missing or SHA differs')
    print('PRECHECK_PASS 17 N130 TRAINED, SEALED 1985, ROUTER_SHA OK, REF2000 SHA OK')
    print('CHECKPOINT_POLICY',dict(policy))
    print('ROUTER_REPRODUCTION_2000_PASS; no reference eigenvalue solves')
    print('TRAINED_N130_CHECKPOINT_POLICY_FINAL_14_BEST_JOINT_3',dict(policy))
    print('RESULTS_DIR',p['out'])
    return allv

def prepare(p):
    require(not p['out'].exists(),'evaluation V2 already exists: '+str(p['out']))
    a=plan(p)
    out=p['out'];out.mkdir(mode=0o750)
    for sub in ('code','results','logs','jobs'):(out/sub).mkdir()
    history_source=Path(__file__).resolve().parent/'n130_historical_N120_N125_report.json'
    require(history_source.is_file() and sha(history_source)==HISTORY_SHA,
            'historical comparison source SHA differs')
    copies=[(Path(__file__),'s4ab_ablation_eval_n130_v1.py'),
            (p['v2'],'s4ab_joint_ref2000_v2.py'),
            (p['router'],'router_s4ab_k3_plus5_v1.py'),
            (history_source,'historical_N120_N125_report.json')]
    for source,name in copies:shutil.copy2(source,out/'code'/name)
    # CPU compute nodes do not mount STORE. Only copy sealed metadata (never archives),
    # validate the original manifest identity and check it again on every worker.
    snap=out/'code'/'sealed_metadata'
    snap.mkdir()
    for name in ('SEALED.json','manifest.json'):
        shutil.copy2(p['seal']/name,snap/name)
    require(sha(snap/'manifest.json')==MANIFEST_SHA and
            read_json(snap/'SEALED.json').get('manifest_sha256')==MANIFEST_SHA,
            'local sealed metadata snapshot has bad SHA256')
    manifest={'status':'PREPARED','source_baseline':'SEALED_VERIFIED',
             'baseline_metadata_snapshot':'code/sealed_metadata (SEALED.json and manifest.json only)',
             'store_archive_access':'not required from cpu_p1 during pilot, workers or report',
             'baseline_sha256':a['seal']['manifest_sha256'],
             'router_sha256':ROUTER_SHA,'ref_sha256':REF_SHA,
             'reference_routed_joint':1985,'budgets':list(BUDGETS),
             'checkpoint_policy':{str(n)+'/'+pid:v for (n,pid),v in sorted(a['meta'].items())},
             'sources_sha256':{name:sha(out/'code'/name) for _,name in copies},
             'comparison_scope':'N130 17-PINN atlas; selected checkpoint uses original stage policy',
             'selection':'frozen K3+5 geometry; REF2000 errors not used at inference',
             'provenance_warning':'Original router was tuned in-sample on REF2000; ablation evaluation is exploratory, not independent test.',
             'classical_computation':'strict modal pressure reconstruction at fixed frozen REF2000 eigenvalues; no eigenvalue solves'}
    (out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('PREPARE_PASS',out,'LOCAL_SEALED_METADATA_SHA256_OK',MANIFEST_SHA)

def runtime(p):
    a=plan(p,copied=True)
    man=read_json(p['out']/'MANIFEST.json')
    require(man['sources_sha256']=={name:sha(p['out']/'code'/name) for name in man['sources_sha256']},
            'copied code changed')
    require(man['checkpoint_policy']=={str(n)+'/'+pid:v for (n,pid),v in sorted(a['meta'].items())},
            'checkpoint input changed')
    return a


def assure_imports_pinn_frozen(base):
    """Make the Stage-4 PINN namespace coexist with P1/P3's scripts package.

    This touches only this Python process. It does not modify frozen code or files.
    """
    import importlib
    source_root=(base/'code').resolve()
    scripts_dir=source_root/'scripts'
    pinn_dir=scripts_dir/'pinn_supersonic'
    expected=pinn_dir/'modal_n76_supervision_v1.py'
    require(expected.is_file(),
            'frozen PINN modal module absent: '+str(expected))
    if str(source_root) not in sys.path:
        sys.path.insert(0,str(source_root))
    # P1 and Stage-4 can each provide a top-level package named scripts.
    # Once Python imports one, changing sys.path by itself does NOT extend
    # the already-imported package's __path__.
    import scripts
    require(hasattr(scripts,'__path__'),
            'top-level scripts is not a package: '+str(getattr(scripts,'__file__',None)))
    existing=[str(x) for x in scripts.__path__]
    scripts.__path__=[str(scripts_dir)]+[x for x in existing if x!=str(scripts_dir)]
    if 'scripts.pinn_supersonic' in sys.modules:
        pkg=sys.modules['scripts.pinn_supersonic']
        require(hasattr(pkg,'__path__'),'scripts.pinn_supersonic is not a package')
        current=[str(x) for x in pkg.__path__]
        pkg.__path__=[str(pinn_dir)]+[x for x in current if x!=str(pinn_dir)]
    importlib.invalidate_caches()
    pin=importlib.import_module('scripts.pinn_supersonic')
    found=importlib.util.find_spec('scripts.pinn_supersonic.modal_n76_supervision_v1')
    require(found is not None and found.origin is not None,
            'Stage-4 frozen modal module unresolved after package-root repair')
    require(Path(found.origin).resolve()==expected.resolve(),
            'wrong scripts.pinn_supersonic module selected: '+str(found.origin))
    print('STAGE4_PINN_IMPORT_ORIGIN:',found.origin,flush=True)
    print('STAGE4_PINN_PACKAGE_PATH:',list(pin.__path__),flush=True)

def science_and_trainers(p,a):
    import torch
    torch.set_num_threads(2)
    v2=load_py(a['v2code'],'historical_s4ab_modal_science_ref2000_eval')
    base=p['base']
    assure_imports_pinn_frozen(base)
    classical=p['root']/'experiments/baseline/campaign/p3_branch_modal_qual_v1/scripts/kh_sup_p3_branch_modal_qual_v1.py'
    require(classical.is_file(),'classical P3 source missing')
    science=v2.load_science(p['root'],classical,base)
    trainers={}
    sys.path[:0]=[str(p['ab']/'code'),str(base/'code')]
    for fam,pn in [('base','train_base_abl_v1.py'),('c00','train_c00_abl_v1.py'),('c01','train_c01_abl_v1.py')]:
        tr=p['ab']/'code'/pn
        require(tr.is_file(),'trainer missing: '+str(tr))
        trainers[fam]=load_py(tr,'eval_trainer_'+fam)
    return v2,science,trainers

def make_loader(a,trainers):
    import torch
    cache={}
    def model_for(n,pid):
        key=(n,pid)
        if key in cache:return cache[key]
        z=a['meta'][key]
        orig=pid in ('PINN_02','PINN_04','PINN_05')
        fam='c00' if pid=='PINN_02' else 'c01' if pid in ('PINN_04','PINN_05') else 'base'
        ckpt=torch.load(z['ckpt'],map_location='cpu',weights_only=False)
        require(isinstance(ckpt,dict) and 'model_state_dict' in ckpt and isinstance(ckpt.get('config'),dict),
                'checkpoint format unexpected '+z['ckpt'])
        model=trainers[fam].build_model(ckpt['config']).cpu().eval()
        model.load_state_dict(ckpt['model_state_dict'],strict=True)
        cache[key]=(model,ckpt['config'])
        return cache[key]
    return model_for

def evaluate_rows(p,a,idxs,pilot):
    v2,science,trainers=science_and_trainers(p,a)
    import torch
    get_model=make_loader(a,trainers)
    routed=a['routed'].set_index('target_id')
    ref=a['ref'].set_index('target_id')
    out=[]
    baseline_rows=[]
    modelmap=a['models'].set_index('pinn_id')
    # Validate original BASELINE predictions at several representative points,
    # including at least one per PINN. Never use baseline errors to select model.
    for j,tid in enumerate(idxs):
        t=int(tid);rr=routed.loc[t];r=ref.loc[t]
        M=float(r['Mach']);alpha=float(r['alpha']);pid=str(rr['pinn_id'])
        y,pressure,delta=v2.classical_mode(r,science)
        if pilot:
            cp_path=Path(modelmap.loc[pid,'checkpoint_pt'])
            ckpt=torch.load(cp_path,map_location='cpu',weights_only=False)
            family=('c00' if pid=='PINN_02' else
                    'c01' if pid in ('PINN_04','PINN_05') else 'base')
            base_model=trainers[family].build_model(ckpt['config']).cpu().eval()
            base_model.load_state_dict(ckpt['model_state_dict'],strict=True)
            cr,ci=v2.predict_spectrum(base_model,M,alpha)
            ecr=100*abs(cr-float(r['cr']))/v2.CR_RANGE
            eci=100*abs(ci-float(r['ci']))/v2.CI_RANGE
            em,_=v2.modal_error(base_model,ckpt['config'],M,alpha,y,pressure)
            require(max(abs(ecr-float(rr['cr_abs_pct'])),abs(eci-float(rr['ci_abs_pct'])),
                        abs(em-float(rr['modal_rel_l2_pct'])))<0.1,
                    f'BASELINE sample modal/spectral mismatch id={t} {pid}; do not launch worker jobs')
            baseline_rows.append((t,pid,float(em)))
            del base_model
        for n in BUDGETS:
            model,cfg=get_model(n,pid)
            cr,ci=v2.predict_spectrum(model,M,alpha)
            err_cr=100*abs(cr-float(r['cr']))/v2.CR_RANGE
            err_ci=100*abs(ci-float(r['ci']))/v2.CI_RANGE
            err_modal,ov=v2.modal_error(model,cfg,M,alpha,y,pressure)
            vals=[cr,ci,err_cr,err_ci,err_modal,ov,delta]
            require(np.isfinite(vals).all(),f'nonfinite evaluation N{n} id={t} {pid}')
            out.append({'budget':n,'target_id':t,'Mach':M,'alpha':alpha,'pinn_id':pid,
                'chart':rr['chart'],'checkpoint_kind':rr['checkpoint_kind'],
                'checkpoint_policy':a['meta'][(n,pid)]['checkpoint_policy'],
                'cr_pred':cr,'ci_pred':ci,'cr_abs_pct':err_cr,'ci_abs_pct':err_ci,
                'modal_rel_l2_pct':err_modal,'modal_overlap':ov,
                'nominal_strict_rel_l2':delta,
                'spectral_pass':bool(err_cr<5 and err_ci<5),
                'modal_pass':bool(err_modal<7),
                'joint_pass':bool(err_cr<5 and err_ci<5 and err_modal<7)})
        if (j+1)%10==0:print('EVAL_PROGRESS',j+1,'/',len(idxs),'last_id',t,flush=True)
    return pd.DataFrame(out),baseline_rows

def pilot(p):
    a=runtime(p)
    routed=a['routed']
    ids=sorted({int(g.iloc[0]['target_id']) for _,g in routed.groupby('pinn_id')}
               | {21,22,114,117,158,159,202,203,314,315,318,319,892,1334,1853})
    print('PILOT',len(ids),'points; all 17 active PINNs included')
    data,old=evaluate_rows(p,a,ids,pilot=True)
    require(len(old)==len(ids) and len(data)==len(ids),'pilot evaluations incomplete')
    f=p['out']/'results/PILOT_PASS.json'
    require(not f.exists(),'pilot already exists; do not overwrite')
    f.write_text(json.dumps({'status':'PILOT_PASS','n_points':len(ids),
                             'n_budget_evaluations':len(data),
                             'baseline_checkpoint_reproduction':True,
            'sealed_manifest_sha256':MANIFEST_SHA,
                             'all_17_pinn_tested':True,
                             'checkpoint_policy':'baseline-matched',
                             'note':'No TEST error used in routing; strict classical pressure at frozen eigenvalue.'},indent=2)+'\n')
    print('PILOT_PASS',len(ids),'REF2000 points,',len(data),'N130 evaluations; baseline sample reproduction PASS')

def worker(p,idx,chunk):
    require((p['out']/'results/PILOT_PASS.json').is_file(),'pilot PASS missing')
    a=runtime(p)
    require(chunk==50,'only certified chunk-size 50 supported')
    require(0<=idx<40,'worker index must be 0..39')
    q=p['out']/'results'/f'chunk_{idx:03d}.csv'
    require(not q.exists(),'worker output exists; no overwrite: '+str(q))
    ids=sorted(a['routed'].target_id.astype(int))
    subset=ids[idx*50:(idx+1)*50]
    require(len(subset)==50,'worker subset not 50')
    data,_=evaluate_rows(p,a,subset,pilot=False)
    require(len(data)==50 and not data.duplicated(['budget','target_id']).any(),'worker output invalid')
    temp=q.with_name('.'+q.name+'.tmp.'+str(os.getpid()))
    data.to_csv(temp,index=False)
    os.replace(temp,q)
    print('CHUNK_WRITTEN',q,'50 rows; 50 TEST coords, N130 only')

def report(p):
    a=runtime(p)
    need=[p['out']/'results'/f'chunk_{i:03d}.csv' for i in range(40)]
    require(all(x.is_file() for x in need),'missing chunks: '+repr([z.name for z in need if not z.is_file()]))
    out=pd.concat([pd.read_csv(z) for z in need],ignore_index=True)
    require(len(out)==2000 and not out.duplicated(['budget','target_id']).any(),'2k N130 evaluation rows mismatch')
    require(set(out.budget.astype(int))==set(BUDGETS),'budget list mismatch')
    require(set(out.target_id.astype(int))==set(a['ref'].target_id.astype(int)),'REF2000 coverage mismatch')
    sel=a['routed'][['target_id','pinn_id']]
    check=out.merge(sel,on='target_id',suffixes=('_result','_fixed'),validate='many_to_one')
    require((check.pinn_id_result==check.pinn_id_fixed).all(),'router changed during evaluation')
    results=[]
    for n in BUDGETS:
        f=out[out.budget.eq(n)].copy()
        require(len(f)==2000,'budget incomplete N'+str(n))
        for k in ('spectral_pass','modal_pass','joint_pass'):
            f[k]=f[k].astype(str).str.lower().eq('true')
        joint=f[f.joint_pass]
        stats={'budget':n,'total':2000,'joint_n':len(joint),
            'joint_pct':100*len(joint)/2000,'spectral_n':int(f.spectral_pass.sum()),
            'modal_n':int(f.modal_pass.sum()),'failed_ids':sorted(f.loc[~f.joint_pass,'target_id'].astype(int).tolist()),
            'mean_cr_pct':float(f.cr_abs_pct.mean()),'mean_ci_pct':float(f.ci_abs_pct.mean()),
            'mean_modal_pct':float(f.modal_rel_l2_pct.mean()),
            'max_cr_pct_all':float(f.cr_abs_pct.max()),'max_ci_pct_all':float(f.ci_abs_pct.max()),
            'max_modal_pct_all':float(f.modal_rel_l2_pct.max()),
            'max_cr_pct_accepted':float(joint.cr_abs_pct.max()) if len(joint) else None,
            'max_ci_pct_accepted':float(joint.ci_abs_pct.max()) if len(joint) else None,
            'max_modal_pct_accepted':float(joint.modal_rel_l2_pct.max()) if len(joint) else None,
            'means_ok':bool(f.cr_abs_pct.mean()<2 and f.ci_abs_pct.mean()<2 and f.modal_rel_l2_pct.mean()<5),
            'pointwise_99_ok':bool(len(joint)>=1980)}
        stats['joint_acceptance_ok']=bool(stats['means_ok'] and stats['pointwise_99_ok'])
        results.append(stats)
    root=p['out']/'results'
    outputs=('01_N130_JOINT_REF2000.csv','02_N130_SUMMARY.csv','03_REPORT.json','04_FAILURES.csv','05_COMPARISON_N120_N125_N127_N130.csv')
    require(all(not (root/n).exists() for n in outputs),'refuse overwrite existing final report')
    out.to_csv(root/outputs[0],index=False)
    pd.DataFrame([{k:v for k,v in r.items() if k!='failed_ids'} for r in results]).to_csv(root/outputs[1],index=False)
    (root/outputs[2]).write_text(json.dumps({'status':'COMPLETE','n_budget':1,'n_test':2000,
        'baseline_joint':1985,'baseline_pct':99.25,'router_sha256':ROUTER_SHA,
        'classical_reference_sha256':REF_SHA,'strict_pointwise_thresholds_pct':{'cr':5,'ci':5,'modal':7},
        'global_mean_thresholds_pct':{'cr':2,'ci':2,'modal':5},
        'protocol':'Matched K3+5 deterministic routing, 1 x 2000 fresh N130 checkpoint spectral+modal inferences',
        'limits':'Router corrections chosen on REF2000 previously: in-sample ablation, not independent holdout',
        'budgets':results},indent=2)+'\n')
    out.loc[~out.joint_pass.astype(str).str.lower().eq('true')].to_csv(root/outputs[3],index=False)
    history=read_json(p['out']/'code/historical_N120_N125_report.json')
    require(len(history.get('budgets',[]))==2 and set(int(z['budget']) for z in history['budgets'])=={120,125},
            'historical N120/N125 comparison report invalid')
    comparative=[{'budget':int(z['budget']),'joint_n':int(z['joint_n']),
                  'joint_pct':float(z['joint_pct']), 'source':'historical_N120_N125_report'}
                 for z in history['budgets']]
    comparative.append({'budget':127,'joint_n':1985,'joint_pct':99.25,'source':'sealed_router_baseline'})
    comparative.append({'budget':130,'joint_n':results[0]['joint_n'],
                        'joint_pct':results[0]['joint_pct'],'source':'fresh_N130_REF2000_inference'})
    pd.DataFrame(comparative).sort_values('budget').to_csv(root/outputs[4],index=False)
    print('COMPARISON_N120_N125_N127_N130')
    print(pd.DataFrame(comparative).sort_values('budget').to_string(index=False))
    print(pd.DataFrame([{k:v for k,v in r.items() if k!='failed_ids'} for r in results])
          [['budget','joint_n','joint_pct','mean_cr_pct','mean_ci_pct','mean_modal_pct','pointwise_99_ok','means_ok']].to_string(index=False))
    print('JOINT_ABLATION_REPORT_COMPLETE:',root/outputs[2])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('plan','prepare','pilot','worker','report'))
    ap.add_argument('--index',type=int,default=-1)
    args=ap.parse_args();p=paths()
    if args.stage=='plan':plan(p)
    elif args.stage=='prepare':prepare(p)
    elif args.stage=='pilot':pilot(p)
    elif args.stage=='worker':worker(p,args.index,50)
    else:report(p)
if __name__=='__main__':
    try:main()
    except Exception as e:print(type(e).__name__+': '+str(e),file=sys.stderr);sys.exit(2)
