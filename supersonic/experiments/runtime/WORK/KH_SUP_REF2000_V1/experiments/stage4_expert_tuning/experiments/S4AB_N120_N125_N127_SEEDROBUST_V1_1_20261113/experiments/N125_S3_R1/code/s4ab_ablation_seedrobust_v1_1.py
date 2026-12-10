#!/usr/bin/env python3
"""Versioned 17-network N-anchor ablation preparer/CPU smoke/GPU task/report for Jean Zay.

WARNING: No TEST reference values are loaded during PLAN/PREPARE/SMOKE/TRAIN.
REF2000 coordinates are read ONLY to prevent TRAIN/TEST overlap. Frozen sources untouched.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, shutil, sys, gc
from collections import Counter, defaultdict
from pathlib import Path

BUDGETS = (125,)
SELECTION_AUDIT_BUDGETS = (130,)
BASELINE = 'S4AB_K3_PLUS5_JOINT99_BASELINE_V2_20261106'
EXPORT = 'S4AB_ACTIVE_PINN17_TRAIN127_V1_20261107'
FOLDER = 'S4AB_N120_N125_N127_SEEDROBUST_V1_1_20261113/experiments/N125_S3_R1'
ROUTER_HASH = '196ebe693b47c5bf3d24361de6d2cf295d831a1b978e0db54c983921c49b8478'

def check(ok, msg):
    if not ok: raise RuntimeError('STOP: ' + str(msg))

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(2**20), b''):h.update(block)
    return h.hexdigest()

def rows(p):
    check(p.is_file(), 'required CSV missing: '+str(p))
    with p.open(newline='',encoding='utf-8-sig') as f: out=list(csv.DictReader(f))
    check(bool(out),'empty CSV '+str(p))
    return out

def rows_coords(p):
    check(p.is_file(), "missing TEST routing coordinates: "+str(p))
    with p.open(newline="",encoding="utf-8-sig") as f:
        it=csv.DictReader(f)
        check({"Mach","alpha"}.issubset(it.fieldnames or []),"routing coordinates absent")
        return [{"Mach":r["Mach"],"alpha":r["alpha"]} for r in it]

def write_csv(p,data,cols=None):
    check(data,'refusing empty CSV '+str(p))
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols or list(data[0]),extrasaction='ignore')
        w.writeheader();w.writerows(data)

def key(r):
    return (round(float(r['Mach']),9),round(float(r['alpha']),9))

def uniq_mach(anchors, idxs):
    return len({round(float(anchors[i]['Mach']),9) for i in idxs})

def reference_checks(s4, store, export):
    seal=store / 'KH_SUP_REF2000_BASELINES' / BASELINE / 'SEALED.json'
    check(seal.is_file(), 'SEALED baseline missing '+str(seal))
    sj=json.loads(seal.read_text())
    check(sj.get('status')=='SEALED_VERIFIED' and sj.get('n_joint')==1985 and sj.get('n_test')==2000 and sj.get('router_hash')==ROUTER_HASH,'baseline seal mismatch')
    manifest=export/'MANIFEST_PINN17_TRAIN127.json'
    check(manifest.is_file(),'missing export manifest')
    ej=json.loads(manifest.read_text())
    check(ej['active_networks']==17 and ej['active_train_unique']==127 and ej['active_train_assignments']==247,'export summary mismatch')
    for fn,expected in ej['export_hashes'].items():
        p=export/fn
        check(p.is_file() and sha(p)==expected,'export corrupted: '+str(p))
    return sj,ej

def read_sources(s4, exp):
    anchors=rows(exp/'TRAIN_127.csv')
    ass=rows(exp/'TRAIN_127_AFFECTATIONS_PAR_PINN.csv')
    models=rows(exp/'PINN_MAP_17.csv')
    tests=rows_coords(exp/'REF2000_ROUTAGE_PINN17.csv')
    check(len(anchors)==127 and len(ass)==247 and len(models)==17 and len(tests)==2000,'source size mismatch')
    check([int(r['anchor_id_127']) for r in anchors]==list(range(127)),'not canonical anchor ids')
    check(len({key(r) for r in anchors})==127,'duplicate train coords')
    ts={key(r) for r in tests}
    check(len(ts)==2000,'duplicate TEST coordinates')
    check(not ({key(r) for r in anchors}&ts),'TRAIN/TEST coordinate leakage')
    mids={m['pinn_id'] for m in models}
    check(mids=={'PINN_%02d'%i for i in range(1,18)},'unexpected PINN map')
    for m in models:
        for fld,sfield in [('checkpoint_pt','checkpoint_sha256'),('config_json','config_sha256'),('dataset_csv','dataset_sha256')]:
            p=Path(m[fld]);check(p.is_file() and sha(p)==m[sfield],f'original {fld} SHA mismatch: {m["pinn_id"]}')
    bym=defaultdict(set)
    for r in ass:
        check(r['pinn_id'] in mids, 'unknown assignment '+str(r['pinn_id']))
        i=int(r['anchor_id_127']);check(key(r)==key(anchors[i]),'assignment inconsistent at '+str(i))
        bym[r['pinn_id']].add(i)
    check(sum(map(len,bym.values()))==247,'duplicate assignments')
    check(all(len(bym[m['pinn_id']])==int(m['n_train_anchors']) for m in models),'per-PINN assignments disagree')
    check(set.union(*bym.values())==set(range(127)),'unused train anchor')
    return anchors,ass,models,tests,bym

def d2(a,b,lo,hi):
    dm=max(hi[0]-lo[0],0.025); da=max(hi[1]-lo[1],0.025)
    return ((a[0]-b[0])/dm)**2+((a[1]-b[1])/da)**2

def choose_nested(anchors,bym):
    # Deterministic greedy backward thinning. Uses ONLY coordinates and preexisting
    # per-model memberships, never TEST errors or eigenvalue/mode values.
    coords=[key(r) for r in anchors]
    modelnames=sorted(bym)
    cmin={n:min(3,len(bym[n])) for n in modelnames}
    modelbounds={}
    for n in modelnames:
        aa=[coords[i] for i in bym[n]]
        modelbounds[n]=((min(x[0] for x in aa),min(x[1] for x in aa)),
                        (max(x[0] for x in aa),max(x[1] for x in aa)))
    users=defaultdict(list)
    for n,group in bym.items():
        for i in group: users[i].append(n)
    selected=set(range(127));snap={}
    for nxt in range(126, min(SELECTION_AUDIT_BUDGETS)-1,-1):
        viable=[]
        for i in sorted(selected):
            loss=0.; possible=True
            for n in users[i]:
                subset=(bym[n]&selected)-{i}
                if len(subset)<cmin[n] or (uniq_mach(anchors,bym[n])>=2 and uniq_mach(anchors,subset)<2):
                    possible=False;break
                lo,hi=modelbounds[n]
                gap=min(d2(coords[i],coords[j],lo,hi) for j in subset)
                # Deleting a point isolated within one chart is costly.
                loss += math.sqrt(gap)/math.sqrt(len(bym[n]))
            if possible:viable.append((round(loss,12),-len(users[i]),i))
        check(viable, 'cannot reach N='+str(nxt)+' with min anchors per model and two Mach groups; must revise constraints')
        _,__,removed=min(viable)
        selected.remove(removed)
        if len(selected) in SELECTION_AUDIT_BUDGETS:snap[len(selected)]=set(selected)
    check(set(snap)==set(SELECTION_AUDIT_BUDGETS),'nested budget generation failed')
    for hi,lo in zip(SELECTION_AUDIT_BUDGETS,SELECTION_AUDIT_BUDGETS[1:]):check(snap[lo].issubset(snap[hi]),'not nested')
    return snap

def locate_trainers(s4, models):
    e=s4/'experiments'
    base=e/'S4_AB_ANCHOR_DENSITY_V1/payload'
    bscript=base/'code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'
    bmodal=base/'code/scripts/pinn_supersonic/modal_n76_supervision_v1.py'
    c00=Path(next(m['checkpoint_pt'] for m in models if m['old_network_name']=='C00.TARGETED23')).parents[2]
    c01=Path(next(m['checkpoint_pt'] for m in models if m['old_network_name']=='C01.LOW')).parents[2]
    # checkpoint is runs/ARM/checkpoint.pt => parents[2] is campaign root
    src={
       'base':(bscript,bmodal),
       'c00':(c00/'code/c00_train_target23_full_v1.py', c00/'code/c00_modal_supervision_115_target23_v1.py'),
       'c01':(c01/'code/c01_train_local127_v1.py',c01/'code/c01_modal_supervision_127_local_v1.py'),
    }
    for family,paths in src.items():
        for p in paths:check(p.is_file(),f'missing {family} trainer or modal loader: {p}')
    return base,src

def construct(args):
    raise RuntimeError("STOP: N130 uses prepare_s4ab_n130_train_v1_6.py; never rebuild historical ablations")

def envpaths(dest):
    work=Path(os.environ['WORK']);s4=work/'KH_SUP_REF2000_V1/experiments/stage4_expert_tuning'
    base=s4/'experiments/S4_AB_ANCHOR_DENSITY_V1/payload'
    return str(dest/'code')+os.pathsep+str(base/'code')+os.pathsep+os.environ.get('PYTHONPATH',''), base

def load_manifest(dest):
    check(dest.is_dir(),'ablation folder missing: '+str(dest))
    manifest=json.loads((dest/'MANIFEST_SEEDROBUST_V1_1.json').read_text())
    tasks=json.loads((dest/'TASKS.json').read_text())
    check(len(tasks)==17 and manifest['num_gpu_training_tasks']==17,'task corruption')
    for t in tasks:
        for pfield,hfield in [('config','config_sha256'),('dataset','dataset_sha256'),('trainer','trainer_sha256'),('mode_index','mode_index_sha256')]:
            p=Path(t[pfield]);check(p.is_file() and sha(p)==t[hfield],'task source SHA drift '+str(t['task_id'])+' '+pfield)
        loader=Path(manifest['trainers'][t['family']]['modal'])
        check(loader.is_file() and sha(loader)==t['modal_loader_sha256'],
              'task modal-loader SHA drift '+str(t['task_id']))
    return manifest,tasks

def smoke(dest):
    import torch
    man,tasks=load_manifest(dest)
    # Test ALL 17 tasks. Includes dataset, config, neural architecture and real
    # modal-target loader evaluation against the corresponding N99/N115/N127 index.
    sys.path[:0]=envpaths(dest)[0].split(os.pathsep)[:2]
    for t in tasks:
        cfg=json.loads(Path(t['config']).read_text())
        spec=importlib.util.spec_from_file_location('abl_trainer_'+str(t['task_id']),t['trainer'])
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        df=mod.load_dataset(cfg)
        check(len(df)==t['n_train'],'dataset count failed '+str(t['task_id']))
        check((df['mach_split']=='train').all(),'non TRAIN row loaded '+str(t['task_id']))
        mdl=mod.build_model(cfg).cpu().eval()
        lib={'base':'modal_base_abl_v1','c00':'modal_c00_abl_v1','c01':'modal_c01_abl_v1'}[t['family']]
        mlib=__import__(lib)
        targets=mlib.load_all_modal_targets(cfg,df,mdl,torch.device('cpu'))
        check(isinstance(targets,dict) and bool(targets),'modal targets not returned '+str(t['task_id']))
        # Explicitly audit the effective supervision: no modal samples may
        # originate outside this network's filtered TRAIN_N subset.
        actual=set()
        sample_count=0
        for mach, bundle in targets.items():
            check('alpha' in bundle and 'xi' in bundle,
                  'unexpected modal target structure for '+str(t['task_id']))
            alphas=bundle['alpha'].detach().cpu().reshape(-1).tolist()
            sample_count += len(alphas)
            check(len(alphas)==int(bundle['xi'].shape[0]),
                  'modal alpha/xi length mismatch for '+str(t['task_id']))
            actual.update((round(float(mach),6), round(float(a),6)) for a in alphas)
        expected={(round(float(m),6),round(float(a),6))
                  for m,a in zip(df['Mach'],df['alpha'])}
        check(actual==expected,
              'modal supervised coordinates diverge from TRAIN_N for task '+str(t['task_id'])+
              ': missing='+repr(sorted(expected-actual))+' extra='+repr(sorted(actual-expected)))
        check(sample_count==128*len(df),
              'modal supervised sample count != 128*TRAIN_N for task '+str(t['task_id'])+
              ': '+str(sample_count))
        del mdl,df,mod,targets;gc.collect()
        print('SMOKE_PASS task',t['task_id'],'N',t['N'],t['pinn_id'],
              'anchors',t['n_train'],'modal_samples',sample_count,flush=True)
    (dest/'SMOKE_PASS.txt').write_text('17/17 network config/dataset/modal loader checks PASSED\n')
    print('ALL_17_CPU_SMOKE_PASS; safe to submit GPU arrays')

def run_task(dest, taskid):
    import subprocess
    man,tasks=load_manifest(dest)
    check((dest/'SMOKE_PASS.txt').is_file(),'CPU smoke not completed')
    check(0<=taskid<17,'bad task id')
    t=tasks[taskid]
    run=dest/'runs'/f'N{t["N"]}'/t['pinn_id']
    check(not run.exists(),'refuse overwrite/relaunch task output '+str(run))
    # Original trainer refuses an existing output directory unless --overwrite.
    # Never precreate the run directory; trainer creates it once.
    path,base=envpaths(dest)
    env=dict(os.environ,PYTHONPATH=path,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='10',MKL_NUM_THREADS='10',OPENBLAS_NUM_THREADS='1')
    cmd=[sys.executable,'-B',t['trainer'],'--config',t['config'],'--output-dir',str(run),
         '--device','cuda','--prefit-steps','2000','--modal-steps','4000','--joint-steps','4000',
         '--spectral-lr','2e-4','--modal-lr','1e-4','--joint-spectral-lr','5e-5',
         '--joint-modal-lr','5e-5','--n-interior','1024','--n-boundary','96','--print-every','500']
    print('START_ABLATION_TASK',taskid,'N',t['N'],t['pinn_id'],'from scratch',flush=True)
    proc=subprocess.run(cmd,env=env,cwd=base/'code')
    check(proc.returncode==0,'GPU trainer failed, task '+str(taskid)+' exit '+str(proc.returncode))
    check((run/'final_checkpoint.pt').is_file(),'final checkpoint missing '+str(run))
    (run/'TASK_COMPLETE.json').write_text(json.dumps({'task':taskid,'N':t['N'],'pinn_id':t['pinn_id'],
             'final_checkpoint_sha256':sha(run/'final_checkpoint.pt'),'dataset_sha256':t['dataset_sha256'],
             'config_sha256':t['config_sha256']},indent=2)+'\n')
    print('TRAIN_TASK_COMPLETE',taskid,t['pinn_id'],flush=True)

def report(dest):
    man,tasks=load_manifest(dest)
    done=[];missing=[]
    for t in tasks:
        p=dest/'runs'/f'N{t["N"]}'/t['pinn_id']/'TASK_COMPLETE.json'
        if p.is_file():
            a=json.loads(p.read_text());q=p.parent/'final_checkpoint.pt'
            check(q.is_file() and sha(q)==a['final_checkpoint_sha256'],'checkpoint SHA mismatch '+str(q))
            done.append(a)
        else:missing.append(t['task_id'])
    print('COMPLETED_TASKS',len(done),'/17','MISSING',missing)
    if len(done)==17:
        (dest/'reports'/'ALL_17_TRAINED_SHA_VERIFIED.json').write_text(json.dumps(done,indent=2)+'\n')
        print('TRAIN_ABLATION_N120_N125_ALL_COMPLETE; NEXT: full REF2000 joint evaluation with fixed K3+5 router')
    else:
        print('TRAIN_NOT_COMPLETE: inspect sacct/logs before any retry. No jobs are resubmitted here.')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',required=True,choices=('plan','prepare','smoke','train-task','report'))
    parser.add_argument('--task-id',type=int,default=-1)
    parser.add_argument('--out',default='')
    args=parser.parse_args()
    if args.stage in ('plan','prepare'):
        construct(args)
    else:
        check(os.environ.get('WORK'), 'WORK not set')
        s4=Path(os.environ['WORK'])/'KH_SUP_REF2000_V1/experiments/stage4_expert_tuning'
        dest=Path(args.out) if args.out else s4/'experiments'/FOLDER
        if args.stage=='smoke':smoke(dest)
        elif args.stage=='train-task':run_task(dest,args.task_id)
        elif args.stage=='report':report(dest)

if __name__=='__main__':
    try:main()
    except Exception as err:
        print(type(err).__name__+': '+str(err),file=sys.stderr)
        sys.exit(2)
