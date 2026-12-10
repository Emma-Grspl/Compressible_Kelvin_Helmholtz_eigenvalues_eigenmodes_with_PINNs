#!/usr/bin/env python3
"""N120 controlled, geometrically selected splits for PINN_01,04,06,07,10.

Never edits original N120. Reads archived SHA-pinned TASKS.json, datasets, modal indexes.
Produces five controls + ten children (15 GPU trainings). PINN_02 H2 is separate.
Stages: prepare, smoke, pilot, train, status.
Only historical training coordinates are used for determining split geometry.
"""
from __future__ import annotations
import argparse,csv,hashlib,importlib.util,json,os,subprocess,sys
from collections import Counter
from pathlib import Path

STUDY='S4AB_N120_N125_N127_SEEDROBUST_V1_1_20261113'
PARENTS=('PINN_01','PINN_04','PINN_06','PINN_07','PINN_10')
# Axes chosen a priori for chart-local numerical representation, not REF2000 scores.
AXES={'PINN_01':'alpha','PINN_04':'alpha','PINN_06':'Mach','PINN_07':'Mach','PINN_10':'Mach'}
TRAINER_HASHES={
  'base':'0974887c6033738db4494225fd0aa841536c08ce75ec4c214a13f5a079bcff45',
  'c00':'cb543818234a23aceba4b8939d8a656618cd661aac7fa70f0492b1c89ba9ce25',
  'c01':'019e9ba85aaaf7b2201f43e9e7481b6fdf56a8368e41b611b8970a8ffad925b7'
}
FULL=(2000,4000,4000); PILOT=(3,3,3)

def fail(c,msg):
    if not c: raise RuntimeError('STOP: '+msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def readcsv(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def writecsv(p,rows,fields):
    with Path(p).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def coord(r): return (round(float(r['Mach']),9),round(float(r['alpha']),9))
def truth(s): return str(s).lower() in ('true','1','1.0','yes')
def loadtasks(root):
    s4=root/'experiments/stage4_expert_tuning'
    run=s4/'experiments'/STUDY/'experiments/N120_S1_R1'
    fail((run/'TASKS.json').is_file(),'historical N120 TASKS.json missing '+str(run))
    tasks=json.loads((run/'TASKS.json').read_text())
    manifest=json.loads((run/'MANIFEST_SEEDROBUST_V1_1.json').read_text())
    chosen={}
    for parent in PARENTS:
        t=[x for x in tasks if x.get('pinn_id')==parent and int(x.get('N',0))==120]
        fail(len(t)==1,'historical task ambiguous '+parent)
        t=t[0]
        for field,hfield in (('config','config_sha256'),('dataset','dataset_sha256'),('trainer','trainer_sha256'),('mode_index','mode_index_sha256')):
            p=Path(t[field]);fail(p.is_file() and sha(p)==t[hfield],'historical SHA fail '+parent+':'+field)
        family=t['family'];fail(family in TRAINER_HASHES and sha(t['trainer'])==TRAINER_HASHES[family],
                             'unknown historical trainer '+parent)
        mode=Path(manifest['trainers'][family]['modal'])
        fail(mode.is_file() and sha(mode)==t['modal_loader_sha256'],'modal loader SHA fail '+parent)
        cfg=json.loads(Path(t['config']).read_text())
        fail(Path(cfg['dataset_file']).resolve()==Path(t['dataset']).resolve(), 'dataset path differs '+parent)
        fail(Path(cfg['modal_reference_index']).resolve()==Path(t['mode_index']).resolve(), 'modal index path differs '+parent)
        chosen[parent]=(t,cfg,str(mode))
    return run,chosen

def verify_refs(rows,t,parent):
    index={}
    for r in readcsv(t['mode_index']): index.setdefault(coord(r),[]).append(r)
    statuses=Counter(); partitions=Counter()
    for r in rows:
        entries=index.get(coord(r),[])
        fail(len(entries)==1,'modal coordinate missing/duplicate '+parent+str(coord(r)))
        a=entries[0]
        for key in ('cr','ci'):
            fail(abs(float(a[key])-float(r[key]))<1e-8,'modal/spectral eigenvalue mismatch '+parent+str(coord(r)))
        for pf,hf in (('mode_npz','mode_npz_sha256'),('source_result','source_result_sha256')):
            q=Path(a.get(pf,''));h=a.get(hf,'')
            fail(bool(h) and bool(a.get(pf)) and q.is_file() and sha(q)==h,
                 'missing/changed modal provenance '+parent+str(coord(r))+':'+pf)
        statuses[a.get('modal_status','').strip() or '(empty)']+=1
        partitions[a.get('global_master_split','').strip() or '(empty)']+=1
    return dict(statuses),dict(partitions)

def choose_split(rows,axis,min_child=8):
    # Consider a priori geometries defined entirely by training coordinates.
    xs=sorted(set(float(r[axis]) for r in rows))
    candidates=[]
    for i,right_min in enumerate(xs):
        for left_max in xs[i:]:
            a=[r for r in rows if float(r[axis])<=left_max+1e-12]
            b=[r for r in rows if float(r[axis])>=right_min-1e-12]
            na,nb=len(a),len(b); shared=len(a)+len(b)-len(rows)
            if shared<1 or na<min_child or nb<min_child or na==len(rows) or nb==len(rows):continue
            if any(len({float(r['Mach']) for r in v})<2 for v in (a,b)): continue
            coverage={coord(r) for r in a}|{coord(r) for r in b}
            fail(coverage=={coord(r) for r in rows},'split coverage bug')
            width=(left_max-right_min)/max(xs[-1]-xs[0],1e-12)
            mid=(left_max+right_min)/2
            # Balanced children, modest overlap and non-negligible representation on each side.
            score=(abs(na-nb)*2 + shared + 8*width, abs(mid-(xs[0]+xs[-1])/2), shared)
            candidates.append((score,left_max,right_min,a,b,shared,width))
    fail(candidates,'no feasible two-child split at >= '+str(min_child)+' anchors along '+axis)
    _,left_max,right_min,a,b,shared,width=min(candidates,key=lambda x:x[0])
    return {'axis':axis,'left_max':left_max,'right_min':right_min,'cut':(left_max+right_min)/2,
            'shared':shared,'overlap_width_fraction':width,'n_A':len(a),'n_B':len(b)},a,b

def prepare(root,out,seed,min_child):
    fail(not out.exists(),'output path already exists: '+str(out))
    run,chosen=loadtasks(root)
    provisional={};source_sets={};task_names=[];anchor_union=set();profiles=[]
    for parent in PARENTS:
        t,cfg,modal=chosen[parent]
        src=readcsv(t['dataset'])
        fail(src and len(src)==int(cfg['n_spectral_anchors'])==int(cfg['n_modal_anchors']),
             'anchor counts differ '+parent)
        fail(len({coord(r) for r in src})==len(src),'duplicates '+parent)
        fail(all(r['mach_split']=='train' and truth(r['usable_as_training_anchor']) for r in src),
             'non-training anchors in parent '+parent)
        st,part=verify_refs(src,t,parent)
        geom,a,b=choose_split(src,AXES[parent],min_child)
        name=parent
        for sub,subset in (('CONTROL',src),('A',a),('B',b)):
            key=f'{name}_{sub}'; task_names.append(key)
            provisional[key]=(parent,t,cfg,subset,geom,modal,st,part,sub)
        source_sets[parent]={coord(r) for r in src};anchor_union|=source_sets[parent]
        profiles.append({'parent':parent,'n_parent':len(src),**geom,'modal_statuses':st,'modal_index_splits':part})
    out.mkdir(parents=True)
    for folder in ('configs','datasets','pilot_runs','runs','logs','results'):(out/folder).mkdir()
    jobs={}
    for key,(parent,t,orig,subset,geom,modal,st,part,sub) in provisional.items():
        c=json.loads(json.dumps(orig))
        c.update(seed=seed,experiment='N120_MULTISPLIT_V1_'+key,
                 dataset_file=str((out/'datasets'/f'{key}.csv').resolve()),
                 output_dir=str((out/'runs'/key).resolve()),
                 n_spectral_anchors=len(subset),n_modal_anchors=len(subset))
        c['split_policy']['train']=sorted({float(r['Mach']) for r in subset})
        c['split_policy']['validation']=[];c['split_policy']['test']=[]
        if sub=='A': c['mach_max' if geom['axis']=='Mach' else 'alpha_max']=geom['left_max']
        if sub=='B': c['mach_min' if geom['axis']=='Mach' else 'alpha_min']=geom['right_min']
        pp=out/'datasets'/f'{key}.csv';cp=out/'configs'/f'{key}.json'
        writecsv(pp,subset,list(subset[0]));cp.write_text(json.dumps(c,indent=2,sort_keys=True)+'\n')
        jobs[key]={'parent':parent,'kind':sub,'dataset':str(pp),'dataset_sha256':sha(pp),
                   'config':str(cp),'config_sha256':sha(cp),'n_anchors':len(subset),
                   'trainer':t['trainer'],'trainer_sha256':t['trainer_sha256'],
                   'modal_loader':modal,'modal_loader_sha256':sha(modal),
                   'modal_reference_index':t['mode_index'],'mode_index_sha256':t['mode_index_sha256'],
                   'parent_dataset':t['dataset'],'parent_dataset_sha256':t['dataset_sha256']}
    man={'protocol':'KH_SUP_N120_MULTISPLIT_V1','historical_run':str(run),
         'anchor_budget':'N120 unchanged; all training rows taken from corresponding historic parent datasets',
         'target_experts':list(PARENTS),'unchanged_experts':12,
         'excluded':'PINN_02 has existing H2 split; no double counting of its training data',
         'predefined_axes':AXES,'selection_rule':'training-anchor balanced overlapping geometry only; no REF2000 error oracle',
         'seed':seed,'min_child_anchors':min_child,'train_steps':FULL,'pilot_steps':PILOT,
         'tasks_order':task_names,'tasks':jobs,'profiles':profiles,
         'uniques_target_parents':len(anchor_union),
         'warning':'Control vs children train at different cost; REF2000 used only for subsequent DEVELOPMENT evaluation.'}
    (out/'MANIFEST_MULTISPLIT_V1.json').write_text(json.dumps(man,indent=2,sort_keys=True)+'\n')
    print('PREPARE_PASS',out,'TASKS',len(task_names),'TARGET_PARENT_UNIQUE_COORDS',len(anchor_union))
    for p in profiles:print('SPLIT',p['parent'],p['axis'],f"A={p['n_A']}",f"B={p['n_B']}",
                            f"shared={p['shared']}",f"right_min={p['right_min']:.8g}",
                            f"left_max={p['left_max']:.8g}",f"cut={p['cut']:.8g}")
    print('NEXT smoke; no GPU jobs until it passes')

def check(out):
    mf=out/'MANIFEST_MULTISPLIT_V1.json';fail(mf.is_file(),'prepare first: '+str(mf))
    man=json.loads(mf.read_text())
    for name,t in man['tasks'].items():
        for pfield,hfield in [('dataset','dataset_sha256'),('config','config_sha256'),
                             ('trainer','trainer_sha256'),('modal_loader','modal_loader_sha256'),
                             ('modal_reference_index','mode_index_sha256'),('parent_dataset','parent_dataset_sha256')]:
            p=Path(t[pfield]);fail(p.is_file() and sha(p)==t[hfield],'artifact hash mismatch '+name+':'+pfield)
    return man

def setup(t):
    trainer=Path(t['trainer']);source_pkg=None
    for a in trainer.parents:
        cand=a/'S4_AB_ANCHOR_DENSITY_V1/payload/code'
        if a.name=='experiments' and cand.is_dir():source_pkg=cand;break
    fail(source_pkg is not None,'historical trainer source package not found')
    pieces=[str(trainer.parent),str(source_pkg)]
    sys.path[:0]=pieces
    os.environ['PYTHONPATH']=os.pathsep.join(pieces+([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else []))
    return source_pkg

def get_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    fail(spec and spec.loader,'trainer import failed '+str(path))
    obj=importlib.util.module_from_spec(spec);sys.modules[name]=obj;spec.loader.exec_module(obj)
    return obj

def smoke(out):
    man=check(out)
    import torch
    checks={}
    for i,name in enumerate(man['tasks_order']):
        t=man['tasks'][name];setup(t)
        mod=get_module(t['trainer'],f'historical_multisplit_{i}')
        cfg=json.loads(Path(t['config']).read_text())
        frame=mod.load_dataset(cfg)
        fail(len(frame)==t['n_anchors'] and bool(frame['usable_as_training_anchor'].all()),'frame mismatch '+name)
        model=mod.build_model(cfg).cpu().eval()
        machs,_=mod.build_training_metadata(frame)
        spectra=mod.load_spectral_targets(frame,machs,model,torch.device('cpu'))
        modes=mod.load_all_modal_targets(cfg,frame,model,torch.device('cpu'))
        fail(set(map(float,spectra))==set(map(float,modes)),'spectral modal Mach mismatch '+name)
        actual=set(); count=0
        for m,b in modes.items():
            arr=b['alpha'].detach().cpu().reshape(-1).tolist()
            fail(len(arr)==int(b['xi'].shape[0]),'modal alpha spatial count mismatch')
            actual.update((round(float(m),6),round(float(a),6)) for a in arr)
            count+=len(arr)
        expected={(round(float(m),6),round(float(a),6)) for m,a in zip(frame['Mach'],frame['alpha'])}
        fail(actual==expected,'MODAL/SPECTRAL SUPERVISION LEAKAGE '+name+' missing='+str(expected-actual)+' extra='+str(actual-expected))
        fail(count==128*len(frame),'unexpected modal samples '+name)
        checks[name]={'anchors':len(frame),'modal_samples':count}
        print('SMOKE_PASS',name,len(frame),count,flush=True)
    info={'status':'PASS','manifest_sha256':sha(out/'MANIFEST_MULTISPLIT_V1.json'),'checks':checks}
    (out/'SMOKE_MULTISPLIT_PASS.json').write_text(json.dumps(info,indent=2)+'\n')
    print('MULTISPLIT_SMOKE_PASS')

def run(out,name,pilot):
    man=check(out)
    mark=out/'SMOKE_MULTISPLIT_PASS.json'
    fail(mark.is_file() and json.loads(mark.read_text()).get('manifest_sha256')==sha(out/'MANIFEST_MULTISPLIT_V1.json'),
         'smoke required before training')
    fail(name in man['tasks'],'unknown task '+name)
    t=man['tasks'][name];pkg=setup(t)
    import torch
    fail(torch.cuda.is_available(),'CUDA required: use Slurm V100')
    dest=out/('pilot_runs' if pilot else 'runs')/name
    fail(not dest.exists(),'output already exists, refusing overwrite '+str(dest))
    steps=PILOT if pilot else FULL
    cmd=[sys.executable,'-B',t['trainer'],'--config',t['config'],'--output-dir',str(dest),
         '--device','cuda','--prefit-steps',str(steps[0]),'--modal-steps',str(steps[1]),
         '--joint-steps',str(steps[2]),'--spectral-lr','2e-4','--modal-lr','1e-4',
         '--joint-spectral-lr','5e-5','--joint-modal-lr','5e-5',
         '--n-interior','1024','--n-boundary','96','--print-every','1' if pilot else '500']
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='10',MKL_NUM_THREADS='10',OPENBLAS_NUM_THREADS='1')
    print('RUN',name,'PILOT' if pilot else 'FULL',flush=True)
    print('COMMAND',' '.join(cmd),flush=True)
    result=subprocess.run(cmd,cwd=pkg,env=env)
    fail(result.returncode==0,'trainer failed '+name+' exit '+str(result.returncode))
    best=dest/'best_joint_checkpoint.pt';last=dest/'final_checkpoint.pt'
    fail(best.is_file() and last.is_file(),'missing checkpoint '+name)
    done={'task':name,'mode':'pilot' if pilot else 'full','selected_checkpoint':str(best),
          'best_sha256':sha(best),'last_sha256':sha(last),'steps':steps}
    (dest/'COMPLETE_MULTISPLIT.json').write_text(json.dumps(done,indent=2)+'\n')
    print('TRAIN_PASS',name,'PILOT' if pilot else 'FULL',flush=True)

def status(out):
    man=check(out); print('EXPERIMENT',out)
    print('CPU_SMOKE','PASS' if (out/'SMOKE_MULTISPLIT_PASS.json').is_file() else 'MISSING')
    for kind in ('pilot_runs','runs'):
        counts=Counter()
        for name in man['tasks_order']:
            dest=out/kind/name;mark=dest/'COMPLETE_MULTISPLIT.json'
            if mark.is_file():
                d=json.loads(mark.read_text());b=Path(d['selected_checkpoint'])
                state='COMPLETE_SHA_PASS' if b.is_file() and sha(b)==d['best_sha256'] else 'BAD_SHA'
            elif dest.exists():state='INCOMPLETE'
            else:state='NOT_STARTED'
            counts[state]+=1;print(kind,name,state)
        print('SUMMARY',kind,dict(counts))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('prepare','smoke','pilot','train','status'),required=True)
    p.add_argument('--root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=20261127)
    p.add_argument('--min-child',type=int,default=8)
    p.add_argument('--task')
    a=p.parse_args();out=a.out.expanduser().resolve()
    if a.stage=='prepare':
        fail(a.root is not None,'--root required');prepare(a.root.expanduser().resolve(),out,a.seed,a.min_child)
    elif a.stage=='smoke':smoke(out)
    elif a.stage in ('pilot','train'):
        fail(a.task is not None,'--task required');run(out,a.task,a.stage=='pilot')
    else:status(out)
if __name__=='__main__':
    try:main()
    except Exception as e:
        print(type(e).__name__+': '+str(e),file=sys.stderr);sys.exit(2)
