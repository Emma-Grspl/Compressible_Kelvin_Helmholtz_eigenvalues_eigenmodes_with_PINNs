#!/usr/bin/env python3
"""N160 supersonic KH: +40 unique FULL (cr, ci, complete mode) classical anchors.

STAGES: prepare -> classical Slurm array -> finalize -> smoke -> pilot -> train -> status.
Original atlas and REF2000 remain immutable. CPU-only reference computation.
Training reuses historical spectral/modal/joint phases with a separate modal index.
Scientific limitation: automatic numerical and independent-seed checks are not a
substitute for a proven branch-continuity certification; failures block training.
"""
from __future__ import annotations
import argparse,csv,hashlib,importlib.util,json,math,os,shutil,subprocess,sys
from pathlib import Path
from collections import Counter

N_NEW={'PINN_07':16,'PINN_06':16,'PINN_01':8}
ROOT_STUDY='S4AB_N120_N125_N127_SEEDROBUST_V1_1_20261113'
PARENTS=tuple(N_NEW)
STEPS_PILOT=(3,3,3)
STEPS_TRAIN=(2000,4000,4000)
REF_SEPARATION=2e-6   # Physical coordinate max-norm separation in BOTH axes (not ID-based)
AN_SEPARATION=1e-5

def require(cond,msg):
    if not cond: raise RuntimeError('STOP: '+msg)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def rows(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write_csv(path,data,keys):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(data)
def _json_default(value):
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, complex):
        return {'real': value.real, 'imag': value.imag}
    raise TypeError('unsupported JSON value: ' + type(value).__name__)

def save_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,
                               default=_json_default)+'\n')
def load_json(path):return json.loads(Path(path).read_text())
def xy(r):return float(r['Mach']),float(r['alpha'])
def near(a,b,tol):return abs(a[0]-b[0])<=tol and abs(a[1]-b[1])<=tol
def mindist(pt,other):return min((math.hypot(pt[0]-p[0],pt[1]-p[1]) for p in other),default=float('inf'))
def get_hist():
    import kh_sup_n120_multisplit_train_v1 as hist
    return hist

def source(root):
    run=(root/'experiments/stage4_expert_tuning/experiments'/ROOT_STUDY/'experiments/N120_S1_R1')
    tp=run/'TASKS.json';require(tp.is_file(),'historical TASKS missing '+str(tp))
    tasks=load_json(tp)
    require(isinstance(tasks,list),'historical TASKS should be a list')
    chosen={}
    for p in PARENTS:
        arr=[r for r in tasks if r.get('pinn_id')==p and int(r.get('N',0))==120]
        require(len(arr)==1,'historical ambiguous '+p)
        t=arr[0]
        for key,hkey in [('dataset','dataset_sha256'),('config','config_sha256'),('trainer','trainer_sha256'),('mode_index','mode_index_sha256')]:
            require(Path(t[key]).is_file() and sha(t[key])==t[hkey],p+' historical sha '+key)
        chosen[p]=t
    all_old=[]
    for t in tasks:
        if int(t.get('N',-1))!=120: continue
        path=Path(t['dataset'])
        require(path.is_file(),'missing N120 dataset '+str(path))
        if t.get('dataset_sha256'):require(sha(path)==t['dataset_sha256'],'bad N120 dataset sha')
        all_old += [xy(r) for r in rows(path) if str(r.get('mach_split','')).lower()=='train' and
                   str(r.get('usable_as_training_anchor','')).lower() in ('true','1','yes')]
    return run,chosen,all_old

def halton(i,base):
    out=0.;step=1./base
    while i:
        i,r=divmod(i,base);out+=r*step;step/=base
    return out

def choose(parent,old,ref,global_old,n,config,start):
    bound=(float(config['mach_min']),float(config['mach_max']),float(config['alpha_min']),float(config['alpha_max']))
    ml,mh,al,ah=bound
    require(mh>ml and ah>al,'bad bounds '+parent)
    anchor=[xy(r) for r in old];reserve=[]
    def normalized_distance(point,existing):
        return min((math.hypot((point[0]-p[0])/(mh-ml),(point[1]-p[1])/(ah-al)) for p in existing),default=1.)
    # deterministic 2D quasi-random low discrepancy candidates. Excludes all REF2000
    # and N120 coordinates with a physical tolerance, not just target IDs.
    pool=[]
    for j in range(1,16001):
        u=0.025+0.95*halton(j+start,2)
        v=0.025+0.95*halton(j+start,3)
        p=(round(ml+u*(mh-ml),10),round(al+v*(ah-al),10))
        pool.append(p)
    import numpy as np
    from scipy.spatial import cKDTree, Delaunay
    points=np.asarray(pool,dtype=float)
    # Limit new seeds to the physical footprint supported by existing COMPLETE
    # anchors; avoid unconstrained extrapolation into potentially stable regions.
    anchors=np.asarray(anchor,dtype=float)
    scaled=lambda a: np.column_stack(((a[:,0]-ml)/(mh-ml),(a[:,1]-al)/(ah-al)))
    try:
        hull=Delaunay(scaled(anchors))
        interior=hull.find_simplex(scaled(points))>=0
    except Exception as exc:
        raise RuntimeError('STOP: N120 anchor hull not 2D for '+parent+': '+str(exc)) from exc
    good=interior & (cKDTree(ref).query(points,p=np.inf)[0] > REF_SEPARATION) & (cKDTree(global_old).query(points,p=np.inf)[0] > AN_SEPARATION)
    pool=[q for q,keep in zip(pool,good) if keep]
    require(len(pool)>n,'candidate pool insufficient '+parent)
    for i in range(n):
        # farthest-point placement against existing classical labels and already-selected anchors;
        # no REF2000 spectral/modal labels are ever accessed.
        point=max(pool,key=lambda p:(normalized_distance(p,anchor+reserve),p[0],p[1]))
        reserve.append(point);pool.remove(point)
    return reserve

def prepare(root,out,refpath,benchpath):
    require(not out.exists(),'output exists; refusing overwrite '+str(out))
    run,chosen,allold=source(root)
    require(len(set(allold))==120,'N120 unique coordinate count is not 120: '+str(len(set(allold))))
    refrows=rows(refpath);benchrows=rows(benchpath)
    require(len(refrows)==len(benchrows)==2000,'expected REF2000 corrected and benchmark of 2000 rows')
    ref=[xy(r) for r in refrows]+[xy(r) for r in benchrows]
    require(len(set(ref[:2000]))==2000 and len(set(ref[2000:]))==2000,'duplicate REF2000 points')
    tasks=[];selected=[];seed_data={}
    # Frozen historical sources are shipped with this N160 package and copied
    # into a per-campaign snapshot. Never mutate the original reference repo.
    source_bundle=Path(__file__).resolve().parent/'n160_source_bundle'
    bundled_classical=source_bundle/'src/classical/p1_riccati_physical_v1.py'
    bundled_modal=source_bundle/'scripts/evaluation/test_kappa_q_modulus_reconstruction.py'
    require(bundled_classical.is_file() and bundled_modal.is_file(),
            'packaged historical source bundle missing')
    require(sha(bundled_classical)==
            '655695d1fe44b2fd6094292cc587371674a7fc9029751d94943135d93fcad8cf',
            'classical historical source SHA mismatch')
    require(sha(bundled_modal)==
            '8f73f6377f6b7ae52316345f358f7446a0dd657ce540caad35295ee477af89ed',
            'modal historical source SHA mismatch')
    classical_src=out/'code/source_snapshot/src/classical/p1_riccati_physical_v1.py'
    modal_src=out/'code/source_snapshot/scripts/evaluation/test_kappa_q_modulus_reconstruction.py'
    for p in PARENTS:
        t=chosen[p];old=rows(t['dataset']);config=load_json(t['config'])
        selected_parent=choose(p,old,ref,allold,N_NEW[p],config,10000*int(p[-2:]))
        for i,point in enumerate(selected_parent):
            require(not any(near(point,q,REF_SEPARATION) for q in ref),'REF collision')
            require(not any(near(point,q,AN_SEPARATION) for q in allold+selected),'prior anchor collision')
            selected.append(point)
            tasks.append(dict(id=f'N160_{len(tasks):03d}',parent=p,Mach=f'{point[0]:.10f}',alpha=f'{point[1]:.10f}'))
        seed_data[p]=dict(old_dataset=t['dataset'],sha256=t['dataset_sha256'],config=t['config'],
                          config_sha256=t['config_sha256'],modal_index=t['mode_index'],
                          modal_index_sha256=t['mode_index_sha256'],trainer=t['trainer'],
                          trainer_sha256=t['trainer_sha256'],old_count=len(old))
    require(len(tasks)==40 and len(set(selected))==40,'exactly 40 new unique coords')
    out.mkdir(parents=True)
    for d in ('classical','logs','datasets','indexes','configs','code','pilot_runs','runs','results'):(out/d).mkdir()
    loader=Path(__file__).with_name('n160_modal_loader.py')
    require(loader.is_file(),'bundled N160 modal loader missing')
    shutil.copy2(loader,out/'code/n160_modal_loader.py')
    classical_src.parent.mkdir(parents=True,exist_ok=True)
    modal_src.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(bundled_classical,classical_src)
    shutil.copy2(bundled_modal,modal_src)
    require(sha(classical_src)==sha(bundled_classical) and
            sha(modal_src)==sha(bundled_modal),
            'staged classical/modal historical source hash mismatch')
    write_csv(out/'CANDIDATES_40.csv',tasks,['id','parent','Mach','alpha'])
    manifest=dict(protocol='KH_SUP_N160_FULL_ANCHOR_V1',reference_corrected=str(refpath.resolve()),
        reference_corrected_sha256=sha(refpath),reference_benchmark=str(benchpath.resolve()),
        reference_benchmark_sha256=sha(benchpath),root=str(root.resolve()),
        historical_run=str(run),original_training_uniques=120,new_uniques=40,
        chosen=seed_data,counts=N_NEW,coordinates_sha256=sha(out/'CANDIDATES_40.csv'),
        solver='SHA256-pinned historical Riccati and modal reconstruction snapshot (isolated N160 campaign)',
        classical_src=str(classical_src),classical_src_sha256=sha(classical_src),
        modal_src=str(modal_src),modal_src_sha256=sha(modal_src),
        policy='complete classic spectral cr,ci and pressure mode, disjoint from REF2000 and all N120',
        branch_warning='independent seed / strict numerical checks required; no branch automatically inferred from convergence')
    save_json(out/'PLAN_N160.json',manifest)
    print('PREPARE_PASS 40 NEW UNIQUE FULL_ANCHOR_COORDINATES REF2000_DISJOINT 120_OLD_DISJOINT')
    for p in PARENTS:print(p,'NEW',N_NEW[p],'ORIGINAL',seed_data[p]['old_count'])
    print('NEXT: submit classical CPU array; do not submit GPU before FINALIZE_PASS')

def source_check(out):
    m,_=check_plan(out)
    solver=load_classical(m)
    for name in ('solve_with_fallbacks','solve_once','SolverSettings','base'):
        require(hasattr(solver,name),'historic classical function missing '+name)
    for name in ('integrate_branch','reconstruct_mode'):
        require(hasattr(solver.base,name),'historic complex mode function missing '+name)
    print('CLASSICAL_SOURCE_CHECK_PASS FULL_MODE_RECONSTRUCTION_IMPORTABLE')

def check_plan(out):
    planpath=out/'PLAN_N160.json';require(planpath.is_file(),'run prepare first')
    m=load_json(planpath)
    for k,h in [('reference_corrected','reference_corrected_sha256'),('reference_benchmark','reference_benchmark_sha256')]:
        require(Path(m[k]).is_file() and sha(m[k])==m[h],'reference changed: '+k)
    require(sha(out/'CANDIDATES_40.csv')==m['coordinates_sha256'],'candidate coordinates changed')
    for k in ('classical_src','modal_src'):
        require(Path(m[k]).is_file() and sha(m[k])==m[k+'_sha256'],
                'historic solver source changed '+k)
    cand=rows(out/'CANDIDATES_40.csv');require(len(cand)==40,'wrong candidate count')
    for p,t in m['chosen'].items():
        for k,h in [('old_dataset','sha256'),('config','config_sha256'),('modal_index','modal_index_sha256'),('trainer','trainer_sha256')]:
            require(Path(t[k]).is_file() and sha(t[k])==t[h],'old source changed '+p+' '+k)
    return m,cand

def import_file(name,p):
    spec=importlib.util.spec_from_file_location(name,str(p));require(spec and spec.loader,'cannot import '+str(p))
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

def load_classical(m):
    # Import the exact SHA256-pinned historical solver and modal integrator.
    # Preserve original data root and original reference releases untouched.
    script=Path(m['classical_src'])
    modal=Path(m['modal_src'])
    require(script.is_file() and modal.is_file(),'staged historical sources missing')
    require(sha(script)==m['classical_src_sha256'] and sha(modal)==m['modal_src_sha256'],
            'staged historical source drift')
    snapshot_root=script.parents[2]
    require((snapshot_root/'scripts/evaluation/test_kappa_q_modulus_reconstruction.py').resolve()==modal.resolve(),
            'source snapshot layout mismatch')
    sys.path.insert(0,str(snapshot_root))
    solver=import_file('n160_classical_riccati',script)
    require(Path(solver.base.__file__).resolve()==modal.resolve(),
            'historical modal import resolved to unexpected file: '+str(solver.base.__file__))
    return solver

def numerical_mode(base,point,c):
    m,a=point
    d=dict(Mach=m,alpha=a,c=c,Ly=40.0,matching_y=1.0,
           output_dy=0.02,max_step=0.2,rtol=1e-10,atol=1e-12,method='DOP853')
    le=base.integrate_branch(side='left',**d)
    ri=base.integrate_branch(side='right',**d)
    frame,stats=base.reconstruct_mode(le,ri)
    need=['y','kappa','q','p_real','p_imag']
    require(all(name in frame.columns for name in need),'reconstructed mode schema mismatch')
    import numpy as np
    for name in need:require(np.isfinite(frame[name].to_numpy(dtype=float)).all(),'nonfinite mode '+name)
    y=frame['y'].to_numpy(dtype=float)
    require(len(y)>=128 and min(y)<-12 and max(y)>12,'incomplete modal grid')
    require(np.all(np.diff(y)>0),'nonmonotonic modal grid')
    return frame,stats

def compat_smoke(out):
    """CPU preflight BEFORE expensive references: reproduce historical modal labels exactly."""
    m,_=check_plan(out)
    hist=get_hist()
    import torch
    root=Path(m['root'])
    _,historical=hist.loadtasks(root)
    for parent in PARENTS:
        t,cfg,modal_source=historical[parent]
        hist.setup(t)
        mod=hist.get_module(t['trainer'],'n160_compat_trainer_'+parent)
        old_loader=hist.get_module(modal_source,'n160_compat_original_modal_'+parent)
        new_loader=import_file('n160_compat_new_modal_'+parent,out/'code/n160_modal_loader.py')
        frame=mod.load_dataset(cfg)
        model=mod.build_model(cfg).cpu().eval()
        prev=old_loader.load_all_modal_targets(cfg,frame,model,torch.device('cpu'))
        curr=new_loader.load_all_modal_targets(cfg,frame,model,torch.device('cpu'))
        require(set(prev)==set(curr),'modal Mach keys changed '+parent)
        for mach,pv in prev.items():
            cv=curr[mach]
            require(set(pv)==set(cv),'modal key schema changed '+parent)
            for name,old_value in pv.items():
                new_value=cv[name]
                if isinstance(old_value,torch.Tensor):
                    require(torch.equal(old_value,new_value),'modal value changed '+parent+' '+name)
                else:
                    require(old_value==new_value,'modal non-tensor value changed '+parent+' '+name)
        print('COMPAT_PASS',parent,'EXACT_ORIGINAL_SUPERVISION_LABELS',flush=True)
    save_json(out/'COMPAT_PASS.json',dict(plan_sha256=sha(out/'PLAN_N160.json'),
           new_loader_sha256=sha(out/'code/n160_modal_loader.py')))
    print('N160_HISTORICAL_MODAL_COMPAT_PASS')

def classical_one(out,idx):
    m,candidates=check_plan(out)
    q=out/'COMPAT_PASS.json'
    require(q.is_file() and load_json(q).get('plan_sha256')==sha(out/'PLAN_N160.json') and
        load_json(q).get('new_loader_sha256')==sha(out/'code/n160_modal_loader.py'),
        'historical modal compatibility smoke must pass BEFORE classical CPU')
    require(0<=idx<40,'bad array index')
    task=candidates[idx];name=task['id'];dst=out/'classical'/name
    if dst.exists():
        prior=dst/'RESULT.json'
        if prior.is_file():
            d=load_json(prior);f=Path(d.get('mode_npz',''))
            require(d.get('status')=='NUMERIC_AND_SEED_CONSISTENT' and f.is_file() and
                    sha(f)==d.get('mode_npz_sha256'), 'existing result invalid '+str(dst))
            print('CLASSICAL_ALREADY_COMPLETE_SHA_PASS',name,flush=True)
            return
        raise RuntimeError('STOP: failed/incomplete prior attempt at '+str(dst)+
             '; preserve ATTEMPTS.json for triage, do not overwrite')
    root=Path(m['root']);dst.mkdir()
    point=xy(task); parent=task['parent'];t=m['chosen'][parent]
    old=rows(t['old_dataset']);ml,mh,al,ah=(float(load_json(t['config'])[x]) for x in ('mach_min','mach_max','alpha_min','alpha_max'))
    ranked=sorted(old,key=lambda r:math.hypot((float(r['Mach'])-point[0])/(mh-ml),
                                                  (float(r['alpha'])-point[1])/(ah-al)))
    # Different initial full classical anchor eigenpairs. No benchmark labels are used.
    # V5: additional full classical anchor initializations only; accepted
    # root, physical thresholds, complex mode and branch-continuity tests stay untouched.
    seed_rows=list(ranked)
    for prior in sorted((out/'classical').glob('N160_*')):
        if prior==dst:continue
        result_path=prior/'RESULT.json'
        if not result_path.is_file():continue
        d=load_json(result_path)
        mode_path=prior/'mode_full.npz'
        if (d.get('parent')!=parent or
            d.get('status')!='NUMERIC_AND_SEED_CONSISTENT' or
            not mode_path.is_file() or sha(mode_path)!=d.get('mode_npz_sha256')):
            continue
        seed_rows.append(d)
    seed_rows.sort(key=lambda r:math.hypot((float(r['Mach'])-point[0])/(mh-ml),
                                          (float(r['alpha'])-point[1])/(ah-al)))
    seeds=[]
    projected_initializations=0
    for row in seed_rows:
        cr0,ci0=float(row['cr']),float(row['ci'])
        if not math.isfinite(cr0) or not math.isfinite(ci0) or ci0<=0:continue
        if cr0<0:projected_initializations+=1
        s=(max(0.,cr0),ci0)
        if s not in seeds:seeds.append(s)
    require(len(seeds)>=2,'need >=2 distinct complete historical seeds')
    print('N160_V5_INITIALIZATIONS',name,'total',len(seeds),
          'negative_cr_projected',projected_initializations,flush=True)
    solver=load_classical(m)
    attempts=[];accepted=[]
    config={'root_tolerance':1e-8,'max_nfev':115,'ci_floor':1e-12,'ci_upper':0.25,
        'cr_half_width':0.12,'ci_factor':200.,'method':'DOP853','fallbacks':[
           dict(name='strict_L30',extent=30.,matching_y=1.,max_step=0.25,rtol=1e-10,atol=1e-12),
           dict(name='strict_L40',extent=40.,matching_y=1.,max_step=0.20,rtol=1e-11,atol=1e-13)]}
    # The solver config must exist BEFORE it can be modified.
    config['max_nfev']=max(int(config['max_nfev']),220)
    for j,(cr,ci) in enumerate(seeds[:16]):
        try:
            res,att=solver.solve_with_fallbacks(Mach=point[0],alpha=point[1],seed_cr=cr,seed_ci=ci,config=config)
            attempts.append({'seed':j,'result':res,'attempts':att})
            if res is not None and res['accepted']:accepted.append((j,res))
            if len(accepted)>=2:break
        except Exception as exc:attempts.append({'seed':j,'exception':repr(exc)})
    status='BLOCKED'
    reason='fewer than 2 independent initializations converged to positive-growth roots'
    primary=None;frame=None;stats=None;continuation=[]
    if len(accepted)>=2:
        ref=accepted[0][1];other=accepted[1][1]
        delta=max(abs(ref['cr']-other['cr']),abs(ref['ci']-other['ci']))
        if delta<=2e-5:
            # independent strict-L40 solve (numerical convergence check), not only residual of one fit
            try:
                strict=solver.SolverSettings('strict_L40_2nd',40.,1.,0.15,3e-11,3e-13)
                secondary=solver.solve_once(Mach=point[0],alpha=point[1],seed_cr=ref['cr'],seed_ci=ref['ci'],
                                        settings=strict,config=config)
                if secondary['accepted'] and max(abs(ref['cr']-secondary['cr']),abs(ref['ci']-secondary['ci']))<=2e-5:
                    base=solver.base
                    frame,stats=numerical_mode(base,point,complex(secondary['cr'],secondary['ci']))
                    mismatch=math.hypot(stats['delta_kappa_at_match'],stats['delta_q_at_match'])
                    if mismatch<=1e-4:
                        # Branch evidence: TWO independent continuation paths from
                        # existing N120 full classical anchors, not just convergence
                        # to an arbitrary root at the candidate point.
                        continuation=[]
                        settings=solver.SolverSettings('N120_branch_path',30.,1.,0.25,1e-10,1e-12)
                        for entry in ranked[:5]:
                            m0,a0=xy(entry)
                            prev_cr,prev_ci=float(entry['cr']),float(entry['ci'])
                            success=True;history=[]
                            for fraction in (1/3,2/3,1.):
                                mstep=m0+(point[0]-m0)*fraction
                                astep=a0+(point[1]-a0)*fraction
                                try:
                                    step=solver.solve_once(Mach=mstep,alpha=astep,seed_cr=prev_cr,
                                        seed_ci=prev_ci,settings=settings,config=config)
                                    if not step['accepted']:
                                        success=False;history.append('NOT_ACCEPTED');break
                                    prev_cr,prev_ci=step['cr'],step['ci']
                                    history.append((round(mstep,9),round(astep,9),round(prev_cr,9),round(prev_ci,9)))
                                except Exception as exc:
                                    success=False;history.append('EXCEPTION '+repr(exc));break
                            close=success and max(abs(prev_cr-secondary['cr']),abs(prev_ci-secondary['ci']))<=2e-5
                            continuation.append({'starting_anchor':[m0,a0],'same_root':bool(close),
                                                 'path_succeeded':bool(success),'history':history})
                            if sum(e['same_root'] for e in continuation)>=2:break
                        if sum(e['same_root'] for e in continuation)>=2:
                            primary=secondary;status='NUMERIC_AND_SEED_CONSISTENT';reason=''
                        else:reason='two independent N120 branch continuations did not agree'
                    else:reason='modal left/right stitching mismatch >1e-4'
                else:reason='strict second solve differs or residual fails'
            except Exception as e:reason='strict modal/spectral check failed '+repr(e)
        else: reason=f'independent roots disagree: {delta:.3g}'
    if status=='NUMERIC_AND_SEED_CONSISTENT':
        import numpy as np
        arrs={
         'modal_nominal__y':frame['y'].to_numpy(dtype=float),
         'modal_nominal__p_real':frame['p_real'].to_numpy(dtype=float),
         'modal_nominal__p_imag':frame['p_imag'].to_numpy(dtype=float),
         'modal_nominal__kappa':frame['kappa'].to_numpy(dtype=float),
         'modal_nominal__q':frame['q'].to_numpy(dtype=float),
        }
        modpath=dst/'mode_full.npz';np.savez_compressed(modpath,**arrs)
        require(modpath.is_file(),'missing NPZ')
        result=dict(id=name,parent=parent,Mach=point[0],alpha=point[1],cr=primary['cr'],ci=primary['ci'],
                    omega_i=point[1]*primary['ci'],status=status,solver=primary,modal_stats=stats,
                    provenance='source solver, independent numerical seeds, two N120 branch continuation paths',
                    continuation=continuation,
                    mode_npz=str(modpath),mode_npz_sha256=sha(modpath))
        save_json(dst/'RESULT.json',result)
        print('CLASSICAL_FULL_TRIPLET_NUMERIC_PASS',name,'cr',primary['cr'],'ci',primary['ci'],'MODE_SHA',sha(modpath),flush=True)
    else:
        print('CLASSICAL_BLOCKED',name,reason,flush=True)
    save_json(dst/'ATTEMPTS.json',dict(task=task,status=status,reason=reason,accepted_seeds=[i for i,_ in accepted],
        attempts=attempts,continuation=continuation,
        solver_source=str(m['classical_src'])))
    # Do NOT represent unresolved results as accepted. A failed array task is deliberate.
    require(status=='NUMERIC_AND_SEED_CONSISTENT',name+' '+reason)

def finalize(out):
    import numpy as np
    m,candidates=check_plan(out)
    q=out/'COMPAT_PASS.json'
    require(q.is_file() and load_json(q).get('plan_sha256')==sha(out/'PLAN_N160.json'),
        'historical modal compatibility preflight was not completed')
    idx={};report=[]
    for r in candidates:
        p=out/'classical'/r['id'];fn=p/'RESULT.json';fp=p/'mode_full.npz'
        require(fn.is_file() and fp.is_file(),'missing full classical anchor '+r['id'])
        d=load_json(fn)
        require(d.get('status')=='NUMERIC_AND_SEED_CONSISTENT','uncertified numeric triplet '+r['id'])
        require(d['mode_npz_sha256']==sha(fp),'mode SHA mismatch '+r['id'])
        require(near(xy(d),xy(r),1e-10),'coordinate shifted '+r['id'])
        require(float(d['ci'])>0 and math.isfinite(float(d['cr'])),'bad spectrum '+r['id'])
        with np.load(fp,allow_pickle=False) as z:
            require(all(k in z for k in ('modal_nominal__y','modal_nominal__p_real','modal_nominal__p_imag',
                 'modal_nominal__kappa','modal_nominal__q')),'missing complete mode '+r['id'])
        report.append(d)
        idx[r['id']]=d
    require(len(report)==40,'expected all forty anchored triplets')
    # Extra strict coordinate veto against both reference catalogs, independent of initial selection.
    ref=[xy(z) for k in ('reference_corrected','reference_benchmark') for z in rows(m[k])]
    olds=[xy(z) for v in m['chosen'].values() for z in rows(v['old_dataset'])]
    new=[xy(r) for r in report]
    require(all(not any(near(p,q,REF_SEPARATION) for q in ref) for p in new),'REF2000 overlap detected')
    require(all(not any(near(p,q,AN_SEPARATION) for q in olds) for p in new),'existing anchor overlap detected')
    require(len(set(new))==40,'nonunique new coordinates')
    root=Path(m['root'])
    hist=get_hist()
    model_index={};tasks={};order=[]
    for parent in PARENTS:
        t=m['chosen'][parent];source_dataset=rows(t['old_dataset']);source_index=rows(t['modal_index'])
        extra=[x for x in report if x['parent']==parent]
        require(len(extra)==N_NEW[parent],'incorrect parent new count '+parent)
        all_index=list(source_index)
        for x in extra:
            src=out/'classical'/x['id']/'RESULT.json';npz=Path(x['mode_npz'])
            all_index.append(dict(Mach=f"{x['Mach']:.10f}",alpha=f"{x['alpha']:.10f}",
                   cr=f"{x['cr']:.17g}",ci=f"{x['ci']:.17g}",mode_npz=str(npz),
                   mode_npz_sha256=sha(npz),source_result=str(src),source_result_sha256=sha(src),
                   modal_status='NUMERIC_AND_SEED_CONSISTENT',global_master_split='train'))
        fields=list(source_index[0])
        for k in ('Mach','alpha','cr','ci','mode_npz','mode_npz_sha256','source_result','source_result_sha256',
                  'modal_status','global_master_split'):
            if k not in fields:fields.append(k)
        ip=out/'indexes'/(parent+'_MODAL_INDEX_N160.csv');write_csv(ip,all_index,fields)
        # Append exactly the same full classical anchors to spectral and modal supervision.
        ds=list(source_dataset);keys=list(ds[0]);
        for x in extra:
            entry={k:'' for k in keys}
            entry.update(Mach=f"{x['Mach']:.10f}",alpha=f"{x['alpha']:.10f}",cr=f"{x['cr']:.17g}",
                ci=f"{x['ci']:.17g}",mach_split='train',usable_as_training_anchor='True')
            if 'anchor_rank' in entry:entry['anchor_rank']=str(len(ds)+1)
            ds.append(entry)
        dp=out/'datasets'/(parent+'_N160.csv');write_csv(dp,ds,keys)
        cfg=load_json(t['config'])
        cfg['dataset_file']=str(dp.resolve());cfg['modal_reference_index']=str(ip.resolve())
        cfg['n_spectral_anchors']=len(ds);cfg['n_modal_anchors']=len(ds)
        cfg['use_spectral_supervision']=True;cfg['use_modal_supervision']=True
        cfg['split_policy']['train']=sorted({float(x['Mach']) for x in ds});cfg['split_policy']['validation']=[];cfg['split_policy']['test']=[]
        cfg['experiment']='KH_SUP_N160_FULL_ANCHOR_V1_'+parent
        cfg['seed']=20261128+int(parent[-2:])*101
        cfg['output_dir']=str((out/'runs'/parent).resolve())
        cp=out/'configs'/(parent+'.json');save_json(cp,cfg)
        require(len(ds)==len(source_dataset)+N_NEW[parent],'N160 counts wrong '+parent)
        # Import the historic trainer with exactly ONE import redirected: a compatible
        # loader of explicit-index full modal triplets. Never edit the original trainer.
        original=Path(t['trainer']).read_text()
        oldimp='from modal_base_abl_v1 import ('
        require(original.count(oldimp)==1,'unexpected historic modal loader import '+parent)
        copy=original.replace(oldimp,'from n160_modal_loader import (')
        fp=out/'code'/(parent+'_trainer.py');fp.write_text(copy)
        tasks[parent]=dict(parent=parent,dataset=str(dp),dataset_sha256=sha(dp),
                           config=str(cp),config_sha256=sha(cp),modal_index=str(ip),modal_index_sha256=sha(ip),
                           trainer=str(fp),trainer_sha256=sha(fp),old_trainer=str(t['trainer']),
                           old_trainer_sha256=t['trainer_sha256'],old_dataset=t['old_dataset'],
                           old_dataset_sha256=t['sha256'],new_anchors=N_NEW[parent],
                           n_anchors=len(ds))
        order.append(parent)
    frozen=out/'code/n160_modal_loader.py'
    require(frozen.is_file(),'missing bundled N160 modal loader '+str(frozen))
    for k,t in tasks.items(): t['new_modal_loader_sha256']=sha(frozen)
    man=dict(protocol='KH_SUP_N160_FULL_ANCHOR_V1',base=144,old_unique=120,new_unique=40,total_unique=160,
             task_order=order,tasks=tasks,plan_sha256=sha(out/'PLAN_N160.json'),
             source_classical_40=[dict(id=r['id'],sha256=sha(out/'classical'/r['id']/'RESULT.json'),
                                       modal_sha256=r['mode_npz_sha256']) for r in report],
             pilot_steps=STEPS_PILOT,full_steps=STEPS_TRAIN,
             warning='Automated checks ensure numerically matching roots and complete modes; independent branch continuation and holdout validation remain scientific obligations')
    save_json(out/'MANIFEST_N160_JOINT.json',man)
    print('FINALIZE_PASS',len(report),'CLASSICAL_COMPLETE_TRIPLETS',
          'OLD_UNIQUE_120','NEW_UNIQUE_40','TOTAL_160','REF2000_DISJOINT')
    print('NEXT smoke -> pilot -> train; all originals preserved')

def check_training(out):
    mp=out/'MANIFEST_N160_JOINT.json';require(mp.is_file(),'finalize first (all 40 complete anchors)')
    m=load_json(mp)
    require(sha(out/'PLAN_N160.json')==m['plan_sha256'],'modified plan')
    for t in m['tasks'].values():
        for key,hkey in [('dataset','dataset_sha256'),('config','config_sha256'),('modal_index','modal_index_sha256'),
                         ('trainer','trainer_sha256'),('old_trainer','old_trainer_sha256'),
                         ('old_dataset','old_dataset_sha256')]:
            require(Path(t[key]).is_file() and sha(t[key])==t[hkey],key+' SHA failed '+t['parent'])
        require(sha(out/'code/n160_modal_loader.py')==t['new_modal_loader_sha256'],'modal loader changed')
        cfg=load_json(t['config']);ds=rows(t['dataset'])
        require(cfg['use_spectral_supervision'] and cfg['use_modal_supervision'] and
            len(ds)==cfg['n_spectral_anchors']==cfg['n_modal_anchors']==t['n_anchors'],
            'FULL anchor supervision violated '+t['parent'])
    return m

def prepare_runtime(out,t):
    hist=get_hist()
    # Historical PYTHONPATH resolution comes from the source trainer, not our copy.
    fake={'trainer':t['old_trainer']};pkg=hist.setup(fake)
    path=str(out/'code');os.environ['PYTHONPATH']=path+os.pathsep+os.environ['PYTHONPATH']
    sys.path.insert(0,path)
    return pkg

def smoke(out):
    m=check_training(out)
    import torch
    for i,parent in enumerate(m['task_order']):
        t=m['tasks'][parent];prepare_runtime(out,t)
        hist=get_hist();old=hist.get_module(t['old_trainer'],'n160_old_'+parent)
        mod=hist.get_module(t['trainer'],'n160_new_'+parent)
        cfg=load_json(t['config']);oldcfg=load_json(out/'PLAN_N160.json')['chosen'][parent]
        old_cfg=load_json(oldcfg['config'])
        fr=mod.load_dataset(cfg);model=mod.build_model(cfg).cpu().eval()
        machs,_=mod.build_training_metadata(fr)
        spectra=mod.load_spectral_targets(fr,machs,model,torch.device('cpu'))
        modes=mod.load_all_modal_targets(cfg,fr,model,torch.device('cpu'))
        require(set(map(float,spectra))==set(map(float,modes)),'spectral/modal Mach mismatch '+parent)
        from collections import Counter
        counts=Counter()
        for mach,b in modes.items():
            for a in b['alpha'].reshape(-1).tolist():
                pt=(round(float(mach),6),round(float(a),6));counts[pt]+=1
        expect={(round(float(r['Mach']),6),round(float(r['alpha']),6)) for r in rows(t['dataset'])}
        require(set(counts)==expect and all(v==128 for v in counts.values()),'modal and spectral FULL anchor mismatch '+parent)
        # Regression equivalence: old loader and new N160 loader must agree on every
        # original 120-row supervision label for this parent.
        oldfr=old.load_dataset(old_cfg);oldmodel=old.build_model(old_cfg).cpu().eval()
        oldmod=old.load_all_modal_targets(old_cfg,oldfr,oldmodel,torch.device('cpu'))
        new_cfg=dict(old_cfg)
        newmod=mod.load_all_modal_targets(new_cfg,oldfr,oldmodel,torch.device('cpu'))
        for mach,b in oldmod.items():
            require(mach in newmod,'modal original Mach lost')
            for key in ('xi','alpha','mach','kappa','q','log_amp','log_amp_mask','kappa_scale','q_scale','log_amp_scale'):
                require(torch.equal(b[key],newmod[mach][key]),'modal original differs '+parent+' '+key)
        print('SMOKE_PASS',parent,'FULL_TRIPLETS',len(fr),'ORIGINAL_MODAL_EQUIVALENCE_EXACT',flush=True)
    save_json(out/'SMOKE_PASS.json',dict(manifest_sha256=sha(out/'MANIFEST_N160_JOINT.json')))
    print('N160_FULL_TRIPLET_CPU_SMOKE_PASS')

def run(out,parent,pilot):
    m=check_training(out)
    mark=out/'SMOKE_PASS.json'
    require(mark.is_file() and load_json(mark)['manifest_sha256']==sha(out/'MANIFEST_N160_JOINT.json'),
            'CPU smoke not passed')
    require(parent in m['tasks'],'unknown task')
    if not pilot:
        for p in m['task_order']:
            f=out/'pilot_runs'/p/'COMPLETE_N160_JOINT.json'
            require(f.is_file(),'all 3 pilots must pass first '+p)
            d=load_json(f);require(sha(d['checkpoint'])==d['checkpoint_sha256'],'pilot checkpoint corrupt '+p)
    require(os.environ.get('SLURM_JOB_ID'),'run inside Slurm')
    import torch
    require(torch.cuda.is_available(),'GPU required')
    t=m['tasks'][parent];dest=out/('pilot_runs' if pilot else 'runs')/parent
    require(not dest.exists(),'refuse overwrite '+str(dest))
    pkg=prepare_runtime(out,t)
    st=STEPS_PILOT if pilot else STEPS_TRAIN
    cmd=[sys.executable,'-B',t['trainer'],'--config',t['config'],'--output-dir',str(dest),
        '--device','cuda','--prefit-steps',str(st[0]),'--modal-steps',str(st[1]),
        '--joint-steps',str(st[2]),'--spectral-lr','2e-4','--modal-lr','1e-4',
        '--joint-spectral-lr','5e-5','--joint-modal-lr','5e-5',
        '--n-interior','1024','--n-boundary','96','--print-every','1' if pilot else '500']
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='10',MKL_NUM_THREADS='10',OPENBLAS_NUM_THREADS='1')
    z=subprocess.run(cmd,cwd=pkg,env=env)
    require(z.returncode==0,'trainer failed '+parent)
    best=dest/'best_joint_checkpoint.pt';last=dest/'final_checkpoint.pt'
    require(best.is_file() and last.is_file(),'missing joint checkpoint')
    ck=torch.load(best,map_location='cpu',weights_only=False)
    require(ck.get('stage')=='joint','selected checkpoint not joint')
    mod=get_hist().get_module(t['trainer'],'n160_checkpoint_'+parent)
    model=mod.build_model(load_json(t['config']));model.load_state_dict(ck['model_state_dict'],strict=True)
    save_json(dest/'COMPLETE_N160_JOINT.json',dict(parent=parent,steps=st,checkpoint=str(best),
              checkpoint_sha256=sha(best),last_sha256=sha(last),n_anchors=t['n_anchors']))
    print('N160_JOINT_TRAIN_PASS',parent,'ANCHORED',t['n_anchors'],'SHA_PASS',flush=True)

def status(out):
    m,candidates=check_plan(out)
    print('N160_PLAN',out,'CANDIDATES',len(candidates))
    st=Counter()
    for r in candidates:
        dest=out/'classical'/r['id'];f=dest/'RESULT.json'
        flag='NUMERIC_COMPLETE' if f.is_file() else 'BLOCKED' if (dest/'ATTEMPTS.json').is_file() else 'NOT_STARTED'
        st[flag]+=1
    print('CLASSICAL',dict(st))
    man=out/'MANIFEST_N160_JOINT.json'
    if not man.exists():print('TRAINING_NOT_PREPARED: finalize requires 40 full anchors');return
    q=check_training(out)
    sm=out/'SMOKE_PASS.json';print('SMOKE','PASS' if sm.is_file() else 'MISSING')
    for part in ('pilot_runs','runs'):
        counts=Counter()
        for p in q['task_order']:
            file=out/part/p/'COMPLETE_N160_JOINT.json'
            if file.is_file():
                z=load_json(file);s='COMPLETE_SHA_PASS' if Path(z['checkpoint']).is_file() and sha(z['checkpoint'])==z['checkpoint_sha256'] else 'BAD_SHA'
            elif file.parent.exists():s='INCOMPLETE'
            else:s='NOT_STARTED'
            counts[s]+=1;print(part,p,s)
        print('SUMMARY',part,dict(counts))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['prepare','source-check','compat-smoke','classical','finalize','smoke','pilot','train','status'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--benchmark',type=Path)
    p.add_argument('--task-index',type=int)
    p.add_argument('--parent')
    a=p.parse_args();out=a.out.expanduser().resolve()
    if a.stage=='prepare':
        require(a.root is not None and a.reference is not None and a.benchmark is not None,
                'prepare needs root/reference/benchmark')
        prepare(a.root.resolve(),out,a.reference.resolve(),a.benchmark.resolve())
    elif a.stage=='source-check':source_check(out)
    elif a.stage=='compat-smoke':compat_smoke(out)
    elif a.stage=='classical':
        require(a.task_index is not None,'--task-index required');classical_one(out,a.task_index)
    elif a.stage=='finalize':finalize(out)
    elif a.stage=='smoke':smoke(out)
    elif a.stage in ('pilot','train'):
        require(a.parent,'--parent required');run(out,a.parent,a.stage=='pilot')
    else:status(out)
if __name__=='__main__':
    try:main()
    except Exception as e:
        print(type(e).__name__+': '+str(e),file=sys.stderr,flush=True);sys.exit(2)
