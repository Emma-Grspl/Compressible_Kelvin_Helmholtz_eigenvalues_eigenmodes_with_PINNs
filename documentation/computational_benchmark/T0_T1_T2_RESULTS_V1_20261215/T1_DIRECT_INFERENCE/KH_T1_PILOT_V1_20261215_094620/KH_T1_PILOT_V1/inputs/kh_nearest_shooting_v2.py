#!/usr/bin/env python3
"""Nearest-anchor shooting sidecar. Canonical archived drivers remain read-only."""
from __future__ import annotations
import argparse, ast, csv, hashlib, importlib, inspect, json, math, os, statistics, subprocess, sys, types
from pathlib import Path
from collections import Counter, defaultdict

NAMES=('REFERENCE','SEED_2345','SEED_3456')
COUNTS=dict(zip(NAMES,[(1880,1991,1879),(1841,1991,1837),(1890,1991,1886)]))
RANDOM={'RANDOM_11939':1082,'RANDOM_24471':1013,'RANDOM_39077':1000}
SOURCE_DIGESTS={
 'shooting_roots.py':'49e32867eaf0df0b85169afea96c3d9546e71b716f99450d7a27da6036d55f3d',
 'score_roots_fix1.py':'ea1d4a570fa9625cd4a6be830747ea995b74bbd3430da5863d02a50c95935dc4',
 'shooting_modal_fix1.py':'13f8971148757f9c2953e3daf26d14dfa7ff917e0e6632c450feee08f6345752',
 'time_direct_pinn.py':'e0fb4f1024752c094716bf49940aace6a39bd32fb85b0f4215beb3901604b743',
}

def req(ok,msg):
    if not ok: raise RuntimeError('STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()
def load(p): return json.loads(Path(p).read_text())
def pin(p):
    p=Path(p).resolve(); return dict(path=str(p),sha256=sha(p))
def verify(x):
    p=Path(x['path']); req(sha(p)==x['sha256'],f'SHA drift: {p}'); return p
def save(p,x):
    p=Path(p)
    with p.open('x') as f: json.dump(x,f,indent=2,allow_nan=False); f.write('\n')
def read(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def table(p,rows):
    req(bool(rows),f'Empty table: {p}')
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
def readjl(p):
    with Path(p).open() as f: return [json.loads(l) for l in f if l.strip()]
def writejl(p,rows):
    with Path(p).open('x') as f:
        for r in rows: f.write(json.dumps(r,allow_nan=False)+'\n')
def key(r): return r['configuration'],str(r['target_id'])
def pt(r): return float(r['Mach']),float(r['alpha'])
def truth(x):
    req(str(x).lower() in ('true','false','1','0'),f'Invalid boolean {x}')
    return str(x).lower() in ('true','1')
def unique(rows,k):
    m={k(r):r for r in rows}; req(len(m)==len(rows),'Duplicate key'); return m
def project(cr,ci,cfg):
    return (min(max(cr,0.),math.nextafter(1.2,0.)),min(max(ci,math.nextafter(cfg['ci_floor'],math.inf)),cfg['ci_upper']))
def root_counts(rows): return dict(Counter(r['configuration'] for r in rows if r['root_converged']))
def setup():
    global A,O,R,P,PIPE,OLDROOT,OLDMOD,RUN,REF,SELF,sr,sm,dt
    A=Path(os.environ['WORK'])/'KH_ARTICLE_SUPERSONIC'
    O=A/'07_SHOOTING_BENCHMARK'; R=A/'09_ARTICLE_ASSETS/NEAREST_ANCHOR_RELEASE_V1'
    P=A/'08_RUNTIME/WORK/KH_SUP_REF2000_V1'; PIPE=O/'PIPELINE'
    RUN=O/'NEAREST_ANCHOR_V1'; SELF=Path(__file__).resolve()
    OLDROOT=O/'ROOT_RESULTS_V1/full'; OLDMOD=O/'MODAL_RESULTS_FIX1_V1/full'
    REF=A/'03_REFERENCES/REF2000_CLASSICAL_2000.csv'
    os.environ.update(KH_ARTICLE=str(A),KH_SHOOT=str(O),KH_NEAREST=str(R),KH_PROJECT=str(P),
        KH_OLD_BENCH=str(P/'experiments/stage4_expert_tuning/experiments/S4AB_FINAL_4METHODS_REF2000_V1_1_20261116'),
        KH_ROBUST=str(A/'08_RUNTIME/WORK/KH_SUP_ATLAS17_ROBUSTNESS_V1_20261207'))
    for name,d in SOURCE_DIGESTS.items():
        p=PIPE/name
        req(hashlib.sha256(p.read_text().strip().encode()).hexdigest()==d,f'Canonical driver differs from supplied Mac source: {p}')
    sys.path.insert(0,str(PIPE))
    sr=importlib.import_module('shooting_roots'); sm=importlib.import_module('shooting_modal_fix1'); dt=importlib.import_module('time_direct_pinn')
    for mod in (sr,sm,dt): req(Path(mod.__file__).resolve()==(PIPE/(mod.__name__+'.py')).resolve(),'Unexpected module import')
    sm.runtime=frozen_modal_runtime

# The historical modal plan already pins the classical science modules and
# their full configuration. Do not initialize the obsolete neural N130 study.
def frozen_modal_runtime():
    original_plan=load(O/'MANIFESTS/MODAL_PLAN_V1.json')
    identity=original_plan['runtime']
    for key in ('script','spectral_source','spectral_report','reference'):
        verify(original_plan[key])
    paths={k:verify(identity[k]) for k in ('sr','s8','v2','audit','modal')}
    req(identity['sr']['sha256']=='66143ba47ce65e0b58bdd4bfa775360da2953eac575b804e9883653cb98abeac','Historical modal driver digest')
    req(identity['s8']['sha256']=='9307c878db0c3b228f8f173036d6fc127be0787cd8a651b5a38505ac57b2344d','Historical S8 digest')
    req(identity['v2']['sha256']=='d725aeaae8d5576d7ca2a8619e2257e41bc542d923b9e90509712eeeda9f55e9','Historical classical certifier digest')
    rootplan=load(O/'MANIFESTS/ROOT_PLAN_V1.json')
    package=Path(rootplan['package'])
    req(package.is_dir(),f'Missing classical source package {package}')
    # The historical science sources use the original classical package.
    # Insert the same package and pinned source directories, not a trainer.
    for path in reversed([package, paths['modal'].parent, paths['audit'].parent, paths['v2'].parent]):
        path=str(path)
        if path not in sys.path: sys.path.insert(0,path)
    v2=sm.module(paths['v2'],'kh_na_frozen_classical_v2')
    modal=sm.module(paths['modal'],'kh_na_frozen_classical_modal')
    audit=sm.module(paths['audit'],'kh_na_frozen_classical_audit')
    for name,obj in [('v2',v2),('modal',modal),('audit',audit)]:
        req(Path(obj.__file__).resolve()==paths[name].resolve(),f'Modal module path drift {name}')
        req(sha(obj.__file__)==identity[name]['sha256'],f'Modal module bytes drift {name}')
    req(callable(v2.classical_mode) and callable(modal.reconstruct_mode) and callable(audit.modal_errors),'Missing classical API')
    config=identity['audit_config']; prod=identity['production_config']
    settings=[x for x in config['modal_settings'] if x['id'] in ('modal_nominal','modal_strict')]
    req(settings==identity['modal_settings'] and {x['id'] for x in settings}=={'modal_nominal','modal_strict'},'Modal settings drift')
    req(identity['ngrid']==241,'S8 grid drift')
    print('FROZEN_MODAL_RUNTIME_PASS_NO_N130',flush=True)
    return v2,(config,audit,modal,prod),identity

# Exactly the same model and mapping files used by the successful Mac F04
# and geometric replay. The archived direct campaign contains all three.
NEURAL_FILES={
    'global':('src/models/kh_supersonic_global_kappa_q_logamp.py','3ebb0362c92853c0d7bafcb3bab7a7b2c00c4a471d45765a0d289e1f675556f7'),
    'direct':('kh_direct_model_v1.py','f98d134c0f81494ddd7ecef06f13cc2047221dbe9157183d60373943f9ad0049'),
    'mapping':('src/physics/kh_supersonic_riccati_residual.py','0f4c059143191083f13b7cadf4279c609ed8d0a3ddd4d032f7eaf4a2bd8ed2e5'),
}

def neural_sources():
    base=A/'08_RUNTIME/WORK/KH_SUP_SUB2SUP_DIRECT_H2A_V1_20261201/source'
    result={}
    for name,(rel,digest) in NEURAL_FILES.items():
        candidates=(base/rel,A/'02_PIPELINES/SHARED_DEPENDENCIES/objects'/digest/Path(rel).name)
        matches=[p for p in candidates if p.is_file() and sha(p)==digest]
        req(bool(matches),f'Pinned neural source absent: {name}; searched {[str(p) for p in candidates]}')
        result[name]=pin(matches[0])
    return result

def frozen_architectures():
    paths={k:verify(v) for k,v in neural_sources().items()}
    global_model=sr.module(paths['global'],'kh_na_frozen_global_model')
    src=sys.modules.setdefault('src',types.ModuleType('src'))
    models=sys.modules.setdefault('src.models',types.ModuleType('src.models'))
    setattr(src,'models',models)
    sys.modules['src.models.kh_supersonic_global_kappa_q_logamp']=global_model
    setattr(models,'kh_supersonic_global_kappa_q_logamp',global_model)
    direct_model=sr.module(paths['direct'],'kh_na_frozen_direct_model')
    mapping=sr.module(paths['mapping'],'kh_na_frozen_mapping')
    return global_model,direct_model,mapping

_NEURAL_CACHE=None

def frozen_neural_modules():
    global _NEURAL_CACHE
    if _NEURAL_CACHE is None: _NEURAL_CACHE=frozen_architectures()
    return _NEURAL_CACHE

def frozen_build_model(cfg,parent):
    global_model,direct_model,_=frozen_neural_modules()
    m=cfg['model']
    kwargs={k:float(cfg[k]) for k in ('alpha_min','alpha_max','mach_min','mach_max')}
    kwargs.update({k:float(m[k]) for k in ('xi_max','mapping_scale','cr_min','cr_max','ci_floor','ci_max')})
    kwargs.update({k:int(m[k]) for k in ('spectral_width','spectral_depth','modal_width','modal_depth','n_frequencies','mode_experts')})
    if parent=='PINN_02':
        req(cfg.get('modal_representation')=='p_scaled','Direct representation drift')
        return direct_model.KHSupersonicDirectPINN(variant=cfg['modal_representation'],**kwargs)
    req(cfg.get('modal_representation') not in ('p_scaled','p_grad'),'Unexpected direct representation')
    return global_model.KHSupersonicGlobalPINN(**kwargs)

def frozen_y_to_xi():
    return frozen_neural_modules()[2].y_to_xi

# Run one small independent check on the compute node before the timing array.
# Uses historical root values, not reference eigenvalues, in reconstruction.
def runtime_smoke():
    cpu(); f=preflight(); rp,models=original()
    v2,science,identity=sm.runtime()
    req(identity_without_path(identity)==identity_without_path(f['modal_runtime']),'Smoke runtime drift')
    old=read(verify(f['old_modal']))
    accepted=sorted((r for r in old if r['modal_status']=='EVALUATED'),key=lambda r:(float(r['ci_pred']),r['configuration'],int(r['target_id'])))
    req(len(accepted)>3,'Missing certified witnesses')
    refmap=unique(read(verify(f['reference'])),lambda r:str(r['target_id']))
    for i in (0,len(accepted)//2,len(accepted)-1):
        row=accepted[i]
        pp,dp,delta=sm.reconstruct(v2,science,row)
        ref=refmap[str(row['target_id'])]; mode=sm.REFROOT/ref['mode_file']
        req(sha(mode)==row['mode_sha256']==ref['mode_sha256'],'Witness reference drift')
        score=sm.score(pp,dp,mode)
        for k in ('p_rel_l2','p_overlap','dp_overlap'):
            req(math.isclose(float(score[k]),float(row[k]),abs_tol=1e-7,rel_tol=1e-5),f'Classical witness reproduction drift {row["configuration"]} {row["target_id"]} {k}: {score[k]} vs {row[k]}')
        req(int(score['mask_n'])==int(row['mask_n']) and int(score['modal_pass'])==int(row['modal_pass']),'Classical witness classification drift')
        req(math.isclose(delta,float(row['nominal_strict_discrepancy']),abs_tol=1e-7,rel_tol=1e-5),'Classical witness certification discrepancy drift')
        print('CLASSICAL_WITNESS_PASS',row['configuration'],row['target_id'],flush=True)
    # Strictly load every frozen checkpoint before the full timing array.
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    for (atlas,parent),entry in sorted(models.items()):
        item=load(verify(entry['pipeline']))['configuration']
        cfg=load(A/item['relative_path'])
        req(sha(A/item['relative_path'])==item['sha256'],'Smoke configuration drift')
        ck=torch.load(verify(entry['checkpoint']),map_location='cpu',weights_only=False)
        req(ck['config']==cfg,'Smoke checkpoint configuration drift')
        model=frozen_build_model(cfg,parent)
        model.load_state_dict(ck['model_state_dict'],strict=True); model.cpu().eval()
        print('NEURAL_SMOKE_PASS',atlas,parent,flush=True)
    print('ALL_RUNTIME_SMOKES_PASS 3 CLASSICAL 51 NEURAL',flush=True)

def original():
    rp=sr.getplan()
    # The canonical root plan pins the real Jean Zay checkpoint paths.
    models=load(verify(rp['checkpoint_manifest']))
    req(len(models)==51,'Original checkpoint count')
    return rp,unique(models,lambda x:(x['atlas'],x['parent']))

def old_inputs():
    rr=load(OLDROOT/'REPORT.json'); mr=load(OLDMOD/'REPORT.json')
    roots=verify(rr['all_roots']); modal=verify(mr['pointwise'])
    req(sha(roots)=='77ae243e6720b9c9a6bfe57a4e4530894de6f622e37044b1c6ba7e4f80e0e4ac','Historical root source drift')
    return roots,modal

def release():
    m=load(R/'RELEASE_MANIFEST.json')
    req(m['status']=='FROZEN_DIRECT_ATLAS' and m['router']=='NEAREST_ANCHOR','Wrong release')
    for n,d in m['outputs'].items(): req(sha(R/n)==d,f'Release drift: {n}')
    req(sha(REF)==m['ref2000_sha256'],'REF2000 identity')
    req(sha(P/'references/CLASSICAL_REF2000_REBUILD_FIX1_20261205/REF2000_CLASSICAL_2000.csv')==m['ref2000_sha256'],'Runtime REF2000 identity')
    regpath=R/'MODEL_REGISTRY.csv'
    req(sha(regpath)==m['registry_sha256'],'Frozen registry identity')
    # Mac-only registry path is not a prerequisite on Jean Zay.
    optional=A/'06_MANIFESTS/MODEL_REGISTRY.csv'
    if optional.exists(): req(sha(optional)==m['registry_sha256'],'Existing registry differs')
    reg=unique(read(regpath),lambda r:(r['atlas'],r['parent']))
    routes=unique(read(R/'ROUTING_2000.csv'),lambda r:str(r['target_id']))
    plan=unique(read(R/'PINN_SEEDED_PLAN_6000.csv'),key)
    refs=unique(read(REF),lambda r:str(r['target_id']))
    req(len(reg)==51 and len(routes)==len(refs)==2000 and len(plan)==6000,'Release population')
    req(set(routes)==set(refs),'Release target IDs')
    req(sum(int(x['routing_changed']) for x in plan.values())==1455,'Changed population')
    direct={}
    for atlas in NAMES:
        rows=read(R/f'POINTWISE_{atlas}_2000.csv')
        d=unique(rows,lambda r:str(r['target_id'])); req(set(d)==set(refs),'Direct population')
        req(tuple(sum(int(r[k]) for r in rows) for k in ('s5_pass','modal_pass','joint_pass'))==COUNTS[atlas],'Direct totals')
        for tid,r in d.items():
            rt=routes[tid]; ref=refs[tid]; p=plan[('PINN_SEEDED_'+atlas,tid)]
            req(r['parent']==rt['parent']==p['parent'],'Route drift')
            req(pt(r)==pt(rt)==pt(p)==pt(ref),'Coordinate drift')
            req(r['checkpoint_sha256']==p['checkpoint_sha256']==reg[(atlas,r['parent'])]['checkpoint_sha256'],'Checkpoint drift')
            req(r['mode_sha256']==ref['mode_sha256'],'Mode drift')
            req(float(r['cr_pred'])==float(p['cr_initial']) and float(r['ci_pred'])==float(p['ci_initial']),'Frozen seed drift')
        direct[atlas]=d
    return reg,routes,plan,refs,direct

def identity_without_path(x):
    if isinstance(x,dict): return {k:identity_without_path(v) for k,v in x.items() if not (k=='path' and 'sha256' in x)}
    if isinstance(x,list): return [identity_without_path(v) for v in x]
    return x

def prep():
    req(not RUN.exists(),f'Run already exists: {RUN}')
    reg,routes,plan,refs,direct=release(); rp,models=original()
    req(set(reg)==set(models),'Model keys drift')
    for k,m in models.items():
        ck=verify(m['checkpoint']); pipe=verify(m['pipeline'])
        req(sha(ck)==reg[k]['checkpoint_sha256'],f'Checkpoint identity {k}')
        cfg=load(pipe)['configuration']; req(sha(A/cfg['relative_path'])==cfg['sha256'],f'Configuration identity {k}')
        print('CHECKPOINT_PASS',*k,flush=True)
    roots,modal=old_inputs(); oldr=unique(readjl(roots),key); oldm=unique(read(modal),key)
    req(len(oldr)==len(oldm)==12000 and set(oldr)==set(oldm),'Historical populations')
    for k,r in oldr.items():
        req(r['reference_used_for_root_selection'] is False and r['n_starts']==1,'Historical seed policy')
        req(pt(r)==pt(refs[k[1]]) and pt(oldm[k])==pt(r),'Historical coordinates')
        req(truth(oldm[k]['root_converged'])==r['root_converged'],'Historical convergence identity')
        if r['root_converged']: req(float(oldm[k]['cr_pred'])==r['cr_pred'] and float(oldm[k]['ci_pred'])==r['ci_pred'],'Historical root/modal identity')
        req(oldm[k]['mode_sha256']==refs[k[1]]['mode_sha256'],'Historical mode identity')
        req('Xeon(R) Gold 6248 CPU' in r['cpu_model'] and 'Xeon(R) Gold 6248 CPU' in oldm[k]['modal_cpu_model'],'Historical CPU mismatch')
    # Verify the historical modal runtime and its settings before any new calculation.
    mp=sm.getplan(); _,_,identity=sm.runtime()
    nsources=neural_sources()
    print('FROZEN_NEURAL_SOURCE_SHA_PASS 3/3',flush=True)
    req(identity_without_path(identity)==identity_without_path(mp['runtime']),'Modal runtime differs from original')
    jobs=[]
    for atlas in NAMES:
        for parent in sorted(p for a,p in models if a==atlas):
            ts=[{k:r[k] for k in ('target_id','Mach','alpha','parent')} for r in routes.values() if r['parent']==parent]
            if ts: jobs.append(dict(index=len(jobs),atlas=atlas,parent=parent,model=models[(atlas,parent)],targets=ts))
    req(sum(len(j['targets']) for j in jobs)==6000,'Timing jobs coverage')
    RUN.mkdir(); (RUN/'logs').mkdir(); (RUN/'DIRECT_TIMING_V1').mkdir()
    save(RUN/'PREFLIGHT.json',dict(script=pin(SELF),release=pin(R/'RELEASE_MANIFEST.json'),old_root_plan=pin(sr.PLAN),old_modal_plan=pin(sm.PLAN),old_roots=pin(roots),old_modal=pin(modal),modal_runtime=identity,neural_sources=nsources,reference=pin(REF),sources={n:pin(PIPE/n) for n in SOURCE_DIGESTS}))
    save(RUN/'TIMING_PLAN.json',dict(script=pin(SELF),root_plan=pin(sr.PLAN),modal_scoring_script=pin(Path(sm.__file__)),reference=pin(P/'references/CLASSICAL_REF2000_REBUILD_FIX1_20261205/REF2000_CLASSICAL_2000.csv'),direct_sources={a:pin(R/f'POINTWISE_{a}_2000.csv') for a in NAMES},jobs=jobs,n_jobs=len(jobs),n_inferences=6000,cpu_threads=1,grid_n=241,grid_min=-12,grid_max=12,warmup=5,routing_preassigned=True,checkpoint_loading_timed=False,reference_scoring_timed=False,new_training=False,new_shooting=False))
    print('TRANSFER_AND_CHECKPOINT_PREFLIGHT_PASS 51/51'); print('TIMING_JOBS',len(jobs)); print('OUTPUT',RUN)

def preflight():
    f=load(RUN/'PREFLIGHT.json')
    for k in ('script','release','old_root_plan','old_modal_plan','old_roots','old_modal','reference'): verify(f[k])
    for p in f['sources'].values(): verify(p)
    for p in f['neural_sources'].values(): verify(p)
    req(neural_sources()==f['neural_sources'],'Neural source identity drift')
    return f

def adapted_timing_source(source):
    # Remove the obsolete trainer/runtime lookup. Keep checkpoint, config,
    # timing and reference checks in the original worker verbatim.
    a=source.index('    rb = sr.module(')
    b=source.index('    entry = job["model"]',a)
    source=source[:a]+source[b:]
    old='    trainer = rb.runtime(modelinfo, rp)\n\n    model = trainer.build_model(cfg)'
    req(source.count(old)==1,'Timing model adapter boundary')
    source=source.replace(old,'    model = frozen_build_model(cfg,parent)',1)
    old='    from src.physics.kh_supersonic_riccati_residual import y_to_xi'
    req(source.count(old)==1,'Timing mapping adapter boundary')
    source=source.replace(old,'    y_to_xi = frozen_y_to_xi()',1)
    needle='"spectral_cr_difference": er,'
    req(source.count(needle)==1,'Timing raw seed adapter boundary')
    source=source.replace(needle,'"raw_pinn_cr": cr,\n            "raw_pinn_ci": ci,\n            '+needle,1)
    needle='        result.append({'
    req(source.count(needle)==1,'Timing reproduction adapter boundary')
    check='''        for metric in ("p_rel_l2", "p_overlap", "dp_overlap"):
            req(math.isclose(float(score[metric]),float(d[metric]),abs_tol=1e-5,rel_tol=2e-5),"Modal reproduction drift: " + str(tid) + " " + metric)
        req(int(score["mask_n"]) == int(d["mask_n"]) and int(score["modal_pass"]) == old_s8,"Modal classification drift: " + str(tid))
        dr, di = abs(cr-float(ref["cr"])), abs(ci-float(ref["ci"]))
        s5 = int(dr<=.01 and di<=.01 and dr/max(abs(float(ref["cr"])),.05)<=.10 and di/max(abs(float(ref["ci"])),.05)<=.10 and float(ref["alpha"])*di<=.002)
        req(s5==int(d["s5_pass"]),"Spectral classification drift: " + str(tid))
'''
    source=source.replace(needle,check+needle,1)
    return source

def adapt_timing():
    dt.OUT=RUN/'DIRECT_TIMING_V1'; dt.PLAN=RUN/'TIMING_PLAN.json'; dt.EXPECTED=COUNTS
    source=adapted_timing_source(inspect.getsource(dt.worker))
    dt.frozen_build_model=frozen_build_model; dt.frozen_y_to_xi=frozen_y_to_xi
    exec(compile(source,str(PIPE/'time_direct_pinn.py'),'exec'),vars(dt))

def cpu(): req('Xeon(R) Gold 6248 CPU' in sr.cpu_identity(),f'Incompatible CPU: {sr.cpu_identity()}')
def timing_worker(i):
    preflight(); cpu()
    if i==0:
        # Isolate classical imports from the neural model package.
        subprocess.run([sys.executable,'-B',str(SELF),'runtime-smoke'],check=True)
    adapt_timing(); dt.worker(i)

def plan_roots():
    f=preflight(); reg,routes,plan,refs,direct=release(); rp,_=original(); adapt_timing()
    if not (dt.OUT/'REPORT.json').exists(): dt.report()
    times=unique(read(verify(load(dt.OUT/'REPORT.json')['pointwise'])),lambda r:('PINN_SEEDED_'+r['atlas'],str(r['target_id'])))
    req(set(times)==set(plan),'Timing target coverage')
    oldr=unique(readjl(verify(f['old_roots'])),key)
    cfgs={j['configuration']['name']:j['configuration'] for j in rp['jobs']}
    reuse=[]; groups=defaultdict(list); audit=[]
    for k,p in plan.items():
        t=times[k]; old=oldr[k]
        req(pt(t)==pt(p)==pt(old) and t['parent']==p['parent'],'Timing route/coord drift')
        req(t['checkpoint_sha256']==p['checkpoint_sha256'],'Timing checkpoint drift')
        cr,ci=float(t['raw_pinn_cr']),float(t['raw_pinn_ci']); dt0=float(t['spectral_seconds'])
        req(math.isfinite(cr) and math.isfinite(ci) and dt0>=0,'Invalid seed replay')
        req(abs(cr-float(p['cr_initial']))<=1e-6 and abs(ci-float(p['ci_initial']))<=1e-6,'Seed replay drift')
        scr,sci=project(cr,ci,rp['root_config'])
        same_expert=(old['parent']==p['parent'] and old['checkpoint_sha256']==p['checkpoint_sha256'])
        same_seed=(scr,sci)==(old['seed_cr'],old['seed_ci'])
        req(bool(int(p['routing_changed']))==(old['parent']!=p['parent']),'Historical route mismatch')
        use=same_expert and same_seed
        audit.append(dict(configuration=k[0],target_id=k[1],parent=p['parent'],checkpoint_sha256=p['checkpoint_sha256'],routing_changed=p['routing_changed'],raw_cr=cr,raw_ci=ci,seed_cr=scr,seed_ci=sci,same_effective_seed=int(same_seed),reuse_root=int(use)))
        if use:
            r=dict(old); r.update(raw_pinn_cr=cr,raw_pinn_ci=ci,seed_projected=(cr!=scr or ci!=sci),pinn_inference_seconds=dt0,spectral_pipeline_seconds=old['initialization_seconds']+dt0+old['solve_seconds'])
            reuse.append(r)
        else:
            groups[(k[0],p['parent'])].append((dict(target_id=k[1],Mach=p['Mach'],alpha=p['alpha'],parent=p['parent']),dict(target_id=k[1],raw_cr=cr,raw_ci=ci,inference_seconds=dt0,checkpoint_sha256=p['checkpoint_sha256'])))
    jobs=[]
    for (name,parent),pairs in sorted(groups.items()):
        for start in range(0,len(pairs),50):
            chunk=pairs[start:start+50]
            jobs.append(dict(index=len(jobs),configuration=cfgs[name],parent=parent,targets=[p[0] for p in chunk],seeds=[p[1] for p in chunk]))
    nnew=sum(len(j['targets']) for j in jobs); req(nnew+len(reuse)==6000,'Seed allocation coverage')
    req(nnew>=1455,'Changed routes must be recalculated')
    # The random calculations are unchanged; parent is metadata only.
    # Relabel their chart strata to the new route in the new result copy.
    random=[dict(r,parent=routes[str(r['target_id'])]['parent']) for r in oldr.values() if r['configuration'] in RANDOM]
    req(len(random)==6000 and root_counts(random)==RANDOM,'Random identity')
    table(RUN/'SEED_REUSE_AUDIT.csv',audit); writejl(RUN/'REUSED_ROOTS.jsonl',random+reuse)
    (RUN/'ROOT_RESULTS_V1').mkdir(); (RUN/'ROOT_RESULTS_V1/full').mkdir()
    save(RUN/'ROOT_PLAN.json',dict(root_config=rp['root_config'],sources=rp['sources'],boundary_helper=rp['boundary_helper'],package=rp['package'],jobs=jobs,n_new=nnew,n_reused=len(reuse),reused_roots=pin(RUN/'REUSED_ROOTS.jsonl'),timing=pin(dt.OUT/'ALL_POINTWISE_6000.csv'),seed_audit=pin(RUN/'SEED_REUSE_AUDIT.csv')))
    print('ROOT_PLAN_PASS NEW',nnew,'REUSED',len(reuse),'RANDOM_UNCHANGED',6000,'ROOT_JOBS',len(jobs),flush=True)

def rootplan():
    preflight(); p=load(RUN/'ROOT_PLAN.json'); orig=sr.getplan()
    req(p['root_config']==orig['root_config'] and p['sources']==orig['sources'] and p['boundary_helper']==orig['boundary_helper'] and p['package']==orig['package'],'Root runtime drift')
    for k in ('reused_roots','timing','seed_audit'): verify(p[k])
    return p

def adapt_root():
    sr.ROOTS=RUN/'ROOT_RESULTS_V1'; sr.PLAN=RUN/'ROOT_PLAN.json'
    orig_getplan=sr.getplan
    def get():
        preflight(); p=load(sr.PLAN)
        # Original plan is verified using the original global PLAN path.
        new=sr.PLAN; sr.PLAN=O/'MANIFESTS/ROOT_PLAN_V1.json'
        try: old=orig_getplan()
        finally: sr.PLAN=new
        req(all(p[k]==old[k] for k in ('root_config','sources','boundary_helper','package')),'Solver identity drift')
        for k in ('reused_roots','timing','seed_audit'): verify(p[k])
        return p
    sr.getplan=get
    def emit(job,output): save(output,job['seeds'])
    sr.emit_frozen_neural_seeds=emit
    tree=ast.parse(inspect.getsource(sr.run_task)); hits=0
    class Patch(ast.NodeTransformer):
        def visit_Expr(self,node):
            nonlocal hits
            v=node.value
            if isinstance(v,ast.Call) and isinstance(v.func,ast.Attribute) and isinstance(v.func.value,ast.Name) and v.func.value.id=='subprocess' and v.func.attr=='run':
                hits+=1; return ast.copy_location(ast.Expr(ast.Call(ast.Name('emit_frozen_neural_seeds',ast.Load()),[ast.Name('job',ast.Load()),ast.Name('seedfile',ast.Load())],[])),node)
            return self.generic_visit(node)
    tree=Patch().visit(tree); req(hits==1,'Root seed adapter boundary')
    exec(compile(ast.fix_missing_locations(tree),str(PIPE/'shooting_roots.py'),'exec'),vars(sr))

def root_worker(i):
    cpu(); adapt_root(); sr.run_task('full',i)

def collect_roots():
    p=rootplan(); rows=readjl(verify(p['reused_roots'])); dest=RUN/'ROOT_RESULTS_V1/full'
    for j in p['jobs']:
        folder=dest/f"TASK_{j['index']:04d}"; cert=load(folder/'COMPLETE.json')
        req(cert['plan_sha256']==sha(RUN/'ROOT_PLAN.json') and cert['index']==j['index'] and cert['phase']=='full','Root task identity')
        local=readjl(verify(cert['pointwise'])); req(len(local)==len(j['targets'])==cert['n'],'Root task size')
        ss={s['target_id']:s for s in j['seeds']}; ts={t['target_id']:t for t in j['targets']}
        req({r['target_id'] for r in local}==set(ts),'Root target coverage')
        for r in local:
            s=ss[r['target_id']]; t=ts[r['target_id']]
            req(r['configuration']==j['configuration']['name'] and pt(r)==pt(t) and r['parent']==t['parent'],'New root route drift')
            req((r['raw_pinn_cr'],r['raw_pinn_ci'])==(s['raw_cr'],s['raw_ci']) and (r['seed_cr'],r['seed_ci'])==project(s['raw_cr'],s['raw_ci'],p['root_config']),'New root seed drift')
            req(r['checkpoint_sha256']==s['checkpoint_sha256'] and not r['reference_used_for_root_selection'] and r['n_starts']==1,'New root provenance drift')
            req('Xeon(R) Gold 6248 CPU' in r['cpu_model'],'New root CPU drift')
        rows.extend(local)
    idx=unique(rows,key); req(len(idx)==12000 and set(Counter(r['configuration'] for r in rows).values())=={2000},'Merged root population')
    rows=sorted(rows,key=lambda r:(r['configuration'],int(r['target_id'])))
    writejl(dest/'ALL_ROOTS.jsonl',rows); table(dest/'ALL_ROOTS.csv',[{k:v for k,v in r.items() if k not in ('attempts','accepted_root')} for r in rows])
    save(dest/'REPORT.json',dict(n_attempts=12000,all_roots=pin(dest/'ALL_ROOTS.jsonl'),convergence_counts=root_counts(rows),new_attempts=p['n_new'],reused_hybrid=p['n_reused'],random_unchanged=6000,random_parent_relabelled_for_new_stratification=True))
    print('ROOT_MERGE_PASS',root_counts(rows))

def spectral():
    # Retain exact archived S5 scoring. Only the input/output paths and
    # historical hard-coded hybrid convergence counts are replaced.
    path=PIPE/'score_roots_fix1.py'; text=path.read_text(); tree=ast.parse(text)
    counts=root_counts(readjl(verify(load(RUN/'ROOT_RESULTS_V1/full/REPORT.json')['all_roots'])))
    expected={**RANDOM,**{'PINN_SEEDED_'+a:counts.get('PINN_SEEDED_'+a,0) for a in NAMES}}
    req(all(counts.get(k,0)==v for k,v in RANDOM.items()),'Random convergence drift')
    hits=Counter()
    class Patch(ast.NodeTransformer):
        def visit_Assign(self,node):
            names=[t.id for t in node.targets if isinstance(t,ast.Name)]
            if names==['EXPECTED']:
                hits['expected']+=1; node.value=ast.parse(repr(expected),mode='eval').body
            elif names==['p'] and 'POINTWISE_FIX1_2000.csv' in ast.unparse(node.value):
                hits['direct']+=1; node.value=ast.parse('Path(os.environ["KH_NEAREST"])/f"POINTWISE_{atlas}_2000.csv"',mode='eval').body
            return self.generic_visit(node)
    tree=Patch().visit(tree); req(hits=={'expected':1,'direct':1},f'S5 adapter boundaries {hits}')
    (RUN/'COMPARATIVE_RESULTS').mkdir(exist_ok=True)
    old=os.environ['KH_SHOOT']; os.environ['KH_SHOOT']=str(RUN)
    try: exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
    finally: os.environ['KH_SHOOT']=old

def prep_modal():
    f=preflight(); p=rootplan(); collect_roots(); spectral()
    spec=RUN/'COMPARATIVE_RESULTS/SPECTRAL_FIX1_V1'; specpath=spec/'POINTWISE_SPECTRAL_12000.csv'; rows=read(specpath)
    need={ (j['configuration']['name'],t['target_id']) for j in p['jobs'] for t in j['targets'] }
    req(len(need)==p['n_new'],'Modal new population')
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        if key(r) in need: groups[r['configuration']].append(i)
    jobs=[]
    for name,ids in sorted(groups.items()):
        for start in range(0,len(ids),50): jobs.append(dict(index=len(jobs),configuration=name,rows=ids[start:start+50]))
    req(sum(len(j['rows']) for j in jobs)==len(need),'Modal coverage')
    _,_,identity=sm.runtime(); req(identity_without_path(identity)==identity_without_path(f['modal_runtime']),'Modal runtime drift')
    out=RUN/'MODAL_RESULTS_FIX1_V1'; out.mkdir(); (out/'full').mkdir()
    save(RUN/'MODAL_PLAN.json',dict(script=pin(SELF),root_source=pin(RUN/'ROOT_RESULTS_V1/full/ALL_ROOTS.jsonl'),spectral_source=pin(specpath),spectral_report=pin(spec/'SPECTRAL_REPORT.json'),reference=pin(sm.REFROOT/'REF2000_CLASSICAL_2000.csv'),runtime=identity,jobs=jobs,n_new=len(need),root_refinement_allowed=False,reference_used_for_reconstruction=False))
    print('MODAL_PLAN_PASS',len(need),'MODAL_JOBS',len(jobs))

def modal_worker(i):
    preflight(); cpu(); sm.OUT=RUN/'MODAL_RESULTS_FIX1_V1'; sm.PLAN=RUN/'MODAL_PLAN.json'
    # Reuse worker exactly except its historical pilot-report gate. The first
    # new full chunk is the smoke, and must complete before the remaining array.
    source=inspect.getsource(sm.worker); tree=ast.parse(source); f=tree.body[0]; hits=0
    for k,node in enumerate(f.body):
        if isinstance(node,ast.If) and 'Pilot report missing' in ast.unparse(node):
            f.body[k]=ast.Pass(); hits+=1
    req(hits==1,'Modal pilot adapter boundary')
    if i!=0:
        cert=load(sm.OUT/'full/TASK_0000/COMPLETE.json'); req(cert['plan_sha256']==sha(sm.PLAN),'New modal smoke not certified'); verify(cert['pointwise']); verify(cert['modes'])
    exec(compile(ast.fix_missing_locations(tree),str(PIPE/'shooting_modal_fix1.py'),'exec'),vars(sm)); sm.worker('full',i)

def final():
    f=preflight(); p=load(RUN/'MODAL_PLAN.json'); spec=read(verify(p['spectral_source'])); req(len(spec)==12000,'Spectral matrix')
    old=unique(read(verify(f['old_modal'])),key); out=RUN/'MODAL_RESULTS_FIX1_V1/full'; fresh={}
    for j in p['jobs']:
        cert=load(out/f"TASK_{j['index']:04d}"/'COMPLETE.json'); req(cert['plan_sha256']==sha(RUN/'MODAL_PLAN.json') and cert['index']==j['index'],'Modal task identity')
        local=read(verify(cert['pointwise'])); verify(cert['modes']); req(len(local)==len(j['rows'])==cert['n'],'Modal task coverage')
        req({key(r) for r in local}=={key(spec[i]) for i in j['rows']},'Modal keys drift')
        for r in local: req(key(r) not in fresh,'Duplicate modal row'); fresh[key(r)]=r
    req(len(fresh)==p['n_new'],'New modal coverage')
    rows=[]
    for s in spec:
        k=key(s); r=fresh[k] if k in fresh else old[k]
        req(pt(r)==pt(s) and r['mode_sha256']==s['mode_sha256'],'Modal reference drift')
        req(truth(r['root_converged'])==truth(s['root_converged']),'Modal convergence drift')
        if truth(s['root_converged']): req(float(r['cr_pred'])==float(s['cr_pred']) and float(r['ci_pred'])==float(s['ci_pred']),'Modal root drift')
        # Keep the actual reconstruction metrics, update paired direct columns
        # and spectral timing to the current benchmark.
        d=dict(r); d.update(s); d['modal_status']=r['modal_status']
        d['joint_pass']=int(int(s['s5_pass']) and r['modal_status']=='EVALUATED' and int(r['modal_pass']))
        d['total_pipeline_seconds']=float(s['spectral_pipeline_seconds'])+float(r['modal_seconds'])
        d['reconstruction_source']='NEW' if k in fresh else 'REUSED_IDENTICAL_ROOT'
        rows.append(d)
    groups=defaultdict(list); parents=defaultdict(list)
    for r in rows: groups[r['configuration']].append(r); parents[(r['configuration'],r['parent'])].append(r)
    req(len(groups)==6 and all(len(v)==2000 for v in groups.values()),'Final benchmark coverage')
    summaries={k:sm.summarize(v) for k,v in sorted(groups.items())}
    expected_random={'RANDOM_11939':1077,'RANDOM_24471':1010,'RANDOM_39077':992}
    req(all(summaries[k]['joint_confirmed']==v for k,v in expected_random.items()),'Random joint result drift')
    pp=[]
    for (name,parent),v in sorted(parents.items()):
        s=sm.summarize(v); pp.append(dict(configuration=name,parent=parent,n=s['n'],s5_pass=s['s5_pass'],s8_confirmed=s['s8_confirmed'],joint_confirmed=s['joint_confirmed'],modal_uncertified=s['n_modal_uncertified']))
    methods={}
    for label,prefix in [('RANDOM_SHOOTING','RANDOM_'),('PINN_SEEDED_SHOOTING','PINN_SEEDED_')]:
        values=[s['joint_confirmed_pct'] for k,s in summaries.items() if k.startswith(prefix)]
        methods[label]=dict(joint_values_pct=values,joint_mean_pct=statistics.mean(values),joint_sample_std_pp=statistics.stdev(values))
    table(out/'ALL_POINTWISE.csv',rows); table(out/'SUMMARY_PER_PINN.csv',pp)
    save(out/'REPORT.json',dict(n=12000,phase='full',summaries=summaries,method_summary=methods,pointwise=pin(out/'ALL_POINTWISE.csv'),per_parent=pin(out/'SUMMARY_PER_PINN.csv'),root_values_modified=False,unknown_modal_results_retained=True,new_modal_attempts=len(fresh),random_unchanged=True,random_parent_relabelled_for_new_stratification=True,router='NEAREST_ANCHOR'))
    for k,s in summaries.items(): print(k,'S5',s['s5_pass'],'S8',s['s8_confirmed'],'JOINT',s['joint_confirmed'],'PCT',s['joint_confirmed_pct'])
    print('NEAREST_ANCHOR_SHOOTING_COMPLETE',out)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=('prepare','runtime-smoke','timing-worker','plan-roots','root-worker','prepare-modal','modal-worker','final')); parser.add_argument('--index',type=int); a=parser.parse_args()
    setup()
    if a.stage.endswith('worker'): req(a.index is not None,'Missing index')
    {'prepare':prep,'runtime-smoke':runtime_smoke,'timing-worker':lambda:timing_worker(a.index),'plan-roots':plan_roots,'root-worker':lambda:root_worker(a.index),'prepare-modal':prep_modal,'modal-worker':lambda:modal_worker(a.index),'final':final}[a.stage]()
if __name__=='__main__': main()
