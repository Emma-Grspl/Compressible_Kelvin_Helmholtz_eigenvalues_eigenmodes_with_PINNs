#!/usr/bin/env python3
"""Read-only frozen-atlas T1 pilot. One process/configuration; no shooting.
Combined direct prediction uses the unmodified canonical predictor. Component
benchmarks are separate calls, not additive. Historical references are scored
outside timers. Fail closed on missing source/data or reproduction drift.
"""
import argparse, ast, csv, hashlib, importlib, importlib.util, inspect, json, math, os, platform, statistics, sys, time, types
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
I=HERE/'inputs'
CONFIGS=[f'N{n}_seed{s}' for n in (680,720,800) for s in (1234,2345,3456)]+['REFERENCE','SEED_2345','SEED_3456']
CPU='Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz'
REPS=7

def need(ok,msg):
    if not ok: raise RuntimeError('STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()
def verify(p,h):
    p=Path(p); need(p.is_file(),f'Missing {p}'); need(sha(p)==h,f'SHA drift {p}'); return p
def load(p): return json.loads(Path(p).read_text())
def read(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def dump(p,x):
    with Path(p).open('x') as f: json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def imp(p,name):
    spec=importlib.util.spec_from_file_location(name,p); need(spec and spec.loader,f'import {p}')
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def registry(name,regime,cfg):
    rows=[r for r in read(I/name) if r['regime']==regime and r['atlas_or_configuration']==cfg]
    result={r['expert_or_parent']:r['expected_sha256'] for r in rows}
    need(len(result)==len(rows)==(50 if regime=='SUBSONIC' else 17),'registry cardinality'); return result

def select_panel(rows,n=64):
    """One witness per active expert, then archived failures/near limits and spatial diversity.
    Rows contain scaled coordinates u,v and historical difficulty, not timings."""
    groups=defaultdict(list)
    for r in rows: groups[r['expert']].append(r)
    need(len(rows)>=n>=len(groups),'selection size')
    # pick the closest point to each expert's sampled-coordinate centroid.
    chosen={}
    for expert,group in sorted(groups.items()):
        u=statistics.mean(r['u'] for r in group);v=statistics.mean(r['v'] for r in group)
        q=min(group,key=lambda r:((r['u']-u)**2+(r['v']-v)**2,r['id'])); chosen[q['id']]=q
    # Eight additional hard cases where possible, then farthest-point coverage.
    for q in sorted(rows,key=lambda r:(-r['difficulty'],r['id'])):
        if len(chosen)>=min(n,len(groups)+8): break
        chosen.setdefault(q['id'],q)
    while len(chosen)<n:
        q=max((r for r in rows if r['id'] not in chosen),key=lambda r:(min((r['u']-s['u'])**2+(r['v']-s['v'])**2 for s in chosen.values()),r['id']))
        chosen[q['id']]=q
    return sorted(chosen.values(),key=lambda r:r['id'])

def unique(rows,k):
    d={k(r):r for r in rows};need(len(d)==len(rows),'duplicate keys');return d

def flag(s):
    need(str(s).lower() in ('true','false','1','0','yes','no'),'invalid flag '+str(s))
    return str(s).lower() in ('true','1','yes')

def setup_runtime():
    global np,torch,GRID
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        need(os.environ.get(k)=='1',f'{k} must be 1 before imports')
    cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),None)
    need(cpu==CPU,f'Unexpected CPU {cpu}')
    initial=sorted(os.sched_getaffinity(0));need(initial,'empty affinity')
    need(int(os.environ.get('SLURM_CPUS_PER_TASK','0'))==1,'Use one allocated CPU per task')
    os.sched_setaffinity(0,{initial[0]});need(len(os.sched_getaffinity(0))==1,'affinity')
    import numpy as np
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    GRID=np.linspace(-12.,12.,241)
    return dict(cpu=cpu,node=platform.node(),initial_affinity=initial,affinity=sorted(os.sched_getaffinity(0)),python=sys.version,torch=torch.__version__,numpy=np.__version__,threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')},torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),job=os.environ.get('SLURM_JOB_ID'))

def elapsed(t): return (time.perf_counter_ns()-t)*1e-9

def sub_context(args,cfg):
    canonical=imp(verify(I/'direct_common_actual_loader.py','730676fd22b74a20268c0584057da274cd4d4883772ed10be190d3b206982766'),'kh_sub_canonical')
    budget=int(cfg[1:4]);seed=int(cfg.split('seed')[1]); work=Path(args.overlay)
    base,run,campaign=canonical.get_exact_source(work,budget,seed)
    root=Path(args.subroot);report=load(root/'02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/REPORT.json')
    coords=verify(report['sources']['coords'],canonical.COORD_SHA)
    # The validated common-grid pointwise table is the modal reproduction target.
    final=root/'02_P4/P4_DIRECT_MODAL_COMMON_FINAL_V1_20261211'
    receipt=load(final/f'{cfg}.COMPLETE.json');need(receipt['status']=='DIRECT_COMMON241_COMPLETED' and receipt['n_points']==2000,'bad common receipt')
    table=verify(final/f'{cfg}.csv',receipt['results_sha256'])
    old=unique(read(table),lambda r:r['test_id']);need(len(old)==2000,'common table count')
    sealed_path=run/'final_evaluation/SEALED_RESULTS.csv'
    sealed=unique(read(sealed_path),lambda r:r['test_id']) if sealed_path.is_file() else {}
    ckhs=registry('T1_CHECKPOINT_VERIFICATION.csv','SUBSONIC',cfg);cfhs=registry('T1_CONFIG_VERIFICATION.csv','SUBSONIC',cfg)
    # Verify both registries before any model load.
    for chart in sorted(ckhs):
        verify(run/chart/'joint/model_state.pt',ckhs[chart]);verify(base/'configs/experts'/f'{chart}.json',cfhs[chart])
    atlas=load(run/'atlas/ATLAS.json');need(len(atlas['models'])==50,'atlas size')
    os.environ['WORK']=str(work);sys.path[:0]=[str(base),str(base/'scripts')];importlib.invalidate_caches()
    import common, evaluation_core as ec, train_stage as ts
    need(Path(common.BASE).resolve()==base.resolve(),'wrong campaign import')
    # Extract the exact historical loading-only adapter from the verified driver.
    tree=ast.parse(Path(canonical.__file__).read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    adapter=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='_load_frozen_model_only')
    env={'base':base,'campaign':campaign,'_torch_model':torch}
    exec(compile(ast.Module(body=[adapter],type_ignores=[]),canonical.__file__,'exec'),env)
    ts.safe_stage_load=env['_load_frozen_model_only']
    def route(m,a,e): return str(ec.route(atlas['models'],m,e)['chart'])
    points=[]
    for x in read(coords):
        tid=x['test_id'];m,e,a=map(float,(x['Mach'],x['eta'],x['alpha']));c=route(m,a,e);o=old[tid]
        if sealed: need(str(sealed[tid]['chart'])==c,f'route drift {tid}')
        need(c in ckhs and abs(float(o['Mach'])-m)<1e-14 and abs(float(o['alpha'])-a)<1e-14,'coordinates drift')
        ci=float(o['ci_direct_frozen']);ref=float(o['ci_reference']);err=abs(ci-ref)
        diff=max(err/.01,err/max(abs(ref),.05)/.1,a*err/.002,float(o['p_rel'])/.35,(1-float(o['q_overlap']))/.2)
        points.append(dict(id=tid,m=m,a=a,e=e,u=m,v=e,expert=c,difficulty=diff,old=o))
    need(len(points)==len({p['id'] for p in points})==2000,'sub population')
    def build(c):
        pred=ec.predictor(campaign,c,device='cpu')
        closure=inspect.getclosurevars(pred).nonlocals
        need({'ci','field','cfg'}.issubset(closure),'canonical predictor closure changed')
        ci,field,config=closure['ci'],closure['field'],closure['cfg'];need(not ci.training and not field.training,'model not eval')
        def full(r):
            p,q,c=pred(GRID,r['m'],r['a']);return 0.,float(c),p,q
        def spectral(r):
            a=torch.tensor([[r['a']]],dtype=torch.float64);m=torch.tensor([[r['m']]],dtype=torch.float64)
            with torch.no_grad(): return 0.,float(ci(a,m).item())
        def modal(r):
            y=torch.tensor(GRID,device='cpu',dtype=torch.float64).reshape(-1,1);m=torch.full_like(y,r['m']);a=torch.full_like(y,r['a'])
            with torch.no_grad(): p,q=field(y,a,m)
            if config['family']=='pQscaled': q=a*q
            return p.cpu().numpy().reshape(-1),q.cpu().numpy().reshape(-1)
        return full,spectral,modal
    refext=verify(root/'02_P4/P4_REFERENCE_FIXEDROOT_EXTEND_V1_20261211/FULL/DERIVED_REFERENCE_FULLGRID_890.npz',canonical.DERIVED_SHA)
    derived=np.load(refext,allow_pickle=False);refdir=Path(report['sources']['refdir'])
    def validate(r,value):
        cr,ci,p,q=value;o=r['old'];need(abs(ci-float(o['ci_direct_frozen']))<=1e-10,'sub spectral reproduction '+r['id'])
        tid=r['id']
        if f'{tid}_p' in derived: pr=np.asarray(derived[f'{tid}_p'],complex);qr=np.asarray(derived[f'{tid}_q'],complex)
        else:
            with np.load(refdir/f'{tid}.npz',allow_pickle=False) as z:
                y=np.asarray(z['y'],float);need(y[0]<=-12+1e-9 and y[-1]>=12-1e-9,'ref support');pr=canonical.cmplx_interp(y,np.asarray(z['p'],complex));qr=canonical.cmplx_interp(y,np.asarray(z['q'],complex))
        mask,err,op,oq,mpass=canonical.score(p,q,pr,qr)
        vals=(err,op,oq);oldvals=tuple(float(o[k]) for k in ('p_rel','p_overlap','q_overlap'))
        need(all(math.isclose(a,b,abs_tol=1e-7,rel_tol=1e-5) for a,b in zip(vals,oldvals)),'sub modal metric drift '+tid)
        ref=float(o['ci_reference']);e=abs(ci-ref);spass=e<=.01 and e/max(abs(ref),.05)<=.1 and r['a']*e<=.002
        need(mask==int(o['n_modal_mask']) and mpass==flag(o['modal_threshold']) and spass==flag(o['spectral_threshold']) and (spass and mpass)==flag(o['joint_success']),'sub classification drift '+tid)
        return max(abs(a-b) for a,b in zip(vals,oldvals))
    provenance={'predictor_sha256':sha(ec.__file__),'train_stage_sha256':sha(ts.__file__),'common_sha256':sha(common.__file__),'atlas_sha256':sha(run/'atlas/ATLAS.json'),'pointwise_sha256':sha(table),'sealed_routes_available':bool(sealed),'checkpoint_sha256':ckhs,'configuration_sha256':cfhs,'predictor_source':inspect.getsource(ec.predictor)}
    return points,route,build,validate,provenance

# Isolate only known, verified source functions; never execute historical CLIs.
def ast_functions(path,names,env):
    t=ast.parse(Path(path).read_text()); nodes=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in names]
    need({n.name for n in nodes}==set(names),'source functions absent '+str(names))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env);return env

def sup_context(args,cfg):
    S=Path(args.suppack);release=load(I/'RELEASE_MANIFEST.json');plan=load(verify(I/'TIMING_PLAN.json','6f25dab26fe07df53decbeac643f538cb3f21dd23422433c58b96acf8f1a8caa'))
    wrapper=imp(verify(I/'kh_nearest_shooting_v2.py',plan['script']['sha256']),'kh_sup_wrapper')
    # Load exact three neural sources using the historical wrapper's own builder.
    source_map={k:verify(S/'neural'/Path(rel).name,h) for k,(rel,h) in wrapper.NEURAL_FILES.items()}
    wrapper.sr=types.SimpleNamespace(module=imp)
    wrapper.neural_sources=lambda:{k:dict(path=str(p),sha256=sha(p)) for k,p in source_map.items()}
    wrapper._NEURAL_CACHE=None
    # Historical select() is used verbatim, not a reconstruction of its algorithm.
    rt=verify(S/'kh_test_two_routers_v2.py',release['outputs']['PROVENANCE/kh_test_two_routers_v2.py'])
    renv={'TOL':release['eligibility_tolerance'],'require':need}
    ast_functions(rt,['cover','center2','area','anchor2','select'],renv)
    reg=read(verify(I/'MODEL_REGISTRY.csv',release['registry_sha256']));bounds=('mach_min','mach_max','alpha_min','alpha_max')
    charts={r['parent']:tuple(float(r[k]) for k in bounds) for r in reg if r['atlas']=='REFERENCE'}
    anchors=defaultdict(list)
    for r in read(verify(S/'ANCHOR_COORDINATES.csv',release['outputs']['ANCHOR_COORDINATES.csv'])): anchors[r['parent']].append((float(r['Mach']),float(r['alpha'])))
    need(len(charts)==len(anchors)==17 and sum(map(len,anchors.values()))==358 and len(set().union(*(set(x) for x in anchors.values())))==246,'anchor population')
    def route(m,a,e):return renv['select']('NEAREST_ANCHOR',(m,a),charts,anchors,tuple(release['distance_scales']))[0]
    oldroutes=unique(read(verify(I/'ROUTING_2000.csv',release['outputs']['ROUTING_2000.csv'])),lambda r:r['target_id'])
    old=unique(read(verify(S/f'POINTWISE_{cfg}_2000.csv',release['outputs'][f'POINTWISE_{cfg}_2000.csv'])),lambda r:r['target_id'])
    refs=unique(read(verify(S/'REF2000_CLASSICAL_2000.csv',release['ref2000_sha256'])),lambda r:r['target_id'])
    jobs={j['parent']:j for j in plan['jobs'] if j['atlas']==cfg};need(len(jobs)==17 and len(old)==len(oldroutes)==len(refs)==2000,'sup population')
    ckhs=registry('T1_CHECKPOINT_VERIFICATION.csv','SUPERSONIC',cfg);cfhs=registry('T1_CONFIG_VERIFICATION.csv','SUPERSONIC',cfg)
    checkpoints={};configs={}
    for c,j in jobs.items():
        d=j['model']['checkpoint'];need(d['sha256']==ckhs[c],'plan checkpoint drift')
        # Original exact path first, explicit alternative root only if supplied.
        paths=[Path(d['path'])]
        if args.supmodelroot: paths.append(Path(args.supmodelroot)/'01_CHECKPOINTS'/cfg/c/'selected_checkpoint.pt')
        matches=[p for p in paths if p.is_file() and sha(p)==ckhs[c]];need(matches,f'No SHA-verified checkpoint {cfg}/{c}: {paths}')
        checkpoints[c]=matches[0];configs[c]=load(verify(S/'configs'/cfg/c/'resolved_config.json',cfhs[c]))
    dt=verify(I/'time_direct_pinn.py','4e72e8a75439b0bab83cc59dd19fea45b35191477187d7fa96dd4bf84ee12009')
    need(hashlib.sha256(dt.read_text().strip().encode()).hexdigest()==wrapper.SOURCE_DIGESTS['time_direct_pinn.py'],'worker normalized source SHA')
    tree=ast.parse(dt.read_text());worker=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='worker');predict_node=next(n for n in worker.body if isinstance(n,ast.FunctionDef) and n.name=='predict')
    scorer=verify(I/'shooting_modal_fix1.py',plan['modal_scoring_script']['sha256']);scoreenv=ast_functions(scorer,['score'],{'np':np,'math':math,'req':need})
    def build(c):
        config=configs[c];model=wrapper.frozen_build_model(config,c)
        ck=torch.load(checkpoints[c],map_location='cpu',weights_only=False);need(ck['config']==config,'checkpoint/config mismatch');model.load_state_dict(ck['model_state_dict'],strict=True);model.cpu().eval()
        dtype=next(model.parameters()).dtype;mapping=wrapper.frozen_y_to_xi();direct=config.get('modal_representation') in ('p_grad','p_scaled');need(direct==(c=='PINN_02'),'representation drift')
        env=dict(np=np,torch=torch,GRID=GRID,time=time,req=need,model=model,dtype=dtype,y_to_xi=mapping,direct=direct)
        exec(compile(ast.Module(body=[predict_node],type_ignores=[]),str(dt),'exec'),env)
        def full(r):
            cr,ci,p,q,_=env['predict']({'alpha':r['a'],'Mach':r['m']});return cr,ci,p,q
        def spectral(r):
            with torch.no_grad():
                a=torch.tensor([[r['a']]],dtype=dtype);m=torch.tensor([[r['m']]],dtype=dtype);cr,ci=model.get_spectrum(a,m);return float(cr.item()),float(ci.item())
        # The canonical routine's internal spectral/modal timestamps provide
        # disjoint phases; a separate call is measured, not subtracted.
        def modal(r):
            _,_,p,q,t=env['predict']({'alpha':r['a'],'Mach':r['m']});return p,q,t['modal_seconds']
        return full,spectral,modal
    points=[]
    for tid,r in sorted(oldroutes.items(),key=lambda x:int(x[0])):
        m,a=float(r['Mach']),float(r['alpha']);c=route(m,a,None);o=old[tid]
        need(c==r['parent']==o['parent'] and c in ckhs and o['checkpoint_sha256']==ckhs[c],'sup route drift '+tid)
        need(float(o['Mach'])==m and float(o['alpha'])==a,'sup coordinate drift')
        diff=max(float(o['cr_abs_error'])/.01,float(o['ci_abs_error'])/.01,float(o['cr_relative_error'])/.1,float(o['ci_relative_error'])/.1,float(o['omega_i_abs_error'])/.002,float(o['p_rel_l2'])/.35,(1-float(o['dp_overlap']))/.2)
        points.append(dict(id=tid,m=m,a=a,e=None,u=m,v=a/release['distance_scales'][1],expert=c,difficulty=diff,old=o))
    def validate(r,value):
        cr,ci,p,q=value;tid=r['id'];o=r['old'];ref=refs[tid]
        need(max(abs(cr-float(o['cr_pred'])),abs(ci-float(o['ci_pred'])))<=1e-6,'sup spectral drift '+tid)
        candidates=[Path(plan['reference']['path']).parent/ref['mode_file'],S/'modes'/Path(ref['mode_file']).name]
        if args.suprefroot: candidates.insert(0,Path(args.suprefroot)/ref['mode_file'])
        mode=next((p for p in candidates if p.is_file() and sha(p)==ref['mode_sha256']),None)
        need(mode is not None,f'No verified reference mode for {tid}: {candidates}')
        need(ref['mode_sha256']==o['mode_sha256'],'ref mode receipt drift')
        result=scoreenv['score'](p,q,mode);vals=[abs(float(result[k])-float(o[k])) for k in ('p_rel_l2','p_overlap','dp_overlap')]
        need(all(math.isclose(float(result[k]),float(o[k]),abs_tol=1e-5,rel_tol=2e-5) for k in ('p_rel_l2','p_overlap','dp_overlap')),'sup modal metric drift '+tid)
        dr,di=abs(cr-float(ref['cr'])),abs(ci-float(ref['ci']));s5=dr<=.01 and di<=.01 and dr/max(abs(float(ref['cr'])),.05)<=.1 and di/max(abs(float(ref['ci'])),.05)<=.1 and r['a']*di<=.002
        need(result['mask_n']==int(o['mask_n']) and result['modal_pass']==int(o['modal_pass']) and s5==flag(o['s5_pass']) and (s5 and bool(result['modal_pass']))==flag(o['joint_pass']),'sup classification drift '+tid)
        return max(vals)
    provenance={'router_sha256':sha(rt),'wrapper_sha256':sha(wrapper.__file__),'worker_sha256':sha(dt),'scorer_sha256':sha(scorer),'neural_sources':{k:sha(p) for k,p in source_map.items()},'checkpoint_sha256':ckhs,'configuration_sha256':cfhs,'verified_routes':2000}
    return points,route,build,validate,provenance

def worker(args):
    cfg=CONFIGS[args.index];out=Path(args.out);need(not out.exists(),'refusing overwrite')
    runtime=setup_runtime();t=time.perf_counter_ns()
    ctx=sub_context if args.index<9 else sup_context
    points,route,build,validate,prov=ctx(args,cfg)
    panel=select_panel(points) if args.phase=='pilot' else sorted(points,key=lambda r:r['id'])
    if args.index>=9 and args.phase=='pilot':
        need([r['id'] for r in panel]==load(Path(args.suppack)/'PILOT_SELECTION.json')[cfg],'sup pilot selection differs from Mac freeze')
    # Phase 'full' is explicit, never automatically submitted. All routes/expert
    # assignments are frozen before new latency observations.
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'SELECTION.json',{'configuration':cfg,'phase':args.phase,'selection':[dict(id=r['id'],expert=r['expert'],Mach=r['m'],alpha=r['a'],eta=r['e'],difficulty=r['difficulty']) for r in panel]})
    dump(out/'PROVENANCE.json',prov);dump(out/'RUNTIME.json',runtime)
    prep=elapsed(t);t=time.perf_counter_ns()
    models={c:build(c) for c in sorted({r['expert'] for r in points})};loading=elapsed(t)
    # All active experts preloaded, warm each with its own archived point.
    t=time.perf_counter_ns();witness={r['expert']:r for r in points}
    for c,model in models.items():
        for _ in range(5): model[0](witness[c])
    warmup=elapsed(t)
    maxdiff=0.;rows=[]
    def all_output(r):
        c=route(r['m'],r['a'],r['e']);return c,models[c][0](r)
    for i,r in enumerate(panel):
        c=r['expert'];full,spectral,modal=models[c]
        # Compare standalone components with untouched full call before timers.
        value=full(r);cs=spectral(r);md=modal(r);p,q=md[:2]
        need(max(abs(cs[0]-value[0]),abs(cs[1]-value[1]))<=1e-10,'spectral component mismatch')
        need(np.array_equal(p,value[2]) and np.array_equal(q,value[3]),'modal component mismatch')
        need(p.shape==q.shape==(241,) and np.isfinite(p).all() and np.isfinite(q).all(),'invalid fields')
        diff=validate(r,value);maxdiff=max(maxdiff,diff)
        for rep in range(args.repeats):
            t=time.perf_counter_ns();chosen,res=all_output(r);total=elapsed(t)
            need(chosen==c and res[0]==value[0] and res[1]==value[1] and np.array_equal(res[2],p) and np.array_equal(res[3],q),'timed reproduction drift '+r['id'])
            t=time.perf_counter_ns();chosen=route(r['m'],r['a'],r['e']);routing=elapsed(t);need(chosen==c,'routing drift')
            t=time.perf_counter_ns();seed_expert=route(r['m'],r['a'],r['e']);seed_value=models[seed_expert][1](r);seed_total_s=elapsed(t);need(seed_expert==c and seed_value==cs,'seed prediction drift')
            t=time.perf_counter_ns();ss=spectral(r);spectral_s=elapsed(t);need(ss==cs,'spectral drift')
            t=time.perf_counter_ns();mm=modal(r);modal_s=elapsed(t) if args.index<9 else mm[2]
            need(np.array_equal(mm[0],p) and np.array_equal(mm[1],q),'modal drift')
            rows.append(dict(config=cfg,id=r['id'],expert=c,rep=rep,total_s=total,routing_s=routing,spectral_s=spectral_s,modal_s=modal_s,seed_total_s=seed_total_s,joint_success=flag(r['old']['joint_success' if args.index<9 else 'joint_pass'])))
        if (i+1)%16==0:print('POINT_PASS',i+1,len(panel),cfg,flush=True)
    p=out/'TIMINGS.jsonl'
    with p.open('x') as f:
        for row in rows:f.write(json.dumps(row,allow_nan=False)+'\n')
    dump(out/'COMPLETE.json',dict(status='PASS',configuration=cfg,phase=args.phase,n_points=len(panel),n_repeats=args.repeats,n_rows=len(rows),median_total_ms=1000*statistics.median(r['total_s'] for r in rows),max_modal_metric_difference=maxdiff,preparation_s=prep,model_loading_s=loading,warmup_s=warmup,active_experts=len(models),timings_sha256=sha(p),selection_sha256=sha(out/'SELECTION.json'),new_spectral_searches=0,new_training=0))
    print('T1_TASK_PASS',cfg,len(panel),len(rows),flush=True)

def summarize(args):
    root=Path(args.out);allrows=[];reports={}
    for i,cfg in enumerate(CONFIGS):
        d=root/f'task_{i}'
        if not (d/'COMPLETE.json').is_file():
            print('MISSING_COMPLETE',cfg);continue
        receipt=load(d/'COMPLETE.json');runtime=load(d/'RUNTIME.json')
        need(receipt['status']=='PASS' and receipt['configuration']==cfg and receipt['phase']==args.phase,'invalid receipt '+cfg)
        n=64 if args.phase=='pilot' else 2000;nr=receipt['n_repeats']
        need(n==receipt['n_points'] and nr==args.repeats and receipt['new_training']==receipt['new_spectral_searches']==0,'population drift '+cfg)
        need(runtime['cpu']==CPU and len(runtime['affinity'])==1 and runtime['torch_threads']==runtime['torch_interop_threads']==1 and all(v=='1' for v in runtime['threads'].values()),'runtime drift '+cfg)
        sel=load(verify(d/'SELECTION.json',receipt['selection_sha256']))['selection'];expected={(r['id'],r['expert'],rep) for r in sel for rep in range(nr)}
        rows=[json.loads(line) for line in verify(d/'TIMINGS.jsonl',receipt['timings_sha256']).read_text().splitlines() if line.strip()]
        keys={(r['id'],r['expert'],r['rep']) for r in rows}
        need(len(rows)==len(keys)==n*nr==receipt['n_rows'] and keys==expected and all(r['config']==cfg for r in rows),'timing population drift '+cfg)
        allrows.extend(rows);reports[cfg]=receipt
        print('TASK_PASS',cfg,'N',n,'REPS',nr,'MEDIAN_MS',receipt['median_total_ms'])
    if len(reports)!=12:
        print('PARTIAL',len(reports),'/12; completed groups only, no global PASS')
    def quant(v,q):
        v=sorted(v);x=(len(v)-1)*q;a=int(x);return v[a]+(x-a)*(v[min(a+1,len(v)-1)]-v[a])
    def stats(v):
        need(all(math.isfinite(x) and x>=0 for x in v),'invalid timing')
        return dict(n=len(v),mean=statistics.mean(v),median=statistics.median(v),p95=quant(v,.95),p99=quant(v,.99),max=max(v))
    result={}
    for group in ('SUBSONIC','SUPERSONIC'):
        rows=[r for r in allrows if (r['config'].startswith('N'))==(group=='SUBSONIC')]
        if not rows:continue
        result[group]={}
        for f in ('total_s','routing_s','spectral_s','modal_s','seed_total_s'):
            by=defaultdict(list)
            for r in rows:by[(r['config'],r['id'])].append(r[f]*1000)
            med=[statistics.median(v) for v in by.values()]
            result[group][f]={'point_medians_ms':stats(med),'raw_ms':stats([1000*r[f] for r in rows])}
            if args.repeats>1:
                result[group][f]['repeat_cv_percent']=stats([100*statistics.stdev(v)/statistics.mean(v) for v in by.values()])
        print(group,json.dumps(result[group],indent=2))
    print('T1_CONSOLIDATION', 'PASS' if len(reports)==12 else 'PARTIAL', 'REPETITIONS',len(allrows))
    if args.summary:
        dump(Path(args.summary),dict(phase=args.phase,complete_configurations=len(reports),results=result,receipts=reports))

def selftest():
    rows=[dict(id=str(i),expert=str(i%50),u=i/2000,v=(i%37)/37,difficulty=(i%17)/17) for i in range(2000)]
    x=select_panel(rows);need(len(x)==64 and len({r['expert'] for r in x})==50 and x==select_panel(rows),'selection test')
    y=[dict(r,expert=str(int(r['id'])%17)) for r in rows];z=select_panel(y);need(len(z)==64 and len({r['expert'] for r in z})==17 and z==select_panel(y),'sup selection test')
    print('SYNTHETIC_SELECTION_PASS 64/64 for both 50 and 17 experts; no scientific inference')

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['selftest','worker','summarize']);p.add_argument('--index',type=int);p.add_argument('--phase',choices=['pilot','full'],default='pilot');p.add_argument('--repeats',type=int,default=7);p.add_argument('--out');p.add_argument('--overlay');p.add_argument('--subroot');p.add_argument('--suppack');p.add_argument('--supmodelroot');p.add_argument('--suprefroot');p.add_argument('--summary');a=p.parse_args()
    if a.stage=='selftest': selftest();return
    if a.stage=='summarize': need(a.out,'--out required');summarize(a);return
    need(a.index is not None and 0<=a.index<12 and a.out and a.repeats>0,'arguments');need(a.phase!='pilot' or a.repeats==7,'pilot requires 7 repeats');worker(a)
if __name__=='__main__':main()
