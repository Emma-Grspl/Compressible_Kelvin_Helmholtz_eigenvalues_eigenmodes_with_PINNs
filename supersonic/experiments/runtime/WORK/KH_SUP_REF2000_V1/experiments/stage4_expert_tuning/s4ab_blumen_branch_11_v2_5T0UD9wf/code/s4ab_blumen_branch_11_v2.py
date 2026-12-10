#!/usr/bin/env python3
"""V2 read-only Blumen-anchored two-route continuation, with tested modal interface.

Local convergence alone is insufficient for global branch identification. This
program checks two independent paths from verified M=1.1 Blumen V1 seeds, phase-
invariant modal overlap on EVERY numerical step, reverse closure, independent
strict-grid convergence at endpoints, and nearby digitized Blumen contours
where geometrically evaluable. It NEVER edits any reference or model.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, math, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd

IDS=(66,67,68,69,70,150,151,152,157,158,159)
S4_REL='KH_SUP_REF2000_V1/experiments/stage4_expert_tuning'
INSP='s4ab_unconfirmed_11_v1_6fikpgFt'
REFRUN='blumen_ref2000_196_198_S4AB_v1_3fxI3pAI'
M_STEP=.0075
A_STEP=.0025
Z_STEP=.015
MIN_OVERLAP=.95
MAX_ADAPT=6
MAX_STEP_POINTS=160
SPECTRAL_COMPONENT_TOL=1e-7
CROSS_ROUTE_TOL=1e-5
REVERSE_TOL=1e-5
MATCH_REFERENCE_TOL=1e-4
DIFFER_REFERENCE_TOL=1e-3
BLUMEN_CONTOUR_TOL=.01


def need(x,msg):
    if not x:raise RuntimeError('STOP: '+msg)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def readj(p):return json.loads(Path(p).read_text())


def jsonnew(p,data):
    with Path(p).open('x',encoding='utf8') as f:
        json.dump(data,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False,default=str)
        f.write('\n')


def loadmodule(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    need(spec is not None and spec.loader is not None,'cannot import '+str(path))
    obj=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=obj
    spec.loader.exec_module(obj)
    return obj


def root(x):return complex(float(x['cr']),float(x['ci']))


def cdict(z):return {'cr':float(z.real),'ci':float(z.imag)}


def paths(work):
    s4=work/S4_REL
    src=s4/INSP
    ref=s4/REFRUN
    baseroot=work/'KH_SUP_REF2000_V1'
    files={
        'inspection':src/'04_UNCONFIRMED_11.csv',
        'num_summary':src/'07_NUMERICAL_SUMMARY.json',
        'numerical_csv':src/'06_NUMERICAL_QUALIFICATION_11.csv',
        'corrected_reference':ref/'03_REF2000_CORRECTED_ID196_198.csv',
        'fixed_failures':ref/'10_FAILURES_GT5_FIXED_NORMALIZATION.csv',
        'v1':s4/'tools/blumen_continuation_v1.py',
        'v3':s4/'tools/blumen_modal_continuity_v3.py',
        'v4':s4/'classical_A2_Blumen_extension_v4/blumen_extension_v4.py',
        'v1_result':s4/'classical_A2_Blumen_continuation_v1/01_CONTINUATION.json',
        'p3':baseroot/'experiments/baseline/campaign/p3_branch_modal_qual_v1/scripts/kh_sup_p3_branch_modal_qual_v1.py',
        'production':baseroot/'experiments/baseline/campaign/p1_calibration_v1/code/configs/production/classical/dense_supersonic_campaign_config.json',
    }
    for key,p in files.items():need(p.is_file(),f'missing {key}: {p}')
    return s4,files


def inputs(work):
    s4,files=paths(work)
    lcl=readj(files['num_summary'])
    need(lcl.get('n_original_locally_numeric_pass')==11 and lcl.get('branch_certificates')==0,
         'local numerical audit not verified or unexpectedly certified')
    df=pd.read_csv(files['inspection'],keep_default_na=False)
    need(len(df)==11 and sorted(map(int,df.target_id))==list(IDS),'target IDs/rows differ')
    for a in ('Mach','alpha','cr','ci'):
        need(np.isfinite(df[a].to_numpy(float)).all(),'nonfinite '+a)
    ref=pd.read_csv(files['corrected_reference'])
    need(len(ref)==2000 and ref.target_id.is_unique,'expected 2000 refs')
    for r in df.itertuples():
        orig=ref[ref.target_id==int(r.target_id)]
        need(len(orig)==1 and all(abs(float(getattr(orig.iloc[0],k))-float(getattr(r,k)))<1e-10 for k in ('Mach','alpha','cr','ci')),
             f'target {r.target_id} changed between local audit and reference')
    # Coordinate labels of the certified original digitized Blumen benchmark.
    v1=loadmodule('blumen_v1_input_check',files['v1'])
    b=v1.anchor(s4)
    for key,p in [('blumen_ci',Path(b['blumen_dir'])/'ci_datasets.csv'),
                  ('blumen_cr',Path(b['blumen_dir'])/'cr_datasets.csv')]:
        need(p.is_file(),key+' data missing')
        files[key]=p
    need(sha(files['blumen_ci'])==b['blumen_ci_csv_sha256'],'Blumen ci source drift')
    need(sha(files['blumen_cr'])==b['blumen_cr_csv_sha256'],'Blumen cr source drift')
    return df,s4,files,b


def make_manifest(work,out):
    df,s4,files,b=inputs(work)
    need(out.parent.resolve()==s4.resolve() and out.is_dir(),'out not fresh Stage4 directory')
    files['launcher']=Path(__file__).resolve()
    return {'pipeline_version':'KH_SUP_S4AB_BLUMEN_BRANCH_11_V2',
            'model':'S4_AB_combined/new_baseline_complete',
            'method':'Two independent parameter-space routes from certified Blumen V1; modal overlap every step; reverse closure; endpoint spectral/modal qualification; optional independent digitized Blumen contours',
            'ids':list(IDS),'blumen_anchor_M':1.1,'blumen_anchor_alpha':b['alpha_start'],
            'files':{k:{'path':str(v),'sha256':sha(v)} for k,v in files.items()},
            'constants':{'M_step':M_STEP,'alpha_step':A_STEP,'max_complex_step':Z_STEP,'overlap_min':MIN_OVERLAP,
                         'cross_route_tol':CROSS_ROUTE_TOL,'reverse_tol':REVERSE_TOL,
                         'reference_match_tol':MATCH_REFERENCE_TOL,'blumen_contour_tol':BLUMEN_CONTOUR_TOL},
            'training':False,'edit_reference':False}


def validate_manifest(work,out):
    m=readj(out/'00_INPUT_MANIFEST.json')
    current=make_manifest(work,out)
    need(current==m,'source checksum/path/config changed since preflight; STOP')
    return m


class Engine:
    def __init__(self,work,out):
        self.work,self.out=work,out
        _,s4,files,b=inputs(work)
        self.s4=s4;self.files=files;self.benchmark=b
        v4=loadmodule('s4ab_b11_v4',files['v4'])
        v1,v3,old,*_=v4.certified_inputs(s4)
        need(len(old)==35 and all(p['spectral']['pass'] for p in old),
             'Blumen V1 frozen continuation not certified')
        need(abs(float(old[0]['alpha'])-b['alpha_start'])<1e-9,'Blumen V1 origin mismatch')
        base,*_=v1.sources(s4)
        science=v1.load_science(base)
        self.v1,self.v3,self.v4=v1,v3,v4
        self.helper,self.config,self.campaign,self.audit,self.modal,self.settings,self.prod=science
        self.old=old
        self._strictmodal={}
        self._maxsteps=0

    def strictmode(self,node):
        key=(float(node['M']),float(node['alpha']),float(node['cr']),float(node['ci']))
        if key in self._strictmodal:return self._strictmodal[key]
        # Explicit Mach argument: V4 originated as an M=1.1-only helper.
        settings=[q for q in self.config['modal_settings'] if q['id']=='modal_strict']
        need(len(settings)==1,'missing/duplicate modal_strict config')
        cfg=dict(self.prod);cfg.update(settings[0])
        arr,metrics=self.modal.reconstruct_mode(
            row=pd.Series({'alpha':key[1],'cr':key[2],'ci':key[3],'matching_y':1.0}),
            Mach=key[0],config=cfg)
        checks={k:float(metrics[k]) for k in (
            'gamma_mismatch_at_match','mu_left','mu_right',
            'left_far_amplitude','right_far_amplitude')}
        need(all(math.isfinite(x) for x in checks.values()),'nonfinite strict mode quality')
        need(checks['gamma_mismatch_at_match']<=1e-6,'strict mode gamma mismatch')
        need(min(checks['mu_left'],checks['mu_right'])>0,'strict mode nondecaying')
        need(max(checks['left_far_amplitude'],checks['right_far_amplitude'])<=1e-5,
             'strict mode far-field amplitude too high')
        y,p=self.v3.get_mode_arrays(arr)
        self._strictmodal[key]={'y':y,'p':p}
        if len(self._strictmodal)>12:
            first=next(iter(self._strictmodal));del self._strictmodal[first]
        # V3.pair_metrics requires the normalized {'y':..., 'p':...} mapping,
        # NOT the original reconstruct_mode table (which may expose p_real/p_imag).
        return self._strictmodal[key]

    def overlap(self,n1,n2):
        pair=self.v3.pair_metrics(self.strictmode(n1),self.strictmode(n2),20)
        ov=float(pair['direct']['overlap'])
        need(math.isfinite(ov),'modal overlap nonfinite')
        return ov

    def L50(self,M,a,z):
        self.v1.MACH=float(M)
        got,_=self.v1.root_from(self.helper,self.campaign,self.settings,self.prod,float(a),complex(z))
        need(got is not None,f'no L50 numerical root M={M} alpha={a}')
        need(float(got['residual'])<=1e-8 and float(got['ci'])>0,'L50 residual or growth unacceptable')
        return {'M':float(M),'alpha':float(a),'cr':float(got['cr']),
                'ci':float(got['ci']),'residual':float(got['residual'])}

    def step(self,previous,M,a,depth=0):
        # Refuse unnoticed root swaps; adapt before accepting any checkpoint.
        error=''
        try:
            z=root(previous)
            got=self.L50(M,a,z)
            jump=abs(root(got)-z)
            need(jump<=Z_STEP,f'eigenvalue jump {jump:.4g} > {Z_STEP}')
            overlap=self.overlap(previous,got)
            need(overlap>=MIN_OVERLAP,f'modal overlap {overlap:.6f} < {MIN_OVERLAP}')
            got['overlap_prev']=float(overlap)
            got['abs_delta_c']=float(jump)
            return [got]
        except Exception as ex:
            error=f'{type(ex).__name__}: {str(ex)[:240]}'
        dm=abs(float(previous['M'])-float(M))
        da=abs(float(previous['alpha'])-float(a))
        if depth>=MAX_ADAPT or (dm<1e-8 and da<1e-9):
            raise RuntimeError(f'adaptive step failed depth={depth} M={M:.9g} a={a:.10g}: {error}')
        midM=(float(previous['M'])+float(M))/2
        mida=(float(previous['alpha'])+float(a))/2
        first=self.step(previous,midM,mida,depth+1)
        second=self.step(first[-1],M,a,depth+1)
        return first+second

    def leg(self,previous,M,a):
        m0=float(previous['M']);a0=float(previous['alpha'])
        count=max(1,math.ceil(abs(M-m0)/M_STEP),math.ceil(abs(a-a0)/A_STEP))
        need(count<=60,'leg too long')
        points=[];now=previous
        for i in range(1,count+1):
            destM=m0+(M-m0)*i/count
            desta=a0+(a-a0)*i/count
            new=self.step(now,destM,desta)
            points.extend(new);now=new[-1]
            self._maxsteps+=len(new)
            need(self._maxsteps<MAX_STEP_POINTS*4,'too many adaptive steps')
        return points

    def endpoint_check(self,node):
        M=float(node['M']);a=float(node['alpha'])
        self.v1.MACH=M
        sp=self.v1.qualify(self.helper,self.campaign,self.settings,self.prod,a,node)
        need(sp['pass'],'endpoint spectral strict grids failed '+str(sp['issues']))
        # Full endpoint modal audit with explicit Mach and an independent strict/nominal comparison.
        arrays={};details={};issues=[]
        for setting in self.config['modal_settings']:
            name=setting['id'];cfg=dict(self.prod);cfg.update(setting)
            arr,metrics=self.modal.reconstruct_mode(
                row=pd.Series({'alpha':a,'cr':node['cr'],'ci':node['ci'],'matching_y':1.0}),
                Mach=M,config=cfg)
            vals={k:float(metrics[k]) for k in (
                'gamma_mismatch_at_match','mu_left','mu_right',
                'left_far_amplitude','right_far_amplitude')}
            arrays[name]=arr;details[name]=vals
            if (not all(math.isfinite(x) for x in vals.values()) or
                vals['gamma_mismatch_at_match']>1e-6 or
                min(vals['mu_left'],vals['mu_right'])<=0 or
                max(vals['left_far_amplitude'],vals['right_far_amplitude'])>1e-5):
                issues.append('mode gate '+name)
        if 'modal_strict' in arrays and 'modal_nominal' in arrays:
            comparisons=self.audit.modal_errors(arrays,self.config)
            match=next((x for x in comparisons if x.get('modal_setting')=='modal_nominal'),None)
            if match is None:issues.append('missing nominal-vs-strict comparison')
            else:
                l2=float(match['p_rel_l2_core'])
                details['nominal_strict_core_rel_l2']=l2
                if not math.isfinite(l2) or l2>1e-3:issues.append('modal core L2 >1e-3')
        else:issues.append('missing nominal or strict mode')
        need(not issues,'endpoint nominal/strict modal gates failed '+str(issues))
        return {'spectral':sp,'modal':{'pass':True,'details':details}}

    def route(self,seed,M,a,order):
        mid=(M,float(seed['alpha'])) if order=='M_FIRST' else (float(seed['M']),a)
        path=[dict(seed)]
        path+=self.leg(path[-1],*mid)
        self.endpoint_check(path[-1])
        path+=self.leg(path[-1],M,a)
        endpoint=path[-1]
        tests=self.endpoint_check(endpoint)
        return path,tests

    def reverse(self,path):
        # Independent numerical shooting back from the target along the first path.
        current=dict(path[-1]);ovmin=1.; maxdelta=0.
        for older in reversed(path[:-1]):
            steps=self.step(current,float(older['M']),float(older['alpha']))
            ovmin=min(ovmin,*(x['overlap_prev'] for x in steps))
            current=steps[-1]
            maxdelta=max(maxdelta,abs(root(current)-root(older)))
            need(abs(root(current)-root(older))<=1e-5,
                 'reverse mismatch at intermediate waypoint')
        backdiff=abs(root(current)-root(path[0]))
        need(backdiff<=REVERSE_TOL,'reverse did not return to trusted Blumen V1 seed')
        return {'return_abs_complex_error':float(backdiff),
                'max_trajectory_eigenvalue_difference':float(maxdelta),
                'min_modal_overlap':float(ovmin)}

    def physical_contour(self,endpoint):
        # Independent digitized historical figure is graphical, not exact data.
        M=float(endpoint['M']);a=float(endpoint['alpha'])
        curves=self.v1.xy_contours(self.files['blumen_ci'])
        prospects=[]
        for key,points in curves.items():
            try:level=float(key)
            except ValueError:continue
            for crossing in self.v1.crossings(points,M):
                if .05<=crossing<=.36 and abs(crossing-a)<=.04:
                    prospects.append((abs(crossing-a),key,float(level),float(crossing)))
        if not prospects:
            return {'status':'NOT_EVALUABLE','reason':'no nearby unambiguous digitized ci contour at this Mach'}
        prospects.sort()
        for _,label,level,crossing in prospects:
            # Avoid ambiguous multiple crossings on one contour at fixed Mach.
            n=sum(1 for x in self.v1.crossings(curves[label],M) if .05<=x<=.36)
            if n!=1:continue
            try:
                trace=self.leg(endpoint,M,crossing)
                sampled=trace[-1]
                self.endpoint_check(sampled)
                delta=abs(float(sampled['ci'])-level)
                return {'status':'PASS' if delta<=BLUMEN_CONTOUR_TOL else 'DISAGREEMENT',
                        'contour_ci_level':level,'contour_alpha':crossing,'numerical_ci':float(sampled['ci']),
                        'abs_ci_error':float(delta),'contour_label':label,
                        'graphical_tolerance':BLUMEN_CONTOUR_TOL}
            except Exception as exc:
                return {'status':'NUMERICALLY_UNAVAILABLE','contour_label':label,'error':str(exc)[:300]}
        return {'status':'NOT_EVALUABLE','reason':'ambiguous digitized contour crossings'}


def target(engine,r):
    tid=int(r.target_id);M=float(r.Mach);a=float(r.alpha)
    oldroot=complex(float(r.cr),float(r.ci))
    seed_pt=min(engine.old,key=lambda p:abs(float(p['alpha'])-a))
    seed={'M':1.1,'alpha':float(seed_pt['alpha']),'cr':float(seed_pt['cr']),
          'ci':float(seed_pt['ci']),'residual':0.}
    rec={'target_id':tid,'Mach':M,'alpha':a,
         'original_reference':cdict(oldroot),'certified_seed':seed,
         'original_reference_modified':False,'status':'UNRESOLVED'}
    try:
        engine._maxsteps=0
        a_path,a_quality=engine.route(seed,M,a,'M_FIRST')
        rec['route_M_FIRST']={'n_steps':len(a_path)-1,'end':a_path[-1],
                              'min_modal_overlap':min(x['overlap_prev'] for x in a_path[1:]),
                              'max_abs_complex_step':max(x['abs_delta_c'] for x in a_path[1:]),
                              'quality':a_quality,
                              'trajectory':[{k:float(x[k]) for k in ('M','alpha','cr','ci')} for x in a_path]}
        b_path,b_quality=engine.route(seed,M,a,'ALPHA_FIRST')
        rec['route_ALPHA_FIRST']={'n_steps':len(b_path)-1,'end':b_path[-1],
                                 'min_modal_overlap':min(x['overlap_prev'] for x in b_path[1:]),
                                 'max_abs_complex_step':max(x['abs_delta_c'] for x in b_path[1:]),
                                 'quality':b_quality,
                                 'trajectory':[{k:float(x[k]) for k in ('M','alpha','cr','ci')} for x in b_path]}
        zA=root(a_path[-1]);zB=root(b_path[-1])
        route_error=abs(zA-zB)
        route_overlap=engine.overlap(a_path[-1],b_path[-1])
        rec['cross_route']={'eigenvalue_abs_difference':float(route_error),
                            'mode_core20_direct_overlap':float(route_overlap)}
        need(route_error<=CROSS_ROUTE_TOL and route_overlap>=MIN_OVERLAP,
             'two independent path endpoints disagree or modes inconsistent')
        rec['reverse_closure']=engine.reverse(a_path)
        rec['contour_check']=engine.physical_contour(a_path[-1])
        if rec['contour_check']['status']=='DISAGREEMENT':
            raise RuntimeError('independent digitized Blumen contour disagrees; needs scientific review')
        rec['tracked_branch']={**cdict(zA),'locally_spectral_modal_qualified':True,
                               'two_paths_agree':True,'reverse_path_closes':True}
        d=abs(oldroot-zA)
        mirrored=abs(-oldroot.conjugate()-zA)
        rec['original_comparison']={'eigenvalue_abs_distance':float(d),
                                     'mirror_symmetry_quotient_diagnostic_only':float(min(d,mirrored)),
                                     'mirror_is_closer':bool(mirrored<d)}
        if d<=MATCH_REFERENCE_TOL:
            orig={'M':M,'alpha':a,'cr':float(r.cr),'ci':float(r.ci)}
            orig_mode_overlap=engine.overlap(a_path[-1],orig)
            rec['original_comparison']['modal_core20_overlap']=float(orig_mode_overlap)
            if orig_mode_overlap>=MIN_OVERLAP:
                rec['status']='ORIGINAL_CONSISTENT_WITH_TRACKED_BLUMEN_BRANCH'
            else:
                rec['status']='AMBIGUOUS_MODAL_MISMATCH'
        elif mirrored<=MATCH_REFERENCE_TOL:
            rec['status']='AMBIGUOUS_MIRROR_SYMMETRY_NOT_ASSUMED'
        elif d>DIFFER_REFERENCE_TOL:
            rec['status']='ORIGINAL_DIFFERENT_FROM_TRACKED_BLUMEN_BRANCH'
        else:
            rec['status']='AMBIGUOUS_NUMERICAL_DISTANCE'
    except Exception as exc:
        rec['status']=('PIPELINE_ERROR' if isinstance(exc,(KeyError,AttributeError,TypeError,NameError,ImportError))
                       else 'UNRESOLVED_CONTINUATION')
        rec['exception']=type(exc).__name__+': '+str(exc)[:1300]
        rec['traceback_tail']=traceback.format_exc(limit=2)[-1800:]
    return rec



def smoke(work,out):
    """Fail fast on real historical V3 modal interface before the expensive 11 targets."""
    validate_manifest(work,out)
    eng=Engine(work,out)
    a=eng.old[0];b=eng.old[1]
    node_a={'M':1.1,'alpha':float(a['alpha']),'cr':float(a['cr']),'ci':float(a['ci'])}
    node_b={'M':1.1,'alpha':float(b['alpha']),'cr':float(b['cr']),'ci':float(b['ci'])}
    for node in (node_a,node_b):
        data=eng.strictmode(node)
        need(isinstance(data,dict) and set(('y','p')).issubset(data),
             'strictmode did not return normalized pressure arrays')
        need(len(data['y'])==len(data['p']) and len(data['y'])>=100,
             'incorrect normalized modal arrays')
    overlap=eng.overlap(node_a,node_b)
    need(overlap>=MIN_OVERLAP, f'historical V1/V3 neighboring modes fail overlap: {overlap}')
    # Reuse the cache to exercise the same code path as the actual continuation.
    overlap_cached=eng.overlap(node_a,node_b)
    need(abs(overlap-overlap_cached)<=1e-12,'modal cache changes overlap')
    print('SMOKE_MODAL_INTERFACE_V2=PASS',flush=True)
    print(f'HISTORICAL_V1_TWO_ADJACENT_OVERLAP={overlap:.9f}',flush=True)
    print('NO_REFERENCE_MODIFICATIONS=YES',flush=True)


def run(work,out):
    validate_manifest(work,out)
    df,s4,files,b=inputs(work)
    eng=Engine(work,out)
    resdir=out/'targets';resdir.mkdir(exist_ok=True)
    for i,r in enumerate(df.sort_values('target_id').itertuples(index=False),1):
        dest=resdir/f'ID{int(r.target_id):04d}_BRANCH.json'
        if dest.exists():
            prev=readj(dest)
            need(int(prev['target_id'])==int(r.target_id),'cached result mismatch')
            print(f'[EXISTS {i}/11] ID{int(r.target_id)} -> {prev["status"]}',flush=True)
            continue
        print(f'[BLUMEN BRANCH {i}/11] ID{int(r.target_id)} M={float(r.Mach):.9f} a={float(r.alpha):.9f}',flush=True)
        verdict=target(eng,r)
        jsonnew(dest,verdict)
        print(' ->',verdict['status'],verdict.get('exception',''),flush=True)
        if verdict['status']=='PIPELINE_ERROR':
            raise RuntimeError('ABORT: implementation/data interface error on ID'+str(int(r.target_id))+'; no false scientific verdict')
    print('BRANCH_V2_TARGET_RUN_COMPLETE=YES',flush=True)


def summarize(work,out):
    validate_manifest(work,out)
    df,_,_,_=inputs(work)
    records=[]
    for r in df.itertuples(index=False):
        p=out/'targets'/f'ID{int(r.target_id):04d}_BRANCH.json'
        need(p.is_file(),'missing result for '+str(r.target_id))
        x=readj(p)
        need(int(x['target_id'])==int(r.target_id),'mismatched result id')
        compare=x.get('original_comparison',{})
        contour=x.get('contour_check',{})
        route=x.get('cross_route',{})
        records.append({'target_id':int(r.target_id),'Mach':float(r.Mach),'alpha':float(r.alpha),
                        'original_cr':float(r.cr),'original_ci':float(r.ci),
                        'tracked_cr':x.get('tracked_branch',{}).get('cr',''),
                        'tracked_ci':x.get('tracked_branch',{}).get('ci',''),
                        'abs_eigenvalue_distance':compare.get('eigenvalue_abs_distance',''),
                        'mirror_symmetry_quotient_DIAGNOSTIC_ONLY':compare.get('mirror_symmetry_quotient_diagnostic_only',''),
                        'cross_route_delta':route.get('eigenvalue_abs_difference',''),
                        'cross_route_mode_overlap':route.get('mode_core20_direct_overlap',''),
                        'contour_status':contour.get('status',''),
                        'contour_ci_error':contour.get('abs_ci_error',''),
                        'status':x['status'],'file_sha256':sha(p)})
    res=pd.DataFrame(records)
    outcsv=out/'01_BRANCH_COMPARISON_11.csv'
    need(not outcsv.exists(),'output already generated')
    res.to_csv(outcsv,index=False)
    count=collections.Counter(x['status'] for x in records)
    report={'n':len(records),'counts':dict(count),
            'all_local_numerically_qualified_in_predecessor':True,
            'blumen_continuation_anchor':'digitized ci=0.1 at M=1.1 (V1 validated)',
            'scientific_caution':'These are strong numerical branch-continuity checks, not a formal global mathematical uniqueness proof. In crossing/degeneracy or missing contour coverage, a result may remain indeterminate.',
            'reference_corrections_authorized':0,'reference_corrections_written':0,
            'dataset':'S4_AB_combined, 2000 test points off 99 training anchors',
            'disputed_ids':list(IDS)}
    jsonnew(out/'02_BRANCH_SUMMARY_11.json',report)
    print('========== BLUMEN BRANCH QUALIFICATION ==========',flush=True)
    print(res[['target_id','Mach','alpha','status','abs_eigenvalue_distance','contour_status']].to_string(index=False),flush=True)
    print('SUMMARY:',out/'02_BRANCH_SUMMARY_11.json',flush=True)
    print('RESULTS:',outcsv,flush=True)
    print('REFERENCES_MODIFIEES=0 PINN_RELANCE=NON',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=('preflight','smoke','run','summary'))
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();work=a.work.resolve();out=a.out.resolve()
    if a.stage=='preflight':
        m=make_manifest(work,out)
        jsonnew(out/'00_INPUT_MANIFEST.json',m)
        print('BRANCH_V2_PREFLIGHT_OK=YES',flush=True)
        print('TARGETS:',','.join(map(str,IDS)),flush=True)
    elif a.stage=='smoke':smoke(work,out)
    elif a.stage=='run':run(work,out)
    else:summarize(work,out)

if __name__=='__main__':main()
