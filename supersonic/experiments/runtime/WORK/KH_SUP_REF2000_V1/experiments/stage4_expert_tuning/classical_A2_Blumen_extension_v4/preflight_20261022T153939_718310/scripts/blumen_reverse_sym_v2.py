#!/usr/bin/env python3
"""Independent reverse-path audit of Blumen continuation, allowing c -> -conj(c) symmetry.

Immutable V1 forward path is read-only. Reference eigenvalues are never seeds.
The result is a symmetry-quotient NUMERICAL audit, not global physical certification.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, sys
from pathlib import Path
from types import SimpleNamespace

VERSION='KH_SUP_S4_A2_BLUMEN_REVERSE_SYM_V2'
TOL=1e-5
MAX_STEP=0.015


def insist(cond, text):
    if not cond: raise RuntimeError('[STOP] '+text)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def readj(path):return json.loads(Path(path).read_text())

def write_new(path,obj):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')

def root(p):return complex(float(p['cr']),float(p['ci']))

def mirror(z):return -z.conjugate()

def quotient(z,w):return min(abs(z-w),abs(mirror(z)-w))

def load_v1(s4):
    source=s4/'tools/blumen_continuation_v1.py'
    insist(source.is_file(),'Missing historical V1 code')
    spec=importlib.util.spec_from_file_location('blumen_sym_v2_historical',source)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod,source

def inputs(s4):
    insist(s4.name=='stage4_expert_tuning','Unexpected Stage4 directory')
    v1out=s4/'classical_A2_Blumen_continuation_v1'
    v1,source=load_v1(s4)
    v1.verify(SimpleNamespace(s4=s4,out=v1out))
    file=v1out/'01_CONTINUATION.json'
    insist(file.is_file(),'V1 result missing')
    d=readj(file)
    insist(d.get('status')=='REVERSE_BRANCH_MISMATCH','Unexpected V1 status')
    f=d.get('forward',[])
    insist(len(f)==35,'Expected the reported 35 forward points')
    insist(abs(float(f[0]['alpha'])-.160064027807)<1e-10,'Unexpected Blumen start')
    insist(abs(float(f[-1]['alpha'])-.09)<1e-12,'Unexpected endpoint')
    insist(all(float(f[i]['alpha'])>float(f[i+1]['alpha']) for i in range(len(f)-1)),'Nonmonotonic forward alpha')
    insist(all(p['spectral']['pass'] and p['ci']>0 for p in f),'Forward spectral preflight failed')
    insist(all(p.get('modal') is None or p['modal']['pass'] for p in f),'Forward modal preflight failed')
    anchor=f[0]
    insist(abs(float(anchor['ci'])-.1)<.01,'Start no longer matches Blumen ci=0.1 contour')
    end=f[-1]
    return ({'version':VERSION,'v1_source_sha256':sha(source),
             'v1_results_sha256':sha(file),'v1_inputs_sha256':sha(v1out/'00_INPUTS.json'),
             'original_forward_count':len(f),'origin_blumen_ci':.1,
             'observed_start_ci':float(anchor['ci']),
             'original_end_cr':float(end['cr']),'original_end_ci':float(end['ci']),
             'symmetry_quotient_tolerance':TOL,
             'max_complex_step_quotient':MAX_STEP,
             'ref2000_values_used_for_solver_seed':False,
             'training_authorized':False},v1,d)

def verify(s4,out):
    insist(out.parent==s4,'Output must be Stage4 direct child')
    insist(out.is_dir(),'V2 output not prepared')
    expected,v1,d=inputs(s4)
    insist(readj(out/'00_INPUTS.json')==expected,'Sources changed after V2 preparation')
    return expected,v1,d

def audit_old_reverse(d):
    f=d['forward']
    old=d.get('reverse',[])
    if not old:return []
    r=[]
    for j,p in enumerate(old):
        target=f[-1-j]
        delta_alpha=abs(float(p['alpha'])-float(target['alpha']))
        assert delta_alpha<1e-10, 'Historical reverse alpha grid changed'
        zp=root(p);zf=root(target)
        r.append({'reverse_index':j,'alpha':float(p['alpha']),
                  'literal_distance':abs(zp-zf),'symmetry_quotient_distance':quotient(zp,zf),
                  'cr':zp.real,'ci':zp.imag})
    return r

def solve_reverse(s4,out):
    _,v1,d=verify(s4,out)
    file=out/'01_REVERSE_CHECK.json'
    insist(not file.exists(),'V2 result already exists')
    f=d['forward']
    base,_,_,_=v1.sources(s4)
    helper,config,campaign,audit,modal,settings,prod=v1.load_science(base)
    grid=list(reversed(f))
    result=[]
    first=root(grid[0])
    result.append({'alpha':float(grid[0]['alpha']),'cr':first.real,'ci':first.imag,
                   'literal_distance':0.0,'symmetry_quotient_distance':0.0,
                   'spectral':grid[0].get('spectral'), 'modal':grid[0].get('modal'),
                   'orientation':'same'})
    status='FULL_REVERSE_SYMMETRY_CONSISTENT'
    failures=[]
    for j,orig in enumerate(grid[1:],start=1):
        alpha=float(orig['alpha']);prev=result[-1]
        pred=root(prev)
        if len(result)>=2:
            older=result[-2]
            da=prev['alpha']-older['alpha']
            insist(abs(da)>1e-14,'Reverse secant alpha degeneracy')
            pred+=(pred-root(older))*(alpha-prev['alpha'])/da
        if pred.imag<=0:pred=complex(pred.real,max(prev['ci'],1e-5))
        got,counts=v1.root_from(helper,campaign,settings,prod,alpha,pred)
        if got is None:
            status='REVERSE_NO_ROOT';failures.append({'index':j,'alpha':alpha,'reason':'no_root','solves':counts});break
        z=root(got)
        err=quotient(z,root(orig))
        step=quotient(z,root(prev))
        if err>TOL or step>MAX_STEP:
            status='REVERSE_PATH_MISMATCH'
            failures.append({'index':j,'alpha':alpha,'reason':'quotient_mismatch_or_large_jump',
                             'symmetry_quotient_distance':err,'step_quotient_distance':step});break
        sp=v1.qualify(helper,campaign,settings,prod,alpha,got)
        if not sp['pass']:
            status='REVERSE_SPECTRAL_FAILURE'
            failures.append({'index':j,'alpha':alpha,'reason':sp['issues']});break
        md=None
        if v1.is_modal_landmark(alpha,float(f[0]['alpha'])) or j==len(grid)-1:
            md=v1.modal_check(config,modal,audit,prod,alpha,got)
            if not md['pass']:
                status='REVERSE_MODAL_FAILURE'
                failures.append({'index':j,'alpha':alpha,'reason':md['issues']});break
        orientation='same' if abs(z-root(orig))<=abs(mirror(z)-root(orig)) else 'mirror'
        result.append({'alpha':alpha,'cr':z.real,'ci':z.imag,
                       'literal_distance':abs(z-root(orig)),
                       'symmetry_quotient_distance':err,
                       'step_quotient_distance':step,'spectral':sp,'modal':md,
                       'orientation':orientation})
        print('[REVERSE]',j,'alpha',f'{alpha:.10g}','cr',f'{z.real:.10g}',
              'ci',f'{z.imag:.10g}','quotient',f'{err:.3g}',
              'orientation',orientation,flush=True)
    if len(result)!=len(grid) and status=='FULL_REVERSE_SYMMETRY_CONSISTENT':
        status='INCOMPLETE_REVERSE'
    if len(result)==len(grid):
        insist(abs(result[-1]['alpha']-f[0]['alpha'])<1e-12,'Final anchor not reached')
    report={'version':VERSION,'status':status,'n_forward':len(f),
            'n_reverse':len(result),'reverse':result,'failures':failures,
            'historical_v1_reverse_symmetry_check':audit_old_reverse(d),
            'max_quotient_distance':max(p['symmetry_quotient_distance'] for p in result),
            'max_literal_distance':max(p['literal_distance'] for p in result),
            'original_endpoint':{'alpha':f[-1]['alpha'],'cr':f[-1]['cr'],'ci':f[-1]['ci']},
            'training_authorized':False,
            'notes':['Spectral root identities compared modulo c -> -conj(c).',
                     'Symmetry consistency is not a mode-continuation or global Blumen identity certificate.',
                     'REF2000 eigenvalues never used to initialize this reverse path.']}
    write_new(file,report)
    print('[RESULT]',status,'reverse',len(result),'/',len(f),
          'max symmetry quotient error',report['max_quotient_distance'],flush=True)

def summarize(s4,out):
    _,v1,d=verify(s4,out)
    r=readj(out/'01_REVERSE_CHECK.json')
    f=d['forward'];end=root(f[-1])
    frozen=v1.sources(s4)[1]
    import csv
    with (frozen/'upstream_frozen_B/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv').open(newline='') as fi:
        ref=next(row for row in csv.DictReader(fi) if int(row['target_id'])==195)
    refz=complex(float(ref['cr']),float(ref['ci']))
    probe=readj(s4/'classical_A2_criticalC00_v1/03_REPORT.json')
    low=next(q for q in probe['points'] if q['anchor_id']=='REF2000_195_VALIDATION_ONLY')
    lowz=complex(float(low['cr']),float(low['ci']))
    reached=(r['status']=='FULL_REVERSE_SYMMETRY_CONSISTENT' and r['n_reverse']==r['n_forward'])
    result={'version':VERSION,'reverse_path_status':r['status'],
            'reverse_full_grid_pass':reached,'n_forward':r['n_forward'],'n_reverse':r['n_reverse'],
            'max_quotient_distance':r['max_quotient_distance'],
            'max_literal_distance':r['max_literal_distance'],
            'Blumen_contour_anchor':{'Mach':1.1,'alpha':float(f[0]['alpha']),
                                      'ci_isoline':.1,'computed_ci':float(f[0]['ci'])},
            'alpha_0p09':{'cr':end.real,'ci':end.imag},
            'distances_to_REF2000':{'abs_cr':abs(end.real-refz.real),'abs_ci':abs(end.imag-refz.imag)},
            'distances_to_independent_low_root':{'abs_cr':abs(end.real-lowz.real),'abs_ci':abs(end.imag-lowz.imag)},
            'favored_candidate_by_numeric_continuation':('LOW_ROOT' if abs(end-lowz)<abs(end-refz) else 'REF2000'),
            'certification':'NUMERIC_SYMMETRY_QUOTIENT_ONLY_NOT_GLOBAL_BLUMEN_BRANCH',
            'training_authorized':False,
            'limitations':['Blumen anchor digitization error',
                           'No full eigenmode overlap continuity / Krein or parity identity audit',
                           'No numerical relabelling of REF2000 authorized']}
    write_new(out/'02_VERDICT.json',result)
    print(json.dumps(result,indent=2,ensure_ascii=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--s4',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    for name in ('prepare','preflight','run','summarize'):
        g.add_argument('--'+name,action='store_true')
    a=p.parse_args();s4=a.s4.resolve();out=a.out.resolve()
    if a.prepare:
        insist(out.parent==s4 and not out.exists(),'Must prepare new sibling output directory')
        inp,_,_=inputs(s4)
        out.mkdir(parents=True,exist_ok=False)
        write_new(out/'00_INPUTS.json',inp)
        print('[PREPARED]',out,flush=True)
    elif a.preflight:
        verify(s4,out);print('[PREFLIGHT PASS] source SHA, old frozen inputs and forward path verified',flush=True)
    elif a.run:solve_reverse(s4,out)
    else:summarize(s4,out)

if __name__=='__main__':main()
