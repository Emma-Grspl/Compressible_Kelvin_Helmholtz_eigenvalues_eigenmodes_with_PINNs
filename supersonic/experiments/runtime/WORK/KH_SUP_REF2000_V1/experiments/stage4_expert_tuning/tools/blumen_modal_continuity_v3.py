#!/usr/bin/env python3
"""Read-only numerical eigenspace continuity audit of the 35-point Blumen-anchored KH path.

Reconstructs modal_strict pressure at all 35 existing forward roots and at the
REF2000 ID195 spectral candidate only for a separate diagnostic comparison.
This is NOT a physical global branch certificate or training authorization.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

VERSION='KH_SUP_S4_BLUMEN_MODAL_CONTINUITY_V3'
CORE_WINDOWS=(10.0,20.0,40.0)
OVERLAP_FLAG=0.95 # diagnostic, not a mathematical guarantee of branch identity

def require(ok,msg):
    if not ok:raise RuntimeError('[STOP] '+msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def readj(p):return json.loads(Path(p).read_text())

def write_new(p,obj):
    with Path(p).open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')

def load_historical(s4):
    file=s4/'tools/blumen_continuation_v1.py'
    require(file.is_file(),'Historical V1 implementation missing')
    spec=importlib.util.spec_from_file_location('s4_blumen_v1_for_modal_v3',file)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod,file

def inputs(s4):
    require(s4.name=='stage4_expert_tuning','Unexpected Stage4 root')
    v1,script=load_historical(s4)
    old=s4/'classical_A2_Blumen_continuation_v1'
    v1.verify(type('Args',(),{'s4':s4,'out':old})())
    src=old/'01_CONTINUATION.json'
    d=readj(src)
    forward=d.get('forward',[])
    require(len(forward)==35,'Expected 35 recorded forward states')
    require(abs(forward[-1]['alpha']-0.09)<1e-12,'Unexpected endpoint')
    require(all(q['spectral']['pass'] for q in forward),'Forward spectral qualification incomplete')
    verdict=s4/'classical_A2_Blumen_reverse_sym_v2/02_VERDICT.json'
    r=readj(verdict)
    require(r.get('reverse_full_grid_pass') is True and r.get('n_forward')==35 and r.get('n_reverse')==35,
            'Reverse symmetry audit not completed')
    v2source=s4/'classical_A2_Blumen_reverse_sym_v2/01_REVERSE_CHECK.json'
    require(v2source.exists(),'Missing reverse trajectories')
    return ({'version':VERSION,'forward_sha256':sha(src),'reverse_sha256':sha(v2source),
             'reverse_verdict_sha256':sha(verdict),'historical_v1_script_sha256':sha(script),
             'historical_stage3_frozen_manifest_sha256':v1.STAGE3_SHA,
             'Mach':v1.MACH,'alpha_start':forward[0]['alpha'],'alpha_end':forward[-1]['alpha'],
             'n_forward':35,'mode_setting':'modal_strict','core_windows':list(CORE_WINDOWS),
             'overlap_diagnostic_threshold':OVERLAP_FLAG,
             'ref2000_used_for_training_or_solver_continuation':False,
             'training_authorized':False},v1,d)

def verify(s4,out):
    require(out.parent==s4,'Output must be a new Stage4 child')
    require(out.is_dir(),'Output folder missing; run --prepare')
    expected,v1,d=inputs(s4)
    require(readj(out/'00_INPUTS.json')==expected,'Source changed since prepare')
    return expected,v1,d

def get_mode_arrays(a):
    """Require the original solver's y,p arrays rather than guessing unseen columns."""
    require(hasattr(a,'keys'),'reconstruct_mode did not return mapping')
    keys=set(a.keys())
    require('y' in keys,'Missing y modal coordinate; have '+str(sorted(keys)))
    y=np.asarray(a['y'],dtype=float).reshape(-1)
    if 'p' in keys:
        p=np.asarray(a['p'],dtype=complex).reshape(-1)
    elif {'p_real','p_imag'} <= keys:
        p=(np.asarray(a['p_real'],dtype=float).reshape(-1)+
           1j*np.asarray(a['p_imag'],dtype=float).reshape(-1))
    else:
        raise RuntimeError('[STOP] Could not identify pressure keys. Available: '+str(sorted(keys)))
    require(len(y)==len(p) and len(y)>=100,'Invalid mode arrays')
    require(np.isfinite(y).all() and np.isfinite(p).all(),'Nonfinite mode arrays')
    require(np.all(np.diff(y)>0),'Mode y not strictly increasing')
    return y,p

def integrate_overlap(p,q,x):
    pa=np.trapz(np.abs(p)**2,x)
    qb=np.trapz(np.abs(q)**2,x)
    require(pa>1e-22 and qb>1e-22,'Mode nearly zero on common window')
    inner=np.trapz(np.conj(p)*q,x)
    ov=float(np.clip(np.abs(inner)/np.sqrt(pa*qb),0,1))
    rel=float(np.sqrt(max(0.,2-2*ov)))
    return {'overlap':ov,'defect':1-ov,'phase_aligned_normalized_l2':rel}

def interp_complex(y,p,x):
    return np.interp(x,y,p.real)+1j*np.interp(x,y,p.imag)

def pair_metrics(m1,m2,extent):
    y1,p1=m1['y'],m1['p'];y2,p2=m2['y'],m2['p']
    left=max(float(y1[0]),float(y2[0]),-extent)
    right=min(float(y1[-1]),float(y2[-1]),extent)
    require(right-left>=1.8*extent,'Shared modal support narrower than expected for core '+str(extent))
    x=np.linspace(-extent,extent,1001)
    p=interp_complex(y1,p1,x);q=interp_complex(y2,p2,x)
    standard=integrate_overlap(p,q,x)
    flipped=integrate_overlap(p,np.conj(q[::-1]),x)
    return {'direct':standard,'reflected_conjugate_diagnostic':flipped,
            'best_possible_if_symmetry_proved':max(standard['overlap'],flipped['overlap'])}

def reconstruct(s4,v1,forward,cr=None,ci=None):
    import pandas as pd
    base,_,_,_=v1.sources(s4)
    helper,config,campaign,audit,modal,settings,prod=v1.load_science(base)
    opts=[q for q in config['modal_settings'] if q['id']=='modal_strict']
    require(len(opts)==1,'Expected exactly one modal_strict setting')
    cfg=dict(prod);cfg.update(opts[0])
    candidates=[]
    for i,p in enumerate(forward):
        alpha=float(p['alpha']);zc=float(p['cr']);zi=float(p['ci'])
        arr,metrics=modal.reconstruct_mode(
            row=pd.Series({'alpha':alpha,'cr':zc,'ci':zi,'matching_y':1.0}),
            Mach=v1.MACH,config=cfg)
        y,pv=get_mode_arrays(arr)
        mismatch=float(metrics['gamma_mismatch_at_match'])
        left=float(metrics['mu_left']);right=float(metrics['mu_right'])
        require(mismatch<=v1.MODAL_MATCH_TOL and left>0 and right>0,
                'Modal strict numerical gate failed at forward index '+str(i))
        candidates.append({'alpha':alpha,'cr':zc,'ci':zi,'y':y,'p':pv,
                           'gamma_mismatch':mismatch,'mu_left':left,'mu_right':right})
        print('[MODAL]',i,'alpha',f'{alpha:.10f}', 'cr',f'{zc:.9g}', 'ci',f'{zi:.9g}',
              'match',f'{mismatch:.3g}',flush=True)
    return candidates,modal,cfg

def run(s4,out):
    _,v1,data=verify(s4,out)
    require(not (out/'01_MODAL_CONTINUITY.json').exists(),'Audit exists; no overwrite')
    forward=data['forward']
    modes,modal,cfg=reconstruct(s4,v1,forward)
    rows=[]
    for i in range(len(modes)-1):
        a,b=modes[i],modes[i+1]
        item={'index_from':i,'index_to':i+1,'alpha_from':a['alpha'],
              'alpha_to':b['alpha'],'cr_from':a['cr'],'cr_to':b['cr'],
              'ci_from':a['ci'],'ci_to':b['ci'],
              'abs_delta_c':abs(complex(a['cr'],a['ci'])-complex(b['cr'],b['ci'])),
              'per_core':{}}
        for L in CORE_WINDOWS:
            item['per_core'][str(int(L))]=pair_metrics(a,b,L)
        item['core20_direct_overlap']=item['per_core']['20']['direct']['overlap']
        item['needs_manual_review']=(item['core20_direct_overlap']<OVERLAP_FLAG)
        rows.append(item)
        print('[PAIR]',i,i+1,'overlap20',f"{item['core20_direct_overlap']:.7f}",
              'flag',item['needs_manual_review'],flush=True)
    # The disputed REF2000 root is reconstructed only for comparing modes at the endpoint.
    frozen=v1.sources(s4)[1]
    import csv,pandas as pd
    with (frozen/'upstream_frozen_B/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv').open(newline='') as f:
        r=next(q for q in csv.DictReader(f) if int(q['target_id'])==195)
    high=complex(float(r['cr']),float(r['ci']))
    alpha=forward[-1]['alpha']
    high_result={'high_cr':high.real,'high_ci':high.imag,'reconstruction_status':'NOT_ATTEMPTED'}
    try:
        arr,meta=modal.reconstruct_mode(row=pd.Series({'alpha':alpha,'cr':high.real,'ci':high.imag,'matching_y':1.0}),
                                         Mach=v1.MACH,config=cfg)
        yy,pp=get_mode_arrays(arr)
        candidate={'y':yy,'p':pp}
        comparison={str(int(L)):pair_metrics(modes[-1],candidate,L) for L in CORE_WINDOWS}
        high_result.update({'reconstruction_status':'RECONSTRUCTED_DIAGNOSTIC_ONLY',
                            'gamma_mismatch':float(meta['gamma_mismatch_at_match']),
                            'per_core':comparison})
    except Exception as ex:
        high_result.update({'reconstruction_status':'FAILED_DIAGNOSTIC_ONLY','error':repr(ex)})
    report={'version':VERSION,'status':'NUMERIC_MODE_CONTINUITY_DIAGNOSTIC_ONLY',
            'n_modes':len(modes),'n_pairs':len(rows),'pairs':rows,
            'n_flagged_core20':sum(p['needs_manual_review'] for p in rows),
            'min_direct_overlap_core20':min(p['core20_direct_overlap'] for p in rows),
            'endpoint_high_root_modal_comparison':high_result,
            'notes':['Pairwise overlaps invariant to global complex phase and scaling.',
                     'A reflected-conjugate modal comparison is DIAGNOSTIC; it must not be accepted as a symmetry without checking the eigenfunction transformation.',
                     'All modes are reconstructed independently and normalized per comparison, not trained.',
                     'A high local overlap cannot prove a unique global branch across eigenvalue coalescence.',
                     'No REF2000 targets used as continuation seeds or training labels.'],
            'training_authorized':False}
    write_new(out/'01_MODAL_CONTINUITY.json',report)
    print('[RESULT] n_pairs',len(rows),'flags',report['n_flagged_core20'],
          'min overlap',report['min_direct_overlap_core20'],flush=True)
    print('[ENDPOINT]',high_result['reconstruction_status'],
          'high-root/direct overlap core20',
          high_result.get('per_core',{}).get('20',{}).get('direct',{}).get('overlap'),flush=True)

def summarize(s4,out):
    verify(s4,out)
    report=readj(out/'01_MODAL_CONTINUITY.json')
    require(report.get('n_pairs')==34,'Unexpected pair count')
    print('STATUS:',report['status'])
    print('ADJACENT MODAL OVERLAP minimum core20:',report['min_direct_overlap_core20'])
    print('NUMBER BELOW 0.95 (manual review):',report['n_flagged_core20'])
    for q in report['pairs']:
        if q['needs_manual_review'] or (q['alpha_to']<=.096 and q['alpha_to']>=.091):
            print('STEP',q['index_from'],'to',q['index_to'],
                  'alpha',q['alpha_from'],'->',q['alpha_to'],
                  'direct core10/20/40',
                  *(round(q['per_core'][str(int(L))]['direct']['overlap'],6) for L in CORE_WINDOWS),
                  'reflected-conjugate core20',round(q['per_core']['20']['reflected_conjugate_diagnostic']['overlap'],6))
    print('REF2000 ID195 high-root mode comparison (diagnostic only):')
    high=report['endpoint_high_root_modal_comparison']
    print('High candidate status:',high['reconstruction_status'])
    if high['reconstruction_status']=='RECONSTRUCTED_DIAGNOSTIC_ONLY':
        for L in CORE_WINDOWS:
            m=high['per_core'][str(int(L))]
            print('core',L,'direct overlap',m['direct']['overlap'],'reflected-conjugate',
                  m['reflected_conjugate_diagnostic']['overlap'])
    else:
        print('High candidate reconstruction unavailable:',high.get('error'))
    print('[CAUTION] No automatic global Blumen mode identity certificate or training authorization')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--s4',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    g=parser.add_mutually_exclusive_group(required=True)
    for mode in ('prepare','preflight','run','summarize'):
        g.add_argument('--'+mode,action='store_true')
    a=parser.parse_args();s4=a.s4.resolve();out=a.out.resolve()
    if a.prepare:
        require(out.parent==s4 and not out.exists(),'Output must be new separate Stage4 folder')
        m,_,_=inputs(s4)
        out.mkdir(parents=True,exist_ok=False)
        write_new(out/'00_INPUTS.json',m)
        print('[PREPARED]',out)
    elif a.preflight:
        verify(s4,out)
        print('[PREFLIGHT PASS] Source SHA + reverse verdict + frozen inputs validated')
    elif a.run:run(s4,out)
    else:summarize(s4,out)

if __name__=='__main__':main()
