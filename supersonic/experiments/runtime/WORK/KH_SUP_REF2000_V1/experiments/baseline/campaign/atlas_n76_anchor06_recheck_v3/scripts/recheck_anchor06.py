#!/usr/bin/env python3
"""Read-only-source numerical recheck of N76 anchor #6, keeping all tolerances fixed."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, sys
from pathlib import Path

sys.dont_write_bytecode = True

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for buf in iter(lambda:stream.read(1048576), b''):h.update(buf)
    return h.hexdigest()

def dump(obj):return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n').encode()

def write_once(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:stream.write(data)

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path))
    if spec is None or spec.loader is None:raise RuntimeError('Cannot load '+str(path))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.preflight == args.run:raise RuntimeError('Specify exactly --preflight or --run')
    root=args.root.resolve();out=args.out.resolve()
    n76=root/'atlas_n76_anchors_rebuild_v2'
    src=n76/'scripts/kh_sup_atlas_n76_anchor_rebuild_v2.py'
    orig=n76/'results/task_006/RESULT.json'
    tasks_file=n76/'N76_EXACT_TASKS.json'
    for p in (src,orig,tasks_file):
        if not p.is_file():raise RuntimeError('Missing frozen input: '+str(p))
    if out==root or out==n76 or out in n76.parents or root in out.parents and out == root:
        raise RuntimeError('Output must be separate from frozen inputs')
    if not str(out).startswith(str(root)+'/'):
        raise RuntimeError('Output must be located under KH_SUP_REF2000_V1')
    original=json.loads(orig.read_text())
    tasks=json.loads(tasks_file.read_text())
    t=tasks[6]
    if (int(t['index'])!=6 or float(t['Mach'])!=1.0 or float(t['alpha'])!=0.36 or
        original['errors']!=['modal_coarse: modal matching'] or
        not (float(original['modal_metadata']['modal_coarse']['gamma_mismatch_at_match'])>1e-6)):
        raise RuntimeError('N76 frozen anchor-06 diagnosis differs from expected state')
    reference=complex(original['selected_spectral']['cr'],original['selected_spectral']['ci'])
    strict=original['spectral_attempts']['strict_L50_refined']
    candidates=[a for a in strict if a.get('numeric_pass') is True and a.get('residual') is not None
        and all(math.isfinite(float(a[k])) for k in ('cr','ci','residual'))
        and float(a['residual'])<=1e-8
        and abs(float(a['cr'])-reference.real)<1e-7
        and abs(float(a['ci'])-reference.imag)<1e-7
        and abs(float(a['ci'])-reference.imag)/max(abs(reference.imag),1e-12)<0.005]
    candidates.sort(key=lambda a:float(a['residual']))
    seed_list=[]
    for a in candidates:
        z=complex(float(a['cr']),float(a['ci']))
        if not any(abs(z-w)<1e-13 for w in seed_list):seed_list.append(z)
        if len(seed_list)>=3:break
    if not seed_list:raise RuntimeError('No accepted refined seeds from original audit')
    input_manifest={str(p.relative_to(root)):sha(p) for p in (src,orig,tasks_file)}
    print('[PREFLIGHT]',len(seed_list),'accepted strict refined seeds, original coarse mismatch=',original['modal_metadata']['modal_coarse']['gamma_mismatch_at_match'])
    for z in seed_list:print('[SEED]',format(z.real,'.15g'),format(z.imag,'.15g'))
    if args.preflight:
        print('[OK] No original file changed')
        return
    if out.exists() and any(out.iterdir()):raise RuntimeError('Refuse existing output directory')
    helper_v2=load('anchor_recheck_frozen_n76_v2',src)
    p1=root/'p1_calibration_v1';v5=root/'p1_robust_reaudit_v5';p3=root/'p3_branch_modal_qual_v1'
    helper=helper_v2.load_p3(p3)
    cfg,campaign,audit,modal,settings=helper.load_science(p1,v5)
    prod=json.loads((p1/'code/configs/production/classical/dense_supersonic_campaign_config.json').read_text())
    import numpy as np
    import pandas as pd
    reports=[];modal_payload={}
    stage_names=('box_L50','strict_L50_refined','box_L60')
    for index,z in enumerate(seed_list):
        errors=[];spectral={};records={}
        for stage in stage_names:
            got,attempts=helper.solve_from(campaign,settings[stage],prod,1.0,0.36,z)
            records[stage]=attempts
            viable=[r for r in attempts if r.get('numeric_pass') and abs(float(r['cr'])-reference.real)<1e-7
                and abs(float(r['ci'])-reference.imag)<1e-7 and
                abs(float(r['ci'])-reference.imag)/max(abs(reference.imag),1e-12)<0.005]
            if not viable:
                errors.append(stage+': no strict converged same-branch solution')
            else:
                # Choose the best residual, not the closest already valid root.
                r=min(viable,key=lambda r:float(r['residual']))
                spectral[stage]={k:r[k] for k in ('cr','ci','residual')}
        nominal=None
        if len(spectral)==3:
            baseline=complex(spectral['strict_L50_refined']['cr'],spectral['strict_L50_refined']['ci'])
            for stage,r in spectral.items():
                w=complex(r['cr'],r['ci'])
                if (abs(w.real-baseline.real)>1e-7 or abs(w.imag-baseline.imag)>1e-7 or
                    abs(w.imag-baseline.imag)/max(abs(baseline.imag),1e-12)>0.005):
                    errors.append(stage+': 2-component strict disagreement')
                if float(r['residual'])>1e-8:errors.append(stage+': residual')
            nominal=baseline
        modes={};comparisons=[];arr={}
        if nominal is not None:
            for mode_cfg in cfg['modal_settings']:
                name=mode_cfg['id'];conf=dict(prod);conf.update(mode_cfg)
                try:
                    data,metadata=modal.reconstruct_mode(row=pd.Series({'alpha':0.36,'cr':nominal.real,'ci':nominal.imag,'matching_y':1.0}),Mach=1.0,config=conf)
                    modes[name]=metadata;arr[name]=data
                    mismatch=float(metadata['gamma_mismatch_at_match'])
                    if not math.isfinite(mismatch) or mismatch>1e-6:errors.append(name+': modal matching')
                    if min(float(metadata['mu_left']),float(metadata['mu_right']))<=0:errors.append(name+': no decay')
                    if max(float(metadata['left_far_amplitude']),float(metadata['right_far_amplitude']))>1e-5:errors.append(name+': far amplitude')
                except Exception as exc:errors.append(name+': '+repr(exc))
            if 'modal_strict' in arr:
                try:
                    comparisons=audit.modal_errors(arr,cfg)
                    c=next((c for c in comparisons if c.get('modal_setting')=='modal_nominal'),None)
                    if c is None or float(c['p_rel_l2_core'])>1e-3:errors.append('nominal-strict modal L2')
                except Exception as exc:errors.append('modal L2: '+repr(exc))
            if not all(k in arr for k in ('modal_nominal','modal_strict')):errors.append('required modal outputs missing')
        for label,body in arr.items():
            for key,vector in body.items():modal_payload[f'candidate{index:02d}__{label}__{key}']=vector
        reports.append({'candidate':index,'initial_seed':{'cr':z.real,'ci':z.imag},
            'selected_spectral':None if nominal is None else {'cr':nominal.real,'ci':nominal.imag},
            'spectral_results':spectral,'modal_metadata':modes,'modal_comparisons':comparisons,
            'errors':errors,'pass':not errors,'spectral_attempts':records})
        print(f'[CANDIDATE {index}] pass={not errors} errors={errors}',flush=True)
    best=next((r for r in reports if r['pass']),None)
    manifest={'version':'KH_SUP_N76_ANCHOR06_RECHECK_V3','source_sha256':input_manifest,
        'target_id':6,'M':1.0,'alpha':0.36,'pass_count':sum(r['pass'] for r in reports),
        'selected_candidate':None if best is None else best['candidate'],
        'no_thresholds_changed':True,'untouched_original_v2':True,
        'status':'PASS' if best is not None else 'COARSE_STILL_REVIEW',
        'runs':reports}
    out.mkdir(parents=True,exist_ok=True)
    write_once(out/'RESULT.json',dump(manifest))
    if modal_payload:
        with (out/'modal_arrays.npz').open('xb') as f:np.savez_compressed(f,**modal_payload)
    write_once(out/'DONE.json',dump({'status':manifest['status'],'run_count':len(reports)}))
    print('[DONE]',manifest['status'],flush=True)

if __name__=='__main__':main()
