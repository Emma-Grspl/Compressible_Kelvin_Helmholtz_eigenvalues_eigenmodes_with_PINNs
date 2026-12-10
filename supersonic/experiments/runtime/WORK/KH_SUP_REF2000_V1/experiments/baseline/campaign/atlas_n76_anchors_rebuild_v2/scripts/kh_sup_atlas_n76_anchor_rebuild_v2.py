#!/usr/bin/env python3
"""Exact historical supersonic N76 anchor spectral/modal rebuild.

Only writes to --out. Uses historical exact (M,alpha), no grid snap.
NEVER edits old trainer/configs, and NEVER claims original PINN uses modal targets.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, io, json, math, sys, traceback
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
VERSION = 'KH_SUP_ATLAS_N76_ANCHOR_REBUILD_V2'
MAX_RES = 1e-8
MAX_DELTA = 1e-7
MAX_REL_CI = 0.005
MAX_MODAL_MATCH = 1e-6
MAX_MODAL_L2 = 1e-3
MAX_TAIL = 1e-5
OLD_REF_FLAG = 0.025  # diagnostic flag, NEVER relaxation or automatic invalidation


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def readcsv(p):
    with p.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_once(p: Path, data: bytes):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if sha(p) != hashlib.sha256(data).hexdigest():
            raise RuntimeError('Existing output differs; refusing overwrite: '+str(p))
        return
    with p.open('xb') as f:
        f.write(data)


def dump(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=str)+'\n').encode()


def existing_exact(repo, relative):
    paths = [repo/'Part_II'/relative, repo/relative]
    found = [p.resolve() for p in paths if p.is_file()]
    if len(set(found)) != 1:
        raise RuntimeError('Expected exactly one file: '+str(relative)+'; found '+str(found))
    return found[0]


HISTORICAL_N76_SHA256 = '2c72f7ed757e8eb767914fa4868c20723b63ed9a25d3a5d0b7f5931e077ea0ab'
HISTORICAL_N76_RELATIVE = Path('assets/pinn_supersonic/csv/anchor_budget/atlas2d_v1/table_anchors_N76.csv')


def verified_historical_anchors(repo: Path, out: Path) -> Path:
    """Use byte-exact N76 archived in user-supplied local-source audit.

    Any available repository copy must be byte-identical to the archive.
    Never reconstruct, interpolate, or shift historical anchor coordinates.
    """
    snapshot = out / 'inputs' / 'table_anchors_N76.csv'
    if not snapshot.is_file():
        raise RuntimeError('Missing pinned historical N76 input: '+str(snapshot))
    if sha(snapshot) != HISTORICAL_N76_SHA256:
        raise RuntimeError('Pinned N76 historical SHA256 mismatch: '+str(snapshot))
    candidates = [repo / HISTORICAL_N76_RELATIVE,
                  repo / 'Part_II' / HISTORICAL_N76_RELATIVE]
    existing = [p.resolve() for p in candidates if p.is_file()]
    for original in existing:
        if sha(original) != HISTORICAL_N76_SHA256:
            raise RuntimeError('Repository N76 CSV differs from frozen audit snapshot: '+str(original))
    print('[HISTORICAL N76]',str(snapshot.resolve()), 'sha256='+HISTORICAL_N76_SHA256)
    print('[REPO CSV COPIES]',len(existing),'verified identical')
    return snapshot.resolve()


def training_inventory(repo):
    out = {'configs': [], 'trainers': [], 'warnings': []}
    candidates = [
        Path('code/configs/pinn_supersonic/atlas2d_v1_continuousM_fullc_v1/N76'),
        Path('configs/pinn_supersonic/atlas2d_v1_continuousM_fullc_v1/N76'),
    ]
    found = [p for base in [repo, repo/'Part_II'] for d in candidates for p in [base/d] if p.is_dir()]
    if len(found) != 1:
        out['warnings'].append(f'Expected one historical N76 fullc config folder; got {[str(x) for x in found]}')
    else:
        for name in ['C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32']:
            path = found[0]/f'{name}.json'
            if not path.is_file():
                out['warnings'].append(f'Missing chart config {path}')
                continue
            config = json.loads(path.read_text())
            out['configs'].append({'chart':name,'path':str(path.resolve()),'sha256':sha(path),
                'dataset_file':config.get('dataset_file'), 'use_spectral_supervision':config.get('use_spectral_supervision'),
                'use_modal_supervision':config.get('use_modal_supervision'), 'n_spectral_anchors':config.get('n_spectral_anchors'),
                'n_modal_anchors':config.get('n_modal_anchors'), 'loss_weights':config.get('loss_weights'),
                'seed':config.get('seed')})
    for base in (repo, repo/'Part_II'):
        for relative in (
            'code/scripts/training/train_global_supersonic_kappa_q_logamp_continuousM.py',
            'scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py',
        ):
            p = base/relative
            if p.is_file():
                txt = p.read_text()
                out['trainers'].append({'path':str(p.resolve()),'sha256':sha(p),
                    'null_modal_targets_count':txt.count('modal_targets=None'),
                    'modal_disabled_count':txt.count('include_modal=False')})
    if not out['trainers']:
        out['warnings'].append('No historical trainer found')
    return out


def interp_reference(points, m, a):
    group = [r for r in points if math.isclose(float(r['Mach']), m, abs_tol=1e-9)]
    group.sort(key=lambda x:float(x['alpha']))
    if not group:
        raise RuntimeError('No REF2000 line at M='+str(m))
    for r in group:
        if abs(float(r['alpha'])-a) <= 1e-9:
            return complex(float(r['cr']),float(r['ci'])), 'REF2000_EXACT', int(r['target_id'])
    for lo,hi in zip(group, group[1:]):
        a0,a1=float(lo['alpha']),float(hi['alpha'])
        if a0<=a<=a1:
            q=(a-a0)/(a1-a0)
            z=(1-q)*complex(float(lo['cr']),float(lo['ci']))+q*complex(float(hi['cr']),float(hi['ci']))
            return z,'REF2000_ALPHA_INTERPOLATED_SEED_ONLY',None
    return None, 'REF2000_OUTSIDE_SCANNED_ALPHA', None


def prepare(repo, audit, out):
    canonical = verified_historical_anchors(repo,out)
    rows=readcsv(canonical)
    if len(rows)!=76 or len({(round(float(r['Mach']),10),round(float(r['alpha']),10)) for r in rows})!=76:
        raise RuntimeError('Historical N76 must contain exactly 76 unique (Mach,alpha) rows')
    cat=audit/'01_ALL_2000_NUMERIC_CANDIDATES.csv'
    if not cat.is_file():raise RuntimeError('REF2000 candidate catalog missing: '+str(cat))
    ref=readcsv(cat)
    if len(ref)!=2000:raise RuntimeError('Expected 2000 REF2000 numeric candidates')
    tasks=[]
    for i,r in enumerate(rows):
        m,a=float(r['Mach']),float(r['alpha'])
        old=complex(float(r['cr']),float(r['ci']))
        pred, source, exact_id=interp_reference(ref,m,a)
        if not (math.isfinite(old.real) and math.isfinite(old.imag) and old.imag>0):
            raise RuntimeError('Invalid historical anchor '+str(i))
        tasks.append({'index':i,'Mach':m,'alpha':a,'old_cr':old.real,'old_ci':old.imag,
           'ref_cr':None if pred is None else pred.real,
           'ref_ci':None if pred is None else pred.imag,
           'ref_seed_source':source,'ref2000_target_id_if_exact':exact_id,
           'old_to_ref_distance':None if pred is None else abs(pred-old),
           'historical_mach_split':r.get('mach_split'),
           'historical_usable_training_anchor':r.get('usable_as_training_anchor'),
           'historical_is_anchor_N76':r.get('is_anchor_N76'),
           'charts':r.get('charts'), 'primary_chart':r.get('primary_chart'),
           'historical_reference_id':r.get('final_reference_id')})
    inv=training_inventory(repo)
    manifest={'version':VERSION,'input_sha256':{str(canonical):sha(canonical),str(cat):sha(cat)},
              'old_train_inventory':inv,'expected_anchor_rows':76,
              'explanation':'Historical N76 coordinates (train/validation/test flags are preserved); modes are NOT used by old trainer'}
    write_once(out/'N76_EXACT_TASKS.json',dump(tasks))
    write_once(out/'N76_INPUT_MANIFEST.json',dump(manifest))
    print('[PREPARED] 76 exact historical anchor coordinates')
    print('[REF2000 EXACT]',sum(t['ref2000_target_id_if_exact'] is not None for t in tasks),'/76')
    print('[MUST RECALCULATE EXACT]',sum(t['ref2000_target_id_if_exact'] is None for t in tasks),'/76')
    print('[TRAINING INVENTORY] configs=',len(inv['configs']),'trainers=',len(inv['trainers']))
    for msg in inv['warnings']:print('[WARNING]',msg)
    for t in inv['trainers']:
        print('[TRAINER]',t['path'],'modal_targets=None:',t['null_modal_targets_count'],'include_modal=False:',t['modal_disabled_count'])


def validate(out):
    manifest=json.loads((out/'N76_INPUT_MANIFEST.json').read_text())
    tasks=json.loads((out/'N76_EXACT_TASKS.json').read_text())
    if len(tasks)!=76 or [t['index'] for t in tasks]!=list(range(76)):
        raise RuntimeError('Frozen N76 task manifest malformed')
    for path,digest in manifest['input_sha256'].items():
        if sha(Path(path))!=digest:raise RuntimeError('Input SHA256 mismatch: '+path)
    return tasks,manifest


def load_p3(p3):
    src=p3/'scripts/kh_sup_p3_branch_modal_qual_v1.py'
    if not src.is_file():raise RuntimeError('Missing frozen P3 helper: '+str(src))
    spec=importlib.util.spec_from_file_location('kh_frozen_p3_n76_readonly',src)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod


def run_task(i,p1,v5,p3,out):
    import numpy as np
    import pandas as pd
    tasks,_=validate(out)
    if i<0 or i>=76:raise RuntimeError('Invalid N76 task index')
    t=tasks[i]
    dest=out/'results'/f'task_{i:03d}'
    if dest.exists():raise RuntimeError('Existing task directory; refusing overwrite: '+str(dest))
    m,a=float(t['Mach']),float(t['alpha'])
    old=complex(t['old_cr'],t['old_ci'])
    pred=complex(t['ref_cr'],t['ref_ci']) if t['ref_cr'] is not None else old
    helper=load_p3(p3)
    cfg,campaign,audit,modal,settings=helper.load_science(p1,v5)
    prod=json.loads((p1/'code/configs/production/classical/dense_supersonic_campaign_config.json').read_text())
    seeds=[('ref',pred)]
    if abs(old-pred)>0.002:seeds.append(('historical',old))
    solved={}; attempts={}; errors=[]
    for stage in ('box_L50','strict_L50_refined','box_L60'):
        candidates=[]; trials=[]
        for seed_name, seed in seeds:
            try:
                got, recs=helper.solve_from(campaign,settings[stage],prod,m,a,seed)
                trials.extend([dict(x,source=seed_name) for x in recs])
                if got is not None:candidates.append(dict(got,source=seed_name))
            except Exception as exc:
                trials.append({'source':seed_name,'error':repr(exc)})
        attempts[stage]=trials
        if candidates:
            best=min(candidates,key=lambda x:(abs(complex(x['cr'],x['ci'])-pred),x['residual']))
            solved[stage]=best
            print('[SPECTRAL]',i,stage,'cr',best['cr'],'ci',best['ci'],'res',best['residual'],flush=True)
        else:errors.append(stage+': no valid numerical root')
    flags=[]
    nominal=None
    if len(solved)==3:
        z0=complex(solved['box_L50']['cr'],solved['box_L50']['ci'])
        for stage in ('strict_L50_refined','box_L60'):
            z=complex(solved[stage]['cr'],solved[stage]['ci'])
            if abs(z.real-z0.real)>MAX_DELTA or abs(z.imag-z0.imag)>MAX_DELTA or abs(z.imag-z0.imag)/max(abs(z0.imag),1e-12)>MAX_REL_CI:
                errors.append(stage+': 2-component refinement discrepancy')
        for stage,item in solved.items():
            if float(item['residual'])>MAX_RES:errors.append(stage+': residual')
        nominal=z0
        if abs(z0-old)>OLD_REF_FLAG:flags.append('HISTORICAL_REFERENCE_DIFFERENCE_REVIEW')
        if abs(z0-pred)>OLD_REF_FLAG:flags.append('REF2000_BRANCH_SEED_DIFFERENCE_REVIEW')
    arrays={};meta={};comparisons=[]
    if nominal is not None:
        for mode_cfg in cfg['modal_settings']:
            label=mode_cfg['id']
            try:
                conf=dict(prod);conf.update(mode_cfg)
                arr,md=modal.reconstruct_mode(row=pd.Series({'alpha':a,'cr':nominal.real,'ci':nominal.imag,'matching_y':1.}),Mach=m,config=conf)
                arrays[label]=arr;meta[label]=md
                print('[MODAL]',i,label,'match',md['gamma_mismatch_at_match'],flush=True)
                if not math.isfinite(float(md['gamma_mismatch_at_match'])) or float(md['gamma_mismatch_at_match'])>MAX_MODAL_MATCH:errors.append(label+': modal matching')
                if float(md['mu_left'])<=0 or float(md['mu_right'])<=0:errors.append(label+': no exponential decay')
                if max(float(md['left_far_amplitude']),float(md['right_far_amplitude']))>MAX_TAIL:errors.append(label+': far amplitude')
            except Exception as exc:
                errors.append(label+': '+repr(exc))
        if 'modal_strict' in arrays:
            try:
                comparisons=audit.modal_errors(arrays,cfg)
                c=next((v for v in comparisons if v.get('modal_setting')=='modal_nominal'),None)
                if c is None or float(c['p_rel_l2_core'])>MAX_MODAL_L2:
                    errors.append('nominal-vs-strict modal L2')
            except Exception as exc:errors.append('modal comparison: '+repr(exc))
    if not all(k in arrays for k in ('modal_nominal','modal_strict')):errors.append('required modal settings missing')
    result={'version':VERSION,'task':i,'Mach':m,'alpha':a,'historical_seed':{'cr':old.real,'ci':old.imag},
       'REF2000_seed':{'cr':pred.real,'ci':pred.imag,'kind':t['ref_seed_source']},
       'selected_spectral':None if nominal is None else {'cr':nominal.real,'ci':nominal.imag},
       'spectral_results':solved,'spectral_attempts':attempts,'modal_metadata':meta,'modal_comparisons':comparisons,
       'provisional_numeric_modal_pass':not errors,'errors':errors,'branch_review_flags':flags,
       'branch_certified':False, 'historical_mach_split':t['historical_mach_split'],
       'note':'P3 frozen three-setting and three-mode local self-consistency, not final global or branch certificate'}
    dest.mkdir(parents=True,exist_ok=False)
    write_once(dest/'RESULT.json',dump(result))
    if arrays:
        payload={f'{label}__{key}':v for label,vs in arrays.items() for key,v in vs.items()}
        with (dest/'modal_arrays.npz').open('xb') as f:np.savez_compressed(f,**payload)
    write_once(dest/'DONE.json',dump({'task':i,'version':VERSION,'scientific_success':not errors,'branch_review':flags}))
    print('[DONE]',i,'numerical=',not errors,'branch_flags=',flags,flush=True)


def summarize(out):
    tasks,manifest=validate(out)
    rows=[];missing=[]
    for t in tasks:
        i=t['index'];p=out/'results'/f'task_{i:03d}'/'RESULT.json'
        if not p.is_file():missing.append(i);continue
        r=json.loads(p.read_text())
        rows.append({'task':i,'Mach':t['Mach'],'alpha':t['alpha'],'cr':None if r['selected_spectral'] is None else r['selected_spectral']['cr'],
          'ci':None if r['selected_spectral'] is None else r['selected_spectral']['ci'],
          'numeric_modal_pass':r['provisional_numeric_modal_pass'],
          'branch_review':';'.join(r['branch_review_flags']),'reason':';'.join(r['errors']),
          'historical_split':t['historical_mach_split']})
    counts=Counter(('PASS' if r['numeric_modal_pass'] else 'FAIL') for r in rows)
    reviews=sum(bool(r['branch_review']) for r in rows)
    summary={'version':VERSION,'expected':76,'finished':len(rows),'missing':missing,'scientific_counts':counts,
       'branch_review':reviews,'historical_mach_split_counts':dict(Counter(t['historical_mach_split'] for t in tasks)),
       'training_note':'Original historical global trainer sets modal_targets=None and include_modal=False; modal supervision is not enabled merely by providing NPZ.',
       'no_originals_modified':True}
    write_once(out/'N76_ANCHOR_REBUILD_SUMMARY.json',dump(summary))
    if rows:
        buf=io.StringIO()
        writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
        write_once(out/'N76_ANCHOR_REBUILD_TABLE.csv',buf.getvalue().encode())
    print('[SUMMARY]',json.dumps(summary,indent=2,default=dict))
    return int(bool(missing))


def main():
    p=argparse.ArgumentParser()
    for name in ('repo','audit','p1','v5','p3','out'):
        p.add_argument('--'+name,type=Path,required=True)
    flags=p.add_mutually_exclusive_group(required=True)
    flags.add_argument('--prepare',action='store_true')
    flags.add_argument('--preflight',action='store_true')
    flags.add_argument('--task',type=int)
    flags.add_argument('--summarize',action='store_true')
    a=p.parse_args()
    repo,audit,p1,v5,p3,out=[getattr(a,k).expanduser().resolve() for k in ('repo','audit','p1','v5','p3','out')]
    if any(out==x or out in x.parents or x in out.parents for x in (repo,audit,p1,v5,p3)):
        raise RuntimeError('--out must not overlap frozen input directories')
    if a.prepare:prepare(repo,audit,out)
    elif a.preflight:
        tasks,manifest=validate(out)
        print('[PREFLIGHT OK]',len(tasks),'frozen exact historical N76 anchors')
        print('[ATLAS CONFIGS]',len(manifest['old_train_inventory']['configs']))
        print('[TRAINING WARNING] Existing trainer has modal supervision disabled; do not silently claim a modal PINN.')
    elif a.task is not None:run_task(a.task,p1,v5,p3,out)
    else:sys.exit(summarize(out))
if __name__=='__main__':main()
