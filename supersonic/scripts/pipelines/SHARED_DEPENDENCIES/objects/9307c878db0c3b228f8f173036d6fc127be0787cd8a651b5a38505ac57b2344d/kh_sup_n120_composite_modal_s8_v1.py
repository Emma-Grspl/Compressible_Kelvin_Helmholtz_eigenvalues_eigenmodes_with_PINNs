#!/usr/bin/env python3
"""N120 COMPOSITE modal diagnostics on existing archived REF2000.

Stages: preflight, worker --expert PINN_XX, report. NO classical calculations.
IMPORTANT: resulting S8 is PROVISIONAL until exact canonical subsonic interpolation,
mask fallback and branch policy have been verified. Never label V3 candidates
as physically accepted on the basis of numerical SCREEN_PASS alone.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, sys
from collections import Counter, defaultdict
from pathlib import Path

STUDY='S4AB_N120_N125_N127_SEEDROBUST_V1_1_20261113'
ORIG_SOURCE_SHA='63be7d336ff89950b64b56cfad909953d8be3dc2909b53b88c93417ad62e1b2c'
VARIANTS={'PINN_01':'CONTROL','PINN_02':'SPLIT','PINN_04':'CONTROL','PINN_06':'ORIGINAL','PINN_07':'CONTROL','PINN_10':'ORIGINAL'}
EXPERTS=[f'PINN_{i:02d}' for i in range(1,18)]
NGRID=241


def insist(cond,msg):
    if not cond: raise RuntimeError('STOP: '+msg)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def read(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def writetable(path,items):
    insist(items,'empty table '+str(path))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,list(items[0]),extrasaction='raise');w.writeheader();w.writerows(items)

def truth(s):return str(s).strip().lower() in ('true','yes','1','1.0')

def key(r):return round(float(r['Mach']),8),round(float(r['alpha']),8)

def getmod(p,name):
    sp=importlib.util.spec_from_file_location(name,str(p))
    insist(sp is not None and sp.loader is not None,'cannot import '+str(p))
    ob=importlib.util.module_from_spec(sp);sys.modules[name]=ob;sp.loader.exec_module(ob)
    return ob

def target_file(root,base):
    p=base/'KH_SUP_N120_REF2000_ROUTED_2000_V1.csv'
    insist(p.is_file() and sha(p)==ORIG_SOURCE_SHA,'frozen benchmark input missing/sha mismatch '+str(p))
    return p

def reference_index(root,bench):
    """Join by physical coordinate, never by potentially incompatible target_id."""
    status=root/'experiments/baseline/campaign/ref2000_production_v2/REF2000_POINTS_STATUS.csv'
    if not status.is_file():status=root/'ref2000_production_v2/REF2000_POINTS_STATUS.csv'
    insist(status.is_file(),'V2 status table missing')
    v2=read(status)
    insist(len(v2)==2000,'V2 table must have 2000 rows')
    base=status.parent/'results'
    if not base.is_dir():
        base=root/'experiments/baseline/campaign/ref2000_production_v2/results'
    v2_by_coord={}
    for r in v2:
        k=key(r);insist(k not in v2_by_coord,'duplicate V2 coordinate '+str(k))
        tid=int(r['target_id'])
        arr=list(base.glob(f'block_*/target_{tid:04d}/mode_strict.npz'))
        if not arr: arr=list(base.glob(f'block_*/target_{tid}/mode_strict.npz'))
        insist(len(arr)<=1,'multiple V2 modes for '+str(k))
        v2_by_coord[k]=(r,str(arr[0]) if arr else '')
    v3root=root/'ref2000_recovery_v3/results'
    v3={}
    for f in sorted(v3root.glob('task_*/candidate_*/CANDIDATE_RESULT.json')):
        meta=json.loads(f.read_text());info=meta.get('local_result') or {}
        if 'Mach' not in info or 'alpha' not in info:continue
        k=key(info);npz=f.with_name('mode_strict.npz')
        insist(k not in v3,'duplicate V3 physical coordinates '+str(k))
        v3[k]=(meta,str(npz) if npz.is_file() else '')
    lookup={};missing=[];diff=[];v3ids=[]
    for r in bench:
        k=key(r);v2row,v2file=v2_by_coord.get(k,(None,''))
        if v2row is None:
            lookup[int(r['target_id'])]={'kind':'UNMATCHED_COORDINATES','path':'','status':''}
            missing.append(r['target_id']);continue
        try:
            mismatch=max(abs(float(v2row['cr'])-float(r['cr_ref'])),abs(float(v2row['ci'])-float(r['ci_ref'])))
        except (ValueError,TypeError):
            mismatch=math.inf
        if mismatch>1e-6:diff.append((r['target_id'],mismatch))
        if v2file:
            kind='V2_SCREEN_PASS' if v2row['status']=='SCREEN_PASS' else 'V2_UNEXPECTED_STATUS'
            path=v2file
        elif k in v3:
            meta,path=v3[k]
            kind='V3_NUMERIC_CANDIDATE' if meta.get('numerical_modal_status')=='SCREEN_PASS' else 'V3_NOT_SCREEN_PASS'
            v3ids.append(r['target_id'])
        else:
            kind='REFERENCE_MODE_UNAVAILABLE';path=''
        lookup[int(r['target_id'])]={'kind':kind,'path':path,'status':v2row['status'],
                                      'spectrum_difference':mismatch,'v2_target_id':v2row['target_id']}
    return lookup,{'v2_modes':sum(bool(x[1]) for x in v2_by_coord.values()),
                   'v3_candidates':len(v3),'bench_coordinate_unmatched':missing,
                   'spectrum_label_diff_gt_1e-6':diff,'bench_v3_candidate_ids':v3ids}

def load_sources(a):
    root=a.root.resolve();multi=a.multi.resolve();h2=a.h2.resolve();out=a.out.resolve()
    bench=read(target_file(root,Path(a.points).resolve().parent))
    insist(len(bench)==2000 and len({int(r['target_id']) for r in bench})==2000,'bench invalid')
    comp=read(multi/'results/COMPOSITE_S5_AUDIT_V1/COMPOSITE_S5_POINTWISE_2000.csv')
    insist(len(comp)==2000 and sum(truth(r['s5_pass']) for r in comp)==1774,'composite not frozen 1774')
    assert {int(r['target_id']) for r in comp}=={int(r['target_id']) for r in bench}
    for r in comp:
        b=next((x for x in bench if x['target_id']==r['target_id']),None)
        insist(b is not None and b['N120_expert']==r['expert'],'parent route mismatch id '+r['target_id'])
    return root,multi,h2,out,bench,comp

def base_run(root):
    return root/'experiments/stage4_expert_tuning/experiments'/STUDY/'experiments/N120_S1_R1'

def load_model_for_task(root,task,cfg,ck,expected_sha=None):
    import torch
    if expected_sha is not None:insist(sha(ck)==expected_sha,'checkpoint sha drift '+str(ck))
    # Same imports and model builder as historical N120 training.
    s4root=root/'experiments/stage4_expert_tuning/experiments/S4_AB_ANCHOR_DENSITY_V1/payload/code'
    code=base_run(root)/'code'
    for p in [s4root,code,Path(task['trainer']).parent]:
        if str(p) not in sys.path:sys.path.insert(0,str(p))
    tr=getmod(task['trainer'],'kh_sup_modal_tr_'+task['pinn_id'])
    model=tr.build_model(cfg)
    chk=torch.load(str(ck),map_location='cpu',weights_only=False)
    insist(isinstance(chk,dict) and 'model_state_dict' in chk,'invalid checkpoint '+str(ck))
    model.load_state_dict(chk['model_state_dict'],strict=True)
    return model.eval().cpu()

def load_model(root,multi,h2,parent,variant,comp_rows):
    import torch
    study=base_run(root)
    tasks=json.loads((study/'TASKS.json').read_text())
    tt=[t for t in tasks if t.get('pinn_id')==parent and int(t.get('N',0))==120]
    insist(len(tt)==1,'historical task not unique '+parent)
    task=tt[0]
    if variant=='ORIGINAL':
        cfg=json.loads(Path(task['config']).read_text())
        orig=study/'runs/N120'/parent
        name='best_joint_checkpoint.pt' if parent in ('PINN_02','PINN_04','PINN_05') else 'final_checkpoint.pt'
        ck=orig/name
        insist(ck.is_file(),'historical selected ck absent '+str(ck))
        m=load_model_for_task(root,task,cfg,ck)
        # Check frozen spectral predictions before any modal claims.
        subs=comp_rows[:min(4,len(comp_rows))]
        dtype=next(m.parameters()).dtype
        alpha=torch.tensor([[float(r['alpha'])] for r in subs],dtype=dtype)
        Mach=torch.tensor([[float(r['Mach'])] for r in subs],dtype=dtype)
        with torch.no_grad():cr,ci=m.get_spectrum(alpha,Mach)
        dif=max([max(abs(float(cr[i])-float(r['cr_pred'])),abs(float(ci[i])-float(r['ci_pred']))) for i,r in enumerate(subs)],default=0)
        insist(dif<5e-5,'frozen original checkpoint does NOT reproduce composite spectrum '+parent+' max diff '+str(dif))
        return m,{'checkpoint':str(ck),'sha256':sha(ck),'spectral_check_max_diff':dif}
    if parent=='PINN_02':
        manifest=json.loads((h2/'MANIFEST_H1_H2_V1.json').read_text())
        name='H2_CHILD_A' if variant=='A' else 'H2_CHILD_B'
        cfg=json.loads(Path(manifest['tasks'][name]['config']).read_text())
        ck=h2/'runs'/name/'best_joint_checkpoint.pt'
        done=json.loads((ck.parent/'COMPLETE_H1_H2.json').read_text())
        m=load_model_for_task(root,task,cfg,ck,done['sha_best_joint'])
    else:
        manifest=json.loads((multi/'MANIFEST_MULTISPLIT_V1.json').read_text())
        # Some versions use a different manifest basename; prefer exactly one matching file.
        name=parent+'_'+('CONTROL' if variant=='CONTROL' else variant)
        if 'tasks' not in manifest:
            matches=list(multi.glob('*MANIFEST*.json'))
            insist(len(matches)==1,'cannot locate multisplit task manifest')
        cfg=json.loads(Path(manifest['tasks'][name]['config']).read_text())
        ck=multi/'runs'/name/'best_joint_checkpoint.pt'
        done=json.loads((ck.parent/'COMPLETE_MULTISPLIT.json').read_text())
        m=load_model_for_task(root,task,cfg,ck,done['best_sha256'])
    return m,{'checkpoint':str(ck),'sha256':sha(ck)}

def model_variant(root,multi,h2,parent,row,comp_rows):
    v=VARIANTS.get(parent,'ORIGINAL')
    if v!='SPLIT':return v
    if parent=='PINN_02':return 'A' if float(row['Mach'])<=1.1+1e-12 else 'B'
    raise RuntimeError('Unexpected split '+parent)

def y_to_xi_fn(root):
    # Import mapping from exact historical module, no guessed tanh/arctan formula.
    import torch
    base=root/'experiments/stage4_expert_tuning/experiments/S4_AB_ANCHOR_DENSITY_V1/payload/code'
    if str(base) not in sys.path:sys.path.insert(0,str(base))
    # Import the same y_to_xi symbol actually used by the archived modal
    # loader (which may re-export it from another physical-code module).
    loader=base_run(root)/'code/modal_base_abl_v1.py'
    insist(loader.is_file(),'historical modal loader absent '+str(loader))
    code=loader.parent
    if str(code) not in sys.path:sys.path.insert(0,str(code))
    mod=getmod(loader,'kh_sup_modal_loader_mapping_verified')
    insist(callable(getattr(mod,'y_to_xi',None)),
           'historical modal loader does not expose y_to_xi')
    return mod.y_to_xi

def score_mode(model,refpath,alpha,Mach,fn):
    import numpy as np, torch
    with np.load(refpath,allow_pickle=False) as z:
        fields={'y','kappa','q','p_real','p_imag'}
        insist(fields.issubset(z.files),'reference missing '+str(fields-set(z.files)))
        y=np.asarray(z['y'],float);p=np.asarray(z['p_real'],float)+1j*np.asarray(z['p_imag'],float)
        kr=np.asarray(z['kappa'],float);qr=np.asarray(z['q'],float)
    insist(np.all(np.isfinite(y)) and np.all(np.diff(y)>0),'reference y not strictly increasing')
    insist(y.min()<=-12 and y.max()>=12,'reference misses common central window')
    grid=np.linspace(-12,12,NGRID)
    pr=np.interp(grid,y,p.real)+1j*np.interp(grid,y,p.imag)
    kref=np.interp(grid,y,kr);qref=np.interp(grid,y,qr)
    dr=pr*(kref+1j*qref)
    dtype=next(model.parameters()).dtype
    yt=torch.as_tensor(grid,dtype=dtype).reshape(-1,1)
    with torch.no_grad():
        xi=fn(yt,model.get_mapping_scale())
        insist(float(xi.abs().max())<=float(model.xi_max)+1e-9,'xi grid beyond model domain')
        ap=torch.full_like(yt,float(alpha));mp=torch.full_like(yt,float(Mach))
        raw=model(xi,ap,mp).cpu().numpy()
    k=raw[:,0];q=raw[:,1];logA=raw[:,2]
    insist(np.isfinite(raw).all(),'nonfinite network modal outputs')
    # q is the imaginary part of gamma=p'/p; integrate it for relative phase.
    phase=np.zeros(NGRID)
    phase[1:]=np.cumsum(.5*(q[1:]+q[:-1])*np.diff(grid))
    phase-=phase[NGRID//2]
    pp=np.exp(np.clip(logA,-70,70)+1j*phase)
    dp=pp*(k+1j*q)
    central=np.abs(pr)
    insist(np.max(central)>1e-14,'degenerate reference pressure')
    mask=central>=.02*np.max(np.abs(p))
    # We refuse to guess the canonical fallback; expose as unassessable if too short.
    if np.sum(mask)<32:
        return {'modal_status':'MASK_FALLBACK_NOT_CERTIFIED','modal_pass':'','p_rel_l2':'',
                'p_overlap':'','dp_overlap':'','mask_n':int(np.sum(mask))}
    a=np.vdot(pp[mask],pr[mask])/np.vdot(pp[mask],pp[mask])
    def overlap(x,z):
        den=np.linalg.norm(x)*np.linalg.norm(z)
        return float(abs(np.vdot(x,z))/den) if den>0 else math.nan
    e=float(np.linalg.norm(a*pp[mask]-pr[mask])/np.linalg.norm(pr[mask]))
    op=overlap(pp[mask],pr[mask]);od=overlap(dp[mask],dr[mask])
    insist(all(np.isfinite(x) for x in (e,op,od)),'nonfinite modal metrics')
    return {'modal_status':'EVALUATED','modal_pass':int(e<=.35 and op>=.9 and od>=.8),
            'p_rel_l2':e,'p_overlap':op,'dp_overlap':od,'mask_n':int(mask.sum())}

def preflight(a):
    root,multi,h2,out,bench,comp=load_sources(a)
    insist(not out.exists(),'output already exists '+str(out))
    refs,meta=reference_index(root,bench)
    out.mkdir(parents=True)
    (out/'WORKERS').mkdir()
    man={'version':'KH_SUP_COMPOSITE_MODAL_PROVISIONAL_V1','root':str(root),'multi':str(multi),'h2':str(h2),
         'points':str(Path(a.points).resolve()),'source_sha256':ORIG_SOURCE_SHA,
         'composite_sha256':sha(multi/'results/COMPOSITE_S5_AUDIT_V1/COMPOSITE_S5_POINTWISE_2000.csv'),
         'reference_counts':dict(Counter(x['kind'] for x in refs.values())),
         'reference_provenance':meta,'n_grid':NGRID,
         'scientific_status':'PROVISIONAL_NOT_FROZEN_S8: canonical mask fallback/interpolation not verified',
         'no_new_classical_calculations':True}
    (out/'MANIFEST.json').write_text(json.dumps(man,indent=2)+'\n')
    print('PREFLIGHT_PASS S5_COMPOSITE=1774/2000; REFERENCE_COUNTS',man['reference_counts'])
    print('WARNING: PROVISIONAL modal common-grid implementation; not certified frozen S8.')
    print('OUTPUT',out)

def worker(a):
    import numpy as np
    root,multi,h2,out,bench,comp=load_sources(a)
    insist((out/'MANIFEST.json').is_file(),'preflight required')
    man=json.loads((out/'MANIFEST.json').read_text())
    insist(man['source_sha256']==ORIG_SOURCE_SHA,'manifest drift')
    exp=a.expert
    insist(exp in EXPERTS,'expert must be PINN_01..PINN_17')
    dest=out/'WORKERS'/f'{exp}.csv'
    insist(not dest.exists(),'worker already completed; never overwrite '+str(dest))
    refs,meta=reference_index(root,bench)
    b={int(r['target_id']):r for r in bench}
    mine=[r for r in comp if r['expert']==exp]
    insist(mine,'expert with no points '+exp)
    fn=y_to_xi_fn(root)
    models={};cmeta={};res=[]
    for r in mine:
        vid=model_variant(root,multi,h2,exp,r,mine)
        if vid not in models:models[vid],cmeta[vid]=load_model(root,multi,h2,exp,vid,[z for z in mine if model_variant(root,multi,h2,exp,z,mine)==vid])
        tid=int(r['target_id']);ref=refs[tid];status=ref['kind'];vals={}
        if not ref.get('path') or ref.get('spectrum_difference',0)>1e-6:
            vals={'modal_status':'REF_UNAVAILABLE_OR_BRANCH_LABEL_DIFFERENCE','modal_pass':'','p_rel_l2':'','p_overlap':'','dp_overlap':'','mask_n':''}
        else:
            try:vals=score_mode(models[vid],ref['path'],float(r['alpha']),float(r['Mach']),fn)
            except Exception as e:
                vals={'modal_status':'EVAL_ERROR_'+type(e).__name__,'modal_pass':'','p_rel_l2':'','p_overlap':'','dp_overlap':'','mask_n':'','error_detail':str(e)[:160]}
        rec={'target_id':tid,'Mach':r['Mach'],'alpha':r['alpha'],'expert':exp,
             'selected_variant':r['selected_variant'],'selected_child':vid,
             's5_pass':int(truth(r['s5_pass'])),'reference_kind':status,
             'ref_spectrum_diff':ref.get('spectrum_difference',''),
             'ref_modal_sha256':sha(ref['path']) if ref.get('path') and Path(ref['path']).is_file() else '',
             **vals}
        if 'error_detail' not in rec:rec['error_detail']=''
        res.append(rec)
    writetable(dest,res)
    (out/'WORKERS'/f'{exp}.json').write_text(json.dumps({'expert':exp,'count':len(res),'csv_sha256':sha(dest),
             'checkpoints':cmeta},indent=2)+'\n')
    print('WORKER_PASS',exp,len(res),'evaluated',sum(z['modal_status']=='EVALUATED' for z in res),
          'missing',sum(z['modal_status']!='EVALUATED' for z in res))

def report(a):
    root,multi,h2,out,bench,comp=load_sources(a)
    insist((out/'MANIFEST.json').is_file(),'no manifest')
    allrows=[]
    for e in EXPERTS:
        p=out/'WORKERS'/f'{e}.csv';m=out/'WORKERS'/f'{e}.json'
        insist(p.is_file() and m.is_file(),'worker missing '+e)
        j=json.loads(m.read_text());insist(sha(p)==j['csv_sha256'],'worker SHA mismatch '+e)
        allrows.extend(read(p))
    ids=[int(r['target_id']) for r in allrows]
    insist(len(ids)==len(set(ids))==2000,'must have 2000 distinct targets')
    assert sum(truth(r['s5_pass']) for r in allrows)==1774
    categories=Counter();by_expert=defaultdict(Counter)
    for r in allrows:
        if r['modal_status']!='EVALUATED':cat='MODAL_UNAVAILABLE_OR_UNVERIFIED'
        else:
            sp=truth(r['s5_pass']);mo=truth(r['modal_pass'])
            cat='JOINT_PASS' if sp and mo else ('SPECTRAL_ONLY_FAIL' if not sp and mo else ('MODAL_ONLY_FAIL' if sp and not mo else 'BOTH_FAIL'))
        r['joint_category_provisional']=cat
        categories[cat]+=1;by_expert[r['expert']][cat]+=1
    outrows=sorted(allrows,key=lambda x:int(x['target_id']))
    dest=out/'COMPOSITE_S5_MODAL_PROVISIONAL_POINTWISE_2000.csv'
    insist(not dest.exists(),'report already exists; never overwrite')
    writetable(dest,outrows)
    expert=[]
    for e in EXPERTS:
        rs=[r for r in outrows if r['expert']==e];stat=by_expert[e]
        expert.append({'expert':e,'n':len(rs),**{k:stat[k] for k in ('SPECTRAL_ONLY_FAIL','MODAL_ONLY_FAIL','BOTH_FAIL','JOINT_PASS','MODAL_UNAVAILABLE_OR_UNVERIFIED')}})
    writetable(out/'COMPOSITE_MODAL_BY_EXPERT.csv',expert)
    textlines=['COMPOSITE N120 — MODAL/SPECTRAL TAXONOMY; PROVISIONAL NOT FROZEN S8',
               'CLASSIFICATION ON SAME 2000 REF2000 DEVELOPMENT POINTS; NO NEW CLASSICAL CALCULATIONS',
               'S5_SPECTRAL_PASS 1774/2000','S5_SPECTRAL_FAIL 226/2000']
    for k in ('SPECTRAL_ONLY_FAIL','MODAL_ONLY_FAIL','BOTH_FAIL','JOINT_PASS','MODAL_UNAVAILABLE_OR_UNVERIFIED'):
        textlines.append(k+' '+str(categories[k]))
    textlines+=['','JOINT_PASS_WITH_V2_SCREEN_PASS '+str(sum(r['joint_category_provisional']=='JOINT_PASS' and r['reference_kind']=='V2_SCREEN_PASS' for r in outrows)),
                'JOINT_PASS_WITH_V3_NUMERIC_CANDIDATE '+str(sum(r['joint_category_provisional']=='JOINT_PASS' and r['reference_kind']=='V3_NUMERIC_CANDIDATE' for r in outrows)),
                'MODAL_STATUS',str(dict(Counter(r['modal_status'] for r in outrows))),
                'REFERENCE_KIND',str(dict(Counter(r['reference_kind'] for r in outrows))),
                'WARNING: V3 SCREEN_PASS means numerical status, NOT verified physical Blumen branch.',
                'WARNING: grid [-12,12] 241 uniform points; default mask 2%; no fallback selected.',
                'WARNING: exact canonical subsonic interpolation/mask fallback pending verification;',
                'the results are a transparent provisional diagnostic, NOT a certified S8.',
                'REF2000 is a development set and not independent validation.']
    (out/'REPORT.txt').write_text('\n'.join(textlines)+'\n')
    print('\n'.join(textlines))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=('prepare','worker','report'),required=True)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--multi',type=Path,required=True)
    ap.add_argument('--h2',type=Path,required=True)
    ap.add_argument('--points',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--expert',default='')
    a=ap.parse_args()
    if a.stage=='prepare':preflight(a)
    elif a.stage=='worker':worker(a)
    else:report(a)
if __name__=='__main__':
    try:main()
    except Exception as e:
        print(type(e).__name__+': '+str(e),file=sys.stderr);sys.exit(2)
