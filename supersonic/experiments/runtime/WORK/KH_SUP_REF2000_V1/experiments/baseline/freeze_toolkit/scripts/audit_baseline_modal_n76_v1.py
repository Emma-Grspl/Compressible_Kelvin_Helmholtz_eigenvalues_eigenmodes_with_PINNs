#!/usr/bin/env python3
"""READ-ONLY inference audit of original N76 fullc baseline on all 76 classical modal anchors.

Outputs per-chart modal scores for 152 chart uses, plus aggregated chart-use and
unique-anchor diagnostics. NOT an independent/held-out modal test.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

CHARTS = ('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32')
TRAINER_SHA = '03a10f13c77fbdb18487eddd56a639ccfc1cf4cb919d686e67b2de4f43d216b9'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):h.update(buf)
    return h.hexdigest()

def loadj(p):return json.loads(Path(p).read_text())
def coord(m,a):return (round(float(m),9),round(float(a),9))
def readcsv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def full_index(atlas):
    rows=readcsv(atlas/'MODAL_REFERENCE_INDEX_76.csv')
    if len(rows)!=76:raise RuntimeError('Expected 76 indexed classical modes')
    index={}
    for r in rows:
        k=coord(r['Mach'],r['alpha'])
        if k in index:raise RuntimeError('Duplicate modal reference coordinate '+str(k))
        for name,hash_field in [('mode_npz','mode_npz_sha256'),('source_result','source_result_sha256')]:
            path=Path(r[name]);h=r[hash_field]
            if not path.is_file() or sha(path)!=h:raise RuntimeError('Missing/modified source: '+str(path))
        index[k]=r
    return index

def ref_arrays(npz):
    # Classical frozen P3 reconstruct_mode stores arrays as modal_nominal__<field>.
    name='modal_nominal__'
    fields={k[len(name):]:np.asarray(npz[k]) for k in npz.files if k.startswith(name)}
    if 'y' not in fields:raise RuntimeError('modal_nominal__y not found; available: '+repr(npz.files[:30]))
    y=np.asarray(fields['y'],float).reshape(-1)
    if not np.isfinite(y).all() or len(y)<32:raise RuntimeError('Invalid modal reference y')
    order=np.argsort(y)
    y=y[order]
    if not np.all(np.diff(y)>0):raise RuntimeError('Classical modal y must be unique/increasing')
    def field(key):
        if key not in fields:return None
        v=np.asarray(fields[key]).reshape(-1)
        if len(v)!=len(y):raise RuntimeError('Modal array length mismatch: '+key)
        return v[order]
    p=field('p')
    if p is None:
        real=field('p_real');imag=field('p_imag')
        if real is not None and imag is not None:p=real+1j*imag
    if p is None:
        raise RuntimeError('No actual complex pressure field p in nominal reconstruction; available: '+repr(sorted(fields)))
    p=np.asarray(p,complex)
    gamma=field('gamma')
    kappa=field('kappa');q=field('q')
    if gamma is not None:
        if kappa is None:kappa=np.asarray(gamma).real
        if q is None:q=np.asarray(gamma).imag
    if kappa is None or q is None:
        raise RuntimeError('Missing kappa/q or complex gamma in nominal reference; fields='+repr(sorted(fields)))
    kappa=np.asarray(kappa,float);q=np.asarray(q,float)
    if not all(np.isfinite(v).all() for v in [p.real,p.imag,kappa,q]):
        raise RuntimeError('Nonfinite nominal modal fields')
    return y,p,kappa,q

def preflight(args):
    atlas=args.atlas;recon=args.recon;repo=args.repo
    if not atlas.is_dir() or not recon.is_dir() or not repo.is_dir():raise RuntimeError('Missing source path')
    trainer=repo/'scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'
    if sha(trainer)!=TRAINER_SHA:raise RuntimeError('Frozen trainer hash mismatch: '+sha(trainer))
    idx=full_index(atlas)
    assert len(idx)==76
    chart_coord={}
    uses=0
    for chart in CHARTS:
        run=atlas/'runs'/chart
        paths=['final_checkpoint.pt','initial_checkpoint.pt','best_joint_checkpoint.pt','resolved_config.json','spectral_metrics.json','training_history.csv']
        if any(not (run/x).is_file() for x in paths):raise RuntimeError(chart+': incomplete frozen run')
        conf=loadj(run/'resolved_config.json')
        if conf.get('use_modal_supervision') is not False or int(conf.get('n_modal_anchors',-1))!=0:
            raise RuntimeError(chart+': historical baseline is not modal-supervision OFF')
        datafile=Path(conf['dataset_file'])
        if not datafile.is_file():raise RuntimeError('Training dataset missing: '+str(datafile))
        rows=readcsv(datafile)
        if len(rows)<1:raise RuntimeError(chart+': empty chart dataset')
        ids=set()
        for row in rows:
            k=coord(row['Mach'],row['alpha']);ids.add(k)
            if k not in idx:raise RuntimeError(chart+': anchor coordinate not in N76 '+str(k))
            if row['mach_split'].strip()!='train' or row['usable_as_training_anchor'].strip().lower() not in ('true','1','yes','y'):
                raise RuntimeError(chart+': training-eligibility differs from historical run')
            r=idx[k]
            if abs(float(row['cr'])-float(r['cr']))>1e-9 or abs(float(row['ci'])-float(r['ci']))>1e-9:
                raise RuntimeError(chart+': reference eigenvalue and mode mismatch '+str(k))
        uses+=len(rows);chart_coord[chart]=ids
    if uses!=152 or len(set.union(*chart_coord.values()))!=76:
        raise RuntimeError('Expected 152 training uses / 76 unique anchors')
    if args.verbose:
        for i,k in enumerate(sorted(idx)):
            r=idx[k]
            with np.load(r['mode_npz'],allow_pickle=False) as z:
                y,p,kappa,q=ref_arrays(z)
                if i in (0,6,75):print('[SCHEMA]',i,'keys=',list(z.files)[:25], 'y-size=',len(y), flush=True)
        print('[OK] 76 nominal reference arrays readable',flush=True)
    print('[PREFLIGHT OK] 12 charts, 76 unique modes, 152 chart uses, original trainer pinned',flush=True)
    return idx

def phase_integration(y,q):
    dyd=np.diff(y)
    phases=np.r_[0,np.cumsum(0.5*(q[1:]+q[:-1])*dyd)]
    c=np.argmin(abs(y))
    return phases-phases[c]

def aligned_error(pred,ref,mask):
    p=pred[mask];r=ref[mask]
    den=np.vdot(p,p)
    norm=np.linalg.norm(r)
    if abs(den)<1e-20 or norm<1e-20:return float('nan'),float('nan')
    scale=np.vdot(p,r)/den
    err=float(np.linalg.norm(scale*p-r)/norm)
    ov=float(abs(np.vdot(r,p))/(np.linalg.norm(r)*np.linalg.norm(p)))
    return err,ov

def nrmse(pred,ref,mask):
    return float(np.sqrt(np.mean((pred[mask]-ref[mask])**2))/max(float(np.sqrt(np.mean(ref[mask]**2))),1e-12))

def evaluate_chart(args,chart,index):
    import torch
    trainerpath=args.repo/'scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'
    sys.path.insert(0,str(args.repo))
    from scripts.pinn_supersonic import train_global_supersonic_kappa_q_logamp_continuousM as trainer
    from src.physics.kh_supersonic_riccati_residual import y_to_xi
    torch.set_num_threads(max(1,args.cpus))
    dev=torch.device('cpu')
    run=args.atlas/'runs'/chart
    cp=torch.load(run/'final_checkpoint.pt',map_location=dev,weights_only=False)
    conf=loadj(run/'resolved_config.json')
    if cp['config'] != conf:raise RuntimeError(chart+': checkpoint config differs from resolved config')
    model=trainer.build_model(conf).to(dev)
    model.load_state_dict(cp['model_state_dict'],strict=True)
    model.eval()
    dtype=next(model.parameters()).dtype
    mapping=float(model.get_mapping_scale().detach().cpu())
    xi_max=float(model.xi_max.detach().cpu())
    rows=readcsv(conf['dataset_file'])
    output=[]
    for n,r in enumerate(rows,1):
        m=float(r['Mach']);a=float(r['alpha']);ref=index[coord(m,a)]
        with np.load(ref['mode_npz'],allow_pickle=False) as z:
            y,p_ref,kref,qref=ref_arrays(z)
        # Select fixed core (no extrapolation beyond the neural coordinate interval).
        core40=np.abs(y)<=40.0+1e-12
        if int(core40.sum())<32:raise RuntimeError(chart+': insufficient mode core40 grid')
        y=y[core40];p_ref=p_ref[core40];kref=kref[core40];qref=qref[core40]
        yc=torch.tensor(y[:,None],dtype=dtype,device=dev)
        xi=y_to_xi(yc,mapping)
        if torch.max(torch.abs(xi)).item()>xi_max+1e-9:
            raise RuntimeError(chart+': core points outside PINN xi_max')
        outs=[]
        with torch.no_grad():
            for lo in range(0,len(y),1024):
                ss=xi[lo:lo+1024]
                aa=torch.full_like(ss,a);mm=torch.full_like(ss,m)
                outs.append(model(ss,aa,mm).detach().cpu().numpy())
            alpha=torch.tensor([[a]],dtype=dtype)
            mach=torch.tensor([[m]],dtype=dtype)
            cr,ci=model.get_spectrum(alpha,mach)
        pred=np.concatenate(outs,axis=0)
        kp,qp,lp=[pred[:,i] for i in range(3)]
        if not np.isfinite(pred).all():raise RuntimeError(chart+': nonfinite PINN modes')
        near_zero=int(np.argmin(abs(y)))
        center=p_ref[near_zero]
        if abs(center)<1e-14:raise RuntimeError(chart+': reference pressure center degenerate')
        pref_g=p_ref/center
        amp=abs(pref_g)
        p_pred=np.exp(np.clip(lp,-50,20)+1j*phase_integration(y,qp))
        core20=np.abs(y)<=20.0
        supp=(np.abs(y)<=40.0)&(amp>=1e-4)
        for label,mask in [('core20',core20),('core40',np.ones(len(y),bool)),('support40',supp)]:
            if mask.sum()<16:raise RuntimeError(chart+': insufficient points '+label)
        l2_20,ov20=aligned_error(p_pred,pref_g,core20)
        l2_40,ov40=aligned_error(p_pred,pref_g,np.ones(len(y),bool))
        l2_s,ovs=aligned_error(p_pred,pref_g,supp)
        if not all(math.isfinite(v) for v in [l2_20,l2_40,l2_s,ov20,ov40,ovs]):raise RuntimeError(chart+': invalid aligned pressure metrics')
        ref_logamp=np.log(np.maximum(amp,1e-30))
        row={'chart':chart,'anchor_id':int(ref['anchor_id']),'Mach':m,'alpha':a,
             'global_master_split':ref['global_master_split'],
             'n_y_core40':len(y),'n_support40':int(supp.sum()),
             'cr_reference':float(r['cr']),'ci_reference':float(r['ci']),
             'cr_pinn':float(cr.item()),'ci_pinn':float(ci.item()),
             'cr_abs_error':abs(float(cr.item())-float(r['cr'])),
             'ci_abs_error':abs(float(ci.item())-float(r['ci'])),
             'pressure_rel_l2_aligned_core20':l2_20,
             'pressure_rel_l2_aligned_core40':l2_40,
             'pressure_rel_l2_aligned_support40':l2_s,
             'pressure_overlap_core20':ov20,'pressure_overlap_core40':ov40,'pressure_overlap_support40':ovs,
             'kappa_nrmse_core40':nrmse(kp,kref,np.ones(len(y),bool)),
             'q_nrmse_core40':nrmse(qp,qref,np.ones(len(y),bool)),
             'logamp_rmse_support40':float(np.sqrt(np.mean((lp[supp]-ref_logamp[supp])**2))),
             'nominal_reference_sha256':ref['mode_npz_sha256'],
             'reference_note':ref['modal_status']}
        output.append(row)
        print(f'[MODAL] {chart} {n}/{len(rows)} M={m:g} alpha={a:g} L2p40={l2_40:.6g} overlap40={ov40:.6g}',flush=True)
    dest=args.out/chart
    if dest.exists():raise RuntimeError('Refusing to overwrite '+str(dest))
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/'POINTWISE.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
    d={'chart':chart,'n':len(output),'checkpoint_sha256':sha(run/'final_checkpoint.pt'),
       'data_sha256':sha(conf['dataset_file']),
       'mean_p_aligned_core40':float(np.mean([r['pressure_rel_l2_aligned_core40'] for r in output])),
       'max_p_aligned_core40':float(np.max([r['pressure_rel_l2_aligned_core40'] for r in output])),
       'meaning':'modal scores on TRAINED SPECTRAL anchor coordinates only; reference modes not used to train baseline'}
    (dest/'SUMMARY.json').write_text(json.dumps(d,indent=2)+'\n')
    print('[DONE]',chart,'modal_mean_p40=',d['mean_p_aligned_core40'],flush=True)

def summarize(args):
    out=args.out
    if (out/'00_SUMMARY.json').exists():raise RuntimeError('Summary already exists; immutable')
    allrows=[];per={}
    for chart in CHARTS:
        sub=out/chart
        if not (sub/'POINTWISE.csv').is_file() or not (sub/'SUMMARY.json').is_file():
            raise RuntimeError('Missing complete chart '+chart)
        rows=readcsv(sub/'POINTWISE.csv');d=loadj(sub/'SUMMARY.json')
        if len(rows)!=d['n']:raise RuntimeError('Chart count mismatch '+chart)
        allrows+=rows;per[chart]=d
    if len(allrows)!=152 or len({coord(r['Mach'],r['alpha']) for r in allrows})!=76:
        raise RuntimeError('Expected precisely 152 uses and 76 unique modes')
    keys=('pressure_rel_l2_aligned_core20','pressure_rel_l2_aligned_core40','pressure_rel_l2_aligned_support40',
          'pressure_overlap_core40','kappa_nrmse_core40','q_nrmse_core40','logamp_rmse_support40',
          'cr_abs_error','ci_abs_error')
    def stats(vals):
        x=np.asarray(vals,float)
        if not np.isfinite(x).all():raise RuntimeError('Nonfinite aggregated metric')
        return {'mean':float(x.mean()),'median':float(np.median(x)),
                'p95':float(np.quantile(x,.95)),'max':float(x.max())}
    chartuse={k:stats([float(r[k]) for r in allrows]) for k in keys}
    grouped={}
    for r in allrows:grouped.setdefault(coord(r['Mach'],r['alpha']),[]).append(r)
    unique_anchor={k:stats([float(np.mean([float(r[k]) for r in group])) for group in grouped.values()]) for k in keys}
    summary={'version':'N76_BASELINE_MODAL_AUDIT_V1','status':'DIAGNOSTIC_ON_TRAINED_COORDINATES_NOT_INDEPENDENT_MODAL_TEST',
             'chart_uses':len(allrows),'unique_anchors':len(grouped),'chart_use_stats':chartuse,
             'unique_anchor_mean_across_charts_stats':unique_anchor,
             'per_chart':per,
             'modal_error_definition':'Phase/amplitude-aligned complex p relative L2 on fixed |y|<=40; q integrated via trapezoids; kappa/q NRMSE and logamp support RMSE reported separately.',
             'important':'Previous baseline modal-target loss OFF. These are in-sample modal diagnostics on spectral-training coordinates. Do not claim reference modes independent/holdout.',
             'test_sealed':True}
    if (out/'01_ALL_CHART_ANCHOR_MODAL_METRICS.csv').exists():raise RuntimeError('Refusing to overwrite aggregate')
    with (out/'01_ALL_CHART_ANCHOR_MODAL_METRICS.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    (out/'00_SUMMARY.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print('[DONE] 12 charts 152 uses 76 unique, mean aligned p40 (uses):',chartuse['pressure_rel_l2_aligned_core40']['mean'],flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',required=True,type=Path)
    ap.add_argument('--atlas',required=True,type=Path)
    ap.add_argument('--recon',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--cpus',type=int,default=4)
    ap.add_argument('--verbose',action='store_true')
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--chart',choices=CHARTS)
    group.add_argument('--summarize',action='store_true')
    args=ap.parse_args()
    args.repo=args.repo.resolve();args.atlas=args.atlas.resolve();args.recon=args.recon.resolve();args.out=args.out.resolve()
    if args.out==args.atlas or args.atlas in args.out.parents or args.out==args.recon or args.recon in args.out.parents:
        raise RuntimeError('Output must be separate from training and N76 sources')
    if args.summarize:return summarize(args)
    if args.chart and (args.out/args.chart).exists():raise RuntimeError('Already evaluated '+args.chart)
    index=preflight(args)
    if args.preflight:
        if args.verbose:
            print('[READY] No model inference or file modification performed')
    elif args.chart:evaluate_chart(args,args.chart,index)

if __name__=='__main__':main()
