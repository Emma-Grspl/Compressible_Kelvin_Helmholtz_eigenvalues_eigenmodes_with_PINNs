"""Only new scientific term for the N76 FULLC A/B experiment.

Frozen nominal classical modes -> (kappa, q, log|p/p(0)|) at fixed
128 y coordinates per anchor within |y|<=40, from the historical 76 anchors.
No RNG used, no change to existing physics/spectral sampling.
"""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import torch
from src.physics.kh_supersonic_riccati_residual import y_to_xi

POINTS_PER_ANCHOR = 128

def key(m, a):
    return (round(float(m), 9), round(float(a), 9))

def nominal(npz):
    prefix = 'modal_nominal__'
    d = {k[len(prefix):]: np.asarray(npz[k]) for k in npz.files if k.startswith(prefix)}
    if 'y' not in d:
        raise RuntimeError('Missing nominal y: '+repr(list(d)))
    y = np.asarray(d['y'], float).reshape(-1)
    order = np.argsort(y)
    y = y[order]
    if len(y) < 32 or not np.all(np.diff(y) > 0):
        raise RuntimeError('Invalid nominal grid')
    def field(name):
        if name not in d: return None
        v = np.asarray(d[name]).reshape(-1)
        if len(v) != len(y): raise RuntimeError('Modal shape mismatch '+name)
        return v[order]
    p = field('p')
    if p is None:
        r, im = field('p_real'), field('p_imag')
        if r is not None and im is not None:
            p = r + 1j*im
    if p is None: raise RuntimeError('Complex pressure missing')
    p = np.asarray(p, complex)
    kappa, q, gamma = field('kappa'), field('q'), field('gamma')
    if gamma is not None:
        if kappa is None: kappa = np.asarray(gamma).real
        if q is None: q = np.asarray(gamma).imag
    if kappa is None or q is None: raise RuntimeError('Nominal gamma components missing')
    kappa, q = np.asarray(kappa,float), np.asarray(q,float)
    if not all(np.isfinite(z).all() for z in (y,p.real,p.imag,kappa,q)):
        raise RuntimeError('Non-finite nominal mode')
    return y,p,kappa,q

def _read(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def _as_tensor(arr, model, device):
    dtype = next(model.parameters()).dtype
    return torch.as_tensor(np.asarray(arr, float), dtype=dtype, device=device).reshape(-1,1)

def load_all_modal_targets(config, frame, model, device):
    if not config.get('use_modal_supervision'):
        raise RuntimeError('Direct modal supervision must be enabled')
    index_rows = _read(config['modal_reference_index'])
    if (not index_rows): raise RuntimeError('Expected exactly 127 certified nominal modal references')
    index = {key(r['Mach'],r['alpha']):r for r in index_rows}
    if (len(index) != len(index_rows)): raise RuntimeError('Duplicate modal coordinate in reference index')
    anchors=frame[(frame['mach_split']=='train') & frame['usable_as_training_anchor']]
    if len(anchors)!=int(config['n_modal_anchors']):
        raise RuntimeError('Modal anchor count mismatch for chart')
    if len(anchors)==0: raise RuntimeError('Empty modal training anchors')
    assert POINTS_PER_ANCHOR == 128
    mapping = model.get_mapping_scale()
    xi_max = float(model.xi_max.detach().cpu())
    grouped={}
    for r in anchors.itertuples(index=False):
        m,a = float(r.Mach), float(r.alpha)
        anchor = index.get(key(m,a))
        if anchor is None: raise RuntimeError(f'Missing nominal mode: {m},{a}')
        with np.load(anchor['mode_npz'],allow_pickle=False) as z:
            y,p,k,q=nominal(z)
        sel=np.flatnonzero(np.abs(y)<=40.0+1e-12)
        if len(sel)<POINTS_PER_ANCHOR:
            raise RuntimeError(f'Insufficient mode grid at M={m} alpha={a}: {len(sel)}')
        take=sel[np.rint(np.linspace(0,len(sel)-1,POINTS_PER_ANCHOR)).astype(int)]
        # This is the same center gauge as the frozen baseline modal audit.
        center=p[np.argmin(np.abs(y))]
        if abs(center)<1e-14:raise RuntimeError('Degenerate nominal center pressure')
        logamp=np.log(np.maximum(np.abs(p[take]/center),1e-30))
        arr=np.column_stack([y[take],k[take],q[take],logamp])
        if not np.isfinite(arr).all():raise RuntimeError('Nonfinite supervised target')
        grouped.setdefault(m,[]).append((a,arr))
    targets={}
    for mach,items in grouped.items():
        items.sort(key=lambda z:z[0])
        stack=np.concatenate([x[1] for x in items],axis=0)
        y=_as_tensor(stack[:,0],model,device)
        xi=y_to_xi(y,mapping)
        if float(xi.abs().max().detach().cpu()) > xi_max+1e-9:
            raise RuntimeError('Modal target outside neural xi domain')
        alphas=np.concatenate([np.full(len(x[1]),x[0]) for x in items])
        k=_as_tensor(stack[:,1],model,device)
        q=_as_tensor(stack[:,2],model,device)
        lp=_as_tensor(stack[:,3],model,device)
        mask=(lp[:,0]>-12.0)
        if mask.sum().item()<32:raise RuntimeError('Insufficient modal logamplitude support')
        targets[mach]={
          'xi':xi.detach(), 'alpha':_as_tensor(alphas,model,device),
          'mach':_as_tensor(np.full(len(alphas),mach),model,device),
          'kappa':k, 'q':q, 'log_amp':lp, 'log_amp_mask':mask,
          'kappa_scale':torch.std(k).clamp_min(.02),
          'q_scale':torch.std(q).clamp_min(.02),
          'log_amp_scale':torch.std(lp[mask]).clamp_min(.5),
        }
    if sum(len(v) for v in grouped.values()) != len(anchors):
        raise RuntimeError('Modal target count mismatch')
    return targets

def compute_modal_supervision(model, targets, weights):
    pred=model(targets['xi'], targets['alpha'], targets['mach'])
    k=((pred[:,0:1]-targets['kappa'])/targets['kappa_scale']).square().mean()
    q=((pred[:,1:2]-targets['q'])/targets['q_scale']).square().mean()
    mask=targets['log_amp_mask']
    log=((pred[mask,2:3]-targets['log_amp'][mask])/targets['log_amp_scale']).square().mean()
    losses={'modal_kappa':k,'modal_q':q,'modal_log_amp':log}
    total=sum(float(weights[n])*v for n,v in losses.items())
    if not torch.isfinite(total):raise RuntimeError('Nonfinite direct modal loss')
    return total,{name:float(v.detach()) for name,v in losses.items()}
