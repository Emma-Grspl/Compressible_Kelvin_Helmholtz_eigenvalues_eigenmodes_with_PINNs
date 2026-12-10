"""Experimental direct complex pressure modal supervision and residuals.

Uses exactly the historical 128 spatial samples per full classical anchor,
complex center gauge, historical physics sampler and spectral loss. The direct
loss numerics differ inherently from historical Riccati losses: do not claim
identical loss scales, only a controlled change of modal representation.
"""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import torch
from modal_c00_abl_v1 import nominal, POINTS_PER_ANCHOR
from kh_direct_historical_helpers_v1 import spectral_loss, sample_interior
from src.physics.kh_supersonic_riccati_residual import (
    xi_to_y, dy_dxi, y_to_xi, base_velocity,
    base_velocity_derivative, differentiate, asymptotic_riccati_gammas,
)


def _t(array, model, device):
    return torch.as_tensor(np.asarray(array, dtype=float),
                           dtype=next(model.parameters()).dtype, device=device).reshape(-1,1)


def load_all_modal_targets(config, frame, model, device):
    if not config.get('use_modal_supervision', False):
        raise RuntimeError('STOP: complete modal supervision required')
    with Path(config['modal_reference_index']).open(newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    def key(m,a):return (round(float(m),9),round(float(a),9))
    ix={key(r['Mach'],r['alpha']):r for r in rows}
    if len(ix)!=len(rows): raise RuntimeError('STOP: duplicated modal index coordinate')
    anchors=frame[(frame['mach_split']=='train') & frame['usable_as_training_anchor']]
    if len(anchors)!=int(config['n_modal_anchors']) or len(anchors)!=int(config['n_spectral_anchors']):
        raise RuntimeError('STOP: complete classical anchor count mismatch')
    grouped={}; included=[]
    for r in anchors.itertuples(index=False):
        m,a=float(r.Mach),float(r.alpha)
        loc=ix.get(key(m,a))
        if loc is None: raise RuntimeError(f'STOP: no nominal complete eigenmode {m} {a}')
        with np.load(loc['mode_npz'],allow_pickle=False) as z:
            y,p,kappa,q=nominal(z)
        valid=np.flatnonzero(np.abs(y)<=40+1e-12)
        if len(valid)<POINTS_PER_ANCHOR:
            raise RuntimeError('STOP: incomplete nominal mode y grid '+str(key(m,a)))
        take=valid[np.rint(np.linspace(0,len(valid)-1,POINTS_PER_ANCHOR)).astype(int)]
        center=p[np.argmin(np.abs(y))]
        if abs(center)<1e-14:raise RuntimeError('STOP: zero pressure gauge '+str(key(m,a)))
        pr=p[take]/center
        derivative=pr*(kappa[take]+1j*q[take])
        logamp=np.log(np.maximum(abs(pr),1e-30))
        if not (np.isfinite(pr).all() and np.isfinite(derivative).all()):
            raise RuntimeError('STOP: nonfinite complex modal target')
        arr=np.column_stack((y[take],pr.real,pr.imag,derivative.real,derivative.imag,logamp))
        grouped.setdefault(m,[]).append((a,arr));included.append(key(m,a))
    if len(included)!=len(set(included)) or len(included)!=len(anchors):
        raise RuntimeError('STOP: repeated or missing full classical anchor')
    result={}
    for mach,items in grouped.items():
        items.sort(key=lambda t:t[0]); n=sum(len(v) for _,v in items)
        yy=np.concatenate([v[:,0] for _,v in items]); aa=np.concatenate([np.full(len(v),a) for a,v in items])
        d=np.concatenate([v for _,v in items])
        xi=y_to_xi(_t(yy,model,device),model.get_mapping_scale())
        if float(xi.abs().max().detach().cpu())>float(model.xi_max.detach().cpu())+1e-9:
            raise RuntimeError('STOP: reference spatial coordinate outside model domain')
        mask=_t(d[:,5],model,device)[:,0]>-12
        if int(mask.sum())<32:raise RuntimeError('STOP: insufficient modal supervision mask')
        p=_t(d[:,1:3],model,device).view(n,2)
        q=_t(d[:,3:5],model,device).view(n,2)
        # Single complex gauge applies to BOTH pressure and its physical derivative.
        ps=torch.sqrt(p.square().sum(-1).mean()).clamp_min(.10).detach()
        qs=torch.sqrt(q.square().sum(-1).mean()).clamp_min(.02).detach()
        result[mach]={'xi':xi.detach(),'alpha':_t(aa,model,device),
          'mach':_t(np.full(n,mach),model,device),'p':p,'dp':q,'mask':mask,
          'p_scale':ps,'dp_scale':qs,'anchors':len(items)}
    if sum(t['anchors'] for t in result.values())!=len(anchors):
        raise RuntimeError('STOP: anchor-per-Mach accounting mismatch')
    return result


def compute_modal_supervision(model, targets, weights):
    pred=model(targets['xi'], targets['alpha'], targets['mach'])
    mask=targets['mask']
    p_loss=((pred[mask,:2]-targets['p'][mask])/targets['p_scale']).square().sum(-1).mean()
    q_loss=((pred[mask,2:4]-targets['dp'][mask])/targets['dp_scale']).square().sum(-1).mean()
    total=float(weights['modal_pressure'])*p_loss+float(weights['modal_gradient'])*q_loss
    if not torch.isfinite(total):raise RuntimeError('STOP: nonfinite modal-supervision loss')
    vals={'modal_pressure':float(p_loss.detach()),'modal_gradient':float(q_loss.detach())}
    return total,vals


def complex_fields(model, xi, alpha, mach):
    pr=model(xi,alpha,mach)
    return torch.complex(pr[:,:1],pr[:,1:2]),torch.complex(pr[:,2:3],pr[:,3:4])


def compute_losses(model, config, *, spectral_targets, modal_targets, generator,
                   n_interior, n_boundary, include_spectral, include_modal, device):
    # Exact historical interior sampling AST and Mach-context RNG policy.
    cfg=config['model'];w=config['direct_loss_weights'];mach=float(config['Mach'])
    xi,alpha=sample_interior(model,n_points=n_interior,
        alpha_min=float(config['alpha_min']),alpha_max=float(config['alpha_max']),
        xi_max=float(cfg['xi_max']),generator=generator,device=device)
    p,qp=complex_fields(model,xi,alpha,None)
    jac=dy_dxi(xi,model.get_mapping_scale())
    py=torch.complex(differentiate(p.real,xi)/jac,differentiate(p.imag,xi)/jac)
    qpy=torch.complex(differentiate(qp.real,xi)/jac,differentiate(qp.imag,xi)/jac)
    y=xi_to_y(xi,model.get_mapping_scale())
    U=base_velocity(y);Uy=base_velocity_derivative(y)
    cr,ci=model.get_spectrum(alpha)
    d=torch.complex(U-cr,-ci)
    R=1.0-mach**2*d.square()
    # Pole-free residual is algebraically identical to compressible pressure ODE.
    comp=py-qp
    ode=d*qpy-2*Uy*qp-alpha.square()*d*R*p
    # Detach adaptivity: scale should not be minimized by the model itself.
    comp_scale=(1+py.abs()+qp.abs()).detach()
    ode_scale=(1+d.abs()*qpy.abs()+2*Uy.abs()*qp.abs()+alpha.square()*d.abs()*R.abs()*p.abs()).detach()
    comp_norm=comp/comp_scale;ode_norm=ode/ode_scale
    ode_real=ode_norm.real.square().mean()
    ode_imag=ode_norm.imag.square().mean()
    compatibility=comp_norm.abs().square().mean()
    aa=torch.linspace(float(config['alpha_min']),float(config['alpha_max']),n_boundary,
                      dtype=alpha.dtype,device=device).view(-1,1)
    xl=torch.full_like(aa,-float(cfg['xi_max']));xr=torch.full_like(aa,float(cfg['xi_max']))
    pl,ql=complex_fields(model,xl,aa,None)
    pr,qr=complex_fields(model,xr,aa,None)
    crb,cib=model.get_spectrum(aa)
    gl,gr=asymptotic_riccati_gammas(aa,mach,crb,cib)
    bcl=ql-gl*pl;bcr=qr-gr*pr
    bsl=(1+ql.abs()+(gl*pl).abs()).detach()
    bsr=(1+qr.abs()+(gr*pr).abs()).detach()
    lr=bcl/bsl;rr=bcr/bsr
    boundary_real=lr.real.square().mean()+rr.real.square().mean()
    boundary_imag=lr.imag.square().mean()+rr.imag.square().mean()
    total=(float(w['ode_real'])*ode_real+float(w['ode_imag'])*ode_imag+
           float(w['compatibility'])*compatibility+
           float(w['boundary_real'])*boundary_real+float(w['boundary_imag'])*boundary_imag)
    values={'riccati_kappa':float(ode_real.detach()),'riccati_q':float(ode_imag.detach()),
       'pressure_ode_real':float(ode_real.detach()),'pressure_ode_imag':float(ode_imag.detach()),
       'pressure_compatibility':float(compatibility.detach()),
       'boundary_real':float(boundary_real.detach()),'boundary_imag':float(boundary_imag.detach())}
    # The original trainer calls both with False and adds direct supervision later.
    if include_spectral and spectral_targets is not None:
        spec=spectral_loss(model,spectral_targets)
        total=total+float(w['spectral'])*spec
        values['spectral']=float(spec.detach())
    if include_modal and modal_targets is not None:
        modal_loss, modal_parts=compute_modal_supervision(model,modal_targets,w)
        total=total+modal_loss;values.update(modal_parts)
    values['loss']=float(total.detach())
    if not torch.isfinite(total):raise RuntimeError('STOP: nonfinite physical loss')
    return total,values
