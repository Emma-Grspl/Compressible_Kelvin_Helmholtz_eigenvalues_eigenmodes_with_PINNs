"""Direct-pressure S8 adapter: exact historic reference grid, mask, alignment, thresholds.

Only original Riccati model output decoding replaced by direct (p,p_y) fields.
Not yet independently certified canonical S8.
"""
from __future__ import annotations
import math
NGRID=241
def insist(c,msg):
 if not c:raise RuntimeError("STOP: "+msg)

def score_mode_direct(model,refpath,alpha,Mach,fn):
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
    insist(raw.shape==(NGRID,4) and np.isfinite(raw).all(),'nonfinite or incorrect direct modal outputs')
    # Only modified part relative to the historical S8: the NEW network
    # predicts complex pressure and its physical derivative directly.
    pp=raw[:,0]+1j*raw[:,1]
    dp=raw[:,2]+1j*raw[:,3]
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
