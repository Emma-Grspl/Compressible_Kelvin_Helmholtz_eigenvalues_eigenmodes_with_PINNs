"""Read-only inference and historical spectral/modal metrics; no checkpoint selection."""
from common import *

def route(charts,m,e):
    candidates=[]
    for c in charts:
        d=c['domain'] if 'domain' in c else c
        if d['mach_min']-5e-10<=m<=d['mach_max']+5e-10 and d['eta_min']-5e-10<=e<=d['eta_max']+5e-10:
            mh=(d['mach_max']-d['mach_min'])/2;eh=(d['eta_max']-d['eta_min'])/2
            dist=((m-(d['mach_min']+d['mach_max'])/2)/mh)**2+((e-(d['eta_min']+d['eta_max'])/2)/eh)**2
            candidates.append((4*mh*eh,dist,c['chart'],c))
    require(candidates,'No chart covers query');return min(candidates,key=lambda x:x[:3])[3]

def predictor(campaign,chart,device='cpu'):
    import torch
    from train_stage import safe_stage_load,make_field,modules
    value,_=safe_stage_load(campaign,chart,'joint',device);cfg=get_config(chart);field=make_field(cfg,'joint',device);field.load_state_dict(value['field_state_dict'],strict=True);_,j=modules(cfg['family']);p=cfg['joint']
    ci=j.CiAtlasNet(**cfg['domain'],ci_init=1.,width=p['ci_width'],depth=p['ci_depth']).to(device=device,dtype=torch.float64);ci.load_state_dict(value['ci_state_dict'],strict=True);field.eval();ci.eval()
    def predict(y,m,a):
        yt=torch.tensor(y,device=device,dtype=torch.float64).reshape(-1,1);mt=torch.full_like(yt,m);at=torch.full_like(yt,a)
        with torch.no_grad():pp,qq=field(yt,at,mt);cc=float(ci(at[:1],mt[:1]).item())
        if cfg['family']=='pQscaled':qq=at*qq
        return pp.cpu().numpy().reshape(-1),qq.cpu().numpy().reshape(-1),cc
    return predict

def metrics(predict,label,config):
    import numpy as np
    from source.runtime.metrics import phase_alignment,overlap_complex,rel_l2,modal_mask,fields_from_pq
    m,a,cr=(float(label[k]) for k in ['Mach','alpha','ci'])
    with np.load(label['npz_path'],allow_pickle=False) as z:y,pr,qr=z['y'],z['p'],z['q']
    p,q,c=predict(y,m,a)
    require(math.isfinite(c) and np.isfinite(p).all() and np.isfinite(q).all(),'Nonfinite inference')
    # Frozen global-validator defaults from original lines 91/93; no tuning CLI.
    mask=modal_mask(y,pr,y_max=12.0,amplitude_floor=0.02)
    require(mask.sum()>=2,'Insufficient modal support');scale=phase_alignment(p,pr,y,mask);p=p*scale;q=q*scale
    result={'ci_pred':c,'ci_ref':cr,'ci_abs_err':abs(c-cr),'ci_rel_err_reg':abs(c-cr)/max(abs(cr),.05),'omega_abs_err':a*abs(c-cr),'n_modal_mask':int(mask.sum()),'p_rel':rel_l2(p,pr,y,mask),'q_rel':rel_l2(q,qr,y,mask),'p_overlap':overlap_complex(p,pr,y,mask),'q_overlap':overlap_complex(q,qr,y,mask)}
    pred=fields_from_pq(y,p,q,a,m,c);ref=fields_from_pq(y,pr,qr,a,m,cr)
    for k in ['rho','u','v','gamma']:
        finite=mask & np.isfinite(pred[k]) & np.isfinite(ref[k]);result[k+'_n']=int(finite.sum());result[k+'_rel']=rel_l2(pred[k],ref[k],y,finite) if finite.sum()>=2 else None
    require(all(math.isfinite(result[k]) for k in ['ci_abs_err','ci_rel_err_reg','omega_abs_err','p_rel','q_rel','p_overlap','q_overlap']),'Invalid core metric')
    result['historical_six_threshold_pass']=bool(result['ci_abs_err']<=.01 and result['ci_rel_err_reg']<=.1 and result['omega_abs_err']<=.002 and result['p_rel']<=.35 and result['p_overlap']>=.9 and result['q_overlap']>=.8)
    return result
