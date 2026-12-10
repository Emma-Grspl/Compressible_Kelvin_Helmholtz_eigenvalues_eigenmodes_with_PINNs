#!/usr/bin/env python3
"""Read-only CPU pilot: demonstrate ALL direct modal loss terms have nonzero model gradients."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--payload',type=Path,required=True)
    ap.add_argument('--chart',default='C00')
    ap.add_argument('--baseline',type=Path,required=True)
    args=ap.parse_args()
    root=args.payload.resolve()
    sys.path.insert(0,str(root/'code'))
    from scripts.pinn_supersonic import train_global_supersonic_kappa_q_logamp_continuousM as trainer
    from scripts.pinn_supersonic.modal_n76_supervision_v1 import load_all_modal_targets,compute_modal_supervision
    config=json.loads((root/'configs'/f'{args.chart}.json').read_text())
    torch.manual_seed(int(config.get('seed',12345)))
    model=trainer.build_model(config).to(torch.device('cpu'))
    # Exact same starting weights as the baseline, not only the same seed.
    initial=args.baseline.resolve()/'campaign/atlas_n76_fullc_refresh_v2/payload/runs'/args.chart/'initial_checkpoint.pt'
    cp=torch.load(initial,map_location='cpu',weights_only=False)
    reference=cp['model_state_dict'];fresh=model.state_dict()
    if reference.keys()!=fresh.keys():
        raise RuntimeError('INITIAL MODEL STATE STRUCTURE CHANGED')
    for name,expected in reference.items():
        actual=fresh[name]
        match=(torch.allclose(expected,actual,rtol=0,atol=0,equal_nan=True)
               if expected.is_floating_point() or expected.is_complex()
               else torch.equal(expected,actual))
        if not match:raise RuntimeError('INITIALIZATION IS NOT IDENTICAL: '+name)
    print('[INITIAL STATE PASS] bytewise tensor values identical for',len(fresh),'state tensors',flush=True)
    frame=trainer.load_dataset(config)
    targets=load_all_modal_targets(config,frame,model,torch.device('cpu'))
    print('[MODEL]',args.chart,'training Mach:',len(targets),'modal anchors:',config['n_modal_anchors'],flush=True)
    # Evaluate one training Mach, all components; direct loss only, no physics/training.
    mach=sorted(targets)[0]
    params=list(model.modal_parameters())
    pred=model(targets[mach]['xi'],targets[mach]['alpha'],targets[mach]['mach'])
    t=targets[mach]
    mask=t['log_amp_mask']
    per={
        'modal_kappa':((pred[:,0:1]-t['kappa'])/t['kappa_scale']).square().mean(),
        'modal_q':((pred[:,1:2]-t['q'])/t['q_scale']).square().mean(),
        'modal_log_amp':((pred[mask,2:3]-t['log_amp'][mask])/t['log_amp_scale']).square().mean(),
    }
    for name,loss in per.items():
        gradients=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        maxnorm=max(float(g.detach().abs().max()) for g in gradients if g is not None)
        if not torch.isfinite(loss) or maxnorm<=1e-12:
            raise RuntimeError('No effective gradient for '+name)
        print('[GRADIENT PASS]',name,'loss=',float(loss.detach()),'max_abs_grad=',maxnorm,flush=True)
    total, values=compute_modal_supervision(model,t,config['loss_weights'])
    require=sum(config['loss_weights'][name]*per[name] for name in per)
    assert torch.allclose(total,require)
    print('[PASS] All three modal losses active with historical weight=1; no model update',flush=True)

if __name__=='__main__':main()
