#!/usr/bin/env python3
"""CPU-only: both new chart modal losses have actual nonzero gradients, no update."""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import torch

def main():
 a=argparse.ArgumentParser();a.add_argument('--payload',required=True,type=Path);args=a.parse_args();p=args.payload.resolve()
 sys.path.insert(0,str(p/'code'))
 from scripts.pinn_supersonic import train_global_supersonic_kappa_q_logamp_continuousM as t
 from scripts.pinn_supersonic.modal_n76_supervision_v1 import load_all_modal_targets,compute_modal_supervision
 for chart in ('C40','C41'):
  conf=json.loads((p/'configs'/f'{chart}.json').read_text());torch.manual_seed(int(conf['seed']))
  m=t.build_model(conf).to('cpu');frame=t.load_dataset(conf)
  targets=load_all_modal_targets(conf,frame,m,torch.device('cpu'))
  if not targets or len(frame)!=int(conf['n_modal_anchors']):raise RuntimeError('Invalid grouped modal targets')
  print('[MODEL]',chart,'machs',len(targets),'anchors',len(frame),'modal anchors',conf['n_modal_anchors'],flush=True)
  trainm=sorted(targets)[0];z=targets[trainm]
  pred=m(z['xi'],z['alpha'],z['mach']);mask=z['log_amp_mask']
  individual={'modal_kappa':((pred[:,0:1]-z['kappa'])/z['kappa_scale']).square().mean(),
              'modal_q':((pred[:,1:2]-z['q'])/z['q_scale']).square().mean(),
              'modal_log_amp':((pred[mask,2:3]-z['log_amp'][mask])/z['log_amp_scale']).square().mean()}
  params=list(m.modal_parameters());check={}
  for name,loss in individual.items():
   gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
   nonnull=[g for g in gs if g is not None]
   if not nonnull or not torch.isfinite(loss):raise RuntimeError(f'{chart}: {name} has invalid/no grad')
   maxabs=max(float(x.detach().abs().max()) for x in nonnull)
   if not math.isfinite(maxabs) or maxabs<=1e-12:raise RuntimeError(f'{chart}: {name} gradient zero/nonfinite')
   check[name]=maxabs
   print('[GRADIENT PASS]',chart,name,'loss',float(loss.detach()),'max',maxabs,flush=True)
  total,_=compute_modal_supervision(m,z,conf['loss_weights']);expect=sum(float(conf['loss_weights'][k])*v for k,v in individual.items())
  if not torch.allclose(total,expect):raise RuntimeError('weighted modal loss mismatch')
 print('[NEW2 GRADIENT PASS] 2 experts x 3 loss terms, no optimizer update')
if __name__=='__main__':main()
