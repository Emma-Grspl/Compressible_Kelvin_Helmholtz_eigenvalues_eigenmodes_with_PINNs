#!/usr/bin/env python3
"""CPU-only 4x3 direct modal gradient check for Stage4 N99 without optimizer updates."""
from __future__ import annotations
import argparse,json,math,os,sys
from pathlib import Path
import torch

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--payload',type=Path,required=True);a=ap.parse_args()
 p=a.payload.resolve();code=(p/'code').resolve()
 trainer=code/'scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'
 helper=code/'scripts/pinn_supersonic/modal_n76_supervision_v1.py'
 for src in (trainer,helper):
  if not src.is_file():raise RuntimeError('[STOP] Missing stage4 trainer/helper: '+str(src))
 os.chdir(code);sys.path.insert(0,str(code))
 from scripts.pinn_supersonic import train_global_supersonic_kappa_q_logamp_continuousM as t
 from scripts.pinn_supersonic import modal_n76_supervision_v1 as mh
 if Path(t.__file__).resolve()!=trainer or Path(mh.__file__).resolve()!=helper:
  raise RuntimeError('[STOP] Stage4 modules imported from wrong repository')
 print('[IMPORT PIN PASS] trainer=',trainer,flush=True)
 print('[IMPORT PIN PASS] modal_helper=',helper,flush=True)
 for c,stem in [('C00','S4_A1_C00'),('C01','S4_A1_C01'),('C40','S4_B1_C40'),('C41','S4_B1_C41')]:
  conf=json.loads((p/'configs'/f'{stem}.json').read_text());torch.manual_seed(int(conf['seed']))
  m=t.build_model(conf).to('cpu');frame=t.load_dataset(conf)
  targets=mh.load_all_modal_targets(conf,frame,m,torch.device('cpu'))
  if not targets or len(frame)!=int(conf['n_modal_anchors']):raise RuntimeError('Invalid modal targets '+stem)
  print('[MODEL]',stem,'machs',len(targets),'anchors',len(frame),flush=True)
  z=targets[sorted(targets)[0]];pred=m(z['xi'],z['alpha'],z['mach']);mask=z['log_amp_mask']
  individual={'modal_kappa':((pred[:,0:1]-z['kappa'])/z['kappa_scale']).square().mean(),
              'modal_q':((pred[:,1:2]-z['q'])/z['q_scale']).square().mean(),
              'modal_log_amp':((pred[mask,2:3]-z['log_amp'][mask])/z['log_amp_scale']).square().mean()}
  params=list(m.modal_parameters())
  for name,loss in individual.items():
   gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
   nonnull=[g for g in gs if g is not None]
   if not nonnull or not torch.isfinite(loss):raise RuntimeError(f'{stem}: {name} invalid loss or gradients')
   mx=max(float(x.detach().abs().max()) for x in nonnull)
   if not math.isfinite(mx) or mx<=1e-12:raise RuntimeError(f'{stem}: {name} zero/nonfinite gradients')
   print('[GRADIENT PASS]',stem,name,'loss',float(loss.detach()),'max',mx,flush=True)
  total,_=mh.compute_modal_supervision(m,z,conf['loss_weights'])
  expect=sum(float(conf['loss_weights'][k])*v for k,v in individual.items())
  if not torch.allclose(total,expect):raise RuntimeError('Weighted supervision mismatch '+stem)
 print('[STAGE4 GRADIENT PASS] 4 experts x 3 modal terms; no optimizer updates',flush=True)
if __name__=='__main__':main()
