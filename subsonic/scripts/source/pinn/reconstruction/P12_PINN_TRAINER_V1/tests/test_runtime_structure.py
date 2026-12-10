from __future__ import annotations
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
try:
 import torch
 TORCH=True
except Exception:
 TORCH=False
@unittest.skipUnless(TORCH,'PyTorch unavailable')
class RuntimeStructure(unittest.TestCase):
 def test_model_residual_loss_backward(self):
  from kh_subsonic_pinn import KHSubsonicFixedMachPINN
  from kh_subsonic_trainer import KHSubsonicTrainingConfig,sample_training_batch,compute_loss_terms
  m=KHSubsonicFixedMachPINN(alpha_min=.1,alpha_max=.8,mach=.5,hidden_dim=16,mode_depth=2,ci_depth=1,mode_experts=2,mode_representation='riccati')
  x=torch.linspace(-.2,.2,8).view(-1,1).requires_grad_(True);a=torch.linspace(.1,.8,8).view(-1,1)
  self.assertEqual(tuple(m(x,a).shape),(8,2));self.assertEqual(tuple(m.get_ci(a).shape),(8,1));self.assertTrue(torch.all(m.get_ci(a)>0))
  cfg=KHSubsonicTrainingConfig(mach=.5,alpha_min=.1,alpha_max=.8,epochs=1,hidden_dim=16,mode_depth=2,ci_depth=1,n_interior=8,n_boundary=4,n_anchor_alpha=4,riccati_boundary_band_points=4,enable_classic_mode_audit=False,focus_fraction=0.0,mode_representation='riccati',mode_experts=2,alpha_split_threshold=.4,output_dir='/tmp/p12_reconstruction_smoke')
  batch=sample_training_batch(cfg,device=torch.device('cpu'));terms=compute_loss_terms(m,cfg,batch);terms['total'].backward()
  self.assertTrue(any(p.grad is not None for p in m.parameters()));self.assertTrue(torch.isfinite(terms['total']))
 def test_historical_config_interfaces(self):
  compat=ROOT/'compat_src';sys.path.insert(0,str(compat))
  import importlib.util
  pub=ROOT.parents[3]
  def load(path,name):
   spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
  p1=load(pub/'results/p1/fixed_M_alpha_snapshot/frozen_campaign/run_p1_single_point_physics_only_20k.py','p1_runner_reconstructed_test')
  p2=load(pub/'results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/run_p2_fixed_mach_alpha_sweep.py','p2_runner_reconstructed_test')
  c1=p1.build_p1_config(seed=1234,device='cpu',deterministic=True,output_dir=Path('/tmp/p1'))
  self.assertEqual(c1.epochs,20000);self.assertEqual(c1.mode_representation,'riccati')
  cp=p2.build_p2_config(variant='physics_only',seed=1234,device='cpu',deterministic=True,epochs=20000,output_dir=Path('/tmp/p2p'))
  ch=p2.build_p2_config(variant='hybrid',seed=1234,device='cpu',deterministic=True,epochs=20000,output_dir=Path('/tmp/p2h'))
  p2.assert_paired_configs(cp,ch)
if __name__=='__main__':unittest.main()
