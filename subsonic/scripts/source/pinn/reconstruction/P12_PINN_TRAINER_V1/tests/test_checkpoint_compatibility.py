from __future__ import annotations
import os,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
try:
 import torch
 TORCH=True
except Exception:TORCH=False
@unittest.skipUnless(TORCH,'PyTorch unavailable')
class HistoricalCheckpointCompatibility(unittest.TestCase):
 def _check(self,env,alpha_min,alpha_max):
  path=os.environ.get(env)
  if not path:self.skipTest(f'{env} not set')
  from kh_subsonic_pinn import KHSubsonicFixedMachPINN,load_fixed_mach_state_dict_compat
  model=KHSubsonicFixedMachPINN(alpha_min=alpha_min,alpha_max=alpha_max,mach=.5,hidden_dim=160,mode_depth=4,ci_depth=2,mode_experts=2,alpha_split_threshold=.4,mode_representation='riccati')
  payload=torch.load(path,map_location='cpu');load_fixed_mach_state_dict_compat(model,payload,strict=True)
 def test_p1(self):self._check('P12_P1_CHECKPOINT',.5,.5)
 def test_p2_physics(self):self._check('P12_P2_PHYSICS_CHECKPOINT',.1,.8)
 def test_p2_hybrid(self):self._check('P12_P2_HYBRID_CHECKPOINT',.1,.8)
if __name__=='__main__':unittest.main()
