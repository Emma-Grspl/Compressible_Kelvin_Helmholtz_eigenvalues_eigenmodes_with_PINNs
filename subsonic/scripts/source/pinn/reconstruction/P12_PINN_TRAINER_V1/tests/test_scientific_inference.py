from __future__ import annotations
import csv,os,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
try:
 import torch
 TORCH=True
except Exception:TORCH=False
@unittest.skipUnless(TORCH,'PyTorch unavailable')
class ScientificInferenceComparison(unittest.TestCase):
 def test_reference_points(self):
  ckpt=os.environ.get('P12_SCIENTIFIC_CHECKPOINT');ref=os.environ.get('P12_REFERENCE_POINTS_CSV')
  if not ckpt or not ref:self.skipTest('P12_SCIENTIFIC_CHECKPOINT and P12_REFERENCE_POINTS_CSV are required')
  from kh_subsonic_pinn import KHSubsonicFixedMachPINN,load_fixed_mach_state_dict_compat
  rows=list(csv.DictReader(Path(ref).open(newline='',encoding='utf-8')));self.assertTrue(rows)
  amin=min(float(r['alpha']) for r in rows);amax=max(float(r['alpha']) for r in rows)
  m=KHSubsonicFixedMachPINN(alpha_min=amin,alpha_max=amax,mach=.5,hidden_dim=160,mode_depth=4,ci_depth=2,mode_experts=2,alpha_split_threshold=.4,mode_representation='riccati')
  load_fixed_mach_state_dict_compat(m,torch.load(ckpt,map_location='cpu'),strict=True);m.eval()
  xi=torch.tensor([[float(r['xi'])] for r in rows]);alpha=torch.tensor([[float(r['alpha'])] for r in rows])
  with torch.no_grad():pred=m.predict(xi,alpha)
  atol=float(os.environ.get('P12_REFERENCE_ATOL','1e-6'))
  self.assertTrue(torch.allclose(pred['ci'],torch.tensor([[float(r['ci'])] for r in rows]),atol=atol,rtol=0))
  self.assertTrue(torch.allclose(pred['kappa'],torch.tensor([[float(r['kappa'])] for r in rows]),atol=atol,rtol=0))
  self.assertTrue(torch.allclose(pred['q'],torch.tensor([[float(r['q'])] for r in rows]),atol=atol,rtol=0))
if __name__=='__main__':unittest.main()
