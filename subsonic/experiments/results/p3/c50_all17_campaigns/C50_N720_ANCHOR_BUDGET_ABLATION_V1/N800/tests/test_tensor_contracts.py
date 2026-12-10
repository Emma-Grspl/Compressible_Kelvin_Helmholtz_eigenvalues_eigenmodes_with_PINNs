"""Optional CPU forward/autograd tests; no optimizer.step and no training.
Skipped explicitly if torch is unavailable. Synthetic sample counts are test fixtures only.
"""
from pathlib import Path
import sys,unittest,importlib.util
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'scripts'))
from common import get_config,read_rows,BASE

@unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch unavailable: forward/autograd unverified locally')
class TensorContracts(unittest.TestCase):
    def test_shapes_and_roundtrip_all_fifty(self):
        import torch
        from train_stage import make_field
        for row in read_rows(BASE/'configs/INDEX.tsv'):
            c=get_config(row['chart']);p=make_field(c,'primary','cpu');j=make_field(c,'joint','cpu');j.load_state_dict(p.state_dict(),strict=True)
            d=c['domain'];m=torch.tensor([[.5*(d['mach_min']+d['mach_max'])]],dtype=torch.float64);a=.5*(d['eta_min']+d['eta_max'])*torch.sqrt(1-m*m);pp,qq=j(torch.zeros_like(m),a,m)
            self.assertEqual(pp.shape,(1,1));self.assertEqual(pp.dtype,torch.complex128);self.assertTrue(torch.isfinite(pp).all() and torch.isfinite(qq).all())
    def test_physics_gradient_reaches_ci_three_families(self):
        import torch
        from train_stage import make_field,modules
        for chart in ['MID','HM1_LOW','VLOW_MOD_QSCALED']:
            c=get_config(chart);field=make_field(c,'joint','cpu');mod,j=modules(c['family']);ci=j.CiAtlasNet(**c['domain'],ci_init=.1).double();p=c['joint']
            y,a,m,_=mod.sample_batch_eta(n=8,ymax=p['ymax'],central_ymax=p['central_ymax'],**c['domain'],device='cpu');fn=mod.physics_losses_scaledQ if c['family']=='pQscaled' else mod.physics_losses;terms=fn(field,ci,y,a,m,p['ymax'],False)
            grads=torch.autograd.grad(sum(terms[k] for k in ['compat','ode','bc','gauge','q_center']),tuple(ci.parameters()),allow_unused=True)
            self.assertGreater(j.gradient_norm(grads),0.);self.assertTrue(all(g is None or torch.isfinite(g).all() for g in grads))
if __name__=='__main__':unittest.main(verbosity=2)
