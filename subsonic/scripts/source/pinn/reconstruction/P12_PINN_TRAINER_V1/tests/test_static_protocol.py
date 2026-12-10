from __future__ import annotations
import ast,csv,hashlib,unittest
from pathlib import Path

PUB=Path(__file__).resolve().parents[5]
P1=PUB/'results/p1/fixed_M_alpha_snapshot/frozen_campaign/run_p1_single_point_physics_only_20k.py'
P2=PUB/'results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/run_p2_fixed_mach_alpha_sweep.py'
class StaticProtocolEvidence(unittest.TestCase):
    def test_certified_residual_and_reconstruction_markers(self):
        residual=PUB/'src/pinn/p1_p2_partial_snapshot/src/physics/kh_subsonic_residual.py'
        self.assertEqual(hashlib.sha256(residual.read_bytes()).hexdigest(),'fe2de0e535fe47a4b122c23694b202f627eb3f51ed87732decf426906073b588')
        root=Path(__file__).resolve().parents[1]
        model=(root/'kh_subsonic_pinn.py').read_text()
        trainer=(root/'kh_subsonic_trainer.py').read_text()
        self.assertIn('RECONSTRUCTED_V1',model);self.assertIn('RECONSTRUCTED_V1',trainer)
        self.assertIn('53cd8296e5de062adabbc4bbb04d8c57fb64f120b9ae14e61af99640b5dd2e50',model)
        self.assertIn('20a7b2131711fbce8f66fc7a58de79ab34b02238dbfa0fd8c9351ddc60444c5c',trainer)
    def test_launchers_and_seed_sets(self):
        self.assertTrue(P1.is_file());self.assertTrue(P2.is_file())
        p1=ast.parse(P1.read_text());p2=ast.parse(P2.read_text())
        self.assertIn('epochs=20000',P1.read_text().replace(' ',''))
        self.assertIn('default=20000',P2.read_text().replace(' ',''))
        seeds=set()
        for p in (PUB/'results/p1/fixed_M_alpha_snapshot/frozen_campaign/runs_20k').glob('seed_*/config.csv'):
            with p.open(newline='',encoding='utf-8') as f:seeds.add(next(csv.DictReader(f))['seed'])
        self.assertEqual(seeds,{'1234','2345','3456','4567','5678'})
    def test_p2_anchor_contract(self):
        text=P2.read_text();
        for value in ('0.1','0.287','0.52','0.8'):self.assertIn(value,text)
        self.assertIn('w_ci_supervision = 5.0',text);self.assertIn('w_gamma_supervision = 1.0',text)
        self.assertIn('mode_representation="riccati"',text.replace(' ',''))
if __name__=='__main__':unittest.main()
