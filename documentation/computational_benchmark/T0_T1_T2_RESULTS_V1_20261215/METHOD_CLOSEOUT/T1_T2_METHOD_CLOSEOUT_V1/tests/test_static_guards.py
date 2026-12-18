import pathlib, unittest
ROOT=pathlib.Path(__file__).parents[1]
class StaticGuards(unittest.TestCase):
 def test_shell_syntax_contract(self):
  for name in ('JEAN_ZAY_READONLY_PREFLIGHT_V2.sh','JEAN_ZAY_T2_TARGETED_SEARCH_READONLY.sh'):
   s=(ROOT/name).read_text()
   for forbidden in ('sbatch ','srun ','torch.load','least_squares(','solve_ivp('):self.assertNotIn(forbidden,s)
 def test_no_scientific_imports_in_mac_preflight(self):
  s=(ROOT/'MAC_READONLY_PREFLIGHT_V2.py').read_text()
  for forbidden in ('import torch','import numpy','import scipy','import pandas'):self.assertNotIn(forbidden,s)
 def test_root_manifest_fail_closed(self):
  import json
  d=json.loads((ROOT/'T2_ROOT_PACKET_MANIFEST.json').read_text());self.assertEqual(d['status'],'INCOMPLETE');self.assertFalse(d['ready_for_execution'])
if __name__=='__main__':unittest.main()
