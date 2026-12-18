import csv, hashlib, importlib.util, json, shutil, tempfile, unittest
from pathlib import Path

SCRIPT=Path(__file__).parents[1]/'MAC_READONLY_PREFLIGHT_V2.py'
spec=importlib.util.spec_from_file_location('preflight',SCRIPT);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def writecsv(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

class PreflightTests(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.r=Path(self.t.name)
  sub=[]
  for i in range(450):
   cp=self.r/f'cp/s{i}.pt';cfg=self.r/f'cfg/s{i}.json';cp.parent.mkdir(parents=True,exist_ok=True);cfg.parent.mkdir(parents=True,exist_ok=True);cp.write_bytes(f'cp{i}'.encode());cfg.write_text('{}')
   sub.append({'configuration':f'c{i//50}','expert':f'e{i%50}','verified_local_path':str(cp.relative_to(self.r)),'expected_checkpoint_sha256':digest(cp),'config_path':str(cfg.relative_to(self.r)),'expected_config_sha256':digest(cfg)})
  sup=[]
  for i in range(51):
   a=f'a{i//17}';p=f'p{i%17}';cp=self.r/f'supersonic/atlas/checkpoints/{a}/{p}/selected_checkpoint.pt';cfg=self.r/f'supersonic/scripts/pipelines/{a}/{p}/resolved_config.json';cp.parent.mkdir(parents=True,exist_ok=True);cfg.parent.mkdir(parents=True,exist_ok=True);cp.write_bytes(f'u{i}'.encode());cfg.write_text('{}')
   sup.append({'atlas':a,'parent':p,'checkpoint_sha256':digest(cp)})
  writecsv(self.r/m.SUB_REG,sub);writecsv(self.r/m.SUP_REG,sup)
  self.wrapper=self.r/'wrapper.py';self.wrapper.write_text('not exact wrapper')
 def tearDown(self):self.t.cleanup()
 def evaluate(self,**kw):return m.evaluate(self.r,kw.get('wrapper'),kw.get('hybrid'),kw.get('random'))
 def test_wrapper_absent_no_false_pass(self):self.assertNotEqual(self.evaluate()['verdicts']['T1_DRIVER_PROVENANCE'],'PASS')
 def test_wrong_wrapper_sha_no_false_pass(self):self.assertNotEqual(self.evaluate(wrapper=self.wrapper)['verdicts']['T1_DRIVER_PROVENANCE'],'PASS')
 def test_missing_checkpoint_fails(self):next((self.r/'cp').glob('*.pt')).unlink();self.assertEqual(self.evaluate()['verdicts']['T1_CHECKPOINT_INTEGRITY'],'FAIL')
 def test_bad_checkpoint_sha_fails(self):next((self.r/'cp').glob('*.pt')).write_text('drift');self.assertEqual(self.evaluate()['verdicts']['T1_CHECKPOINT_INTEGRITY'],'FAIL')
 def test_missing_config_blocks(self):next((self.r/'cfg').glob('*.json')).unlink();self.assertEqual(self.evaluate()['verdicts']['T1_ENVIRONMENT_READINESS'],'BLOCKED')
 def test_incomplete_registry_fails(self):
  p=self.r/m.SUB_REG
  with p.open(newline='') as f:rr=list(csv.DictReader(f))
  writecsv(p,rr[:-1]);self.assertEqual(self.evaluate()['verdicts']['T1_CHECKPOINT_INTEGRITY'],'FAIL')
 def test_duplicate_ids_fails(self):
  p=self.r/m.SUB_REG
  with p.open(newline='') as f:rr=list(csv.DictReader(f))
  rr[-1]['configuration']=rr[0]['configuration'];rr[-1]['expert']=rr[0]['expert'];writecsv(p,rr);self.assertEqual(self.evaluate()['verdicts']['T1_CHECKPOINT_INTEGRITY'],'FAIL')
 def test_partial_root_packet_not_pass(self):
  h=self.r/'h/chunks/c/chunk_00';h.mkdir(parents=True);(h/'SPECTRAL_RESULTS.jsonl').write_text('{}\n');self.assertNotEqual(self.evaluate(hybrid=h.parents[2])['verdicts']['T2_ROOT_PACKET_AVAILABILITY'],'PASS')
 def test_t2_missing_does_not_invalidate_t1_hashes(self):self.assertEqual(self.evaluate()['verdicts']['T1_CHECKPOINT_INTEGRITY'],'PASS')
 def test_compute_node_never_falsely_passes(self):self.assertEqual(self.evaluate()['verdicts']['T1_COMPUTE_NODE_VALIDATION'],'UNVERIFIED')
if __name__=='__main__':unittest.main()
