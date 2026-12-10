"""Synthetic integrity tests; never perform optimizer steps, training, Slurm or solver calls."""
from pathlib import Path
import unittest,sys,tempfile,json,shutil,hashlib,ast,importlib.util
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'scripts'))
from common import *
from evaluation_core import route
SCRATCH=B/'audits/test_scratch';SCRATCH.mkdir(exist_ok=True)

class GuardTests(unittest.TestCase):
    def test_geometry_all_fifty_and_n3(self):
        a,m,uses=geometry();self.assertEqual((len(a),len(m),len(uses)),(720,50,864));self.assertEqual((min(map(len,m.values())),max(map(len,m.values()))),(10,52));self.assertGreaterEqual(len(m['N3_LOW']),10);self.assertGreaterEqual(len(m['N3_HIGH']),10)
    def test_coordinate_mutation_refused(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            p=Path(td)/'changed.csv';p.write_bytes((BASE/'data/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv').read_bytes()+b'\n')
            with self.assertRaises(Blocked):geometry(p)
    def test_v2_n3_budgets_are_explicit_decisions(self):
        self.assertEqual(config_blockers(),[])
        for n in ['N3_LOW','N3_HIGH']:
            c=get_config(n)
            for stage in ['primary','joint']:
                self.assertEqual(c[stage]['epochs'],30000)
                self.assertEqual(c['parameter_provenance'][stage+'.epochs']['status'],'NEW_BASELINE_SCIENTIFIC_DECISION_NOT_CERTIFIED_HISTORY')
    def test_existing_result_refused_without_changes(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            p=Path(td)/'result';new_dir(p);(p/'sentinel').write_text('keep')
            with self.assertRaises(FileExistsError):new_dir(p)
            self.assertEqual((p/'sentinel').read_text(),'keep')
    def test_path_traversal_absolute_and_symlink_escape(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            root=Path(td)/'labels';root.mkdir();other=Path(td)/'other';other.write_text('no');(root/'redirect').symlink_to(other)
            for rel in ['../other',str(other),'redirect']:
                with self.assertRaises(Blocked):contained(root,rel)
    def test_atomic_report_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            p=Path(td)/'report.json';dump_new(p,{'a':1})
            with self.assertRaises(FileExistsError):dump_new(p,{'a':2})
    def test_no_sealed_reader_in_training_import_graph(self):
        files=['common.py','labels.py','preflight.py','train_stage.py','init_campaign.py']
        for name in files:
            text=(BASE/'scripts'/name).read_text()
            self.assertNotIn('/TEST',text);self.assertNotIn('SEALED_TEST',text);self.assertNotIn('evaluate_final',text)
        for p in (BASE/'source/runtime').glob('*.py'):
            self.assertNotIn('RobustSubsonicShootingSolver',p.read_text());self.assertNotIn('.solve(',p.read_text())
    def test_only_guarded_campaign_checkpoint_load(self):
        calls=[]
        for p in (BASE/'scripts').glob('*.py'):
            for n in ast.walk(ast.parse(p.read_text())):
                if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='torch' and n.func.attr=='load':calls.append((p.name,n.lineno))
        self.assertEqual(len(calls),1);self.assertEqual(calls[0][0],'train_stage.py')
        s=(BASE/'scripts/train_stage.py').read_text();self.assertIn('verify_stage(campaign,chart,stage)',s);self.assertNotIn('--init-checkpoint',s)
    def test_all_source_symbols_byte_identical(self):
        for r in read_rows(BASE/'provenance/EXTRACTED_SYMBOLS.tsv'):
            original=(BASE/r['original']).read_text().splitlines(keepends=True);segment=''.join(original[int(r['start'])-1:int(r['end'])]);self.assertEqual(hashlib.sha256(segment.encode()).hexdigest(),r['segment_sha256']);self.assertIn(segment,(BASE/'source/runtime'/f'{r["runtime_module"]}.py').read_text())
    def test_route_area_then_center_then_id(self):
        d={'mach_min':0.,'mach_max':1.,'eta_min':0.,'eta_max':1.};charts=[dict(d,chart='b'),dict(d,chart='a')];self.assertEqual(route(charts,.5,.5)['chart'],'a')
        with self.assertRaises(Blocked):route(charts,2.,2.)
    @unittest.skipUnless(importlib.util.find_spec('numpy'),'NumPy unavailable')
    def test_modal_metrics_phase_invariance_and_errors(self):
        import numpy as np
        from source.runtime.metrics import phase_alignment,rel_l2,overlap_complex
        y=np.linspace(-2,2,101);ref=np.exp(-y*y).astype(complex)*(1+1j*y);pred=ref*(2+3j);mask=np.ones(len(y),dtype=bool);scale=phase_alignment(pred,ref,y,mask)
        self.assertLess(rel_l2(pred*scale,ref,y,mask),1e-12);self.assertAlmostEqual(overlap_complex(pred,ref,y,mask),1.,12)
    @unittest.skipUnless(importlib.util.find_spec('numpy'),'NumPy unavailable')
    def test_label_acceptance_and_adversarial_failures(self):
        import numpy as np
        from labels import check_label
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            root=Path(td);coord={'anchor_id':'SYNTHETIC_NOT_TRAIN','Mach':.5,'eta':.2,'alpha':.2*math.sqrt(.75)};conv='p_complex_q_equals_dpdy_same_eigenpair';meta=dict(coord,ci=.1,status='SCIENTIFICALLY_ACCEPTED',mode_convention=conv);jp=root/'synthetic.json';zp=root/'synthetic.npz';y=np.linspace(-2,2,21);p=np.exp(-y*y).astype(complex);q=-2*y*p
            jp.write_text(json.dumps(meta));np.savez(zp,**{k:meta[k] for k in ['anchor_id','Mach','eta','alpha','ci']},y=y,p=p,q=q);e={'anchor_id':coord['anchor_id'],'json':jp.name,'npz':zp.name,'json_sha256':sha(jp),'npz_sha256':sha(zp)}
            self.assertEqual(check_label(root,e,coord,conv)['ci'],.1)
            for change in [{'status':'PENDING'},{'Mach':.6},{'mode_convention':'UNKNOWN'},{'ci':float('nan')}]:
                jp.write_text(json.dumps(dict(meta,**change)));e['json_sha256']=sha(jp)
                with self.assertRaises(Blocked):check_label(root,e,coord,conv)
            jp.write_text(json.dumps(meta));e['json_sha256']='0'*64
            with self.assertRaises(Blocked):check_label(root,e,coord,conv)
    def test_no_train_stage_when_preflight_blocked(self):
        import train_stage
        from unittest.mock import patch
        with patch.object(train_stage,'ready',side_effect=Blocked('not released')):
            with self.assertRaises(Blocked):train_stage.run('SHOULD_NOT_EXIST','MID','primary','cpu')
        self.assertFalse((BASE/'runs/SHOULD_NOT_EXIST').exists())

if __name__=='__main__':unittest.main(verbosity=2)
