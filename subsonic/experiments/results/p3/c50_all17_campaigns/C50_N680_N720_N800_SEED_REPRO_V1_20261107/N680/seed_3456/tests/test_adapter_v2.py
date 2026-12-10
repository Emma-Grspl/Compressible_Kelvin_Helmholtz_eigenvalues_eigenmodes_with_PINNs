"""Synthetic fixtures written through real producer functions. No classical solve/training.
These fixtures are NOT real Jean Zay pilots or scientifically accepted data.
"""
from pathlib import Path
import sys,ast,json,math,time,os,tempfile,hashlib,types,unittest,importlib.util
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'scripts'))
from common import *
from reference_adapter_core import adapt_bundle
from record_reference_acceptance import record_acceptance
from labels import check_label
SCRATCH=B/'audits/test_scratch';SCRATCH.mkdir(exist_ok=True)

def producer_namespace():
    text=(B/'provenance/producer/C50_N720_classical_reference_runner_v1.py.txt').read_text();tree=ast.parse(text)
    names={'sha','sha_file','atomic_json','finite_or_none','solve_one','checkpoint_paths','save_npz'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    env=dict(Path=Path,hashlib=hashlib,json=json,math=math,os=os,sys=sys,tempfile=tempfile,time=time)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'actual_producer_pure_functions','exec'),env)
    return env

def make_sources(root,count=5):
    import numpy as np
    env=producer_namespace();raw=root/'raw';raw.mkdir();allpoints=read_rows(B/'data/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv');points=allpoints[:count]
    def classic(alpha,mach):
        y=np.linspace(-12,12,101);p=np.exp(-y*y/8).astype(np.complex128)*(1+.05j*y);q=np.gradient(p,y).astype(np.complex128);ci=.2;v=-q/(1j*alpha*(np.tanh(y)-1j*ci));rho=mach**2*p;u=-(1-np.tanh(y)**2)*v/(1j*alpha*(np.tanh(y)-1j*ci))-p/(np.tanh(y)-1j*ci)
        return dict(y=y,p=p,q=q,rho=rho,u=u,v=v),ci
    class RobustStub:
        def __init__(self,**kw):pass
        def solve(self,**kw):return types.SimpleNamespace(ci=.20000001,success=True)
    for i,row in enumerate(points):
        meta,arrays=env['solve_one'](row,classic,RobustStub,1e-5)
        jp=raw/f'{i:04d}_{row["anchor_id"]}.json';npz=jp.with_suffix('.npz');env['save_npz'](npz,arrays);meta['mode_npz_sha256']=env['sha_file'](npz);env['atomic_json'](jp,meta)
    return raw,points

def convert(raw,out):
    cp=B/'data/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv'
    return adapt_bundle(raw,cp,sha(cp),720,'anchor_id',out,purpose='TRAIN_CANDIDATE')

@unittest.skipUnless(importlib.util.find_spec('numpy'),'NumPy unavailable')
class AdapterTests(unittest.TestCase):
    def test_five_producer_serialized_fixtures_preserve_status_arrays_and_originals(self):
        import numpy as np
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            root=Path(td);raw,points=make_sources(root);before={p.name:sha(p) for p in raw.iterdir()};out=root/'converted';report=convert(raw,out)
            self.assertEqual((report['converted'],report['missing'],report['automatically_accepted']),(5,715,0));self.assertFalse((out/'ACCEPTED_LABELS.json').exists());m=load(out/'PROVISIONAL_LABELS.json')
            for e in m['labels']:
                meta=load(out/e['json']);self.assertEqual(meta['status'],'PROVISIONAL_NUMERIC_AGREEMENT_MODAL_AUDIT_REQUIRED');self.assertEqual(meta['ci'],meta['ci_modal_solver']);self.assertNotEqual(meta['ci'],meta['ci_robust_shooting'])
                with np.load(raw/meta['adapter']['source_npz']) as a,np.load(out/e['npz']) as b:
                    for k in ['y','p','q','rho','u','v']:self.assertEqual(a[k].tobytes(),b[k].tobytes())
                p=next(p for p in points if p['anchor_id']==e['anchor_id'])
                with self.assertRaises(Blocked):check_label(out,e,p,m['mode_convention'])
            self.assertEqual(before,{p.name:sha(p) for p in raw.iterdir()})
            second=root/'converted_again';convert(raw,second)
            self.assertEqual(sha(out/'PROVISIONAL_LABELS.json'),sha(second/'PROVISIONAL_LABELS.json'))
            with self.assertRaises(FileExistsError):convert(raw,out)
    def test_spectral_review_never_promoted(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            root=Path(td);raw,_=make_sources(root,1);jp=next(raw.glob('*.json'));m=load(jp);m['status']='REQUIRES_SPECTRAL_REVIEW';m['ci_robust_shooting']=.21;m['ci_solver_difference']=abs(m['ci_modal_solver']-.21);jp.write_text(json.dumps(m))
            out=root/'out';convert(raw,out);e=load(out/'PROVISIONAL_LABELS.json')['labels'][0];self.assertEqual(load(out/e['json'])['status'],'REQUIRES_SPECTRAL_REVIEW');self.assertEqual(load(out/'ADAPTER_REPORT.json')['automatically_accepted'],0)
    def test_bad_hash_coordinates_missing_npz_and_failed_label(self):
        for fault in ['hash','coordinate','missing_npz','failed','wrong_difference','wrong_index']:
            with self.subTest(fault=fault),tempfile.TemporaryDirectory(dir=SCRATCH) as td:
                root=Path(td);raw,_=make_sources(root,1);jp=next(raw.glob('*.json'));m=load(jp)
                if fault=='hash':m['mode_npz_sha256']='0'*64
                elif fault=='coordinate':m['Mach']+=1e-12
                elif fault=='missing_npz':jp.with_suffix('.npz').unlink()
                elif fault=='failed':m['status']='FAILED_NO_LABEL'
                elif fault=='wrong_difference':m['ci_solver_difference']=.9
                jp.write_text(json.dumps(m))
                if fault=='wrong_index':jp.rename(raw/('9999_'+jp.name.split('_',1)[1]))
                r=convert(raw,root/'out');self.assertEqual(r['converted'],0);self.assertEqual(r['invalid_or_duplicate'],1)
    def test_duplicate_id_never_arbitrarily_selected(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            root=Path(td);raw,_=make_sources(root,1);jp=next(raw.glob('*.json'));(raw/'duplicate.json').write_bytes(jp.read_bytes());r=convert(raw,root/'out');self.assertEqual(r['converted'],0);self.assertEqual(r['invalid_or_duplicate'],1)
    def test_explicit_hash_bound_acceptance_keeps_original_status(self):
        # Small test-only frozen CSV to exercise the generic approval mechanism, never a training input.
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            root=Path(td);raw,points=make_sources(root,1);cp=root/'fixture.csv'
            with cp.open('w') as f:w=csv.DictWriter(f,list(points[0]));w.writeheader();w.writerows(points)
            out=root/'out';adapt_bundle(raw,cp,sha(cp),1,'anchor_id',out,purpose='TRAIN_CANDIDATE');m=load(out/'PROVISIONAL_LABELS.json');e=m['labels'][0];before=sha(out/e['json']);decision={'point_id':e['anchor_id'],'decision':'SCIENTIFICALLY_ACCEPTED','reviewer':'TEST_FIXTURE_NOT_A_REAL_APPROVAL','evidence':'Synthetic guard test only','original_status':e['original_status'],'source_json_sha256':e['source_json_sha256'],'source_npz_sha256':e['source_npz_sha256']};dp=root/'decisions.json';dump_new(dp,{'provisional_manifest_sha256':sha(out/'PROVISIONAL_LABELS.json'),'decisions':[decision]})
            record_acceptance(out,dp);approved=load(out/'ACCEPTED_LABELS.json')['labels'][0];check_label(out,approved,points[0],m['mode_convention']);self.assertEqual(sha(out/e['json']),before)
            approved['scientific_approval']['source_npz_sha256']='0'*64
            with self.assertRaises(Blocked):check_label(out,approved,points[0],m['mode_convention'])
            with self.assertRaises(FileExistsError):record_acceptance(out,dp)
    def test_partial_or_pilot_bundle_cannot_be_accepted(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            root=Path(td);raw,_=make_sources(root,1);out=root/'out';convert(raw,out);dp=root/'d.json';dump_new(dp,{})
            with self.assertRaises(Blocked):record_acceptance(out,dp)
            m=load(out/'PROVISIONAL_LABELS.json');m['purpose']='PILOT_UNVALIDATED';(out/'PROVISIONAL_LABELS.json').write_text(json.dumps(m))
            with self.assertRaises(Blocked):record_acceptance(out,dp)

class VersionAndLineageTests(unittest.TestCase):
    def test_only_four_training_hyperparameters_changed(self):
        changes=[]
        for row in read_rows(B/'configs/INDEX.tsv'):
            old=load(B/'provenance/version_history/v1'/row['config']);new=load(B/row['config'])
            for stage in ['primary','joint']:
                for k in old[stage]:
                    if old[stage][k]!=new[stage][k]:changes.append((row['chart'],stage,k,new[stage][k]))
            for k in ['family','domain','optimizer','scheduler','clip_norm','dtype','selection','modal_labels_role']:self.assertEqual(old[k],new[k])
            normalized=json.loads(json.dumps(new))
            if row['chart'] in ['N3_LOW','N3_HIGH']:
                for stage in ['primary','joint']:
                    normalized[stage]['epochs']=old[stage]['epochs']
                    normalized['parameter_provenance'][stage+'.epochs']=old['parameter_provenance'][stage+'.epochs']
                normalized['blockers']=old['blockers']
            self.assertEqual(old,normalized)
        self.assertEqual(set(changes),{(n,s,'epochs',30000) for n in ['N3_LOW','N3_HIGH'] for s in ['primary','joint']})
    def test_transitive_training_graph_has_no_sealed_adapter_imports(self):
        start=['train_stage','preflight','labels','adapt_train_references'];seen=set();todo=start[:]
        while todo:
            name=todo.pop()
            if name in seen:continue
            seen.add(name);p=B/'scripts'/f'{name}.py'
            if not p.exists():continue
            text=p.read_text();self.assertNotIn('/TEST',text);self.assertNotIn('SEALED_TEST_2000',text)
            for n in ast.walk(ast.parse(text)):
                if isinstance(n,ast.ImportFrom) and n.module:todo.append(n.module.split('.')[0])
                elif isinstance(n,ast.Import):todo.extend(x.name.split('.')[0] for x in n.names)
        self.assertFalse({'evaluate_final','adapt_sealed_references'} & seen)
    def test_receipt_lineage_and_mutation_guards_without_tensor_loading(self):
        import common
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            b=Path(td);camp=b/'runs/c';camp.mkdir(parents=True);dump_new(camp/'CAMPAIGN.json',{'id':'c'});cfg=b/'configs/experts/MID.json';cfg.parent.mkdir(parents=True);cfg.write_text('{}');previous=None
            for stage in ['primary','prefit','joint']:
                p=camp/'MID'/stage;p.mkdir(parents=True);(p/'model_state.pt').write_bytes(('SYNTHETIC_HASH_FIXTURE_'+stage).encode());h=sha(p/'model_state.pt');r={'campaign':'c','chart':'MID','stage':stage,'package_lock_sha256':'test_lock','config_sha256':sha(cfg),'campaign_manifest_sha256':sha(camp/'CAMPAIGN.json'),'checkpoint_sha256':h,'outputs':{'model_state.pt':h},'predecessor':previous};dump_new(p/'COMPLETE.json',r);previous={'stage':stage,'sha256':h}
            with patch.object(common,'BASE',b),patch.object(common,'verify_source_lock',return_value='test_lock'),patch.object(common,'get_config',return_value={'chart':'MID'}):
                common.verify_stage('c','MID','joint');rp=camp/'MID/prefit/COMPLETE.json';r=load(rp);r['predecessor']['sha256']='wrong';rp.write_text(json.dumps(r))
                with self.assertRaises(Blocked):common.verify_stage('c','MID','joint')
                r['predecessor']['sha256']=sha(camp/'MID/primary/model_state.pt');rp.write_text(json.dumps(r));(camp/'MID/primary/model_state.pt').write_bytes(b'changed')
                with self.assertRaises(Blocked):common.verify_stage('c','MID','joint')
if __name__=='__main__':unittest.main(verbosity=2)
