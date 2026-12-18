"""Compile and run synthetic tests only; writes exclusively inside baseline/audits."""
from pathlib import Path
import sys,subprocess,json,py_compile,hashlib,csv,ast,importlib.util
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'scripts'))
from common import sha,load,read_rows,geometry
cache=B/'audits/compile_cache';cache.mkdir(exist_ok=True);compiled=[]
for p in sorted(B.rglob('*.py')):
 if any(x in p.parts for x in ['compile_cache','test_scratch']):continue
 c=cache/(hashlib.sha256(str(p.relative_to(B)).encode()).hexdigest()+'.pyc');py_compile.compile(str(p),cfile=str(c),doraise=True);compiled.append(str(p.relative_to(B)))
env=__import__('os').environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
tests=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(B/'tests'),'-v'],env=env,text=True,capture_output=True)
(B/'audits/UNIT_TESTS.txt').write_text(tests.stdout+tests.stderr)
syntax=[]
for p in (B/'slurm').glob('*.slurm'):
 r=subprocess.run(['bash','-n',str(p)],text=True,capture_output=True);syntax.append({'file':str(p.relative_to(B)),'returncode':r.returncode,'error':r.stderr})
pre=subprocess.run([sys.executable,str(B/'scripts/preflight.py')],text=True,capture_output=True,env=env);report=json.loads(pre.stdout);(B/'audits/PREFLIGHT_LOCAL.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
a,m,u=geometry();result={'status':'PASS_LOCAL_STATIC_AND_GUARD_CHECKS' if tests.returncode==0 and pre.returncode==2 and all(x['returncode']==0 for x in syntax) else 'FAIL','compiled_python_files':len(compiled),'compiled_files':compiled,'unittest_returncode':tests.returncode,'torch_available':bool(importlib.util.find_spec('torch')),'tensor_tests_status':'RUN' if importlib.util.find_spec('torch') else 'SKIPPED_PYTORCH_UNAVAILABLE','slurm_syntax':syntax,'preflight_expected_blocked':pre.returncode==2,'geometry':{'unique':len(a),'experts':len(m),'uses':len(u),'min':min(map(len,m.values())),'max':max(map(len,m.values()))},'training_executed':False,'optimizer_steps_executed':0,'slurm_submitted':False,'classical_solver_executed':False,'sealed_test_opened':False}
(B/'audits/LOCAL_CHECKS.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='compiled_files'},indent=2));raise SystemExit(0 if result['status'].startswith('PASS') else 1)
