#!/usr/bin/env python3
"""Static and synthetic checks only. No optimizer, solver, GPU or submission."""
from pathlib import Path
import sys,subprocess,json,ast,importlib.util,os
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'scripts'))
from common import geometry,verify_source_lock
compiled=[]
for directory in ['scripts','source','tests']:
    for p in sorted((B/directory).rglob('*.py')):
        compile(p.read_text(),str(p),'exec');compiled.append(str(p.relative_to(B)))
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
tests=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(B/'tests'),'-v'],env=env,text=True,capture_output=True)
(B/'audits/UNIT_TESTS.txt').write_text(tests.stdout+tests.stderr)
syntax=[]
for p in sorted((B/'slurm').glob('*.slurm')):
    r=subprocess.run(['bash','-n',str(p)],text=True,capture_output=True);syntax.append({'file':str(p.relative_to(B)),'returncode':r.returncode,'error':r.stderr})
pre=subprocess.run([sys.executable,str(B/'scripts/preflight.py')],env=env,text=True,capture_output=True)
report=json.loads(pre.stdout);(B/'audits/PREFLIGHT_LOCAL.json').write_text(json.dumps(report,indent=2)+'\n')
a,m,u=geometry();torch=bool(importlib.util.find_spec('torch'))
result={'status':'PASS_LOCAL_CHECKS_WITH_TENSOR_SKIPS' if tests.returncode==0 and pre.returncode==2 and all(x['returncode']==0 for x in syntax) else 'FAIL','package_lock_sha256':verify_source_lock(),'compiled_python_files':len(compiled),'compiled_files':compiled,'unittest_returncode':tests.returncode,'torch_available':torch,'tensor_tests_status':'RUN' if torch else 'SKIPPED_PYTORCH_UNAVAILABLE','slurm_syntax':syntax,'preflight_expected_blocked':pre.returncode==2,'geometry':{'unique':len(a),'experts':len(m),'uses':len(u),'min':min(map(len,m.values())),'max':max(map(len,m.values()))},'training_executed':False,'optimizer_steps_executed':0,'slurm_submitted':False,'classical_solver_executed':False,'sealed_test_opened':False,'real_producer_outputs_examined':0,'synthetic_producer_serialized_fixture_points':5}
(B/'audits/LOCAL_CHECKS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='compiled_files'},indent=2));raise SystemExit(1 if result['status']=='FAIL' else 0)
