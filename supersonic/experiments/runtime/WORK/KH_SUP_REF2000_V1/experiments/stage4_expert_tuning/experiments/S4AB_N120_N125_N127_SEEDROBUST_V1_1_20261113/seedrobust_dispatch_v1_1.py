#!/usr/bin/env python3
"""Slurm dispatcher for 27 isolated atlas experiments, using frozen cloned driver."""
from __future__ import annotations
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path

def need(ok,msg):
    if not ok:raise RuntimeError('STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=('pilot','train','report'))
    ap.add_argument('--index',type=int,required=True)
    a=ap.parse_args()
    dest=Path(__file__).resolve().parent
    runs=json.loads((dest/'RUNS.json').read_text())
    need(len(runs)==27,'wrong number of atlas repetitions')
    if a.stage=='train':
        need(0<=a.index<459,'training index must be in 0..458')
        ri,ei=divmod(a.index,17)
    else:
        need(0<=a.index<27,'atlas index must be in 0..26')
        ri,ei=a.index,None
    run=runs[ri];root=Path(run['root']);driver=Path(run['driver'])
    need(driver.is_file(),'missing cloned training driver')
    man=json.loads((root/'MANIFEST_SEEDROBUST_V1_1.json').read_text())
    need(sha(driver)==man['generator_sha256'],'cloned driver SHA drift')
    tasks=json.loads((root/'TASKS.json').read_text())
    need(len(tasks)==17 and len({x['pinn_id'] for x in tasks})==17,'corrupted task list')
    if a.stage=='train':
        # Only train after the corresponding independent CPU pilot succeeded.
        marker=dest/'markers'/f'{run["token"]}.pilot_pass'
        need(marker.is_file(),'pilot marker absent for '+run['token'])
        need(marker.read_text().strip()==sha(root/'TASKS.json'),'pilot task manifest mismatch')
        t=tasks[ei];cfg=json.loads(Path(t['config']).read_text())
        need(int(cfg['seed'])==int(t['seed']),'seed mismatch '+run['token'])
        out=Path(cfg['output_dir'])
        need(not out.exists(),'training output already exists '+str(out))
        args=[sys.executable,'-B',str(driver),'train','--index',str(ei)]
    elif a.stage=='pilot':
        args=[sys.executable,'-B',str(driver),'smoke']
    else:
        args=[sys.executable,'-B',str(driver),'report']
    if a.stage=='train':
        try:
            import torch
            print('RUNTIME_FINGERPRINT',dict(torch=torch.__version__,cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_CUDA',
                cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG','UNSET'),
                pythonhashseed=os.environ.get('PYTHONHASHSEED','UNSET')),flush=True)
            need(torch.cuda.is_available(),'GPU training task has no visible CUDA device')
        except ImportError:
            raise RuntimeError('STOP: PyTorch unavailable in GPU training environment')
    process_env=os.environ.copy()
    process_env['PYTHONHASHSEED']=str(t['seed']) if a.stage=='train' else '0'
    print('CHILD_PYTHONHASHSEED',process_env['PYTHONHASHSEED'],flush=True)
    print('RUN',a.stage,run['token'],'budget',run['budget'],
          'seed_group',run['seed_group'],'repeat',run['repeat'],
          'PINN_INDEX',ei,flush=True)
    proc=subprocess.run(args,cwd=str(root/'code'),stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,text=True,env=process_env)
    if proc.stdout:print(proc.stdout,flush=True)
    if proc.stderr:print(proc.stderr,file=sys.stderr,flush=True)
    need(proc.returncode==0,'historical training driver failed '+run['token']+
         ' returncode='+str(proc.returncode))
    if a.stage=='pilot':
        need('ALL_17_CPU_SMOKE_PASS' in proc.stdout,'missing full 17 PINN smoke marker '+run['token'])
        mark=dest/'markers';mark.mkdir(exist_ok=True)
        target=mark/f'{run["token"]}.pilot_pass'
        need(not target.exists(),'pilot marker already exists')
        target.write_text(sha(root/'TASKS.json')+'\n')
    if a.stage=='train':
        t=tasks[ei]
        output=Path(json.loads(Path(t['config']).read_text())['output_dir'])
        need((output/'final_checkpoint.pt').is_file(),'missing new final checkpoint '+str(output))
    if a.stage=='report':
        report=root/'reports/ALL_17_TRAINED_SHA_VERIFIED.json'
        need(report.is_file(),'training report missing '+str(report))
        q=json.loads(report.read_text())
        need(isinstance(q,list) and len(q)==17,'not 17 verified trained networks')
    print('SEEDROBUST_'+a.stage.upper()+'_PASS',run['token'],flush=True)

if __name__=='__main__':
    try:main()
    except Exception as ex:
        print(type(ex).__name__+': '+str(ex),file=sys.stderr)
        sys.exit(2)
