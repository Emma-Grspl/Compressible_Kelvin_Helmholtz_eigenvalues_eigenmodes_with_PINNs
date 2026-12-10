#!/usr/bin/env python3
"""V1.2 recovery dispatcher. Runs pre-existing immutable V1.1 atlas drivers.

Only this dispatcher and a new jobs/logs/markers overlay are versioned.
No dataset, configuration, checkpoint, source driver, or previous Slurm job is edited.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def need(ok, msg):
    if not ok:
        raise RuntimeError('STOP: ' + str(msg))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def env_paths():
    overlay = Path(__file__).resolve().parent
    root = overlay.parent
    need(overlay.name == 'RECOVERY_V1_2_20261113',
         'dispatcher must be installed in versioned recovery directory')
    return root, overlay


def load_runs(root):
    runs = json.loads((root / 'RUNS.json').read_text())
    need(len(runs) == 27, 'expected 27 atlas manifests')
    tokens = [r['token'] for r in runs]
    need(len(set(tokens)) == 27, 'duplicate run tokens')
    for run in runs:
        r = Path(run['root'])
        need(r.resolve().is_relative_to((root / 'experiments').resolve()),
             'run directory escapes experiment root: ' + str(r))
        need(r.name == run['token'], 'unexpected atlas directory name')
        man = json.loads((r/'MANIFEST_SEEDROBUST_V1_1.json').read_text())
        driver = Path(run['driver'])
        need(driver.resolve() == (r/'code/s4ab_ablation_seedrobust_v1_1.py').resolve(),
             'unexpected immutable driver file')
        need(driver.is_file() and sha(driver) == man['generator_sha256'],
             'immutable training driver SHA mismatch: ' + run['token'])
        tasks = json.loads((r/'TASKS.json').read_text())
        need(len(tasks) == 17 and {x['pinn_id'] for x in tasks} == {
            f'PINN_{i:02d}' for i in range(1, 18)},
            'unexpected expert list: ' + run['token'])
        need(sum(int(x['n_train']) for x in tasks) == int(run['n_assignments']),
             'assignment count differs: ' + run['token'])
        yield run, tasks, driver, r


def build_command(stage, driver, root, expert_index=None):
    """Exact argparse interface confirmed in the N130 driver stderr/--help."""
    mode = {'pilot':'smoke', 'train':'train-task', 'report':'report'}[stage]
    cmd = [sys.executable, '-B', str(driver), '--stage', mode, '--out', str(root)]
    if stage == 'train':
        need(expert_index is not None and 0 <= expert_index < 17,
             'expert index must be in 0..16')
        cmd += ['--task-id', str(expert_index)]
    else:
        need(expert_index is None, 'only train-task accepts an expert index')
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('pilot', 'train', 'report'))
    ap.add_argument('--index', type=int, required=True)
    a = ap.parse_args()
    root, overlay = env_paths()
    runs = list(load_runs(root))
    if a.stage == 'train':
        need(0 <= a.index < 459, 'GPU task index must be 0..458')
        ri, ei = divmod(a.index, 17)
    else:
        need(0 <= a.index < 27, 'CPU atlas index must be 0..26')
        ri, ei = a.index, None
    run, tasks, driver, runroot = runs[ri]
    need(int(run['budget']) in (120, 125, 127), 'invalid budget')
    need(int(run['seed_group']) in (1, 2, 3), 'invalid seed group')
    need(int(run['repeat']) in (1, 2, 3), 'invalid repetition')
    if a.stage == 'train':
        marker = overlay/'markers'/f'{run["token"]}.pilot_pass'
        need(marker.is_file(), 'V1.2 pilot marker missing: '+run['token'])
        need(marker.read_text().strip() == sha(runroot/'TASKS.json'),
             'V1.2 pilot manifest differs: '+run['token'])
        t = tasks[ei]
        cfg = json.loads(Path(t['config']).read_text())
        need(int(cfg['seed']) == int(t['seed']), 'training seed mismatch')
        output = Path(cfg['output_dir'])
        need(output.resolve().is_relative_to((runroot/'runs').resolve()),
             'training output escapes atlas run directory')
        need(not output.exists(), 'training output already exists; never resume silently: '+str(output))
        try:
            import torch
            print('RUNTIME_FINGERPRINT',dict(torch=torch.__version__,cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_CUDA',
                cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG','UNSET'),
                pythonhashseed=str(t['seed'])),flush=True)
            need(torch.cuda.is_available(), 'GPU job has no visible CUDA device')
        except ImportError:
            raise RuntimeError('STOP: PyTorch unavailable in GPU environment')
    args = build_command(a.stage, driver, runroot, ei)
    env = os.environ.copy()
    env['PYTHONHASHSEED'] = str(tasks[ei]['seed']) if a.stage == 'train' else '0'
    print('RUN_V1_2',a.stage,run['token'], 'budget',run['budget'],
          'seed_group',run['seed_group'],'repeat',run['repeat'],
          'expert_index',ei,'PYTHONHASHSEED',env['PYTHONHASHSEED'],flush=True)
    proc = subprocess.run(args,cwd=str(runroot/'code'),stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,text=True,env=env)
    if proc.stdout: print(proc.stdout,flush=True)
    if proc.stderr: print(proc.stderr,file=sys.stderr,flush=True)
    need(proc.returncode == 0,
         f'validated atlas driver {a.stage} failed {run["token"]} code={proc.returncode}')
    if a.stage == 'pilot':
        need('ALL_17_CPU_SMOKE_PASS' in proc.stdout,
             '17-expert CPU smoke completion marker missing: '+run['token'])
        target = overlay/'markers'/f'{run["token"]}.pilot_pass'
        need(not target.exists(), 'pilot marker already exists')
        target.write_text(sha(runroot/'TASKS.json')+'\n')
    elif a.stage == 'train':
        need((output/'final_checkpoint.pt').is_file(),
             'new final checkpoint missing: '+str(output))
    else:
        report = runroot/'reports/ALL_17_TRAINED_SHA_VERIFIED.json'
        need(report.is_file(), 'training report missing: '+str(report))
        data = json.loads(report.read_text())
        need(isinstance(data,list) and len(data)==17,
             'not 17 verified expert records: '+run['token'])
    print('SEEDROBUST_V1_2_'+a.stage.upper()+'_PASS',run['token'],flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as ex:
        print(type(ex).__name__+': '+str(ex),file=sys.stderr)
        sys.exit(2)
