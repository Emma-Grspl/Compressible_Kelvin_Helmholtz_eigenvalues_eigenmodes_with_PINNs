#!/usr/bin/env python3
"""Extract exact eight frozen subsonic model runtimes to SCRATCH only.

NEVER writes to $WORK, to the source TAR, or to historical model paths.
Only 400 joint/model_state.pt, source code, configuration/provenance metadata,
and two final evaluation files per atlas. Excludes TEST2000/TRAIN payloads.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, tarfile, time
from collections import defaultdict
from pathlib import Path, PurePosixPath

PREFIX = 'C50_N680_N720_N800_SEED_REPRO_V1_20261107'
TARGETS = [
    'C50_N720_ANCHOR_THRESHOLD_ABLATION_V2_20261106/N680',
    'C50_N720_ANCHOR_BUDGET_ABLATION_V1/N800',
] + [f'{PREFIX}/N{n}/seed_{s}' for n in (680,720,800) for s in (2345,3456)]
BASELINE='C50_N720_BASELINE_FULL_MODAL_RELEASE_v1'
EXPECTED_SHA='76573d4472aa6e956e77256fa973277116e7ab77658b4b4caa4312fc603ad76a'
EXPECTED_BYTES=27188695040

def stop(m): raise RuntimeError('STOP: '+str(m))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def find_target(name):
 p=PurePosixPath(name)
 if p.is_absolute() or '..' in p.parts: stop(f'Unsafe TAR member {name}')
 bits=p.parts
 for target in TARGETS:
  parts=PurePosixPath(target).parts
  for i in range(len(bits)-len(parts)+1):
   if bits[i:i+len(parts)]==parts:
    return target, PurePosixPath(*bits[i+len(parts):]).as_posix() if bits[i+len(parts):] else ''
 return None,None

def desired(inside):
 parts=PurePosixPath(inside).parts
 if not parts: return False
 if any(x in parts for x in ('sealed_references','adapted_references','labels','TEST','TRAIN','raw_data','datasets','__pycache__')): return False
 if inside.startswith('runs/'):
  if inside.endswith('/atlas/ATLAS.json'): return True
  if inside.endswith('/final_evaluation/SEALED_RESULTS.csv'): return True
  if inside.endswith('/final_evaluation/SUMMARY.json'): return True
  if inside.endswith('/joint/model_state.pt'): return True
  # Small fixed model config/acceptance metadata may be used by safe_stage_load.
  if '/joint/' in inside and Path(inside).suffix.lower() in ('.json','.yaml','.yml','.toml','.txt','.sha256'):
   return True
  return False
 # Outside runs: preserve original runtime implementation and configuration metadata.
 if any(x in parts for x in ('diagnostics','logs','plots','figures','history','checkpoints')): return False
 if Path(inside).suffix.lower() in ('.pt','.pth','.ckpt','.npz','.npy','.png','.pdf','.zip','.tar','.gz'):
  return False
 # no payloads/large training CSV banks; include source and metadata/provenance.
 if parts[0] in ('scripts','source','assets','configs','config','provenance','models'):
  return True
 if Path(inside).suffix.lower() in ('.py','.json','.yaml','.yml','.toml','.txt','.cfg','.ini','.sha256'):
  return True
 return False

def expected_run(t):
 if t==BASELINE:return 'C50_N720_SPECTRAL_MODAL_FULL_01'
 if t.endswith('/N680'):return 'C50_N680_ANCHOR_THRESHOLD_V2'
 if t.endswith('/N800'):return 'C50_N800_ANCHOR_BUDGET_V1'
 k=t.split('/')
 return f'C50_N{k[1][1:]}_SEED{k[2].split("_")[-1]}_REPRO_V1'

def check_model(base,t):
 r=base/'runs'/expected_run(t)
 for p in (r/'atlas/ATLAS.json',):
  if not p.is_file():stop(f'Missing original atlas metadata {p}')
 for name in ('evaluation_core.py','train_stage.py','common.py'):
  if not (base/'scripts'/name).is_file() and not (base/name).is_file():
   stop(f'Missing historical source {base}/{name}')
 atlas=json.loads((r/'atlas/ATLAS.json').read_text())
 if len(atlas.get('models',[]))!=50:stop(f'Not 50 atlas charts in {base}')
 ckpts=list(r.glob('*/joint/model_state.pt'))
 if len(ckpts)!=50 or any(x.stat().st_size<4096 for x in ckpts):
  stop(f'Not 50 complete joint model weights in {base}: found {len(ckpts)}')
 csv_file=r/'final_evaluation/SEALED_RESULTS.csv'
 if csv_file.is_file():
  with csv_file.open(newline='',encoding='utf-8-sig') as f:
   ids=[row.get('test_id') for row in csv.DictReader(f)]
  if len(ids)!=2000 or len(set(ids))!=2000: stop(f'Original TEST2000 results malformed for {base}')
 return {'checkpoints':50,'charts':50,'original_sealed_csv_present':csv_file.is_file()}

def main():
 ap=argparse.ArgumentParser()
 for n in ('archive','scratch','work'):
  ap.add_argument('--'+n,required=True)
 args=ap.parse_args()
 archive=Path(args.archive); scratch=Path(args.scratch); work=Path(args.work)
 if not archive.is_file() or archive.stat().st_size!=EXPECTED_BYTES:
  stop(f'Wrong staged archive/size: {archive}')
 root=scratch/'KH_SUB_P4_INFERENCE_MINIMAL_20261211'
 ready=root/'SOURCES_READY.json'
 overlay=root/'overlay'
 if ready.exists():
  j=json.loads(ready.read_text())
  if j.get('status')!='SOURCES_READY' or j.get('archive')!=str(archive) or j.get('archive_sha256')!=EXPECTED_SHA:
   stop(f'Conflicting previous source manifest: {ready}')
  for t in TARGETS:check_model(overlay/t,t)
  check_model(overlay/BASELINE,BASELINE)
  print('SOURCES_ALREADY_READY',ready,flush=True)
  return
 # Reprise idempotente après interruption V3. Ne supprime JAMAIS les fichiers déjà extraits.
 baseline=work/BASELINE
 check_model(baseline,BASELINE)
 if root.is_symlink(): stop(f'Unsafe symlink for staging root {root}')
 root.mkdir(parents=True,exist_ok=True)
 source_root=root/'source'
 overlay.mkdir(exist_ok=True)
 selected=[]
 counts=defaultdict(lambda:{'weights':0,'files':0,'bytes':0})
 print('SCANNING_26GB_ARCHIVE_HEADERS',archive,flush=True)
 with tarfile.open(archive,mode='r:') as tf:
  for member in tf:
   t,inside=find_target(member.name)
   if t is None or not desired(inside) or member.isdir():continue
   if not (member.isfile() or member.islnk() or member.issym()):
    stop(f'Unexpected file type for selected member {member.name}')
   selected.append((member,t,inside))
   counts[t]['files']+=1
   counts[t]['bytes']+=member.size
   if inside.endswith('/joint/model_state.pt'):counts[t]['weights']+=1
  for t in TARGETS:
   if counts[t]['weights']!=50:stop(f'Expected 50 checkpoint members, got {counts[t]["weights"]}: {t}')
  print('SELECTED_FILES',len(selected),'CHECKPOINTS',sum(v['weights'] for v in counts.values()),
        'BYTES',sum(v['bytes'] for v in counts.values()),flush=True)
  seen=set()
  new_files=0; reused_files=0
  for n,(member,t,inside) in enumerate(selected,1):
   key=(t,inside)
   if key in seen:stop(f'Duplicate TAR source {t}/{inside}')
   seen.add(key)
   dst=source_root/t/inside
   if dst.is_symlink():stop(f'Unsafe existing symlink {dst}')
   dst.parent.mkdir(parents=True,exist_ok=True)
   # Un fichier interrompu peut avoir la bonne taille : comparer aussi son hash
   # au contenu ORIGINAL lu depuis le TAR avant de le réutiliser.
   stream=tf.extractfile(member)
   if stream is None:stop(f'Cannot extract original selected file {member.name}')
   tmp=dst.with_name(dst.name+'.kh_v4_partial')
   if tmp.is_symlink():stop(f'Unsafe partial symlink {tmp}')
   if tmp.exists():tmp.unlink() # only exact V4-created staging scratch temporary
   h=hashlib.sha256()
   existing_h=sha(dst) if dst.is_file() and dst.stat().st_size==member.size else None
   try:
    if existing_h is None:
     with tmp.open('xb') as fd:
      while True:
       buf=stream.read(1<<20)
       if not buf:break
       h.update(buf);fd.write(buf)
       if fd.tell()>member.size:stop(f'Invalid TAR member length {member.name}')
     if tmp.stat().st_size!=member.size:stop(f'Truncated selected TAR member: {member.name}')
    else:
     while True:
      buf=stream.read(1<<20)
      if not buf:break
      h.update(buf)
   finally:
    stream.close()
   if existing_h==h.hexdigest():
    reused_files+=1
   elif existing_h is not None:
    # Damaged pre-existing scratch extraction, recover only from trusted archive.
    stream=tf.extractfile(member)
    if stream is None:stop(f'Cannot re-extract {member.name}')
    with tmp.open('xb') as fd:
     while True:
      buf=stream.read(1<<20)
      if not buf:break
      fd.write(buf)
    stream.close()
    if sha(tmp)!=h.hexdigest():stop(f'Hash mismatch on restored {member.name}')
    os.replace(tmp,dst)
    new_files+=1
   else:
    if sha(tmp)!=h.hexdigest():stop(f'Hash mismatch on original TAR member: {member.name}')
    os.replace(tmp,dst)
    new_files+=1
   if n%100==0 or n==len(selected):
    print(f'STAGED_OR_VERIFIED {n}/{len(selected)} new={new_files} reused={reused_files}',flush=True)
  # Overlay reproduces the original path layout without writing symlinks into WORK.
  for t in TARGETS:
   actual=source_root/t
   alias=overlay/t
   alias.parent.mkdir(parents=True,exist_ok=True)
   if alias.is_symlink():
    if alias.resolve()!=actual.resolve():stop(f'Wrong existing overlay link: {alias}')
   elif alias.exists():stop(f'Unexpected non-link overlay path: {alias}')
   else:alias.symlink_to(actual,target_is_directory=True)
  base_link=overlay/BASELINE
  if base_link.is_symlink():
   if base_link.resolve()!=baseline.resolve():stop(f'Wrong existing baseline link: {base_link}')
  elif base_link.exists():stop(f'Unexpected baseline overlay path: {base_link}')
  else:base_link.symlink_to(baseline,target_is_directory=True)
  verified={t:check_model(overlay/t,t) for t in TARGETS}
  verified[BASELINE]=check_model(overlay/BASELINE,BASELINE)
  manifest={'status':'SOURCES_READY','archive':str(archive),'archive_sha256':EXPECTED_SHA,
    'staged_size_bytes':archive.stat().st_size,'model_trees':9,'recovered_model_trees':8,
    'new_weight_files':400,'existing_weight_files':50,'all_models':verified,
    'resume_reused_files':reused_files,'resume_new_files':new_files,
    'source_member_counts':counts,'overlay':str(overlay),
    'no_work_source_writes':True,'excluded_test_and_training_labels':True,
    'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
  tmp=ready.with_suffix('.json.tmp')
  tmp.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
  tmp.rename(ready)
  print('SOURCES_READY',ready,flush=True)

if __name__=='__main__':main()
