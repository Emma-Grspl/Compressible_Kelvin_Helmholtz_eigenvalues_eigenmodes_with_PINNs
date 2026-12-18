#!/usr/bin/env python3
"""Read-only additional P2 exclusions and reference-protocol evidence collection.
Does not read eigenvalues for selecting coordinates, run physics, or modify old files.
If exclusions change, choose first 1000 surviving targets in the precommitted order.
"""
import argparse,csv,hashlib,json,math,os,shutil
from collections import defaultdict,Counter
from pathlib import Path
BASE=Path(__file__).resolve().parent
EPS=1e-3

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rr,fields=None):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rr[0]));w.writeheader();w.writerows(rr)
def dump(p,j):p.write_text(json.dumps(j,indent=2,sort_keys=True,allow_nan=False)+'\n')
def xy(r,reg):
    m=float(r['Mach']);z=float(r['eta' if reg=='subsonic' else 'alpha']);need(math.isfinite(m) and math.isfinite(z),'Nonfinite coordinate');return m,z
def norm(p,reg):
    m,z=p
    return ((m-.02)/.96,(z-.02)/.96) if reg=='subsonic' else (m-1,(z-.04695)/.31305)
class Grid:
    def __init__(self,reg):self.reg=reg;self.g=defaultdict(list)
    def add(self,p):
        x,y=norm(p,self.reg);k=(math.floor(x/EPS),math.floor(y/EPS));self.g[k].append((x,y))
    def near(self,p):
        x,y=norm(p,self.reg);i,j=math.floor(x/EPS),math.floor(y/EPS)
        return any((x-a)**2+(y-b)**2<=EPS**2 for u in (-1,0,1) for v in (-1,0,1) for a,b in self.g.get((i+u,j+v),[]))

def main(a):
    root=a.root.resolve();out=a.out.resolve();need(root.is_dir(),'Missing repo');need(not out.exists(),'Refusing overwrite');need(not out.is_relative_to(BASE),'Output must be outside frozen packet')
    for l in (BASE/'SHA256SUMS').read_text().splitlines():
        h,n=l.split('  ',1);p=BASE/n;need(p.resolve().is_relative_to(BASE) and p.is_file() and sha(p)==h,'Packet SHA mismatch '+n)
    out.mkdir(parents=True,exist_ok=False)
    receipts=[];additional=defaultdict(set)
    for r in read(BASE/'P2_ADDITIONAL_EXCLUSION_SOURCES.csv'):
        p=(root/r['path']).resolve();need(p.is_relative_to(root) and p.is_file(),'Missing source '+r['path']);need(sha(p)==r['sha256'],'Source SHA mismatch '+r['path']);rr=read(p);need(bool(rr),'Empty source '+str(p));reg=r['regime'];ps={xy(x,reg) for x in rr};additional[reg].update(ps);receipts.append(dict(r,rows=len(rr),distinct_coords=len(ps),status='PASS'))
    write(out/'P2_ADDITIONAL_SOURCE_RECEIPTS.csv',receipts)
    excluded=[];stats={}
    for reg in ('subsonic','supersonic'):
        grid=Grid(reg)
        for p in additional[reg]:grid.add(p)
        old=read(BASE/f'P2_{reg.upper()}_PRIMARY_1000.csv');res=read(BASE/f'P2_{reg.upper()}_RESERVE_200.csv');need(len(old)==1000 and len(res)==200,'Wrong source count');keep=[];rejected_primary=0
        for r in old+res:
            if grid.near(xy(r,reg)):
                excluded.append(dict(regime=reg,target_id=r['target_id'],role=r['role'],Mach=r['Mach'],alpha=r['alpha'],eta=r['eta'],reason='WITHIN_NORMALIZED_1E-3_OF_ADDITIONAL_PINNED_SOURCE'))
                rejected_primary+=r['role']=='PRIMARY';continue
            if len(keep)<1000:keep.append(dict(r,original_role=r['role'],role='PRIMARY_GEOMETRY_CHECKED',additional_exclusion_pass='TRUE'))
        need(len(keep)==1000,'Not enough precommitted reserve points: '+reg)
        write(out/f'P2_{reg.upper()}_GEOMETRY_CHECKED_1000.csv',keep)
        stats[reg]=dict(additional_distinct_coordinate_tuples=len(additional[reg]),initial_primary_rejected=rejected_primary,reserve_promoted=sum(r['original_role']!='PRIMARY' for r in keep),n_final=1000)
    write(out/'P2_ADDITIONAL_EXCLUSIONS.csv',excluded,['regime','target_id','role','Mach','alpha','eta','reason'])
    # Capture relevant original reference protocol sources; only small source/config
    # files, never modal arrays/weights/results. Matching names alone are not proof.
    candidates=[];seen=set();exact_names={'shooting_subsonic.py','kh_sup_ref2000_production_v1.py','dense_supersonic_campaign_config.json','audit_config.json'}
    skip={'.git','__pycache__','checkpoints','model_saved','labels','points','logs','plots','figures','node_modules','.venv','venv'}
    for reg in ('subsonic','supersonic'):
        for b,dirs,files in os.walk(root/reg,followlinks=False):
            base=Path(b);dirs[:]=sorted(d for d in dirs if d not in skip and not (base/d).is_symlink())
            rel=base.relative_to(root);parts=rel.parts
            special=any(x in parts for x in ('CLASSICAL_CONVERGENCE_TEST_P12_V1','CLASSICAL_REF2000_REBUILD_FIX1_20261205'))
            for n in sorted(files):
                p=base/n
                if p.is_symlink() or not p.is_file():continue
                if not (n in exact_names or (special and (p.suffix in {'.py','.sbatch','.sh'} or n in {'PLAN.json','MANIFEST.json','MANIFEST_FINAL.json','CONFIG.json'}))):continue
                if p.stat().st_size>4*1024*1024:continue
                relp=p.relative_to(root);h=sha(p);dest=out/'REFERENCE_PROTOCOL_EVIDENCE'/relp
                if relp in seen:continue
                seen.add(relp);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest);need(sha(dest)==h,'Copy mismatch');candidates.append(dict(path=str(relp),sha256=h,bytes=p.stat().st_size,packet_path=str(dest.relative_to(out)),status='SOURCE_CANDIDATE_NOT_EXECUTION_AUTHORIZATION'))
    write(out/'P2_REFERENCE_PROTOCOL_INVENTORY.csv',candidates,['path','sha256','bytes','packet_path','status'])
    status=dict(status='GEOMETRY_CHECKED_PINNED_SCOPE_REFERENCE_PROTOCOL_PENDING',stats=stats,verified_additional_sources=len(receipts),reference_protocol_candidates=len(candidates),reference_generation_authorized=False,scientific_solver_calls=0,neural_inferences=0,slurm_jobs=0,historical_files_modified=0,scope_limit='Known frozen datasets in all splits, historical subsonic 2012 refinement, original supersonic REF2000, plus previous exclusion packet. This does not certify all historical experimental ablations outside these sources.')
    dump(out/'STATUS.json',status)
    with (out/'SHA256SUMS').open('x') as f:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.name!='SHA256SUMS':f.write(f'{sha(p)}  {p.relative_to(out)}\n')
    print(json.dumps(status,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--out',required=True,type=Path);main(p.parse_args())
