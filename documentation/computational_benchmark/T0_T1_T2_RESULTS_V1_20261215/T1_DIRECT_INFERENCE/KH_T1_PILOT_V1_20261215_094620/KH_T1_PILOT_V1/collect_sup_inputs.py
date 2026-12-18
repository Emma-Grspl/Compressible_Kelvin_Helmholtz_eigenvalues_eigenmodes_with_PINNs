#!/usr/bin/env python3
"""Mac: prepare a small SHA-checked supersonic runtime packet, not checkpoints.
Default includes only the pilot's exact reference modes (at most 192 files).
No numerical computation, no changes to historical files.
"""
import argparse, csv, hashlib, json, shutil, tarfile
from pathlib import Path
from kh_t1_pilot import I, load, read, verify, sha, need, select_panel, unique

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',required=True);ap.add_argument('--no-modes',action='store_true');a=ap.parse_args()
    root=Path(a.root).expanduser().resolve();out=Path(a.out).expanduser().resolve();need(not out.exists(),'output exists')
    sup=root/'supersonic';rel=sup/'figures/historical/NEAREST_ANCHOR_RELEASE_V1';release=load(I/'RELEASE_MANIFEST.json')
    need(root.is_dir(),'article root absent')
    expected={}
    def add(src,dest,digest):
        src=verify(src,digest);dest=Path(dest);need(not dest.is_absolute() and '..' not in dest.parts,'unsafe dest')
        if dest in expected:need(expected[dest][1]==digest,'different bytes for destination');return
        expected[dest]=(src,digest)
    for name in ['ANCHOR_COORDINATES.csv','PROVENANCE/kh_test_two_routers_v2.py']+[f'POINTWISE_{c}_2000.csv' for c in ('REFERENCE','SEED_2345','SEED_3456')]:
        add(rel/name,Path(name).name,release['outputs'][name])
    # Use the known, source-pinned local configuration paths in the closeout.
    configs=[r for r in read(I/'T1_CONFIG_VERIFICATION.csv') if r['regime']=='SUPERSONIC']
    need(len(configs)==51,'sup configs');
    for r in configs:add(root/r['local_path'],Path('configs')/r['atlas_or_configuration']/r['expert_or_parent']/'resolved_config.json',r['expected_sha256'])
    # Exact hash-based recovery, restricted to the supersonic tree; no model binaries.
    def locate(name,digest):
        p=sup/'scripts'/'shared_dependencies'/'objects'/digest/name
        if p.is_file() and sha(p)==digest:return p
        hits=[]
        for p in sup.rglob(name):
            if p.is_file() and sha(p)==digest:hits.append(p)
        need(hits,f'No SHA-verified {name} in {sup}; expected {digest}')
        return sorted(hits,key=lambda p:(len(p.parts),str(p)))[0]
    for name,digest in {
        'kh_supersonic_global_kappa_q_logamp.py':'3ebb0362c92853c0d7bafcb3bab7a7b2c00c4a471d45765a0d289e1f675556f7',
        'kh_direct_model_v1.py':'f98d134c0f81494ddd7ecef06f13cc2047221dbe9157183d60373943f9ad0049',
        'kh_supersonic_riccati_residual.py':'0f4c059143191083f13b7cadf4279c609ed8d0a3ddd4d032f7eaf4a2bd8ed2e5'}.items():add(locate(name,digest),Path('neural')/name,digest)
    ref=locate('REF2000_CLASSICAL_2000.csv',release['ref2000_sha256']);add(ref,ref.name,release['ref2000_sha256'])
    refs=unique(read(ref),lambda r:r['target_id']);routes=unique(read(I/'ROUTING_2000.csv'),lambda r:r['target_id']);need(len(refs)==len(routes)==2000,'reference count')
    ids=set();selected={}
    for cfg in ('REFERENCE','SEED_2345','SEED_3456'):
        old=unique(read(rel/f'POINTWISE_{cfg}_2000.csv'),lambda r:r['target_id']);points=[]
        for tid,r in sorted(routes.items(),key=lambda x:int(x[0])):
            m,b=float(r['Mach']),float(r['alpha']);o=old[tid]
            diff=max(float(o['cr_abs_error'])/.01,float(o['ci_abs_error'])/.01,float(o['cr_relative_error'])/.1,float(o['ci_relative_error'])/.1,float(o['omega_i_abs_error'])/.002,float(o['p_rel_l2'])/.35,(1-float(o['dp_overlap']))/.2)
            points.append(dict(id=tid,u=m,v=b/release['distance_scales'][1],expert=r['parent'],difficulty=diff))
        panel=select_panel(points);selected[cfg]=[r['id'] for r in panel];ids.update(selected[cfg]);print('PILOT_SELECTION',cfg,len(panel),flush=True)
    if not a.no_modes:
        # Prefer direct path, then exact hash among copies with the same filename.
        for tid in sorted(ids,key=int):
            r=refs[tid];name=Path(r['mode_file']).name;digest=r['mode_sha256'];p=ref.parent/r['mode_file']
            if not p.is_file() or sha(p)!=digest:p=locate(name,digest)
            add(p,Path('modes')/name,digest)
        print('REFERENCE_MODES',len(ids),'(unique pilot targets)')
    else:print('REFERENCE_MODES OMITTED: remote verified originals required')
    out.mkdir(parents=True,exist_ok=False)
    for dest,(src,digest) in sorted(expected.items()):
        p=out/dest;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,p);verify(p,digest)
    selection=out/'PILOT_SELECTION.json';selection.write_text(json.dumps(selected,indent=2)+'\n')
    manifest=out/'SHA256SUMS'
    manifest.write_text(''.join(f'{digest}  {dest.as_posix()}\n' for dest,(src,digest) in sorted(expected.items()))+f'{sha(selection)}  PILOT_SELECTION.json\n')
    print('SUP_PACKET_PASS',len(expected),'files','bytes',sum((out/d).stat().st_size for d in expected));print('PACKET',out);print('NEW_SCIENTIFIC_COMPUTATIONS: 0')
if __name__=='__main__':main()
