#!/usr/bin/env python3
"""P1 seed preparation only. No scientific solver, no reference loading, no SLURM."""
import argparse, csv, hashlib, json, math
from collections import Counter, defaultdict
from pathlib import Path
EXPECTED='a2d40936d1cba7e10071e9ca895f05e4e42815371f35f9523cb9100b04fe2265'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(c,msg):
    if not c: raise RuntimeError(msg)
def write_csv(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def write_json(p,d): p.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
def prepare(source,out):
    require(sha(source)==EXPECTED,'Raw candidate SHA mismatch')
    with source.open(newline='') as f: rows=list(csv.DictReader(f))
    require(len(rows)==48000,'Unexpected population')
    require(len({(r['regime'],r['configuration'],r['test_id'],r['method']) for r in rows})==48000,'Duplicate logical key')
    counts=Counter((r['regime'],r['method']) for r in rows)
    require(counts=={('subsonic','nearest_anchor'):18000,('subsonic','idw'):18000,('supersonic','nearest_anchor'):6000,('supersonic','idw'):6000},'Incorrect counts')
    groups={};logical=[]; projected=Counter()
    for r in rows:
        reg=r['regime'];method=r['method']; m,a,cr,ci=map(float,(r['Mach'],r['alpha'],r['cr_init'],r['ci_init']))
        require(all(map(math.isfinite,(m,a,cr,ci))) and a>0,'Invalid seed')
        if reg=='subsonic':
            require(cr==0 and 1e-12<ci<1,'Unexpected subsonic projection required'); scr,sci=0.,ci
        else:
            # Canonical historical shooting_roots.py projection. Verify config before execution.
            scr=min(max(cr,0.),math.nextafter(1.2,0.));sci=min(max(ci,math.nextafter(1e-12,math.inf)),.2)
        changed=(scr,sci)!=(cr,ci)
        if changed: projected[(reg,method)]+=1
        # Keep methods separate. Never combine physics/certifiers across regimes.
        key=(reg,method,r['test_id'],m.hex(),a.hex(),scr.hex(),sci.hex())
        uid=hashlib.sha256(json.dumps(key,separators=(',',':')).encode()).hexdigest()
        if uid not in groups:
            groups[uid]={'attempt_id':uid,'regime':reg,'method':method,'test_id':r['test_id'],'Mach':repr(m),'alpha':repr(a),'seed_cr':repr(scr),'seed_ci':repr(sci),'n_logical':0,'any_projection':0}
        g=groups[uid];g['n_logical']+=1;g['any_projection']|=int(changed)
        logical.append(dict(attempt_id=uid,**r,seed_cr=repr(scr),seed_ci=repr(sci),projected=int(changed)))
    unique=sorted(groups.values(),key=lambda g:(g['regime'],g['method'],g['attempt_id']))
    require(len(unique)==10477,'Unique count drift')
    require(projected=={('supersonic','nearest_anchor'):108},'Projection count drift')
    require(sum(g['any_projection'] for g in unique)==36,'Projected unique count drift')
    pilot=[]
    for reg,method in sorted(counts):
        block=[g for g in unique if (g['regime'],g['method'])==(reg,method)]
        # All projected seeds + deterministic hash sample of 16 unprojected seeds per group.
        # Historical problem point is deliberately a separate diagnostic, not random evidence.
        special=[g for g in block if g['any_projection'] or (reg=='subsonic' and g['test_id']=='T2000_0159')]
        ids={g['attempt_id'] for g in special}
        normal=sorted((g for g in block if g['attempt_id'] not in ids),key=lambda g:hashlib.sha256(('P1_PILOT_V1:'+g['attempt_id']).encode()).hexdigest())[:16]
        for g in special+normal:
            pilot.append(dict(g,pilot_selection='PROJECTED' if g['any_projection'] else ('KNOWN_DIFFICULT_COORDINATE' if g['attempt_id'] in ids else 'DETERMINISTIC_HASH_SAMPLE')))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'P1_EFFECTIVE_LOGICAL_MAP.csv',logical);write_csv(out/'P1_UNIQUE_CANDIDATE_ATTEMPTS.csv',unique);write_csv(out/'P1_PILOT_CANDIDATES.csv',pilot)
    def counts_of(rs): return {f'{a}/{b}':n for (a,b),n in sorted(Counter((r['regime'],r['method']) for r in rs).items())}
    write_json(out/'P1_PLAN_STATUS.json',dict(status='PREPARED_NOT_AUTHORIZED_FOR_SHOOTING',raw_sha256=EXPECTED,n_logical=len(logical),n_unique=len(unique),n_pilot=len(pilot),unique_counts=counts_of(unique),pilot_counts=counts_of(pilot),projected_logical=108,projected_unique=36,scientific_solver_calls=0,slurm_jobs=0,conditions=['Exact historical solver configuration and modal certificate must be verified before execution','Deduplication conditional on identical root and reconstruction settings per regime','Supersonic clipping uses historical nonnegative cr search, not symmetry reflection','Pilot is deliberately stratified and not an unbiased success-rate estimate','No evaluation reference enters initialization or root search']))
    with (out/'SHA256SUMS').open('x') as f:
        for p in sorted(out.iterdir()):
            if p.name!='SHA256SUMS': f.write(f'{sha(p)}  {p.name}\n')
    print((out/'P1_PLAN_STATUS.json').read_text())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.raw,a.out)
