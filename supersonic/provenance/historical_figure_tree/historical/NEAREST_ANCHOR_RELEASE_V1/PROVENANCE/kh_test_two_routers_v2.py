#!/usr/bin/env python3
"""Exactly two frozen-atlas routing tests; reuses successful V3 inference."""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import math
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path.home() / 'Documents/KH_ARTICLE_SUPERSONIC'
BASE = ROOT / '09_ARTICLE_ASSETS/ROUTING_GEOMETRIC_COMPARISON_V1'
V3 = BASE / 'run_geometric_inference_v3.py'
OLD = BASE / 'INFERENCE_V1'
OUT = BASE / 'TWO_ROUTERS_V1'
ATLASES = ('REFERENCE', 'SEED_2345', 'SEED_3456')
METHODS = ('CENTER', 'NEAREST_ANCHOR')
BOUNDS = ('mach_min', 'mach_max', 'alpha_min', 'alpha_max')
METRICS = ('cr_abs_error', 'ci_abs_error', 'cr_relative_error',
           'ci_relative_error', 'omega_i_abs_error', 'p_rel_l2',
           'p_overlap', 'dp_overlap')
FLAGS = ('s5_pass', 'modal_pass', 'joint_pass')
FIELDS = ('cr_pred', 'ci_pred', *METRICS, 'mask_n', *FLAGS)
TOL = 5e-10


def require(ok, msg):
    if not ok:
        raise RuntimeError('STOP: ' + str(msg))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    with Path(p).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def dump(p, obj):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def table(p, rows):
    require(rows, f'Empty output {p}')
    with Path(p).open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def verify_outputs(directory, manifest):
    for name, digest in manifest['outputs'].items():
        require(sha(directory / name) == digest, f'Output drift {name}')


def point(row):
    return float(row['Mach']), float(row['alpha'])


def key9(row):
    return tuple(round(v, 9) for v in point(row))


def yes(value):
    return str(value).strip().lower() in {'true', '1', 'yes', 'y'}


def cover(x, b):
    m,a = x; m0,m1,a0,a1 = b
    return m0-TOL <= m <= m1+TOL and a0-TOL <= a <= a1+TOL


def center2(x, b):
    m,a = x; m0,m1,a0,a1 = b
    return ((m-(m0+m1)/2)/((m1-m0)/2))**2 + ((a-(a0+a1)/2)/((a1-a0)/2))**2


def area(b):
    m0,m1,a0,a1 = b
    return (m1-m0)*(a1-a0)


def anchor2(x, pts, scales):
    m,a = x; sm,sa = scales
    return min(((m-u)/sm)**2 + ((a-v)/sa)**2 for u,v in pts)


def select(method, x, charts, anchors, scales):
    eligible = [p for p,b in charts.items() if cover(x,b)]
    require(eligible, f'Uncovered {x}')
    if method == 'CENTER':
        score = lambda p: (center2(x,charts[p]), area(charts[p]), p)
    else:
        score = lambda p: (anchor2(x,anchors[p],scales), center2(x,charts[p]), p)
    chosen = min(eligible, key=score)
    return chosen, len(eligible), score(chosen)[0]


def local_file(s):
    if not isinstance(s,str) or not s:
        return None
    p = Path(s).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    if not p.is_file():
        return None
    p = p.resolve()
    return p if p.is_relative_to(ROOT.resolve()) else None


def strings(obj):
    if isinstance(obj,str):
        yield obj
    elif isinstance(obj,dict):
        for v in obj.values(): yield from strings(v)
    elif isinstance(obj,list):
        for v in obj: yield from strings(v)


def mapping_candidates(obj, raw):
    """Resolve exact original path in mapping or source/destination records."""
    if isinstance(obj,dict):
        for k,v in obj.items():
            if k == raw:
                yield from strings(v)
            elif isinstance(k,str) and k.startswith('/') and raw.startswith(k.rstrip('/')+'/'):
                # Explicit directory-prefix mapping, preserving the full suffix.
                suffix=raw[len(k.rstrip('/'))+1:]
                for mapped in strings(v):
                    yield str(Path(mapped)/suffix)
            if isinstance(v,str) and v == raw:
                for other in obj.values():
                    if isinstance(other,str) and other != raw:
                        yield other
                    elif isinstance(other,dict):
                        for k2,v2 in other.items():
                            if isinstance(v2,str) and any(t in k2.lower() for t in ('path','local','portable','dest','target')):
                                yield v2
            if isinstance(v,(dict,list)):
                yield from mapping_candidates(v,raw)
    elif isinstance(obj,list):
        for v in obj: yield from mapping_candidates(v,raw)


def resolve_dataset(raw, pathmap, hashes=None):
    p = local_file(raw)
    if p is not None:
        return p
    candidates = {p for s in mapping_candidates(pathmap,raw)
                  if (p := local_file(s)) is not None and p.suffix.lower() == '.csv'}
    require(bool(candidates), f'dataset_file not found: {raw}')
    digests = {str(p): sha(p) for p in sorted(candidates)}
    require(len(set(digests.values())) == 1,
            f'dataset_file candidates differ in content: {raw}; SHA256={digests}')
    if hashes is not None:
        hashes.update(digests)
    # Prefer the archived content-addressed dependency, only after proving
    # all mapped copies have identical bytes. No basename-only fallback.
    def priority(p):
        parts = p.relative_to(ROOT.resolve()).parts
        return (0 if parts[:3] == ('02_PIPELINES','SHARED_DEPENDENCIES','objects') else 1, str(p))
    chosen = min(candidates, key=priority)
    if len(candidates) > 1:
        print('DATASET_IDENTICAL_COPIES_PASS', raw, 'N=', len(candidates),
              'SHA256=', digests[str(chosen)], 'SELECTED=', chosen, flush=True)
    return chosen


def get_anchors(reg, charts, refs):
    mapfile = ROOT / '06_MANIFESTS/PORTABLE_PATH_MAP.json'
    pm = load(mapfile)
    hashes = {str(mapfile):sha(mapfile)}
    anchor_sets = {}
    source_rows = []
    for atlas in ATLASES:
        for parent in sorted(charts):
            row = reg[(atlas,parent)]
            config_path = ROOT / row['configuration_path']
            cfg = load(config_path)
            ds = resolve_dataset(cfg['dataset_file'],pm,hashes)
            hashes[str(config_path)] = sha(config_path)
            hashes[str(ds)] = sha(ds)
            data = read(ds)
            require(data, f'Empty dataset {ds}')
            needed = {'Mach','alpha','mach_split','usable_as_training_anchor'}
            require(needed.issubset(data[0]), f'Unexpected anchor schema {ds}: {list(data[0])}')
            chosen = [r for r in data if r['mach_split']=='train' and yes(r['usable_as_training_anchor'])]
            pts = {key9(r) for r in chosen}
            ns,nm = int(row['n_spectral_anchors']),int(row['n_modal_anchors'])
            require(len(chosen)==len(pts)==ns==nm,
                    f'Complete anchor count mismatch {atlas}/{parent}: {len(chosen)}/{len(pts)} expected {ns}/{nm}')
            require(all(math.isfinite(z) for x in pts for z in x), f'Nonfinite anchor {parent}')
            if atlas == ATLASES[0]: anchor_sets[parent] = pts
            else: require(pts==anchor_sets[parent],f'Anchor geometry differs {atlas}/{parent}')
            source_rows.append(dict(atlas=atlas,parent=parent,n_anchors=len(pts),dataset=str(ds.relative_to(ROOT)),dataset_sha256=hashes[str(ds)]))
    union = set().union(*anchor_sets.values())
    require(sum(map(len,anchor_sets.values()))==358, 'Expected 358 local allocations')
    require(len(union)==246,'Expected 246 distinct coordinates')
    require(not union.intersection(key9(r) for r in refs.values()),'Training/REF overlap')
    print('ANCHOR_PROVENANCE_PASS 51/51; 358 allocations; 246 unique; no REF overlap',flush=True)
    return anchor_sets, source_rows, hashes


def v3_prefix(expected_sha):
    require(sha(V3)==expected_sha,'V3 source drift')
    tree = ast.parse(V3.read_text(encoding='utf-8'),filename=str(V3))
    prefix=[]; nrun=0; found=False
    for node in tree.body:
        if (isinstance(node,ast.Expr) and isinstance(node.value,ast.Call)
            and isinstance(node.value.func,ast.Attribute)
            and isinstance(node.value.func.value,ast.Name)
            and node.value.func.value.id=='RUN' and node.value.func.attr=='mkdir'):
            found=True; break
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='RUN' for t in node.targets):
            node.value=ast.Call(func=ast.Name(id='Path',ctx=ast.Load()),args=[ast.Constant(str(OUT / '_unused_preflight_path'))],keywords=[])
            nrun+=1
        prefix.append(node)
    require(found and nrun==1,'Could not isolate V3 read-only preflight')
    mod=ast.fix_missing_locations(ast.Module(body=prefix,type_ignores=[]))
    ns={'__file__':str(V3),'__name__':'kh_v3_readonly_preflight'}
    exec(compile(mod,str(V3),'exec'),ns)
    require(len(ns['models'])==51 and len(ns['controls'])==190,'V3 control population changed')
    return ns


def validate_prediction(r):
    for k in FIELDS:
        require(math.isfinite(float(r[k])),f'Nonfinite {k}')
    require(all(int(r[k]) in (0,1) for k in FLAGS),'Invalid flags')
    require(int(r['joint_pass'])==int(bool(int(r['s5_pass']) and int(r['modal_pass']))),'Joint mismatch')


def counts(rows):
    return {k:sum(int(r[k]) for r in rows) for k in FLAGS}


def stats(rows,np):
    return {k:{'median':float(np.median(v)), 'p05':float(np.quantile(v,.05)),
               'p95':float(np.quantile(v,.95)), 'mean':float(np.mean(v)),
               'min':float(np.min(v)), 'max':float(np.max(v))}
            for k in METRICS for v in [[float(r[k]) for r in rows]]}


def summarise(rows,old,np):
    a,b=counts(old),counts(rows)
    trans=Counter((int(x['joint_pass']),int(y['joint_pass'])) for x,y in zip(old,rows))
    delta=b['joint_pass']-a['joint_pass']
    require(delta==trans[0,1]-trans[1,0],'Transition mismatch')
    return dict(n=len(rows),historical=a,new=b,
                historical_joint_percent=100*a['joint_pass']/len(rows),
                joint_percent=100*b['joint_pass']/len(rows),
                delta_pp=100*delta/len(rows),recovered=trans[0,1],regressed=trans[1,0],
                common_success=trans[1,1],common_failure=trans[0,0],
                errors=stats(rows,np),historical_errors=stats(old,np))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',choices=('both',*METHODS),default='both')
    args=parser.parse_args()
    methods=METHODS if args.method=='both' else (args.method,)
    manifest=load(OLD/'INFERENCE_MANIFEST.json')
    require(manifest['status']=='PASS' and manifest['n_models']==51 and manifest['n_new_predictions']==2778,'V1 not certified')
    verify_outputs(OLD,manifest)
    require(sha(V3)==manifest['inference_script_sha256'],'V3 changed since successful run')
    gm=load(BASE/'GEOMETRY_MANIFEST.json')
    for p,d in gm['inputs'].items(): require(sha(p)==d,f'Input drift {p}')
    verify_outputs(BASE,gm)
    reg={(r['atlas'],r['parent']):r for r in read(ROOT/'06_MANIFESTS/MODEL_REGISTRY.csv')}
    refs={int(r['target_id']):r for r in read(ROOT/'03_REFERENCES/REF2000_CLASSICAL_2000.csv')}
    oldroutes={int(r['target_id']):r for r in read(BASE/'GEOMETRIC_ROUTING_2000.csv')}
    charts={p:tuple(float(reg[('REFERENCE',p)][k]) for k in BOUNDS) for a,p in reg if a=='REFERENCE'}
    require(len(reg)==51 and len(refs)==len(oldroutes)==2000 and len(charts)==17,'Input counts')
    require(set(refs)==set(oldroutes),'Reference IDs')
    scales=(max(b[1] for b in charts.values())-min(b[0] for b in charts.values()),
            max(b[3] for b in charts.values())-min(b[2] for b in charts.values()))
    anchors={}; anchor_rows=[]; anchor_hashes={}; blocked=None
    if 'NEAREST_ANCHOR' in methods:
        try: anchors,anchor_rows,anchor_hashes=get_anchors(reg,charts,refs)
        except (RuntimeError,KeyError,ValueError,OSError) as exc:
            blocked=str(exc)
            print('NEAREST_ANCHOR_BLOCKED:',blocked,flush=True)
    routes={}
    for method in methods:
        if method=='NEAREST_ANCHOR' and blocked: continue
        rows=[]
        for tid,ref in sorted(refs.items()):
            parent,n,score=select(method,point(ref),charts,anchors,scales)
            old=oldroutes[tid]
            rows.append(dict(target_id=tid,Mach=ref['Mach'],alpha=ref['alpha'],
                             old_parent=old['old_parent'],area_parent=old['new_parent'],
                             new_parent=parent,n_eligible=n,score_squared=score))
        routes[method]=rows
        print(method,'N_CHANGED_VS_HISTORICAL',sum(r['new_parent']!=r['old_parent'] for r in rows),flush=True)
    if not routes: raise RuntimeError(blocked or 'No routes')
    OUT.mkdir(exist_ok=True)
    for method in routes:
        require(not (OUT/method).exists(),f'Results already exist: {OUT/method}; use --method for the remaining variant')
    # Both route tables are fixed before any new scores are computed.
    for method,rows in routes.items():
        p=OUT/f'ROUTING_{method}.csv'
        if p.exists():
            require(read(p)==[{k:str(v) for k,v in r.items()} for r in rows],f'Route drift {p}')
        else: table(p,rows)
    ns=v3_prefix(manifest['inference_script_sha256'])
    np=ns['np']; infer=ns['infer']; archived=ns['archived']
    cache={}
    for atlas in ATLASES:
        area_rows=read(OLD/f'POINTWISE_GEOMETRIC_{atlas}.csv')
        require(len(area_rows)==2000,'Area result count')
        require({int(r['target_id']) for r in area_rows}==set(refs),'Area target IDs')
        for source,rows in [('HISTORICAL',archived[atlas].values()),('AREA_V1',area_rows)]:
            for r in rows:
                tid=int(r['target_id']); parent=r['parent']; rr=refs[tid]
                require(r['checkpoint_sha256']==reg[(atlas,parent)]['checkpoint_sha256'],'Cached checkpoint drift')
                require(r['mode_sha256']==rr['mode_sha256'] and point(r)==point(rr),'Cached reference drift')
                expected=oldroutes[tid]['old_parent' if source=='HISTORICAL' else 'new_parent']
                require(parent==expected,'Cached route drift')
                validate_prediction(r)
                cache.setdefault((atlas,tid,parent),(r,source))
    for method,routing in routes.items():
        start=time.perf_counter(); fresh=0; rows=[]; by_atlas={}; expert_rows=[]
        for atlas in ATLASES:
            subset=[]; baseline=[]
            for route in routing:
                tid=route['target_id']; parent=route['new_parent']; k=(atlas,tid,parent)
                if k not in cache:
                    r=infer(atlas,parent,tid); validate_prediction(r)
                    cache[k]=(r,'NEW_LOCAL_INFERENCE'); fresh+=1
                pred,source=cache[k]; old=archived[atlas][tid]
                row=dict(atlas=atlas,target_id=tid,Mach=route['Mach'],alpha=route['alpha'],
                         parent=parent,old_parent=route['old_parent'],area_parent=route['area_parent'],
                         checkpoint_sha256=reg[(atlas,parent)]['checkpoint_sha256'],
                         mode_sha256=refs[tid]['mode_sha256'],prediction_source=source,
                         old_joint_pass=int(old['joint_pass']))
                row.update({f:int(pred[f]) if f in (*FLAGS,'mask_n') else float(pred[f]) for f in FIELDS})
                subset.append(row); baseline.append(old)
            by_atlas[atlas]=summarise(subset,baseline,np)
            for parent in sorted(charts):
                s=[r for r in subset if r['parent']==parent]
                expert_rows.append(dict(atlas=atlas,parent=parent,n=len(s),**counts(s)))
            rows.extend(subset)
            result=by_atlas[atlas]
            print(method,atlas,result['new'],f"JOINT={result['joint_percent']:.2f}% DELTA_PP={result['delta_pp']:+.2f}",
                  f"GAIN={result['recovered']} LOSS={result['regressed']}",flush=True)
        pooled_old=[archived[a][r['target_id']] for a in ATLASES for r in routing]
        by_atlas['POOLED']=summarise(rows,pooled_old,np)
        require(len(rows)==6000,'Result population')
        for p,d in gm['inputs'].items(): require(sha(p)==d,f'Final input drift {p}')
        for p,d in anchor_hashes.items(): require(sha(p)==d,f'Anchor provenance drift {p}')
        dest=OUT/method
        require(not dest.exists(),f'Already exists {dest}')
        # Atomic publish: unfinished runs never look like final outputs.
        with tempfile.TemporaryDirectory(prefix='.partial_',dir=OUT) as tmp:
            work=Path(tmp)/'result'; work.mkdir()
            table(work/'ROUTING_2000.csv',routing)
            table(work/'POINTWISE_6000.csv',rows)
            table(work/'PER_EXPERT.csv',expert_rows)
            if method=='NEAREST_ANCHOR':
                table(work/'ANCHOR_SOURCES.csv',anchor_rows)
                table(work/'ANCHOR_COORDINATES.csv',[dict(parent=p,Mach=m,alpha=a) for p in sorted(anchors) for m,a in sorted(anchors[p])])
            summary=dict(method=method,n_new_inferences=fresh,elapsed_wall_s=time.perf_counter()-start,
                         n_changed=sum(r['new_parent']!=r['old_parent'] for r in routing),results=by_atlas)
            dump(work/'SUMMARY.json',summary)
            dump(work/'MANIFEST.json',dict(status='PASS',method=method,source_v3_sha256=sha(V3),
                 source_v1_manifest_sha256=sha(OLD/'INFERENCE_MANIFEST.json'),
                 source_geometry_manifest_sha256=sha(BASE/'GEOMETRY_MANIFEST.json'),
                 script_sha256=sha(Path(__file__)),route_sha256=sha(OUT/f'ROUTING_{method}.csv'),
                 eligibility_tolerance=TOL,anchor_global_scales=list(scales),
                 anchor_inputs=anchor_hashes if method=='NEAREST_ANCHOR' else {},
                 no_training=True,no_shooting=True,no_new_classical=True,
                 outputs={p.name:sha(p) for p in work.iterdir()}))
            work.rename(dest)
        print(method,'POOLED',by_atlas['POOLED']['new'],f"JOINT={by_atlas['POOLED']['joint_percent']:.4f}% DELTA_PP={by_atlas['POOLED']['delta_pp']:+.4f}",
              'NEW_INFERENCES',fresh,'OUTPUT',dest,flush=True)
    print('HISTORICAL_INPUTS_UNCHANGED',flush=True)
    if blocked:
        print('CENTER completed; anchor variant not executed:',blocked,flush=True)
        raise SystemExit(2)
    print('ROUTER_COMPARISON_COMPLETE',flush=True)


if __name__=='__main__':
    main()
