"""Pure schema adapter for the preserved producer. No solver or split-specific reader.
Nothing here grants scientific acceptance. Coordinates and numerical arrays are never replaced.
"""
from common import *
import io,zipfile,collections
ARRAY_KEYS=('y','p','q','rho','u','v')
PRODUCER_SCHEMA='C50_N720_classical_reference_runner_v1'
CONVENTION='p_complex_q_equals_dpdy_same_eigenpair'

def deterministic_npz(path,arrays):
    import numpy as np
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for key in sorted(arrays):
            buffer=io.BytesIO();np.lib.format.write_array(buffer,np.asarray(arrays[key]),allow_pickle=False)
            info=zipfile.ZipInfo(key+'.npy',(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
            z.writestr(info,buffer.getvalue())

def inspect_record(source,jpath,point,id_key):
    import numpy as np
    meta=load(jpath);pid=point[id_key]
    require(meta['point_id']==pid,'Producer point_id mismatch')
    require(isinstance(meta.get('status'),str) and bool(meta['status']),'Missing producer scientific status')
    if meta['status']=='FAILED_NO_LABEL':raise Blocked('Producer FAILED_NO_LABEL; no conversion')
    for k in ['Mach','eta','alpha']:
        require(math.isfinite(float(meta[k])) and float(meta[k])==float(point[k]),'Frozen coordinate differs: '+k)
    cm,cr,delta=(float(meta[k]) for k in ['ci_modal_solver','ci_robust_shooting','ci_solver_difference'])
    require(all(math.isfinite(x) for x in [cm,cr,delta]) and cm>=0,'Invalid spectral metadata')
    require(delta==abs(cm-cr),'Stored solver difference inconsistent with source values')
    npz=contained(source,jpath.with_suffix('.npz').name);require(sha(npz)==meta['mode_npz_sha256'],'Producer NPZ SHA mismatch')
    with np.load(npz,allow_pickle=False) as z:
        require(set(ARRAY_KEYS)==set(z.files),'Unexpected producer array schema; no guessed conversion')
        arrays={k:z[k].copy() for k in ARRAY_KEYS}
    y=arrays['y'];require(y.ndim==1 and len(y)>=100 and np.isrealobj(y),'Invalid producer y')
    require(np.all(np.diff(y)>0) and np.all(np.isfinite(y)),'Nonfinite/unordered y')
    for k in ARRAY_KEYS[1:]:
        a=arrays[k];require(a.shape==y.shape and np.iscomplexobj(a) and np.all(np.isfinite(a)),'Invalid producer mode '+k)
    require(int(meta['mode_y_n'])==len(y) and float(meta['mode_y_min'])==float(y[0]) and float(meta['mode_y_max'])==float(y[-1]),'Trajectory metadata mismatch')
    return meta,arrays,npz

def adapt_bundle(source,coordinate_path,expected_sha,expected_count,id_key,out,*,purpose):
    """Adapt available points, inventory every expected ID. All outputs new, even on invalid input."""
    source=Path(source);coordinate_path=Path(coordinate_path);out=Path(out)
    require(source.is_dir() and source.resolve()==source.absolute(),'Raw reference directory missing or redirected')
    require(not out.resolve().is_relative_to(source.resolve()) and not source.resolve().is_relative_to(out.resolve()),'Outputs must be disjoint from producer originals')
    require(sha(coordinate_path)==expected_sha,'Frozen coordinate hash mismatch')
    points=read_rows(coordinate_path);require(len(points)==expected_count,'Unexpected coordinate count')
    by={p[id_key]:p for p in points};require(len(by)==expected_count,'Duplicate frozen IDs')
    require(all(pid and all(c.isalnum() or c in '-_' for c in pid) for pid in by),'Unsafe frozen identifier')
    require(len({(float(p['Mach']),float(p['eta'])) for p in points})==expected_count,'Duplicate frozen coordinates')
    expected_files={p[id_key]:f'{i:04d}_{p[id_key]}.json' for i,p in enumerate(points)}
    found=collections.defaultdict(list);discovery_errors=[];source_hashes={}
    for p in sorted(source.glob('*.json')):
        try:
            require(p.resolve().is_relative_to(source.resolve()),'Producer JSON symlink escape')
            source_hashes[p.name]=sha(p);meta=load(p);pid=meta.get('point_id')
            require(pid in by,'Unexpected/missing producer point_id');found[pid].append(p)
        except Exception as exc:discovery_errors.append({'file':p.name,'error':str(exc)})
    new_dir(out);new_dir(out/'labels');entries=[];inventory=[];used_npz=set()
    for point in points:
        pid=point[id_key];paths=found.get(pid,[]);row={id_key:pid,'source_json_count':len(paths),'source_status':None,'adapter_state':'MISSING_JSON','scientific_decision':'NOT_ACCEPTED','error':''}
        if not paths:inventory.append(row);continue
        if len(paths)!=1:row.update(adapter_state='DUPLICATE_POINT_ID',error='Multiple producer JSONs; none selected');inventory.append(row);continue
        jp=paths[0]
        try:
            raw=load(jp);row['source_status']=raw.get('status');require(jp.name==expected_files[pid],'Unexpected producer filename/index; no remapping')
            require(sha(jp)==source_hashes[jp.name],'Producer JSON changed during adaptation')
            meta,arrays,npz=inspect_record(source,jp,point,id_key);used_npz.add(npz.name);source_hashes[npz.name]=sha(npz)
            source_meta_sha=source_hashes[jp.name];source_mode_sha=source_hashes[npz.name]
            # Preserve all source scalars/status. ci is the eigenvalue associated with the stored modes.
            canonical=dict(meta,**{id_key:pid},ci=meta['ci_modal_solver'],mode_convention=CONVENTION,original_status=meta['status'],adapter={'schema':PRODUCER_SCHEMA,'ci_mapping':'ci_modal_solver; never robust solver substitution','source_json':jp.name,'source_json_sha256':source_meta_sha,'source_npz':npz.name,'source_npz_sha256':source_mode_sha,'source_directory':str(source),'purpose':purpose})
            arrays.update({id_key:pid,**{k:meta[k] for k in ['Mach','eta','alpha']},'ci':meta['ci_modal_solver']})
            jrel=f'labels/{pid}.json';nrel=f'labels/{pid}.npz';dump_new(out/jrel,canonical);deterministic_npz(out/nrel,arrays)
            import numpy as np
            with np.load(npz,allow_pickle=False) as original,np.load(out/nrel,allow_pickle=False) as converted:
                for key in ARRAY_KEYS:require(original[key].dtype==converted[key].dtype and original[key].shape==converted[key].shape and original[key].tobytes()==converted[key].tobytes(),'Array modified '+key)
            entries.append({id_key:pid,'json':jrel,'npz':nrel,'json_sha256':sha(out/jrel),'npz_sha256':sha(out/nrel),'original_status':meta['status'],'source_json_sha256':source_meta_sha,'source_npz_sha256':source_mode_sha})
            row.update(adapter_state='ADAPTED_UNACCEPTED',scientific_decision='EXPLICIT_REVIEW_REQUIRED')
        except Exception as exc:row.update(adapter_state='INVALID_OR_FAILED',error=str(exc))
        inventory.append(row)
    orphan_npz=sorted(p.name for p in source.glob('*.npz') if p.name not in used_npz)
    changed=[name for name,h in source_hashes.items() if not (source/name).is_file() or sha(source/name)!=h]
    manifest={'schema_version':2,'status':'PROVISIONAL_NOT_FOR_TRAINING','purpose':purpose,'coordinate_sha256':expected_sha,'mode_convention':CONVENTION,'expected_count':expected_count,'converted_count':len(entries),'accepted_by':None,'scientific_evidence':None,'source_directory':str(source),'producer_schema':PRODUCER_SCHEMA,'labels':entries,'discovery_errors':discovery_errors,'orphan_npz':orphan_npz,'source_mutations_during_adaptation':changed}
    dump_new(out/'PROVISIONAL_LABELS.json',manifest);write_rows_new(out/'REFERENCE_INVENTORY.tsv',inventory)
    summary={'status':'PROVISIONAL_NOT_FOR_TRAINING','expected':expected_count,'present_expected_ids':sum(bool(found.get(p[id_key])) for p in points),'converted':len(entries),'missing':sum(r['adapter_state']=='MISSING_JSON' for r in inventory),'invalid_or_duplicate':sum(r['adapter_state'] in ['INVALID_OR_FAILED','DUPLICATE_POINT_ID'] for r in inventory),'source_status_counts':dict(collections.Counter(r['source_status'] for r in inventory if r['source_status'])),'requires_explicit_acceptance':len(entries),'automatically_accepted':0,'discovery_errors':discovery_errors,'orphan_npz':orphan_npz,'source_mutations_during_adaptation':changed,'all_numerical_arrays_preserved':True,'classical_recalculations':0}
    dump_new(out/'ADAPTER_REPORT.json',summary);dump_new(out/'SOURCE_HASHES.json',source_hashes)
    require(not changed,'Producer files changed during adaptation; snapshot invalid')
    return summary
