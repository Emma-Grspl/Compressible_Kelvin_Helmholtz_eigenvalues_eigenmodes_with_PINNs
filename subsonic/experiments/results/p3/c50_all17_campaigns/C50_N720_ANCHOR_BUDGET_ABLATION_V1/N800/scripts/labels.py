"""Strict N720 TRAIN acceptance reader. No solver, fallback label or coordinate creation."""
from common import *

def check_label(classical,entry,anchor,convention,id_key="anchor_id"):
    import numpy as np
    require(entry[id_key]==anchor[id_key],'Label ID mismatch')
    jp=contained(classical,entry['json']);npz=contained(classical,entry['npz'])
    require(jp.suffix=='.json' and npz.suffix=='.npz','Invalid label file extensions')
    require(sha(jp)==entry['json_sha256'] and sha(npz)==entry['npz_sha256'],'Label hash mismatch')
    meta=load(jp)
    approval=entry.get('scientific_approval')
    if approval is not None:
        require(approval['decision']=='SCIENTIFICALLY_ACCEPTED' and approval['point_id']==anchor[id_key],'Invalid explicit scientific decision')
        require(bool(approval['reviewer']) and bool(approval['evidence']),'Missing scientific decision evidence')
        require(meta['status']==meta['original_status']==entry['original_status']==approval['original_status'],'Original status was changed')
        for k in ['source_json_sha256','source_npz_sha256']:
            require(approval[k]==entry[k]==meta['adapter'][k],'Approval not tied to exact producer hashes')
    else:
        require(meta['status']=='SCIENTIFICALLY_ACCEPTED','Label is not scientifically accepted')
    require(meta['mode_convention']==convention,'Mode convention mismatch')
    require(meta[id_key]==anchor[id_key],'Metadata ID mismatch')
    for key in ['Mach','eta','alpha']:require(math.isfinite(float(meta[key])) and abs(float(meta[key])-float(anchor[key]))<=1e-10,'Metadata coordinate mismatch '+key)
    ci=float(meta['ci']);require(math.isfinite(ci) and ci>0,'Nonfinite/nonpositive ci')
    with np.load(npz,allow_pickle=False) as z:
        require({id_key,'Mach','eta','alpha','ci','y','p','q'}<=set(z.files),'Missing modal NPZ fields')
        require(str(z[id_key].item())==anchor[id_key],'NPZ ID mismatch')
        for key in ['Mach','eta','alpha','ci']:
            val=float(z[key].item());require(math.isfinite(val) and abs(val-float(meta[key]))<=1e-10,'Spectral/modal mismatch '+key)
        y,p,q=(z[k] for k in ['y','p','q'])
        require(y.ndim==1 and len(y)>=3 and p.shape==q.shape==y.shape,'Modal array shape mismatch')
        require(np.isrealobj(y) and np.all(np.diff(y)>0) and y[0]<0<y[-1],'Invalid modal y grid')
        require(all(np.all(np.isfinite(z[k])) for k in ['y','p','q']),'Nonfinite modal array')
        require(np.iscomplexobj(p) and np.iscomplexobj(q),'Complex pressure/derivative fields required')
        require(float(np.linalg.norm(p))>0 and float(np.linalg.norm(q))>0,'Zero modal reference')
    return dict(anchor,ci=ci,json_path=str(jp),npz_path=str(npz),json_sha256=entry['json_sha256'],npz_sha256=entry['npz_sha256'])

def inspect_labels(root, anchors):
    """Hash-bound external index, no TEST labels or fallback to provisional data."""
    from pathlib import Path
    g=load(BASE/'configs/global/training.json')
    release=load(BASE/'configs/global/release.json')
    errors=[]; result=[]
    try:
        p=Path(g['external_reference_index'])
        plan=Path(g['ablation_plan'])
        index_root=plan/'NEW130_ACCEPTANCE_AND_INDEX_v1'
        require(p.is_file() and p.parent.resolve()==index_root.resolve(),'Index path outside approved plan')
        data=load(p); h=sha(p)
        require(release['accepted_labels_manifest_sha256']==h,'Index differs from pinned derivative release')
        require(data['status']=='EXPLICITLY_REVIEWED_ACCEPTANCE' and data['purpose']=='TRAIN_CANDIDATE','Index not accepted for TRAIN')
        require(data['schema']=='KH_C50_N720_BUDGET_EXTERNAL_REFERENCE_INDEX_v1','Wrong external index schema')
        require(data['budget']==g['global_anchor_count'],'Budget mismatch')
        require(Path(data['coordinates']).resolve()==(train_root()/g['coordinates']).resolve(),'Index coordinate path mismatch')
        require(data['coordinate_sha256']==g['coordinate_sha256'],'Coordinate SHA mismatch')
        require(data['test_coordinates_sha256']==g['test_coordinates_sha256'],'TEST provenance pin mismatch')
        frozen=Path(g['frozen_n720_acceptance_manifest'])
        require(frozen.is_file() and sha(frozen)==g['frozen_n720_accepted_sha256'],'Frozen accepted N720 source differs')
        require(data['source_n720_accepted_manifest_sha256']==sha(frozen),'N720 source SHA differs')
        prior=load(frozen)
        require(prior['status']=='EXPLICITLY_REVIEWED_ACCEPTANCE' and len(prior['labels'])==720,'Frozen N720 accepted labels mismatch')
        prior_by={r['anchor_id']:r for r in prior['labels']}
        require(len(prior_by)==720,'Duplicate frozen N720 label IDs')
        frozen_root=frozen.parent
        raw_old=train_root()/'classical/TRAIN_720'
        raw_new=plan/'NEW_130_CLASSICAL_RESULTS_v1/NEW_130'
        convention=load(BASE/'configs/global/label_contract.json')['mode_convention']
        require(data['mode_convention']==convention,'Changed mode convention')
        entries=data['labels']
        require(len(entries)==len(anchors)==g['global_anchor_count'],'Index size mismatch')
        ids={a['anchor_id'] for a in anchors}
        by={e['anchor_id']:e for e in entries}
        require(len(by)==len(entries) and set(by)==ids,'Index anchor IDs mismatch')
    except Exception as e:
        return [],[str(e)],None
    for a in anchors:
        pid=a['anchor_id']
        try:
            e=by[pid]
            approval=dict(e['approval'])
            if pid.startswith('A850_'):
                # The original scientific decision binds point_id independently.
                # Do not alter the signed external index or accepted label bytes.
                screen=index_root/'SCREENING_REPORT.json'
                decisions_file=index_root/'SCIENTIFIC_DECISIONS.json'
                require(sha(screen)==data['new130_screening_sha256'],
                        'Approved screening SHA differs from pinned budget index')
                decisions=load(decisions_file)
                require(decisions['screening_sha256']==sha(screen),
                        'Scientific decisions not tied to reviewed screening')
                records=[r for r in decisions['decisions'] if r.get('point_id')==pid]
                expected_decision=dict(approval)
                require(expected_decision.get('point_id',pid)==pid,
                        'External approval contains a conflicting point_id')
                expected_decision['point_id']=pid
                require(len(records)==1 and records[0]==expected_decision,
                        'Approved anchor not bound to its unique scientific decision')
                approval=expected_decision
            require(approval['decision']=='SCIENTIFICALLY_ACCEPTED' and approval['point_id']==pid,'Label lacks explicit approval')
            require(bool(approval['reviewer']) and bool(approval['evidence']),'Missing review evidence')
            if pid.startswith('A720_'):
                original=prior_by[pid]
                require(approval==original['scientific_approval'],'Original acceptance changed')
                classical=frozen_root
                expected_j=(classical/original['json']).resolve()
                expected_z=(classical/original['npz']).resolve()
                entry=original
                producer_root=raw_old
            elif pid.startswith('A850_'):
                classical=index_root
                expected_j=(classical/'labels'/f'{pid}.json').resolve()
                expected_z=(classical/'labels'/f'{pid}.npz').resolve()
                meta=load(expected_j)
                entry=dict(anchor_id=pid,json=f'labels/{pid}.json',npz=f'labels/{pid}.npz',
                           json_sha256=e['json_sha256'],npz_sha256=e['npz_sha256'],
                           scientific_approval=approval,original_status=meta['original_status'],
                           source_json_sha256=approval['source_json_sha256'],
                           source_npz_sha256=approval['source_npz_sha256'])
                producer_root=raw_new
            else:
                raise RuntimeError('Unexpected anchor ID prefix: '+pid)
            require(Path(e['json']).resolve()==expected_j and Path(e['npz']).resolve()==expected_z,
                    'Indexed paths do not match pinned canonical label files')
            require(e['json_sha256']==entry['json_sha256'] and e['npz_sha256']==entry['npz_sha256'],
                    'Indexed label SHA differs from approved source')
            meta=load(expected_j);provenance=meta['adapter']
            require(provenance['purpose']=='TRAIN_CANDIDATE','Label from wrong purpose')
            require(sha(contained(producer_root,provenance['source_json']))==approval['source_json_sha256'],
                    'Raw producer JSON hash mismatch')
            require(sha(contained(producer_root,provenance['source_npz']))==approval['source_npz_sha256'],
                    'Raw producer NPZ hash mismatch')
            result.append(check_label(classical,entry,a,convention))
        except Exception as e:
            errors.append(pid+': '+str(e))
    return result,errors,h
