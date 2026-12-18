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

def inspect_labels(root,anchors):
    g=load(BASE/'configs/global/training.json');release=load(BASE/'configs/global/release.json');errors=[];result=[]
    snapshot=release.get('adapted_train_snapshot')
    if not snapshot or not all(c.isalnum() or c in '-_' for c in snapshot):return [],['No reviewed adapted training snapshot selected'],None
    classical=contained(BASE,g['adapted_label_root']+'/'+snapshot);mp=classical/g['acceptance_manifest'];producer_root=contained(root,g['classical'])
    if not mp.is_file():return [],['Missing reviewed acceptance manifest: '+str(mp)],None
    try:
        manifest=load(mp);h=sha(mp)
        require(manifest.get('status')=='EXPLICITLY_REVIEWED_ACCEPTANCE' and manifest.get('purpose')=='TRAIN_CANDIDATE','Provisional or wrong-scope references are not training data')
        require(release['accepted_labels_manifest_sha256']==h,'Acceptance manifest SHA not pinned by reviewed release')
        require(manifest['coordinate_sha256']==g['coordinate_sha256'],'Accepted labels refer to different coordinates')
        convention=load(BASE/'configs/global/label_contract.json')['mode_convention'];require(manifest['mode_convention']==convention,'Unreviewed convention mapping')
        require(bool(manifest['accepted_by']) and bool(manifest['scientific_evidence']),'Missing scientific acceptance evidence')
        entries=manifest['labels'];require(len(entries)==720 and len({e['anchor_id'] for e in entries})==720,'Need 720 unique accepted IDs')
        by={e['anchor_id']:e for e in entries};require(set(by)=={a['anchor_id'] for a in anchors},'Acceptance IDs differ from frozen TRAIN')
    except Exception as e:return [],[str(e)],None
    for a in anchors:
        try:
            entry=by[a['anchor_id']];require('scientific_approval' in entry,'Explicit review decision missing')
            meta=load(contained(classical,entry['json']));provenance=meta['adapter']
            require(provenance['purpose']=='TRAIN_CANDIDATE','Invalid label origin purpose')
            require(sha(contained(producer_root,provenance['source_json']))==entry['source_json_sha256'],'Producer JSON changed after review')
            require(sha(contained(producer_root,provenance['source_npz']))==entry['source_npz_sha256'],'Producer NPZ changed after review')
            result.append(check_label(classical,entry,a,convention))
        except Exception as e:errors.append(a['anchor_id']+': '+str(e))
    return result,errors,h
