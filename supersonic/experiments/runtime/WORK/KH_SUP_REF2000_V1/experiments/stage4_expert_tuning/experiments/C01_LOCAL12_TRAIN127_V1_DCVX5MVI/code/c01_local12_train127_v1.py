#!/usr/bin/env python3
"""Versioned C01 LOW/HIGH experts from certified 127-entry modal index.

Preparation uses ONLY TRAIN anchors and TEST (Mach,alpha) to enforce disjointness.
Original frozen code, checkpoints, REF2000 reference values are never modified.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, shutil, sys
from pathlib import Path

EXPECTED_SHA = {
    'configs/S4_A1_C01.json': 'd44e4c4a69571add94f9614af505a17b2b74f9dc2cf3509d6619fdc43cf55cd3',
    'datasets/S4_A1_C01_anchors.csv': '7a47928234456195b22b5a187d8034cbc789a4f1901a10c553ab14caad00cc95',
    'assets/MODAL_REFERENCE_INDEX_99.csv': '82056bd36b4512caf28da249c992db971927497dcec19e278c93bba8e5530b15',
    'code/scripts/pinn_supersonic/modal_n76_supervision_v1.py': '418fd8119499b69247c7a10e2100a6cc339da7a27da488d0ccf538dba6e9549b',
    'code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py': 'a7dbc4147e42ab6fc3f4ae9c48117cee8a57317b7e728ae00f2c943d8343bb62',
}
WINDOWS = {
    'LOW': {'mach_min': 1.0, 'mach_max': 1.0875, 'alpha_min': 0.1, 'alpha_max': 0.22},
    'HIGH': {'mach_min': 1.0375, 'mach_max': 1.1625, 'alpha_min': 0.1, 'alpha_max': 0.22},
}
V2_SUCCESS='ALL12_QUALIFIED_REQUIRE_VERSIONED_MODAL_LOADER'
TRAIN_STEPS={'prefit': 2000, 'modal': 4000, 'joint': 4000}

def need(ok, why):
    if not ok: raise RuntimeError('STOP: '+str(why))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def key(m,a):return (round(float(m),9),round(float(a),9))

def keys(frame):return [key(m,a) for m,a in frame[['Mach','alpha']].itertuples(index=False,name=None)]

def read_json(p):return json.loads(Path(p).read_text())

def prepare(a):
    import pandas as pd
    import numpy as np
    base=a.base.resolve();v1=a.v1.resolve();v2=a.v2.resolve()
    geo=a.geometry.resolve(); master=a.modal115.resolve();test=a.test.resolve();out=a.out.resolve()
    need(out.parent==base.parents[1],'new output must be Stage4 experiments sibling of payload')
    need(not out.exists(),'output already exists; refusing overwrite')
    need(v2!=v1 and v2!=base,'V2 certification path is invalid')
    for name, expected in EXPECTED_SHA.items():
        file=base/name
        need(file.is_file() and sha(file)==expected,'missing/drifted frozen source '+str(file))
    need((base/'runs/S4_A1_C01/best_joint_checkpoint.pt').is_file(),'historical C01 checkpoint missing')
    need(all(p.is_file() for p in [v1/'03_CLASSICAL12_SUMMARY.json',v2/'03_CLASSICAL12_SUMMARY_V2.json',
                                  v2/'04_MODAL_REFERENCE_INDEX_127_VERIFIED_V2.csv',
                                  geo/'00_GEOMETRY_MANIFEST.json',master,test]),'missing campaign inputs')
    s1=read_json(v1/'03_CLASSICAL12_SUMMARY.json');s2=read_json(v2/'03_CLASSICAL12_SUMMARY_V2.json')
    need(s1.get('n_qualified')==10 and s1.get('n_expected')==12,'V1 was not 10/12')
    need(s2.get('status')==V2_SUCCESS and s2.get('n_qualified')==12 and s2.get('n_unresolved')==0 and s2.get('modal127_ready') is True,
         'V2 12/12 certification missing')
    need(Path(s2['modal127_path']).resolve()==(v2/'04_MODAL_REFERENCE_INDEX_127_VERIFIED_V2.csv').resolve(),
         'V2 certified index path drift')
    need(s2['modal115_source_sha256']==sha(master),'modal115 master was changed')
    geom=read_json(geo/'00_GEOMETRY_MANIFEST.json')
    need(geom.get('train_test_coordinate_intersection')==0 and geom.get('target_anchor_count')==12,
         'geometry not independently cleared for 12 non-TEST anchors')
    need(geom.get('proposed_overlapping_domains')==WINDOWS,'specialist geometry does not match certified plan')
    old=pd.read_csv(base/'datasets/S4_A1_C01_anchors.csv')
    source99=pd.read_csv(base/'assets/MODAL_REFERENCE_INDEX_99.csv')
    m115=pd.read_csv(master)
    m127=pd.read_csv(v2/'04_MODAL_REFERENCE_INDEX_127_VERIFIED_V2.csv')
    t=pd.read_csv(test,usecols=['Mach','alpha'])
    need((len(old),len(source99),len(m115),len(m127),len(t))==(20,99,115,127,2000),
         'wrong original/modal/reference counts')
    need(m127.anchor_id.astype(int).tolist()==list(range(127)),'modal IDs not 0..126')
    need(len(set(keys(m127)))==127 and len(set(keys(t)))==2000,'duplicate anchor or TEST coordinates')
    need(not (set(keys(m127))&set(keys(t))),'TRAIN/TEST2000 coordinate collision')
    # The first 115 rows are fixed in value and file identity, not just count.
    for col in ['anchor_id','Mach','alpha','cr','ci']:
        need(np.allclose(m115[col].to_numpy(float),m127[col].iloc[:115].to_numpy(float),atol=1e-12,rtol=0),
             'original 115 index changed: '+col)
    for col in ['mode_npz','mode_npz_sha256','source_result','source_result_sha256','modal_status']:
        need(m115[col].fillna('').astype(str).tolist()==m127[col].iloc[:115].fillna('').astype(str).tolist(),
             'original 115 reference pointers changed: '+col)
    # The frozen N99 prefix must remain exactly the historical reference bank.
    for col in ['anchor_id','Mach','alpha','cr','ci']:
        need(np.allclose(source99[col].to_numpy(float),m127[col].iloc[:99].to_numpy(float),atol=1e-12,rtol=0),
             'original 99 bank changed: '+col)
    for col in ['mode_npz','mode_npz_sha256','source_result','source_result_sha256','modal_status']:
        need(source99[col].fillna('').astype(str).tolist()==m127[col].iloc[:99].fillna('').astype(str).tolist(),
             'original 99 bank path/hash changed: '+col)
    need(set(keys(old)).issubset(set(keys(m127.iloc[:99]))),'C01 historical20 not in modal99')
    geom_targets=pd.read_csv(geo/'01_C01_NEW12_TO_COMPUTE.csv')
    need(len(geom_targets)==12,'new12 geometry incomplete')
    for idx,r in geom_targets.reset_index(drop=True).iterrows():
        mr=m127.iloc[115+idx]
        need(key(r.Mach,r.alpha)==key(mr.Mach,mr.alpha),f'V2 ID{idx} coordinate differs from geometry')
        need(r.region==('LOW' if idx<6 else 'HIGH'),f'V2 ID{idx} wrong group')
        need(s2['targets'][idx]['qualified'] is True and int(s2['targets'][idx]['index'])==idx,
             f'V2 new ID{idx} not certified')
    # Strict file/hash validation before launching any GPU job.
    for r in m127.itertuples(index=False):
        for fcol,hcol in [('mode_npz','mode_npz_sha256'),('source_result','source_result_sha256')]:
            f=Path(str(getattr(r,fcol)))
            expected=str(getattr(r,hcol))
            need(f.is_file() and len(expected)==64 and sha(f)==expected,
                 f'anchor {r.anchor_id}: missing or modified {fcol}: {f}')
    cfg=read_json(base/'configs/S4_A1_C01.json')
    original={key(r.Mach,r.alpha):(float(r.cr),float(r.ci)) for r in old.itertuples(index=False)}
    need(len(original)==20,'duplicate historical20')
    # Restrict local specialists to the previously certified C01 20+8 and six NEW LOCAL12 anchors.
    reusable=m127.iloc[:107].copy()
    reusable=reusable[[key(r.Mach,r.alpha) in original or 99<=int(r.anchor_id)<=106 for r in reusable.itertuples(index=False)]]
    need(len(reusable)==28,'C01 historical20 + previous8 not 28')
    arms={}
    testkeys=set(keys(t))
    for region,w in WINDOWS.items():
        def inregion(r):
            return (w['mach_min']-1e-12<=float(r.Mach)<=w['mach_max']+1e-12 and
                    w['alpha_min']-1e-12<=float(r.alpha)<=w['alpha_max']+1e-12)
        keep=[r for r in reusable.itertuples(index=False) if inregion(r)]
        new=[r for r in m127.iloc[115:127].itertuples(index=False)
             if (115<=int(r.anchor_id)<=120 if region=='LOW' else 121<=int(r.anchor_id)<=126)]
        need(len(new)==6 and all(inregion(r) for r in new),'local six qualified anchors not in window '+region)
        selected=keep+new
        need(len(selected)>=8,'too few certified local anchors '+region)
        need(len({key(r.Mach,r.alpha) for r in selected})==len(selected),'duplicate selected anchor '+region)
        need(len({float(r.Mach) for r in selected})>=2,'insufficient independent Mach values '+region)
        need(not ({key(r.Mach,r.alpha) for r in selected}&testkeys),'selected train/test overlap '+region)
        rows=[]
        for r in sorted(selected,key=lambda z:(float(z.Mach),float(z.alpha))):
            k=key(r.Mach,r.alpha)
            cr,ci=original[k] if k in original else (float(r.cr),float(r.ci))
            origin='HISTORICAL_N99' if k in original else ('PRIOR_C01_NEW8' if int(r.anchor_id)<115 else 'C01_LOCAL12_CERTIFIED_V2')
            rows.append(dict(Mach=float(r.Mach),alpha=float(r.alpha),cr=cr,ci=ci,
                omega_i=float(r.alpha)*ci,mach_split='train',is_spectral_anchor=True,
                usable_as_training_anchor=True,anchor_rank=0,anchor_origin=origin,
                qualified_modal_id=int(r.anchor_id)))
        df=pd.DataFrame(rows)
        df['anchor_rank']=df.groupby('Mach').cumcount()+1
        arms[region]=(df,w)
    # Only after all static checks write to a fresh versioned directory.
    for suffix in ('inputs','code','runs','logs','jobs','reports'):
        (out/suffix).mkdir(parents=True,exist_ok=False)
    loader=(base/'code/scripts/pinn_supersonic/modal_n76_supervision_v1.py').read_text()
    replace={
        "if len(index_rows)!=99: raise RuntimeError('Expected exactly 99 nominal modal references')":
            "if len(index_rows)!=127: raise RuntimeError('Expected exactly 127 certified nominal modal references')",
        "if len(index)!=99: raise RuntimeError('Duplicate N99 modal coordinate')":
            "if len(index)!=127: raise RuntimeError('Duplicate N127 modal coordinate')",
    }
    for src,dst in replace.items():
        need(loader.count(src)==1,'unexpected frozen modal loader code '+src)
        loader=loader.replace(src,dst)
    loader_path=out/'code/c01_modal_supervision_127_local_v1.py'
    loader_path.write_text(loader)
    source=(base/'code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py').read_text()
    oldimp='from scripts.pinn_supersonic.modal_n76_supervision_v1 import ('
    need(source.count(oldimp)==1,'unexpected frozen trainer import')
    newimp='from c01_modal_supervision_127_local_v1 import ('
    trainer=out/'code/c01_train_local127_v1.py'
    trainer.write_text(source.replace(oldimp,newimp))
    indexfile=out/'inputs/MODAL_REFERENCE_INDEX_127.csv'
    shutil.copy2(v2/'04_MODAL_REFERENCE_INDEX_127_VERIFIED_V2.csv',indexfile)
    summaries={}
    for region,(df,w) in arms.items():
        dataset=out/f'inputs/{region}_TRAIN.csv'
        df.to_csv(dataset,index=False,float_format='%.15g')
        c=copy.deepcopy(cfg)
        c['experiment']='C01_LOCAL12_TRAIN127_V1_'+region
        c.update({k:float(v) for k,v in w.items()})
        c['dataset_file']=str(dataset)
        c['modal_reference_index']=str(indexfile)
        c['output_dir']=str(out/'runs'/region)
        c['n_modal_anchors']=len(df)
        c['n_spectral_anchors']=len(df)
        c['split_policy']={'train':sorted(df.Mach.unique().tolist()),'validation':[],'test':[],
                           'validation_kind':'NONE__TRAIN_ANCHORS_ONLY'}
        conf=out/f'inputs/{region}.json'
        conf.write_text(json.dumps(c,indent=2)+'\n')
        summaries[region]={
          'n_anchors':len(df),'historical':int((df.anchor_origin=='HISTORICAL_N99').sum()),
          'prior8':int((df.anchor_origin=='PRIOR_C01_NEW8').sum()),
          'new_local12':int((df.anchor_origin=='C01_LOCAL12_CERTIFIED_V2').sum()),
          'mach_values':sorted(df.Mach.unique().tolist()),
          'data_sha256':sha(dataset),'config_sha256':sha(conf), 'domain':w,
        }
        need(summaries[region]['new_local12']==6,'wrong local12 count')
    manifest={
        'version':'C01_LOCAL12_TRAIN127_V1','status':'PREPARED_FOR_CPU_PILOT_NO_GPU_SUBMITTED',
        'phase':'LOCAL_SPECTRAL_AND_MODAL_TRAIN_FIT__NO_REF2000_TEST_VALUES',
        'base':str(base),'certification_v1':str(v1),'certification_v2':str(v2),
        'geometry':str(geo),'modal115_source':str(master),'test_coords_file':str(test),
        'test_coords_sha256':sha(test), 'test_coords_only_accessed':True,
        'test_values_read':False,'train_test_overlap':0,'frozen_files_modified':False,
        'source_sha256':EXPECTED_SHA,'modal127_sha256':sha(indexfile),
        'copied_code_sha256':{'trainer':sha(trainer),'loader':sha(loader_path)},
        'frozen_c01_checkpoint_sha256':sha(base/'runs/S4_A1_C01/best_joint_checkpoint.pt'),
        'arms':summaries,'training':{'seed':int(cfg['seed']),**TRAIN_STEPS,
             'spectral_lr':2e-4,'modal_lr':1e-4,'joint_spectral_lr':5e-5,
             'joint_modal_lr':5e-5,'n_interior':1024,'n_boundary':96},
        'notice':'Geometry informed by REF2000 failures. Joint REF2000 check is diagnostic, not independent test. Train from scratch; no originals modified.'
    }
    (out/'00_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('PREPARED_LOCAL127=PASS; all 127 modal reference files/hash verified; REF2000 TRAIN collision=0; NO TEST VALUES READ',flush=True)
    for k,v in summaries.items():print('ARM',k,'N',v['n_anchors'],'OLD',v['historical'],'PRIOR8',v['prior8'],'NEW',v['new_local12'],'MACH',v['mach_values'],flush=True)
    print('OUT='+str(out))

def smoke(out):
    import torch
    man=read_json(out/'00_MANIFEST.json')
    need(man['status']=='PREPARED_FOR_CPU_PILOT_NO_GPU_SUBMITTED','invalid manifest')
    base=Path(man['base'])
    need(sha(out/'code/c01_train_local127_v1.py')==man['copied_code_sha256']['trainer'],'trainer changed after preparation')
    need(sha(out/'code/c01_modal_supervision_127_local_v1.py')==man['copied_code_sha256']['loader'],'loader changed after preparation')
    need(sha(out/'inputs/MODAL_REFERENCE_INDEX_127.csv')==man['modal127_sha256'],'index changed after preparation')
    sys.path.insert(0,str(out/'code'))
    sys.path.insert(1,str(base/'code'))
    import c01_train_local127_v1 as trainer
    from c01_modal_supervision_127_local_v1 import load_all_modal_targets
    for arm in ('LOW','HIGH'):
        cfg=read_json(out/f'inputs/{arm}.json')
        need(sha(out/f'inputs/{arm}.json')==man['arms'][arm]['config_sha256'],'config changed '+arm)
        need(sha(out/f'inputs/{arm}_TRAIN.csv')==man['arms'][arm]['data_sha256'],'dataset changed '+arm)
        frame=trainer.load_dataset(cfg)
        need(len(frame)==man['arms'][arm]['n_anchors'],'incorrect train rows '+arm)
        need(len(frame.Mach.unique())>=2,'too few train Mach values '+arm)
        model=trainer.build_model(cfg).cpu().eval()
        with torch.no_grad():target=load_all_modal_targets(cfg,frame,model,torch.device('cpu'))
        total=sum(int(x['alpha'].numel()) for x in target.values())
        need(total==128*len(frame),'modal supervision size mismatch '+arm)
        need(len(target)==frame.Mach.nunique(),'modal Mach groups mismatch '+arm)
        print(f'SMOKE_LOCAL127_{arm}=PASS train_anchors={len(frame)} modal_samples={total} mach_groups={len(target)}',flush=True)
    print('C01_LOCAL12_TRAIN127_PILOT_PASS; no GPU submission or TEST values')

def report(out):
    import numpy as np
    import pandas as pd
    import torch
    man=read_json(out/'00_MANIFEST.json');base=Path(man['base'])
    sys.path.insert(0,str(out/'code'));sys.path.insert(1,str(base/'code'))
    import c01_train_local127_v1 as trainer
    from c01_modal_supervision_127_local_v1 import load_all_modal_targets,compute_modal_supervision
    rec={}; allrows=[]
    for arm in ('LOW','HIGH'):
        cfg=read_json(out/f'inputs/{arm}.json')
        frame=trainer.load_dataset(cfg)
        cp=out/f'runs/{arm}/final_checkpoint.pt'
        need(cp.is_file(),f'training final checkpoint missing: {cp}')
        checkpoint=torch.load(cp,map_location='cpu',weights_only=False)
        need('model_state_dict' in checkpoint,'bad checkpoint '+arm)
        model=trainer.build_model(cfg).cpu().eval()
        model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        with torch.no_grad():
            a=torch.as_tensor(frame.alpha.to_numpy(float),dtype=next(model.parameters()).dtype).reshape(-1,1)
            m=torch.as_tensor(frame.Mach.to_numpy(float),dtype=a.dtype).reshape(-1,1)
            cr,ci=model.get_spectrum(a,m)
            target=load_all_modal_targets(cfg,frame,model,torch.device('cpu'))
            modal_losses={str(k):float(compute_modal_supervision(model,v,cfg['loss_weights'])[0]) for k,v in target.items()}
        f=frame.copy()
        f['cr_pred']=cr.detach().cpu().numpy().ravel();f['ci_pred']=ci.detach().cpu().numpy().ravel()
        f['cr_abs_pct']=100*np.abs((f.cr_pred-f.cr)/0.5303116409469731)
        f['ci_abs_pct']=100*np.abs((f.ci_pred-f.ci)/0.1832481158506915)
        f['arm']=arm
        allrows.append(f)
        rec[arm]={'n':len(f),'mean_cr_train_pct':float(f.cr_abs_pct.mean()),'mean_ci_train_pct':float(f.ci_abs_pct.mean()),
                  'max_cr_train_pct':float(f.cr_abs_pct.max()),'max_ci_train_pct':float(f.ci_abs_pct.max()),
                  'max_worst_spectral_train_pct':float(f[['cr_abs_pct','ci_abs_pct']].max(axis=1).max()),
                  'modal_training_loss_by_mach_NOT_TEST_ERROR':modal_losses,
                  'checkpoint':str(cp),'checkpoint_sha256':sha(cp),
                  'warning':'TRAIN-anchor metrics only. No REF2000, no modal relative-L2 PASS, no joint 99% claim.'}
    pd.concat(allrows,ignore_index=True).to_csv(out/'reports/01_TRAIN_ANCHOR_PREDICTIONS.csv',index=False)
    summary={'status':'TRAINING_COMPLETE_NEEDS_REF2000_JOINT_EVALUATION','arms':rec,'frozen_modified':False,
        'test_values_read':False,'joint_ref2000_coverage_assessed':False}
    (out/'reports/02_TRAIN_REPORT.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    print('TRAIN_FIT_REPORT_PASS__NOT_JOINT_TEST_VALIDATION',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=['prepare','smoke','report'])
    p.add_argument('--out',type=Path,required=True)
    for name in ('base','v1','v2','geometry','modal115','test'):
        p.add_argument('--'+name,type=Path)
    a=p.parse_args();a.out=a.out.expanduser().resolve()
    if a.stage=='prepare':
        for name in ('base','v1','v2','geometry','modal115','test'):
            need(getattr(a,name) is not None,'missing --'+name)
        prepare(a)
    elif a.stage=='smoke':smoke(a.out)
    else:report(a.out)

if __name__=='__main__':main()
