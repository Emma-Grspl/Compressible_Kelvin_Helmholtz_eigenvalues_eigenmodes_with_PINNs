#!/usr/bin/env python3
"""Stage controlled 12-chart N76 spectral+modal ablation from SHA-verified frozen baseline.

Writes ONLY inside --out (a not-yet-existing payload directory). Never writes
inside the frozen baseline, the live repository, or any existing experiment.
"""
from __future__ import annotations
import argparse,csv,hashlib,io,json,os,shutil,sys,tempfile
from collections import Counter
from pathlib import Path
from patch_trainer_v1 import patch,sha,FROZEN_TRAINER_SHA

CHARTS=('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32')
SIZES=(10,15,15,12,17,14,12,14,9,13,14,7)
FILES=('modal_n76_supervision_v1.py','patch_trainer_v1.py')

def readj(p):return json.loads(Path(p).read_text())
def key(m,a):return round(float(m),9),round(float(a),9)
def rows(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def require(cond,msg):
    if not cond: raise RuntimeError(msg)

def verified_source(base,rel,manifest):
    p=base/rel
    require(rel in manifest, 'Source outside frozen manifest: '+rel)
    require(p.is_file() and sha(p)==manifest[rel]['sha256'],'Frozen source SHA mismatch: '+rel)
    return p

def create(args):
    base=args.baseline.resolve(); out=args.out.resolve(); tools=Path(__file__).resolve().parent
    require((base/'FROZEN_OK.json').is_file() and readj(base/'FROZEN_OK.json')['complete'],'Baseline not verified frozen')
    require(out!=base and base not in out.parents, 'Refusing to prepare within frozen baseline')
    require(not out.exists(),'Payload exists; refusing overwrite: '+str(out))
    require(out.parent.is_dir(),'Missing destination parent')
    frozen_manifest=readj(base/'FILE_MANIFEST.json')
    def source(rel):return verified_source(base,rel,frozen_manifest)
    frozen_trainer=source('repository_code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py')
    require(sha(frozen_trainer)==FROZEN_TRAINER_SHA,'Historical trainer SHA mismatch')
    baseline_data=base/'campaign/atlas_n76_fullc_refresh_v2/payload'
    index=rows(source('campaign/atlas_n76_fullc_refresh_v2/payload/MODAL_REFERENCE_INDEX_76.csv'))
    require(len(index)==76 and len({key(r['Mach'],r['alpha']) for r in index})==76,'Wrong nominal modal master')
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'_stage_',dir=out.parent))
    allkeys=set(); totals=0
    try:
        # A *real* independent copy of model + physics + trainer dependencies.
        shutil.copytree(base/'repository_code/src',tmp/'code/src')
        shutil.copytree(base/'repository_code/scripts/pinn_supersonic',tmp/'code/scripts/pinn_supersonic')
        # The frozen archive was deliberately chmod -w; make the NEW copy writable.
        for d in sorted((tmp/'code').rglob('*')):
            if d.is_dir(): d.chmod(d.stat().st_mode | 0o700)
        derived=tmp/'code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'
        derived.chmod(derived.stat().st_mode | 0o600)
        derived.write_text(patch(frozen_trainer))
        import difflib
        (tmp/'TRAINER_MODAL_ONLY_DIFF.patch').write_text(''.join(difflib.unified_diff(
            frozen_trainer.read_text().splitlines(keepends=True),
            derived.read_text().splitlines(keepends=True),
            fromfile='baseline_frozen_trainer.py',tofile='baseline_plus_modale_trainer.py')))
        require(sha(derived)=='a7dbc4147e42ab6fc3f4ae9c48117cee8a57317b7e728ae00f2c943d8343bb62',
                'Unexpected derived trainer bytes')
        shutil.copy2(tools/'modal_n76_supervision_v1.py',tmp/'code/scripts/pinn_supersonic/modal_n76_supervision_v1.py')
        # In case the frozen package has no explicit __init__, PEP420 namespace works.
        for folder in ('configs','datasets','assets/modes','assets/results'):
            (tmp/folder).mkdir(parents=True,exist_ok=False)
        modal_index=[];lookup={}
        for row in index:
            i=int(row['anchor_id']); k=key(row['Mach'],row['alpha'])
            rel_mode=f'campaign/atlas_n76_anchors_rebuild_v2/results/task_{i:03d}/modal_arrays.npz'
            rel_result=f'campaign/atlas_n76_anchors_rebuild_v2/results/task_{i:03d}/RESULT.json'
            mode=source(rel_mode);result=source(rel_result)
            require(sha(mode)==row['mode_npz_sha256'],'Classical nominal mode SHA mismatch')
            require(sha(result)==row['source_result_sha256'],'Classical result SHA mismatch')
            newmode=tmp/'assets/modes'/f'anchor_{i:03d}.npz'
            newresult=tmp/'assets/results'/f'anchor_{i:03d}.json'
            shutil.copy2(mode,newmode); shutil.copy2(result,newresult)
            r=dict(row)
            # Stage temporary paths will be converted to final absolute paths below.
            r['mode_npz']=str(out/'assets/modes'/newmode.name)
            r['source_result']=str(out/'assets/results'/newresult.name)
            modal_index.append(r);lookup[k]=(i,r)
        with (tmp/'assets/MODAL_REFERENCE_INDEX_76.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(modal_index[0]));w.writeheader();w.writerows(modal_index)
        charts={}
        for chart,n in zip(CHARTS,SIZES):
            config_rel=f'campaign/atlas_n76_fullc_refresh_v2/payload/configs/{chart}.json'
            dataset_rel=f'campaign/atlas_n76_fullc_refresh_v2/payload/datasets/{chart}_anchors.csv'
            orig=readj(source(config_rel)); datafile=source(dataset_rel)
            original_rows=rows(datafile)
            require(len(original_rows)==n and orig['use_modal_supervision'] is False
                    and int(orig['n_modal_anchors'])==0,'Baseline chart mismatch: '+chart)
            require(all(r['mach_split']=='train' and r['usable_as_training_anchor'].lower() in ('true','1','yes','y') for r in original_rows),'Non-training modal anchor: '+chart)
            for r in original_rows:
                k=key(r['Mach'],r['alpha'])
                require(k in lookup,'Missing nominal mode chart '+chart+':'+str(k))
                spec=readj(tmp/'assets/results'/f'anchor_{lookup[k][0]:03d}.json')['selected_spectral']
                require(abs(float(r['cr'])-float(spec['cr']))<1e-9 and abs(float(r['ci'])-float(spec['ci']))<1e-9,'Changed spectral reference '+chart+':'+str(k))
                allkeys.add(k)
            totals+=n
            shutil.copy2(datafile,tmp/'datasets'/f'{chart}_anchors.csv')
            config=dict(orig)
            config['dataset_file']=str(out/'datasets'/f'{chart}_anchors.csv')
            config['output_dir']=str(out/'runs'/chart)
            config['use_modal_supervision']=True
            config['n_modal_anchors']=n
            config['modal_reference_index']=str(out/'assets/MODAL_REFERENCE_INDEX_76.csv')
            require(config['loss_weights']['modal_kappa']==1.0 and config['loss_weights']['modal_q']==1.0
                    and config['loss_weights']['modal_log_amp']==1.0,'Historical modal weights not all 1.0')
            (tmp/'configs'/f'{chart}.json').write_text(json.dumps(config,indent=2,sort_keys=True)+'\n')
            changes=[k for k in set(config)|set(orig) if config.get(k)!=orig.get(k)]
            require(set(changes)=={'dataset_file','output_dir','use_modal_supervision','n_modal_anchors','modal_reference_index'},'Unexpected config changes: '+chart+':'+repr(changes))
            charts[chart]={'count':n,'baseline_config_sha256':sha(source(config_rel)),
                           'baseline_dataset_sha256':sha(source(dataset_rel)),
                           'new_config_sha256':sha(tmp/'configs'/f'{chart}.json'),
                           'dataset_sha256':sha(tmp/'datasets'/f'{chart}_anchors.csv'),
                           'changed_config_fields':sorted(changes)}
        require(totals==152 and len(allkeys)==76,'N76 chart uses/unique mismatch')
        # Freeze prepared inputs and names/contents, make no changes to original.
        state={'version':'KH_SUP_BASELINE_PLUS_MODALE_V1',
               'baseline_path':str(base),'baseline_freeze_sha256':sha(base/'FROZEN_OK.json'),
               'baseline_trainer_sha256':FROZEN_TRAINER_SHA,
               'derived_trainer_sha256':sha(derived),
               'modal_helper_sha256':sha(tmp/'code/scripts/pinn_supersonic/modal_n76_supervision_v1.py'),
               'modal_index_sha256':sha(tmp/'assets/MODAL_REFERENCE_INDEX_76.csv'),
               'reference_mode_uses':152,'unique_modal_anchors':76,
               'modal_components':['kappa','q','log_amp'],
               'modal_loss_weights':{'modal_kappa':1.0,'modal_q':1.0,'modal_log_amp':1.0},
               'modal_points_per_anchor':128,'modal_core_y_abs_max':40.0,
               'training_stages':[2000,4000,4000],
               'new_scientific_operation':'Only direct modal reference supervision during stage2 and stage3',
               'sampling_invariance':'No additional RNG draws; stage2 uses nearest training Mach, stage3 reuses original spectral anchor Mach',
               'no_baseline_written':True,'charts':charts}
        (tmp/'MANIFEST.json').write_text(json.dumps(state,indent=2,sort_keys=True)+'\n')
        os.rename(tmp,out)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True)
        raise
    print('[PREPARED] 12 charts / 152 modal uses / 76 unique nominal spectral+modal references')
    print('[INVARIANT] unchanged model/physics/spectral targets/seeds/LRs/sampling/steps; added modal direct losses only')
    print('[OUTPUT]',out)

def verify(args,chart=None):
    base=args.baseline.resolve();out=args.out.resolve()
    mani=readj(out/'MANIFEST.json')
    require(mani['baseline_path']==str(base),'Staged baseline path differs')
    require(sha(base/'FROZEN_OK.json')==mani['baseline_freeze_sha256'],'Frozen baseline marker changed')
    old=base/'repository_code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'
    new=out/'code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'
    require(sha(old)==FROZEN_TRAINER_SHA and sha(new)==mani['derived_trainer_sha256'],'Trainer code altered')
    require(sha(out/'assets/MODAL_REFERENCE_INDEX_76.csv')==mani['modal_index_sha256'],'Modal index changed')
    index=rows(out/'assets/MODAL_REFERENCE_INDEX_76.csv')
    require(len(index)==76,'Modal index incomplete')
    for r in index:
        require(sha(r['mode_npz'])==r['mode_npz_sha256'],'Modal NPZ modified: '+r['anchor_id'])
        require(sha(r['source_result'])==r['source_result_sha256'],'Classical result modified: '+r['anchor_id'])
    charts=(chart,) if chart else CHARTS
    for ch in charts:
        entry=mani['charts'][ch]
        cfg=readj(out/'configs'/f'{ch}.json')
        frozen=readj(base/'campaign/atlas_n76_fullc_refresh_v2/payload/configs'/f'{ch}.json')
        require(sha(out/'configs'/f'{ch}.json')==entry['new_config_sha256'],'Chart config changed: '+ch)
        require(sha(out/'datasets'/f'{ch}_anchors.csv')==entry['dataset_sha256'],'Chart anchors changed: '+ch)
        differences={x for x in set(cfg)|set(frozen) if cfg.get(x)!=frozen.get(x)}
        require(differences==set(entry['changed_config_fields']),'Unexpected config differences: '+ch)
        for f in ('seed','model','loss_weights','alpha_min','alpha_max','mach_min','mach_max','n_spectral_anchors','split_policy','coordinate_policy'):
            require(cfg.get(f)==frozen.get(f),'Scientific config changed: '+ch+':'+f)
        require(cfg['use_modal_supervision'] is True and cfg['n_modal_anchors']==entry['count'],'Modal supervision inactive: '+ch)
        if (out/'runs'/ch).exists():
            raise RuntimeError('Output already exists (no overwrite / no restart): '+ch)
    print('[PREFLIGHT OK]',chart or '12 charts','baseline immutable, modal data intact, only modal changes')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true')
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--verify-chart',choices=CHARTS)
    args=p.parse_args()
    if args.prepare: create(args)
    else: verify(args,args.verify_chart)

if __name__=='__main__':main()
