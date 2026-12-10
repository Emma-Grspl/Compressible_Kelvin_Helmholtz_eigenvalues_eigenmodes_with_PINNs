#!/usr/bin/env python3
"""Fail closed until frozen coordinates, 720 accepted labels, source lock and release are verified."""
from common import *
from labels import inspect_labels
import argparse,importlib.metadata,platform

def check():
    errors=[];report={'status':'BLOCKED','training_started':False};labels=[];root=None
    try:report['package_lock_sha256']=verify_source_lock()
    except Exception as e:errors.append(str(e))
    release=load(BASE/'configs/global/release.json')
    if release['status']!='ABLATION_READY':errors.append('Independent review/release not completed')
    for key in ['snapshot_defaults_policy_accepted','n3_standard_budgets_resolved','label_schema_and_conventions_accepted','slurm_account_partition_verified_on_target']:
        if release[key] is not True:errors.append('Release gate: '+key)
    if not release.get('review_evidence'):errors.append('Release evidence absent')
    errors.extend(config_blockers())
    try:
        root=train_root();g=load(BASE/'configs/global/training.json');anchors,mapping,assign=geometry(root/g['coordinates']);report.update(global_train=g['global_anchor_count'],charts=50,local_occurrences=len(assign),min_anchors=min(map(len,mapping.values())),max_anchors=max(map(len,mapping.values())))
        classical=contained(root,g['classical']);report['raw_label_files_observed']={'json':len(list(classical.glob('*.json'))),'npz':len(list(classical.glob('*.npz'))),'meaning':'File counts only, not accepted labels'}
        labels,le,mh=inspect_labels(root,anchors);errors.extend(le);report['accepted_labels']=len(labels);report['accepted_manifest_sha256']=mh
    except Exception as e:errors.append(str(e))
    try:
        freeze=Path(os.path.expandvars(load(BASE/'configs/global/training.json')['freeze_status']));require(freeze.is_file(),'Coordinate FREEZE_STATUS unavailable');require(sha(freeze)==release['freeze_status_sha256'],'Coordinate freeze evidence not pinned/reviewed');report['freeze_status_sha256']=sha(freeze)
    except Exception as e:errors.append(str(e))
    actual={"python":platform.python_version()}
    for dep in ['torch','numpy','pandas']:
        try:actual[dep]=importlib.metadata.version(dep)
        except importlib.metadata.PackageNotFoundError:errors.append('Missing runtime: '+dep)
    if not release.get('runtime_versions') or release['runtime_versions']!=actual:errors.append('Runtime versions not reviewed/pinned or different')
    report.update(runtime_versions=actual,errors=errors,status='READY' if not errors and len(labels)==load(BASE/'configs/global/training.json')['global_anchor_count'] else 'BLOCKED')
    return report,labels

def ready():
    report,labels=check();require(report['status']=='READY',json.dumps(report,ensure_ascii=False));return report,labels

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--geometry-only',action='store_true');ap.add_argument('--out',type=Path);a=ap.parse_args()
    if a.geometry_only:
        anchors,mapping,assignment=geometry();report={'status':'PASS_GEOMETRY_ONLY','unique_train':len(anchors),'charts':len(mapping),'local_occurrences':len(assignment),'min':min(map(len,mapping.values())),'max':max(map(len,mapping.values())),'labels_checked':False,'test_points_loaded':False}
    else:report,_=check();assignment=None
    if a.out:
        out=new_dir(a.out);dump_new(out/'REPORT.json',report)
        if assignment:write_rows_new(out/'per_expert_training_anchor_ids.tsv',assignment)
    print(json.dumps(report,ensure_ascii=False,indent=2));return 0 if report['status'] in ['READY','PASS_GEOMETRY_ONLY'] else 2
if __name__=='__main__':raise SystemExit(main())
