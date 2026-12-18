#!/usr/bin/env python3
"""Final evaluator of sealed TEST coordinates/references, separate from training. Run only after atlas freezing.
This program never trains, tunes, ranks alternative checkpoints or updates atlas weights.
"""
from common import *
from evaluation_core import route,predictor,metrics
from labels import check_label
import argparse
TEST_SHA='2d9d334d9a166ba4bc4ca1d1320e054ee5d2123bf1350a8525969bddb347c2f5'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',required=True);ap.add_argument('--accepted-test-manifest-sha256',required=True);ap.add_argument('--reference-snapshot',required=True);a=ap.parse_args();root=campaign_dir(a.campaign);atlas_path=root/'atlas/ATLAS.json';atlas=load(atlas_path)
    require(atlas['package_lock_sha256']==verify_source_lock(),'Atlas package changed');require(atlas['campaign_manifest_sha256']==sha(root/'CAMPAIGN.json'),'Atlas campaign changed');require(len(atlas['models'])==50,'Need frozen 50 models')
    require({x['chart'] for x in atlas['models']}=={x['chart'] for x in read_rows(BASE/'configs/INDEX.tsv')},'Wrong chart set')
    for c in atlas['models']:
        p,r=verify_stage(a.campaign,c['chart'],'joint');require(sha(p)==c['sha256'],'Frozen atlas model changed')
    # Exclusive reservation before opening any sealed data; failed runs remain visible.
    out=new_dir(root/'final_evaluation');dump_new(out/'START.json',{'atlas_sha256':sha(atlas_path),'test_coordinate_expected_sha256':TEST_SHA,'accepted_manifest_sha256':a.accepted_test_manifest_sha256,'selection_frozen':True})
    work=Path(os.environ['WORK']);test=work/'KH_C50_N720_DATASETS_v1/TEST';require(test.resolve()==test.absolute(),'Sealed root redirect rejected');coords=test/'TEST_2000_SEALED_COORDINATES.csv';require(sha(coords)==TEST_SHA,'Sealed coordinate hash mismatch');points=read_rows(coords)
    require(len(points)==2000 and len({p['test_id'] for p in points})==2000,'Wrong sealed ID count');xy={(float(p['Mach']),float(p['eta'])) for p in points};require(len(xy)==2000,'Duplicate sealed coordinates')
    anchors,_,_=geometry();require(not xy & {(float(x['Mach']),float(x['eta'])) for x in anchors},'Sealed/train coordinate intersection')
    require(a.reference_snapshot and all(c.isalnum() or c in '-_' for c in a.reference_snapshot),'Invalid reference snapshot');producer_root=contained(test,'classical/SEALED_TEST_2000');classical=contained(root,'sealed_references/'+a.reference_snapshot);mp=classical/'ACCEPTED_LABELS.json';require(sha(mp)==a.accepted_test_manifest_sha256,'Sealed acceptance manifest hash mismatch');accepted=load(mp)
    require(accepted.get('status')=='EXPLICITLY_REVIEWED_ACCEPTANCE' and accepted.get('purpose')=='SEALED_FINAL_EVALUATION','Provisional/wrong-scope sealed references rejected')
    require(accepted['coordinate_sha256']==TEST_SHA and accepted['accepted_by'] and accepted['scientific_evidence'],'Unaccepted sealed references')
    contract=load(BASE/'configs/global/label_contract.json');require(accepted['mode_convention']==contract['mode_convention'],'Sealed convention mismatch');entries=accepted['labels'];by={e['test_id']:e for e in entries}
    require(len(entries)==len(by)==2000 and set(by)=={p['test_id'] for p in points},'Sealed label set mismatch')
    cache={};results=[]
    for point in points:
        n=route(atlas['models'],float(point['Mach']),float(point['eta']))['chart']
        row={'test_id':point['test_id'],'chart':n,'Mach':point['Mach'],'eta':point['eta']}
        try:
            entry=by[point['test_id']];require('scientific_approval' in entry,'Explicit scientific decision absent')
            origin=load(contained(classical,entry['json']))['adapter']
            require(origin['purpose']=='SEALED_FINAL_EVALUATION','Invalid reference origin')
            require(sha(contained(producer_root,origin['source_json']))==entry['source_json_sha256'] and sha(contained(producer_root,origin['source_npz']))==entry['source_npz_sha256'],'Original sealed references changed')
            label=check_label(classical,entry,point,contract['mode_convention'],id_key='test_id')
            if n not in cache:cache[n]=predictor(a.campaign,n)
            row.update(metrics(cache[n],label,get_config(n)),success=True,error='')
        except Exception as e:row.update(success=False,error=str(e),historical_six_threshold_pass=False)
        results.append(row)
    keys=list(dict.fromkeys(k for r in results for k in r));normalized=[{k:r.get(k,'') for k in keys} for r in results];write_rows_new(out/'SEALED_RESULTS.csv',normalized)
    count=sum(r['historical_six_threshold_pass'] for r in results);failures=sum(not r['success'] for r in results)
    dump_new(out/'SUMMARY.json',{'status':'COMPLETE' if not failures else 'INCOMPLETE_REFERENCE_OR_INFERENCE_ERRORS','n_total':2000,'passes':count,'failures_or_invalid':2000-count,'execution_errors':failures,'fraction':count/2000,'atlas_sha256':sha(atlas_path),'scope':'Final sealed evaluation only; no feedback into training or selection','metrics_protocol':'historical global defaults ymax12 amplitude_floor.02; six thresholds frozen; new labels/grid so not an identity replay of 2021/2048'})
if __name__=='__main__':main()
