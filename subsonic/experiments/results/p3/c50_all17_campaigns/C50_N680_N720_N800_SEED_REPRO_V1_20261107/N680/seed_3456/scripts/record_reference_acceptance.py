#!/usr/bin/env python3
"""Record externally supplied per-ID scientific decisions; never manufacture approval.
The provisional manifest, converted files, statuses and original producer files remain untouched.
"""
from common import *
import argparse

def record_acceptance(bundle,decisions_file):
    bundle=Path(bundle).resolve();require(bundle.is_relative_to(BASE.resolve()),'Bundle must be inside this delivery/campaign')
    provisional_path=bundle/'PROVISIONAL_LABELS.json';m=load(provisional_path);d=load(decisions_file)
    require(m['purpose'] in ['TRAIN_CANDIDATE','SEALED_FINAL_EVALUATION'],'Pilot bundle cannot be accepted for production')
    require(not m['discovery_errors'] and not m['orphan_npz'] and not m['source_mutations_during_adaptation'],'Unresolved discovery or integrity issues')
    require(m['converted_count']==m['expected_count']==len(m['labels']),'All expected references must be converted')
    require(d['provisional_manifest_sha256']==sha(provisional_path),'Decisions concern a different provisional snapshot')
    decisions=d['decisions'];by={x['point_id']:x for x in decisions};require(len(by)==len(decisions)==m['expected_count'],'Need exactly one explicit scientific decision per reference')
    key='anchor_id' if m['purpose']=='TRAIN_CANDIDATE' else 'test_id';require(set(by)=={e[key] for e in m['labels']},'Decision ID set mismatch')
    entries=[]
    for e in m['labels']:
        approval=by[e[key]];require(approval['decision']=='SCIENTIFICALLY_ACCEPTED','A reference still requires review: '+e[key])
        require(bool(approval['reviewer']) and bool(approval['evidence']),'Missing reviewer/evidence')
        for k in ['source_json_sha256','source_npz_sha256']:require(approval[k]==e[k],'Decision is not bound to exact producer bytes')
        require(sha(contained(bundle,e['json']))==e['json_sha256'] and sha(contained(bundle,e['npz']))==e['npz_sha256'],'Converted label changed')
        require(approval['original_status']==e['original_status'],'Original scientific status mismatch')
        entries.append(dict(e,scientific_approval=approval))
    manifest=dict(m,status='EXPLICITLY_REVIEWED_ACCEPTANCE',accepted_by=sorted({x['reviewer'] for x in decisions}),scientific_evidence={'decisions_sha256':sha(decisions_file),'provisional_manifest_sha256':sha(provisional_path)},labels=entries)
    # Exclusive write; this function neither changes status in label metadata nor overwrites a file.
    dump_new(bundle/'ACCEPTED_LABELS.json',manifest)
    return sha(bundle/'ACCEPTED_LABELS.json')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=Path,required=True);ap.add_argument('--decisions',type=Path,required=True);a=ap.parse_args();print(record_acceptance(a.bundle,a.decisions))
if __name__=='__main__':main()
