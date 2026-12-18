#!/usr/bin/env bash
set -u
usage(){ echo "usage: $0 --repo-root PATH --sup-wrapper PATH --hybrid-root PATH --random-root PATH" >&2; exit 2; }
repo=''; wrapper=''; hybrid=''; random=''
while [ "$#" -gt 0 ]; do
 case "$1" in
  --repo-root) repo=$2; shift 2;; --sup-wrapper) wrapper=$2; shift 2;;
  --hybrid-root) hybrid=$2; shift 2;; --random-root) random=$2; shift 2;; *) usage;;
 esac
done
[ -n "$repo" ] && [ -n "$wrapper" ] && [ -n "$hybrid" ] && [ -n "$random" ] || usage
python3 - "$repo" "$wrapper" "$hybrid" "$random" <<'PY'
import csv,hashlib,json,pathlib,sys,platform
root,wrapper,hybrid,random=map(pathlib.Path,sys.argv[1:]); anomalies=[]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def add(c,p,m):anomalies.append({'code':c,'path':str(p),'message':m})
def table(p):
 if not p.is_file():add('MISSING',p,'file absent');return []
 with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
sub=table(root/'documentation/cross_regime_audit/MISSING_CANONICAL_CHECKPOINTS.csv')
sup=table(root/'supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/MODEL_REGISTRY.csv')
if len(sub)!=450:add('SUB_COUNT','sub-registry',f'expected 450 got {len(sub)}')
if len(sup)!=51:add('SUP_COUNT','sup-registry',f'expected 51 got {len(sup)}')
if not wrapper.is_file():add('WRAPPER_ABSENT',wrapper,'exact wrapper absent')
elif sha(wrapper)!='fefbf474f222635e292111a18d5709cb2960922fc3691b243e3f04a6116f4105':add('WRAPPER_SHA',wrapper,'hash mismatch')
counts={}
for name,p,expect in [('hybrid',hybrid,180),('random',random,60)]:
 files=list(p.glob('chunks/*/chunk_*/SPECTRAL_RESULTS.jsonl')) if p.is_dir() else []
 counts[name]=len(files)
 if len(files)!=expect:add('ROOT_PACKET_COUNT',p,f'expected {expect} got {len(files)}')
print(json.dumps({'read_only':True,'host':platform.node(),'python':platform.python_version(),'counts':{'sub_registry':len(sub),'sup_registry':len(sup),**counts},'compute_node_validation':'UNVERIFIED','note':'host evidence alone is not accepted as a reserved compute-node validation','anomalies':anomalies},indent=2,sort_keys=True))
sys.exit(1 if anomalies else 0)
PY
