"""Shared, read-only configuration/provenance guards. No model or solver imports."""
from pathlib import Path
import csv, hashlib, json, os, math, sys
BASE=Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:sys.path.insert(0,str(BASE))
class Blocked(RuntimeError):pass

def require(ok,message):
    if not ok:raise Blocked(message)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def load(path):return json.loads(Path(path).read_text())
def dump_new(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def read_rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f,delimiter='\t' if Path(path).suffix=='.tsv' else ','))
def write_rows_new(path,rows):
    with Path(path).open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t' if Path(path).suffix=='.tsv' else ',');w.writeheader();w.writerows(rows)
def new_dir(path):
    p=Path(path);p.mkdir(parents=True,exist_ok=False);return p

def contained(root,relative):
    root=Path(root).resolve();rel=Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts,'Absolute/traversing label path rejected')
    q=(root/rel).resolve();require(q.is_relative_to(root),'Label symlink escapes approved root');return q

def train_root():
    work=os.environ.get('WORK');require(work,'WORK is required')
    p=Path(work)/'KH_C50_N720_DATASETS_v1/TRAIN'
    # Reject redirects and arbitrary dataset overrides; frozen layout is the only entry point.
    require(p.resolve()==p.absolute(),'TRAIN root must not be a symlink redirect')
    return p

def get_config(chart):
    rows=read_rows(BASE/'configs/INDEX.tsv');matches=[x for x in rows if x['chart']==chart or x['index']==str(chart)]
    require(len(matches)==1,'Unknown/ambiguous chart index');return load(BASE/matches[0]['config'])
def geometry(coordinate_path=None):
    g=load(BASE/'configs/global/training.json');cp=Path(coordinate_path) if coordinate_path else train_root()/g['coordinates'];dp=BASE/'data/CHART_USAGE_50.csv'
    require(sha(cp)==g['coordinate_sha256'],'Frozen TRAIN coordinates hash mismatch');require(sha(dp)==g['domain_sha256'],'Frozen domains hash mismatch')
    anchors=read_rows(cp);charts=read_rows(dp)
    require(len(anchors)==g['global_anchor_count'] and len(charts)==50,'Unexpected budget anchors / charts')
    ids=[a['anchor_id'] for a in anchors];xy=[(float(a['Mach']),float(a['eta'])) for a in anchors]
    require(len(set(ids))==g['global_anchor_count'] and len(set(xy))==g['global_anchor_count'],'Duplicate global anchor IDs/coordinates')
    for a in anchors:
        m,e,alpha=(float(a[k]) for k in ['Mach','eta','alpha']);require(all(math.isfinite(v) for v in [m,e,alpha]) and 0<m<1 and e>0,'Invalid coordinate')
        require(abs(alpha-e*math.sqrt(1-m*m))<=1e-10,'alpha convention mismatch')
    mapping={};assignment=[]
    for c in charts:
        n=c['chart_id'];cfg=get_config(n);d=cfg['domain'];require(cfg['family']==c['family'],'Family differs from frozen domains')
        require(all(float(c[k])==d[k] for k in d),'Domain differs from frozen domains')
        chosen=[a for a in anchors if d['mach_min']<=float(a['Mach'])<=d['mach_max'] and d['eta_min']<=float(a['eta'])<=d['eta_max']]
        require(len(chosen)>=10,f'{n}: fewer than 10 local anchors')
        require(10<=len(chosen)<=len(anchors),f'{n}: invalid local anchor coverage')
        mapping[n]=chosen
        for a in chosen:assignment.append({'chart':n,'anchor_id':a['anchor_id'],'Mach':a['Mach'],'eta':a['eta'],'alpha':a['alpha']})
    for a in anchors:
        actual={n for n,ls in mapping.items() if any(x['anchor_id']==a['anchor_id'] for x in ls)}
        require(actual==set(a['eligible_charts'].split(';')),f'{a["anchor_id"]}: eligible charts mismatch')
    require(len(assignment)==g['local_occurrences'] and len({a['anchor_id'] for a in assignment})==g['global_anchor_count'],'Union/overlap mismatch')
    return anchors,mapping,assignment

def config_blockers():
    errors=[]
    for row in read_rows(BASE/'configs/INDEX.tsv'):
        c=get_config(row['chart'])
        for stage in ['primary','joint']:
            for k,v in c[stage].items():
                if v is None:errors.append(f'{c["chart"]}.{stage}.{k}: UNKNOWN/BLOCKER')
        # No bypass by clearing the human-readable blockers alone.
        for k in ['width','depth','n_freq','ymax','central_ymax','sym_ymax']:
            if c['primary'][k]!=c['joint'][k]:errors.append(f'{c["chart"]}: PRIMARY/JOINT incompatible field or support {k}')
        if c['joint']['field_lr']<=0 or c['joint']['ci_prefit_steps']!=3000 or c['joint']['w_ci']!=1000:errors.append(f'{c["chart"]}: not standard unfrozen 48 protocol')
    return errors

def verify_source_lock():
    p=BASE/'provenance/PACKAGE_LOCK.json';require(p.is_file(),'Package lock absent');lock=load(p)
    for rel,h in lock['files'].items():require(sha(BASE/rel)==h,'Package integrity mismatch: '+rel)
    return sha(p)

def campaign_dir(name):
    require(name and all(c.isalnum() or c in '-_' for c in name),'Invalid campaign name')
    return BASE/'runs'/name

def verify_stage(campaign,chart,stage):
    require(stage in ['primary','prefit','joint'],'Unknown checkpoint stage')
    cfg=get_config(chart);require(chart==cfg['chart'],'Canonical chart name required for lineage')
    root=campaign_dir(campaign);p=root/chart/stage;receipt=load(p/'COMPLETE.json')
    require(receipt['campaign']==campaign and receipt['chart']==chart and receipt['stage']==stage,'Wrong stage lineage')
    require(receipt['package_lock_sha256']==verify_source_lock(),'Package changed since run')
    require(receipt['config_sha256']==sha(BASE/f'configs/experts/{chart}.json'),'Config changed since stage')
    require(receipt['campaign_manifest_sha256']==sha(root/'CAMPAIGN.json'),'Wrong campaign manifest')
    checkpoint=p/'model_state.pt';require(checkpoint.resolve().is_relative_to(root.resolve()),'Checkpoint escapes campaign')
    require(sha(checkpoint)==receipt['checkpoint_sha256'],'Checkpoint SHA mismatch')
    for relative,digest in receipt.get('outputs',{}).items():require(sha(contained(p,relative))==digest,'Stage output changed')
    if stage=='primary':
        require(receipt.get('predecessor') is None,'PRIMARY must have no predecessor')
    else:
        parent='primary' if stage=='prefit' else 'prefit'
        _,prior=verify_stage(campaign,chart,parent)
        require(receipt.get('predecessor')=={'stage':parent,'sha256':prior['checkpoint_sha256']},'Checkpoint predecessor chain mismatch')
    return checkpoint,receipt
