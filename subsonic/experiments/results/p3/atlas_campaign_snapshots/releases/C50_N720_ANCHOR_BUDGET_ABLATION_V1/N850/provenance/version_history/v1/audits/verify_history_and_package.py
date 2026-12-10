"""Verify untouched history and construct deterministic review ZIP inside the baseline only."""
from pathlib import Path
import csv,json,hashlib,zipfile,stat
B=Path(__file__).resolve().parents[1];ROOT=B.parent;H=ROOT/'C50_N340_HISTORICAL_ATLAS_RECONSTRUCTION'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
def rows(p):
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
errors=[];count=0
for x in rows(H/'audit/LOCAL_SOURCE_INVENTORY.tsv'):
 p=ROOT/x['local_path'];count+=1
 if not p.is_file() or sha(p)!=x['sha256_local']:errors.append(str(p))
copies=0
for x in rows(H/'FILE_MANIFEST.tsv'):
 p=H/x['centralized_path'];copies+=1
 if not p.is_file() or sha(p)!=x['sha256_local']:errors.append(str(p))
generated=0
for x in rows(H/'GENERATED_ARTIFACT_MANIFEST.tsv'):
 p=H/x['path'];generated+=1
 if not p.is_file() or sha(p)!=x['sha256']:errors.append(str(p))
substantive=[x for x in errors if Path(x).name!='.DS_Store']
record={'status':'PASS_SCIENTIFIC_CONTENT_WITH_METADATA_DELTA' if errors and not substantive else ('FAIL' if substantive else 'PASS'),'historical_originals_rehashed':count,'historical_copies_rehashed':copies,'historical_generated_artifacts_rehashed':generated,'changed_or_missing':errors,'scope':'Read only; outputs solely in new baseline'}
(B/'audits/HISTORICAL_INTEGRITY.json').write_text(json.dumps(record,indent=2)+'\n');assert not substantive,substantive
# Archive will never include its own bytes, temporary compilation files or real runs.
excluded={'C50_N720_BASELINE_v1.zip','C50_N720_BASELINE_v1.zip.sha256','audits/ZIP_VERIFICATION.json','DELIVERY_MANIFEST.tsv'}
def deliverable(p):
 rel=p.relative_to(B)
 return p.is_file() and str(rel) not in excluded and not any(part in ['__pycache__','compile_cache','test_scratch','runs'] for part in rel.parts)
paths=sorted(p for p in B.rglob('*') if deliverable(p));assert not any(p.suffix in ['.pt','.pth','.ckpt','.npz'] for p in paths)
with (B/'DELIVERY_MANIFEST.tsv').open('w') as f:
 w=csv.DictWriter(f,['path','bytes','sha256'],delimiter='\t');w.writeheader();w.writerows({'path':str(p.relative_to(B)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths)
paths.append(B/'DELIVERY_MANIFEST.tsv');archive=B/'C50_N720_BASELINE_v1.zip'
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(paths):
  name=B.name+'/'+str(p.relative_to(B));info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=(stat.S_IFREG|0o644)<<16;z.writestr(info,p.read_bytes())
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 assert len(z.namelist())==len(paths)==len(set(z.namelist()))
 for p in paths:assert hashlib.sha256(z.read(B.name+'/'+str(p.relative_to(B)))).hexdigest()==sha(p)
zh=sha(archive);(B/'C50_N720_BASELINE_v1.zip.sha256').write_text(zh+'  C50_N720_BASELINE_v1.zip\n')
v={'status':'PASS','archive':archive.name,'bytes':archive.stat().st_size,'sha256':zh,'members':len(paths),'all_member_hashes_verified':True,'crc_pass':True,'checkpoints_or_labels_included':False,'excluded':'self ZIP, checksum, post-package verification, caches, synthetic temporary dirs, runs'}
(B/'audits/ZIP_VERIFICATION.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps({'historical_integrity':record,'zip':v},indent=2))
