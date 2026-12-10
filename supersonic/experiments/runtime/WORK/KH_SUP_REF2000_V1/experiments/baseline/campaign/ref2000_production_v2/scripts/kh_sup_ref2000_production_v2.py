#!/usr/bin/env python3
"""Blumen-branch anchored 2000-coordinate KH supersonic production campaign.

Does NOT imply global spectral completeness or final REF2000 certification.
Reads frozen P1/P2 and original digitized Blumen contours; only writes to --out.
Each point gets three spectral resolutions and nominal+strict modal tests.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, io, json, math, os, sys, tempfile, traceback
from pathlib import Path
from collections import Counter, defaultdict
sys.dont_write_bytecode=True
VERSION='KH_SUP_REF2000_PRODUCTION_V2'
N_MACH=41
N_POINTS=2000
BLOCK=10
MAX_BRANCH_DISTANCE=.025             # screening against provisional Blumen-branch predictor
MAX_RESIDUAL=1.e-8
MAX_COMPONENT_DELTA=1.e-7
MAX_REL_CI_DELTA=.005
MAX_MODAL_MATCH=1.e-6
MAX_MODAL_REL_L2=1.e-3
MAX_TAIL_AMP=1.e-5
BLUMEN_TOL=1.e-2
STAGES=('box_L50','strict_L50_refined','box_L60')
SOURCE_PATHS={
 'p1_manifest':('p1','SOURCE_SHA256.json'),
 'p1_config':('p1','code/configs/production/classical/dense_supersonic_campaign_config.json'),
 'p1_audit':('p1','audit/audit_config.json'),
 'v5_source':('v5','scripts/kh_sup_p1_robust_reaudit_v5.py'),
 'p2_table':('p2','P2_SCOUT_TABLE.csv'),
 'p2_report':('p2','P2_SCOUT_SUMMARY.json'),
 'blumen_ci':('blumen','ci_datasets.csv'),
 'blumen_cr':('blumen','cr_datasets.csv'),
}

def dump(v):return json.dumps(v,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,content):
 p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile('w',dir=p.parent,encoding='utf8',delete=False,prefix='.'+p.name+'.',suffix='.tmp') as f:
  f.write(content);tmp=Path(f.name)
 os.replace(tmp,p)
def once(p,content):
 if p.exists():
  if p.read_text()!=content:raise RuntimeError('Frozen output differs; no overwrite: '+str(p))
 else:atomic(p,content)
def readcsv(p):
 with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def csvtext(rows):
 cols=list(dict.fromkeys(k for r in rows for k in r))
 if not cols:return ''
 b=io.StringIO();w=csv.DictWriter(b,fieldnames=cols,lineterminator='\n');w.writeheader();w.writerows(rows)
 return b.getvalue()
def get_source(paths):return {k:paths[base]/rel for k,(base,rel) in SOURCE_PATHS.items()}
def historical_path(p1,p2):
 provenance_file=p2/'P2_SOURCE_PROVENANCE.json'
 if not provenance_file.is_file():
  raise RuntimeError('Missing P2 provenance: '+str(provenance_file))
 provenance=json.loads(provenance_file.read_text())
 path=Path(provenance['p0_reference_csv']).resolve()
 if not path.is_file():
  raise RuntimeError('Missing historical CSV: '+str(path))
 if sha(path)!=provenance['sha256']:
  raise RuntimeError('Historical CSV SHA256 mismatch: '+str(path))
 if not path.is_relative_to(p1.parent):
  raise RuntimeError('Historical CSV outside REF2000 project')
 return path

def p2_data(paths):
 report=json.loads((paths['p2']/'P2_SCOUT_SUMMARY.json').read_text())
 if report.get('reported_targets')!=40 or report.get('status_counts',{}).get('SCOUT_CANDIDATE')!=40:raise RuntimeError('P2 40 candidates not available')
 rows=readcsv(paths['p2']/'P2_SCOUT_TABLE.csv')
 if len(rows)!=40:raise RuntimeError('Expected 40 P2 rows')
 return [{'M':float(r['Mach']),'a':float(r['alpha']),'cr':float(r['cr']),'ci':float(r['ci']),'source':'P2'} for r in rows]

def hist_data(paths):
 path=historical_path(paths['p1'],paths['p2']);rows=readcsv(path)
 if len(rows)!=895:raise RuntimeError('Expected 895 historical points; got '+str(len(rows)))
 out=[]
 for r in rows:
  try:
   m,a,cr,ci=[float(r[k]) for k in ('Mach','alpha','cr','ci')]
   if all(math.isfinite(x) for x in (m,a,cr,ci)) and ci>0:out.append({'M':m,'a':a,'cr':cr,'ci':ci,'source':'P0'})
  except (ValueError,KeyError,TypeError):pass
 if len(out)<800:raise RuntimeError('Too few finite historical seeds')
 return out,path

def line_predict(rows,a):
 rows=sorted(rows,key=lambda r:r['a'])
 if not rows:return None
 near=min(rows,key=lambda r:abs(r['a']-a))
 for r in rows:
  if abs(r['a']-a)<=1e-9:return complex(r['cr'],r['ci']),abs(r['a']-a),r['source']+'_exact'
 for x,y in zip(rows,rows[1:]):
  if x['a']<=a<=y['a'] and y['a']-x['a']>1e-10:
   t=(a-x['a'])/(y['a']-x['a']);z=(1-t)*complex(x['cr'],x['ci'])+t*complex(y['cr'],y['ci'])
   return z,max(abs(a-x['a']),abs(y['a']-a)),x['source']+'_alpha_interp'
 return complex(near['cr'],near['ci']),abs(a-near['a']),near['source']+'_alpha_nearest'

def seed_for(m,a,p2,hist):
 # P0 dense alpha lines anchor the intended historical Blumen branch.
 # P2 verified witnesses supersede historical values at exactly matching coordinates.
 for r in p2:
  if abs(r['M']-m)<1e-9 and abs(r['a']-a)<1e-9:
   return {'cr':r['cr'],'ci':r['ci'],'method':'P2_exact','M_gap':0.,'alpha_gap':0.}
 for r in hist:
  if abs(r['M']-m)<1e-9 and abs(r['a']-a)<1e-9:
   return {'cr':r['cr'],'ci':r['ci'],'method':'P0_exact_provisional','M_gap':0.,'alpha_gap':0.}
 # For exact historic Mach use its dense physical-branch line first; else mix bounding Mach lines.
 groups=defaultdict(list)
 for r in hist+p2:groups[round(r['M'],8)].append(r)
 levels=sorted(groups)
 # At each Mach, prefer P2 values at duplicate alphas.
 def get_level(x):
  data={}
  for r in groups[x]:
   key=round(r['a'],9)
   if key not in data or r['source']=='P2':data[key]=r
  return line_predict(list(data.values()),a)
 for x in levels:
  if abs(x-m)<1.e-9:
   z,gap,method=get_level(x)
   return {'cr':z.real,'ci':z.imag,'method':method+'_at_M','M_gap':0.,'alpha_gap':gap}
 left=max((x for x in levels if x<m),default=None)
 right=min((x for x in levels if x>m),default=None)
 if left is not None and right is not None:
  zl,gl,ml=get_level(left);zr,gr,mr=get_level(right)
  t=(m-left)/(right-left);z=(1-t)*zl+t*zr
  return {'cr':z.real,'ci':z.imag,'method':'two_M_lines_interp','M_gap':max(m-left,right-m),'alpha_gap':max(gl,gr)}
 x=left if right is None else right
 if x is None:raise RuntimeError('No available Mach seed')
 z,g,method=get_level(x)
 return {'cr':z.real,'ci':z.imag,'method':'one_M_extrapolation','M_gap':abs(m-x),'alpha_gap':g}

def boundaries(m,p2):
 levels=sorted(set(r['M'] for r in p2))
 def mm(level):
  al=[r['a'] for r in p2 if r['M']==level]
  return min(al),max(al)
 for level in levels:
  if abs(m-level)<1e-8:return mm(level)
 lo=max((x for x in levels if x<m),default=levels[0])
 hi=min((x for x in levels if x>m),default=levels[-1])
 if lo==hi:return mm(lo)
 l,u=mm(lo),mm(hi);t=(m-lo)/(hi-lo)
 return ((1-t)*l[0]+t*u[0], (1-t)*l[1]+t*u[1])

def targets(p2,hist):
 # 32 levels with 49; 9 levels with 48 -> 2000 exactly.
 # These are an interior phase-chart scaffold based on explored P2 alpha supports,
 # NOT presumed neutral boundaries nor guaranteed 2000 certified eigenpairs.
 quota=[48 if i in (0,5,10,15,20,25,30,35,40) else 49 for i in range(41)]
 assert sum(quota)==2000
 out=[];bounds=[]
 for i in range(N_MACH):
  m=round(1.+.025*i,6);amin,amax=boundaries(m,p2)
  if not (0<amin<amax<.5):raise RuntimeError('Invalid P2 alpha interval at '+str(m))
  n=quota[i]
  exact=sorted({round(r['a'],9) for r in p2 if abs(r['M']-m)<1e-8})
  # Always retain exact P2 witness coordinates at existing Mach lines.
  # Smooth grid otherwise, with mild crowding toward endpoints.
  protected=sorted({round(amin,9),round(amax,9)} | set(exact))
  if len(protected)>n:raise RuntimeError('More anchors than target slots')
  generic=[round(amin+(amax-amin)*(.5-.5*math.cos(math.pi*j/(n-1))),9) for j in range(n)]
  # Replace nearest generic nodes with protected anchors; never overwrite another protected anchor.
  candidates=list(generic)
  for v in protected:
   k=min(range(len(candidates)),key=lambda j:abs(candidates[j]-v))
   candidates.pop(k)
  # Remove n_protected candidate nodes, then merge with exactly protected points.
  alphas=sorted(set(candidates+protected))
  if len(alphas)!=n:raise RuntimeError(f'Grid alpha duplicates at M={m}: {len(alphas)} vs {n}')
  if not all(amin-1e-8<=a<=amax+1e-8 for a in alphas):raise RuntimeError('Alpha out of range')
  bounds.append({'Mach':m,'alpha_min':amin,'alpha_max':amax,'quota':n,'interpretation':'P2 explored support, NOT neutral boundary'})
  for a in alphas:
   pred=seed_for(m,a,p2,hist)
   if not math.isfinite(pred['ci']) or pred['ci']<=0:raise RuntimeError(f'Nonpositive seed M={m} a={a}')
   out.append({'target_id':len(out),'Mach':m,'alpha':a,'seed_cr':pred['cr'],'seed_ci':pred['ci'],
               'seed_method':pred['method'],'seed_M_gap':pred['M_gap'],'seed_alpha_gap':pred['alpha_gap'],
               'seed_branch':'historical P0 / verified P2 selected Blumen branch (provisional)'})
 assert len(out)==2000 and len({(r['Mach'],r['alpha']) for r in out})==2000
 return out,bounds

def prepare(paths):
 for k in ('p1','v5','p2','blumen'):
  if paths['out']==paths[k] or paths['out'] in paths[k].parents or paths[k] in paths['out'].parents:raise RuntimeError('Output overlaps frozen input '+k)
 p2=p2_data(paths);hist,histpath=hist_data(paths)
 t,b=targets(p2,hist)
 blocks=[]
 for m in [round(1.+.025*i,6) for i in range(N_MACH)]:
  ids=[r['target_id'] for r in t if r['Mach']==m]
  for i in range(0,len(ids),BLOCK):
   piece=ids[i:i+BLOCK]
   blocks.append({'task_index':len(blocks),'first_target_id':piece[0],
                  'target_ids':piece,'Mach_values':[m]})
 assert len(blocks)==205
 sources=get_source(paths);sources['historical_P0']=histpath
 for k,p in sources.items():
  if not p.is_file():raise RuntimeError(f'Missing input {k}: {p}')
 manifest={'version':VERSION,'status':'FROZEN_2000_TARGETS_NOT_CERTIFIED','target_count':len(t),'block_count':len(blocks),
           'inputs':{k:{'path':str(p),'sha256':sha(p)} for k,p in sources.items()},
           'parameters':{'original_ci_upper':0.2,'runtime_ci_upper_search_only':0.5,'branch_guard_abs_complex':MAX_BRANCH_DISTANCE,'residual':MAX_RESIDUAL,
                'spectral_absolute_components':MAX_COMPONENT_DELTA,'spectral_relative_ci':MAX_REL_CI_DELTA,
                'modal_match':MAX_MODAL_MATCH,'modal_nominal_strict_core_l2':MAX_MODAL_REL_L2,
                'blumen_component_abs':BLUMEN_TOL},
           'limitations':['P0 is provisional, P2 physically checked where evaluable, but neither is a global branch oracle',
                  'Alpha intervals are based on P2 explored coverage, NOT certified neutral limits',
                  'This campaign screens 3 strict spectral settings plus 2 modal settings; it is NOT the full historical eight-setting independent certificate',
                  'At M=1 or near branch changes multiple roots can coexist; nonmatching roots are flagged rather than substituted',
                  'Blumen manual-digitization reference is compared only where geometrically evaluable']}
 out=paths['out'];out.mkdir(parents=True,exist_ok=True)
 once(out/'TARGETS_2000.json',dump(t))
 once(out/'TARGETS_2000.csv',csvtext(t))
 once(out/'BLOCKS_205.json',dump(blocks))
 once(out/'ALPHA_SUPPORT_41.csv',csvtext(b))
 once(out/'INPUT_MANIFEST.json',dump(manifest))
 print('[PREPARED] 2000 targets / 41 Mach / 205 array blocks (<=10 targets each)')
 print('[IMPORTANT] P2 explored alpha support, not physical neutral boundary; pass/fail preserved')
 print('[SMOKE] 0,10,80,200; then remainder, never overwrite')

def load_science(paths):
 p=paths['v5']/'scripts/kh_sup_p1_robust_reaudit_v5.py'
 spec=importlib.util.spec_from_file_location('ref2000_private_p1v5',p)
 mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 cfg,pts,campaign,audit,modal=mod.validate_and_load(paths['p1'],import_science=True)
 settings={}
 for item in cfg['spectral_settings']+mod.extra_settings():
  settings[item['id']]=campaign.SolverSettings(item['id'],float(item['extent']),float(item['matching_y']),
       float(item['max_step']),float(item['rtol']),float(item['atol']))
 for name in STAGES:
  if name not in settings:raise RuntimeError('Missing strict setting '+name)
 return cfg,campaign,audit,modal,settings

def verify(paths,science=False):
 out=paths['out'];mani=json.loads((out/'INPUT_MANIFEST.json').read_text())
 if mani['version']!=VERSION:raise RuntimeError('Wrong manifest version')
 for name,rec in mani['inputs'].items():
  path=Path(rec['path'])
  if not path.is_file() or sha(path)!=rec['sha256']:raise RuntimeError('SHA mismatch '+str(path))
 t=json.loads((out/'TARGETS_2000.json').read_text());b=json.loads((out/'BLOCKS_205.json').read_text())
 if len(t)!=2000 or len(b)!=205:raise RuntimeError('Unexpected frozen target counts')
 if sha(out/'TARGETS_2000.csv')=='':raise RuntimeError('Target integrity error')
 if science:
  cfg,campaign,audit,modal,settings=load_science(paths)
  return t,b,(cfg,campaign,audit,modal,settings)
 return t,b,None

def run_setting(campaign,s,prod,m,a,predictor):
 # Two-dimensional seeds avoid historical ci-only seed perturbation.
 cr,ci=predictor.real,predictor.imag
 variants=[('pred',cr,ci,.02),('ci_plus',cr,ci*1.002,.02),('cr_plus',cr+.002,ci,.02),
           ('cr_minus',cr-.002,ci,.02),('ci_minus',cr,ci*.998,.02),('fd_small',cr,ci,.005)]
 attempts=[];valid=[]
 for name,x,y,fd in variants:
  rec={'name':name,'seed_cr':x,'seed_ci':y,'fd_step':fd}
  if not (0<y<float(prod['ci_upper'])) or x<-0.2 or x>1.2:
   rec['error']='seed outside configured branch search bounds';attempts.append(rec);continue
  p=dict(prod,linear_ci_diff_step=fd,log_ci_diff_step=fd,max_nfev=max(200,int(prod.get('max_nfev',120))))
  try:
   r=campaign.solve_once(Mach=m,alpha=a,seed_cr=x,seed_ci=y,settings=s,config=p,
                         parameterization=campaign.solver_parameterization(y,p))
   z=complex(float(r['cr']),float(r['ci']));res=float(r['residual_norm'])
   accepted=(bool(r['accepted']) and bool(r['optimizer_success']) and math.isfinite(res) and res<=MAX_RESIDUAL
             and 0<z.imag<float(prod['ci_upper']) and not r.get('active_lower_ci',False)
             and not r.get('active_upper_ci',False))
   dist=abs(z-predictor);near=accepted and dist<=MAX_BRANCH_DISTANCE
   rec.update({'cr':z.real,'ci':z.imag,'residual':res,'accepted':accepted,'distance_from_seed':dist,
               'near_blumen_predictor':near,'nfev':r.get('optimizer_nfev'),'optimizer_message':r.get('optimizer_message')})
   if near:valid.append(rec)
  except Exception as e:rec['error']=f'{type(e).__name__}: {e}'
  attempts.append(rec)
  # Optimisation: first high-quality local root; P2 pilot already established local seed behavior.
  if valid:break
 return (min(valid,key=lambda r:(r['distance_from_seed'],r['residual'])) if valid else None),attempts

def run_point(row,science,prod,dirpath):
 import numpy as np
 import pandas as pd
 quality,campaign,audit,modal,settings=science
 m=float(row['Mach']);a=float(row['alpha']);seed=complex(float(row['seed_cr']),float(row['seed_ci']))
 report={'version':VERSION,'target_id':row['target_id'],'Mach':m,'alpha':a,'seed_cr':seed.real,'seed_ci':seed.imag,
         'seed_method':row['seed_method'],'seed_alpha_gap':row['seed_alpha_gap'],
         'status':'UNRESOLVED','spectral':{},'modal':{},'reasons':[],
         'branch_policy':'Accept only roots near historical/P2 Blumen-branch predictor; no automatic max-ci selection'}
 chosen=None;results={}
 for name in STAGES:
  pred=chosen if chosen is not None else seed
  sol,tries=run_setting(campaign,settings[name],prod,m,a,pred)
  report['spectral'][name]={'solution':sol,'attempts':tries}
  if sol is None:
   report['reasons'].append(name+': no accepted on-branch root')
   continue
  z=complex(sol['cr'],sol['ci']);results[name]=z
  if name=='box_L50':chosen=z
 if len(results)!=3:
  report['status']='UNRESOLVED_SPECTRAL'
 else:
  base=results['box_L50'];differences={}
  for name in STAGES[1:]:
   z=results[name];dr=abs(z.real-base.real);di=abs(z.imag-base.imag)
   differences[name]={'delta_cr':dr,'delta_ci':di,'rel_ci':di/max(base.imag,1e-12)}
   if dr>MAX_COMPONENT_DELTA or di>MAX_COMPONENT_DELTA or di/max(base.imag,1e-12)>MAX_REL_CI_DELTA:
    report['reasons'].append(name+': strict 2-component tolerance failure')
  report['refinement']=differences
  report['root']={'cr':base.real,'ci':base.imag}
  if not report['reasons']:
   arrays={};metas={};errs=[]
   for mc in quality['modal_settings']:
    if mc['id'] not in ('modal_nominal','modal_strict'):continue
    cfg=dict(prod);cfg.update(mc)
    try:
     aout,meta=modal.reconstruct_mode(row=pd.Series({'alpha':a,'cr':base.real,'ci':base.imag,'matching_y':1.0}),Mach=m,config=cfg)
     arrays[mc['id']]=aout;metas[mc['id']]=meta
    except Exception as e:errs.append(f'{mc["id"]}: {type(e).__name__}: {e}')
   cmps=audit.modal_errors(arrays,quality) if 'modal_strict' in arrays else []
   nom=next((v for v in cmps if v.get('modal_setting')=='modal_nominal'),None)
   report['modal']={'metadata':metas,'comparisons':cmps,'errors':errs,'nominal_strict_p_rel_l2_core':None if nom is None else nom.get('p_rel_l2_core')}
   if len(arrays)!=2 or errs or nom is None:report['reasons'].append('modal reconstruction/comparison missing')
   else:
    for label,meta in metas.items():
     if not math.isfinite(float(meta['gamma_mismatch_at_match'])) or float(meta['gamma_mismatch_at_match'])>MAX_MODAL_MATCH:
      report['reasons'].append(label+': matching')
     if min(float(meta['mu_left']),float(meta['mu_right']))<=0:report['reasons'].append(label+': nondecaying asymptote')
     if max(float(meta['left_far_amplitude']),float(meta['right_far_amplitude']))>MAX_TAIL_AMP:
      report['reasons'].append(label+': farfield amplitude')
    if float(nom['p_rel_l2_core'])>MAX_MODAL_REL_L2:report['reasons'].append('modal nominal/strict L2')
   if 'modal_strict' in arrays:
    # Write single strict mode array: atomic binary, no extra intermediate inode leaks.
    path=dirpath/'mode_strict.npz'
    with tempfile.NamedTemporaryFile(dir=dirpath,prefix='.strict.',suffix='.npz',delete=False) as tmp: tmpname=Path(tmp.name)
    try:
     np.savez_compressed(tmpname,**arrays['modal_strict'])
     if path.exists():raise RuntimeError('Refusing existing mode path '+str(path))
     os.replace(tmpname,path)
    finally:
     if tmpname.exists():tmpname.unlink()
   report['status']='SCREEN_PASS' if not report['reasons'] else 'REVIEW_NUMERIC_MODAL'
  else:report['status']='REVIEW_SPECTRAL'
 return report

def execute(paths,index):
 targets,blocks,science=verify(paths,science=True)
 if index<0 or index>=len(blocks):raise RuntimeError('Task outside 0..204')
 block=blocks[index];out=paths['out'];prod=json.loads((paths['p1']/'code/configs/production/classical/dense_supersonic_campaign_config.json').read_text())
 if abs(float(prod['ci_upper'])-.2)>1e-10:raise RuntimeError('Unexpected original ci_upper')
 prod=dict(prod,ci_upper=.5)  # experimental search bound only, branch selected by seed proximity
 directory=out/'results'/f'block_{index:03d}';directory.mkdir(parents=True,exist_ok=True)
 fails=[]
 for tid in block['target_ids']:
  td=directory/f'target_{tid:04d}';res=td/'RESULT.json'
  if res.exists():
   previous=json.loads(res.read_text())
   if previous.get('target_id')!=tid or previous.get('version')!=VERSION:raise RuntimeError('Unexpected pre-existing point output')
   print('[ALREADY DONE]',tid,previous.get('status'),flush=True);continue
  # An incomplete point is quarantined to avoid silent overwrite. Do not auto-clean it.
  if td.exists():raise RuntimeError('Incomplete point dir exists; inspect before retry: '+str(td))
  td.mkdir(parents=True,exist_ok=False)
  try:
   result=run_point(targets[tid],science,prod,td)
  except Exception as e:
   result={'version':VERSION,'target_id':tid,'Mach':targets[tid]['Mach'],'alpha':targets[tid]['alpha'],
           'status':'EXECUTION_EXCEPTION','reasons':[f'{type(e).__name__}: {e}'],'traceback':traceback.format_exc()}
   fails.append(tid)
  once(res,dump(result))
  print('[TARGET]',tid,f"M={targets[tid]['Mach']:.3f}",f"a={targets[tid]['alpha']:.6f}",
        result['status'],result['reasons'][:2],flush=True)
 once(directory/'BLOCK_DONE.json',dump({'version':VERSION,'task_index':index,'target_ids':block['target_ids'],
                    'execution_completed':True,'scientific_fails_kept':True}))
 print('[BLOCK DONE]',index,'science exception ids',fails,flush=True)

def read_curves(path,kind):
 with path.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.reader(f))
 if len(rows)<3:raise RuntimeError('Invalid wide Blumen CSV')
 hdr,xy=rows[0],rows[1];curves=[]
 for i in range(0,len(hdr)-1,2):
  label=hdr[i].strip()
  if xy[i].strip().upper()!='X' or xy[i+1].strip().upper()!='Y':continue
  try:level=float(label)
  except ValueError:continue # special cr=0 and ci_sup=0 handled separately, NOT positive level
  points=[]
  for row in rows[2:]:
   try:
    x=float(row[i]);y=float(row[i+1]);points.append((x,y))
   except (IndexError,TypeError,ValueError):pass
  if len(points)>1:curves.append((level,points))
 return curves

def blumen_estimate(curves,m,a):
 unique=[];multi=False
 for level,points in curves:
  intersections=[]
  for (x0,y0),(x1,y1) in zip(points,points[1:]):
   if abs(x1-x0)<1e-12:continue
   if min(x0,x1)-1e-11<=m<=max(x0,x1)+1e-11:
    v=y0+(m-x0)*(y1-y0)/(x1-x0)
    if not any(abs(v-q)<1e-9 for q in intersections):intersections.append(v)
  if len(intersections)>1:multi=True
  if len(intersections)==1:unique.append((intersections[0],level))
 if multi:return None,'AMBIGUOUS_MULTIPLE_INTERSECTIONS'
 unique.sort()
 if not unique:return None,'NO_MACH_INTERSECTION'
 for (y0,v0),(y1,v1) in zip(unique,unique[1:]):
  if y0<=a<=y1 and y1-y0>1e-10 and v0!=v1:
   return float(v0+(v1-v0)*(a-y0)/(y1-y0)),'INTERPOLATED_GEOMETRIC_DIAGNOSTIC'
 return None,'OUTSIDE_POSITIVE_LEVELS'

def summarize(paths):
 targets,blocks,_=verify(paths,False);results=[];missing=[]
 mapping={tid:block['task_index'] for block in blocks for tid in block['target_ids']}
 for t in targets:
  tid=t['target_id'];bid=mapping[tid]
  path=paths['out']/'results'/f'block_{bid:03d}'/f'target_{tid:04d}'/'RESULT.json'
  if path.exists():
   r=json.loads(path.read_text());results.append(r)
  else:missing.append(tid)
 ci_curves=read_curves(paths['blumen']/'ci_datasets.csv','ci')
 cr_curves=read_curves(paths['blumen']/'cr_datasets.csv','cr')
 table=[];states=Counter();bl_states=Counter()
 for r in results:
  row={key:r.get(key) for key in ('target_id','Mach','alpha','status')}
  row['reasons']=' | '.join(r.get('reasons',[]));s=r['status'];states[s]+=1
  z=r.get('root',{});row.update(cr=z.get('cr'),ci=z.get('ci'))
  for name,curves in [('cr',cr_curves),('ci',ci_curves)]:
   value=z.get(name);estimate,classification=blumen_estimate(curves,float(r['Mach']),float(r['alpha']))
   error=abs(float(value)-estimate) if value is not None and estimate is not None else None
   comp=('CONSISTENT' if error<BLUMEN_TOL else 'DISCREPANCY_REVIEW') if error is not None else 'NOT_EVALUABLE'
   row[f'{name}_blumen_status']=classification;row[f'{name}_blumen_estimate']=estimate
   row[f'{name}_blumen_abs_error']=error;row[f'{name}_blumen_comparison']=comp
   bl_states[f'{name}_{comp}']+=1
  row['review_required']=(s!='SCREEN_PASS' or row['cr_blumen_comparison']=='DISCREPANCY_REVIEW'
                          or row['ci_blumen_comparison']=='DISCREPANCY_REVIEW')
  table.append(row)
 summary={'version':VERSION,'status':'PRODUCTION_DIAGNOSTIC_NOT_FINAL_CERTIFICATE','expected_targets':N_POINTS,
          'reported_targets':len(results),'missing_target_ids':missing[:100],
          'status_counts':dict(states),'blumen_comparisons':dict(bl_states),
          'numerical_modal_screen_pass':states['SCREEN_PASS'],'review_required':sum(bool(r['review_required']) for r in table),
          'complete':len(missing)==0,'limitations':json.loads((paths['out']/'INPUT_MANIFEST.json').read_text())['limitations']}
 atomic(paths['out']/'REF2000_PRODUCTION_SUMMARY.json',dump(summary))
 atomic(paths['out']/'REF2000_POINTS_STATUS.csv',csvtext(table))
 print('[SUMMARY]',dump(summary))
 return 0 if not missing else 2

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('p1','v5','p2','blumen','out'):p.add_argument('--'+k,required=True,type=Path)
 action=p.add_mutually_exclusive_group(required=True)
 action.add_argument('--prepare',action='store_true');action.add_argument('--preflight',action='store_true')
 action.add_argument('--task-index',type=int);action.add_argument('--summarize',action='store_true')
 args=p.parse_args();paths={k:getattr(args,k).expanduser().resolve() for k in ('p1','v5','p2','blumen','out')}
 if args.prepare:prepare(paths)
 elif args.preflight:
  t,b,science=verify(paths,True);print('[PREFLIGHT OK]',len(t),'targets',len(b),'blocks; code sourced from frozen P1')
 elif args.task_index is not None:execute(paths,args.task_index)
 else:sys.exit(summarize(paths))
if __name__=='__main__':main()
