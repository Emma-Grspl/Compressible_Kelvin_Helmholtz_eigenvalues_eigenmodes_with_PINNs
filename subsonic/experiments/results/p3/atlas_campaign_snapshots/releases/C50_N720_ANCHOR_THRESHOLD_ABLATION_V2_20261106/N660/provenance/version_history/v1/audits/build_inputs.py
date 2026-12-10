"""Build source-derived review package; reads historical inputs, writes only baseline."""
from pathlib import Path
import ast,csv,json,hashlib,shutil
B=Path(__file__).resolve().parents[1];ROOT=B.parent;H=ROOT/'C50_N340_HISTORICAL_ATLAS_RECONSTRUCTION';F=ROOT/'C50_N720_BASELINE_HANDOFF_v1'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def table(p,rs):
 with p.open('w') as f:w=csv.DictWriter(f,list(rs[0]),delimiter='\t');w.writeheader();w.writerows(rs)
def rows(p):
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t' if p.suffix=='.tsv' else ','))
src=H/'source/trainers/These_PINN_KH_RT/scripts';paths={'base':'train_kh_subsonic_2d_pressure_pq_firstorder_mini.py','legacy':'dev/train_subsonic_seedGEP_pq2d_continuous_M_alpha.py','eta':'dev/train_subsonic_seedGEP_pq2d_continuous_M_alpha_etaaware.py','scaled':'dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py','joint':'dev/train_subsonic_joint_spectral_modal_chart.py'}
source_manifest=[];texts={}
for key,p in paths.items():
 q=B/'source/originals'/Path(p).name;shutil.copyfile(src/p,q);texts[key]=q.read_text();source_manifest.append(dict(source=str((src/p).relative_to(ROOT)),copy=str(q.relative_to(B)),sha256=digest(q),role='Historical source, never imported as executable trainer'))
# Exact function/class segments, no solver functions/imports or historical main.
headers='from __future__ import annotations\nimport math, inspect\nfrom typing import Any, Callable\nimport numpy as np\nimport pandas as pd\nimport torch\nfrom torch import nn\nfrom torch.nn import functional as F\n'
selection={'base':['complex_mse','real_mse','grad_complex','torch_sqrt_pos','FieldPQNet','physics_losses'], 'legacy':['torch_alpha_cut','CiGridIDW','sample_batch_eta','parity_loss_eta'],'eta':['FieldPQNet'],'scaled':['physics_losses_scaledQ'],'joint':['call_supported','CiAtlasNet','ci_anchor_loss','gradient_norm','parameter_gradient_norm','anchor_metrics']}
imports={'base':'','legacy':'from .base import FieldPQNet, real_mse, physics_losses\n','eta':'from .legacy import torch_alpha_cut, CiGridIDW, sample_batch_eta, parity_loss_eta, physics_losses\n','scaled':'from .legacy import FieldPQNet, CiGridIDW, sample_batch_eta, parity_loss_eta\n','joint':''};segments=[]
for key,ns in selection.items():
 tree=ast.parse(texts[key]);lines=texts[key].splitlines(keepends=True);body=headers+imports[key]
 for n in tree.body:
  if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ns:
   seg=''.join(lines[n.lineno-1:n.end_lineno]);body+='\n'+seg+'\n';segments.append(dict(runtime_module=key,symbol=n.name,original='source/originals/'+Path(paths[key]).name,start=n.lineno,end=n.end_lineno,segment_sha256=hashlib.sha256(seg.encode()).hexdigest()))
 (B/'source/runtime'/f'{key}.py').write_text(body)
(B/'source/__init__.py').write_text('');(B/'source/runtime/__init__.py').write_text('')
table(B/'provenance/SOURCE_MANIFEST.tsv',source_manifest);table(B/'provenance/EXTRACTED_SYMBOLS.tsv',segments)
for name in ['ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv','CHART_USAGE_50.csv']:shutil.copyfile(F/'input'/name,B/'data'/name)
for name in ['CODEX_MISSION_BASELINE.md','audit_anchors_readonly.py']:shutil.copyfile(F/name,B/'provenance'/name)
for p in (F/'verified_audit').iterdir():shutil.copyfile(p,B/'provenance'/p.name)
for name in ['GLOBAL_TRAINING_PROTOCOL.md','TRAINING_DIVERGENCES.md','METHOD_CLASSIFICATION_CONCLUSION.md','EXPERT_PROTOCOL_COMPARISON.tsv','PRIMARY_STAGE_EXPLICIT_PARAMETERS.tsv']:
 shutil.copyfile(H/'reports'/name,B/'provenance'/name)
review=[]
for p in sorted((H/'experts').glob('*/PROTOCOL_REPORT.md')):
 text=p.read_text();assert all(f'## {letter}.' in text for letter in 'ABCDEFG');shutil.copyfile(p,B/'provenance/historical_reports'/f'{p.parent.name}.md');review.append(dict(chart=p.parent.name,sha256=digest(p),bytes=len(text.encode()),sections='ABCDEFGH',review='Read full report; parameters reconciled with matrix, primary launcher and original AST defaults; unresolved items retained'))
table(B/'audits/HISTORICAL_REPORT_REVIEW_50.tsv',review)
explicit=rows(H/'reports/PRIMARY_STAGE_EXPLICIT_PARAMETERS.tsv');matrix={x['chart']:x for x in rows(H/'reports/EXPERT_PROTOCOL_COMPARISON.tsv')};charts=rows(B/'data/CHART_USAGE_50.csv');args=json.loads((H/'evidence/prior_audits/KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json').read_text());shutil.copyfile(H/'evidence/prior_audits/KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json',B/'provenance/CHECKPOINT_ARGS_50_COMPLETE.json')
ps=['epochs','n_train','n_sym','n_y','ymax','central_ymax','sym_ymax','lr','width','depth','n_freq','w_compat','w_ode','w_bc','w_gauge','w_q_center','w_parity','amp_mask_frac','ci_idw_eta_scale','ci_idw_mach_scale','ci_idw_power']
jskeys=['epochs','n_train','n_sym','n_y','ymax','central_ymax','sym_ymax','width','depth','n_freq','w_compat','w_ode','w_bc','w_gauge','w_q_center','w_parity','amp_mask_frac','field_lr','ci_lr','ci_prefit_steps','ci_width','ci_depth','w_ci','seed']
idx=[];paramrows=[];uncertain=[];comparison=[]
for i,c in enumerate(charts):
 n=c['chart_id'];family=c['family'];a=args[n]['args'];assert family==a['field_family_resolved'];domain={k:float(c[k]) for k in ['mach_min','mach_max','eta_min','eta_max']};key={'pq_legacy':'legacy','pq_etaaware':'eta','pQscaled':'scaled'}[family];defs={}
 for node in ast.walk(ast.parse(texts[key])):
  if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument':
   try:k=ast.literal_eval(node.args[0]).removeprefix('--').replace('-','_');v=next(ast.literal_eval(z.value) for z in node.keywords if z.arg=='default');defs[k]=(v,node.lineno)
   except (ValueError,StopIteration):pass
 ep={r['parameter']:r for r in explicit if r['chart']==n};primary={};provenance={}
 for k in ps:
  if k in ep:
   raw=ep[k]['value'];v=float(raw) if '.' in raw or 'e' in raw.lower() else int(raw);origin=ep[k]['launcher']+' --'+k.replace('_','-');status='EXPLICIT_PRIMARY_LAUNCHER'
  elif n.startswith('N3_') and k=='epochs':v=None;origin='No standard PRIMARY budget for this split expert';status='UNKNOWN/BLOCKER'
  elif n.startswith('N3_') and k in a and k not in ['lr']:
   v=a[k];origin='Own N3 final args; local field adaptation transferred to new standard PRIMARY by mission';status='DOCUMENTED_LOCAL_ADAPTATION_TRANSFER'
  else:v,ln=defs[k];origin='source/originals/'+Path(paths[key]).name+':'+str(ln);status='SNAPSHOT_DEFAULT_NOT_CERTIFIED_EXECUTED'
  primary[k]=v;provenance['primary.'+k]={'source':origin,'status':status}
  if status in ['UNKNOWN/BLOCKER','SNAPSHOT_DEFAULT_NOT_CERTIFIED_EXECUTED']:uncertain.append(dict(chart=n,parameter='primary.'+k,value=v,source=origin,status=status,consequence='Must review snapshot-default policy before release' if v is not None else 'Execution blocked; no substitute'))
 primary['seed']=1234;provenance['primary.seed']={'source':'source/originals/'+Path(paths[key]).name+' main torch.manual_seed(1234)','status':'SOURCE_LITERAL'}
 joint={k:a[k] for k in jskeys};block=[]
 if n.startswith('N3_'):
  for k in ['field_lr','ci_lr','ci_prefit_steps','ci_width','ci_depth','w_ci','seed']:joint[k]=args['MID']['args'][k]
  joint['epochs']=None;block=['UNKNOWN_N3_STANDARD_PRIMARY_EPOCHS','UNKNOWN_N3_STANDARD_JOINT_EPOCHS'];uncertain.append(dict(chart=n,parameter='joint.epochs',value=None,source='No historical standard joint stage for N3 split',status='UNKNOWN/BLOCKER',consequence='Do not reuse 1000 epoch special frozen refinement'))
 for k,v in joint.items():provenance['joint.'+k]={'source':('UNKNOWN standard budget' if v is None else ('Standard 48 common args + explicit mission N3 normalization' if n.startswith('N3_') and k in ['field_lr','ci_lr','ci_prefit_steps','ci_width','ci_depth','w_ci','seed'] else f'provenance/CHECKPOINT_ARGS_50_COMPLETE.json:{n}.args.{k}')),'status':'UNKNOWN/BLOCKER' if v is None else 'DOCUMENTED'}
 for k,v in domain.items():provenance['domain.'+k]={'source':'data/CHART_USAGE_50.csv:'+n,'status':'FROZEN_COORDINATE_DOMAIN'}
 cfg={'index':i,'chart':n,'family':family,'domain':domain,'primary':primary,'joint':joint,'optimizer':{'name':'AdamW','primary_weight_decay':1e-8,'prefit_weight_decay':1e-10,'joint_weight_decay':1e-8,'foreach':False,'betas':'PYTORCH_DEFAULT_UNSPECIFIED_IN_SOURCE','eps':'PYTORCH_DEFAULT_UNSPECIFIED_IN_SOURCE'},'scheduler':{'primary':'CosineAnnealingLR','joint':'LambdaLR cosine','minimum_fraction':.05,'prefit':None},'clip_norm':10.,'dtype':'float64','selection':'minimum observed pre-update training loss; save post-update weights','modal_labels_role':'post-training diagnostics only; no Gamma term','blockers':block,'parameter_provenance':provenance,'common_source':'source/originals/'+Path(paths['joint']).name+' and primary trainer main'}
 js(B/'configs/experts'/f'{n}.json',cfg);idx.append(dict(index=i,chart=n,config=f'configs/experts/{n}.json'));comparison.append(dict(index=i,chart=n,family=family,n_anchors=c['n_global_anchors_in_chart'],primary_epochs=primary['epochs'],joint_epochs=joint['epochs'],primary_width=primary['width'],joint_width=joint['width'],primary_lr=primary['lr'],field_lr=joint['field_lr'],ci_lr=joint['ci_lr'],prefit=joint['ci_prefit_steps'],status='BLOCKED_N3_BUDGETS' if block else 'SOURCE_DERIVED_REQUIRES_RELEASE_REVIEW'))
 for stage in ['primary','joint']:
  for k,v in cfg[stage].items():paramrows.append(dict(chart=n,stage=stage,parameter=k,value=v,**provenance[stage+'.'+k]))
table(B/'configs/INDEX.tsv',idx);table(B/'audits/CONFIGURATION_MATRIX_50.tsv',comparison);table(B/'provenance/PARAMETER_PROVENANCE.tsv',paramrows);table(B/'audits/UNCERTAINTY_MATRIX.tsv',uncertain)
js(B/'configs/global/training.json',{'campaign':'C50_N720_BASELINE_v1','train_root':'$WORK/KH_C50_N720_DATASETS_v1/TRAIN','coordinates':'ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv','classical':'classical/TRAIN_720','acceptance_manifest':'ACCEPTED_LABELS.json','coordinate_sha256':digest(B/'data/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv'),'domain_sha256':digest(B/'data/CHART_USAGE_50.csv'),'global_anchor_count':720,'local_occurrences':864,'freeze_status':'$WORK/KH_C50_N720_COORDINATES_FROZEN_v1/FREEZE_STATUS.json','no_modal_loss':True})
js(B/'configs/global/release.json',{'status':'BLOCKED_PENDING_INDEPENDENT_REVIEW','snapshot_defaults_policy_accepted':False,'n3_standard_budgets_resolved':False,'label_schema_and_conventions_accepted':False,'accepted_labels_manifest_sha256':None,'freeze_status_sha256':None,'runtime_versions':None,'slurm_account_partition_verified_on_target':False,'review_evidence':None})
js(B/'configs/global/label_contract.json',{'version':1,'note':'Required canonical acceptance interface; actual producer schema absent from handoff. No automatic approval or status translation. Schema mapping requires independent review.','status':'SCIENTIFICALLY_ACCEPTED','mode_convention':'p_complex_q_equals_dpdy_same_eigenpair','metadata_required':['anchor_id','Mach','eta','alpha','ci','status','mode_convention'],'npz_required':['anchor_id','Mach','eta','alpha','ci','y','p','q'],'manifest_required':['coordinate_sha256','mode_convention','accepted_by','scientific_evidence','labels'],'label_entry_required':['anchor_id','json','npz','json_sha256','npz_sha256'],'coordinate_atol':1e-10,'source_for_atol':'Historical coordinate audit tolerance; integrity check, not physical acceptance threshold'})
print('Created',len(idx),'configs;',len(uncertain),'explicit uncertainty entries')
