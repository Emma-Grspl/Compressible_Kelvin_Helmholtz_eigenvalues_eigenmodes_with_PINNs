#!/usr/bin/env python3
"""Freeze the independent P2 reference suite. No numerical solver or model access."""
import argparse,csv,hashlib,json,math,shutil
from collections import Counter
from pathlib import Path
import numpy as np

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p): return json.loads(Path(p).read_text())
def manifest(p):
    lines=Path(p).read_text().splitlines(); d={}
    for l in lines:
        h,n=l.split(maxsplit=1);need(n not in d,'duplicate '+n);d[n]=h
    return d
def check(d):
    for n,h in manifest(d/'SHA256SUMS').items(): need(sha(d/n)==h,'SHA '+n)
def table(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with open(p,'x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(p,r):p.write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+'\n')
GRID=np.linspace(-12,12,241)
def fields(y,p,q,mask,peak):
    need(np.array_equal(y,GRID),'grid');need(p.shape==q.shape==mask.shape==(241,),'shape');need(np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(peak) and peak>0,'field finite');need(np.array_equal(mask,np.abs(p)>=.02*peak) and mask.sum()>=32,'mask');return p,q,mask,float(peak)
def subcheck(r,m):
    need(r['numerically_certified'] and r['residual_norm']<=1e-8 and r['cr']==0 and r['ci']>0,'SUB root');need(m['provisional_modal_pass'] and all(m['checks'].values()) and m['nominal_strict_rel_l2']<=1e-3 and m['nominal_mismatch']<=1e-6 and m['strict_mismatch']<=1e-6,'SUB mode');need(r['ci']==m['ci'] and r['cr']==m['cr'],'SUB eigenpair')
def supcheck(r):
    need(r['root']['ci']>0 and r['root']['cr']>=-1e-9,'SUP branch representative');need(set(r['spectral'])=={'box_L50','box_L60','strict_L50_refined'},'SUP levels');need(all(v['solution']['accepted'] and v['solution']['residual']<=1e-8 for v in r['spectral'].values()),'SUP root');need(all(max(v['delta_ci'],v['delta_cr'])<=1e-7 for v in r['refinement'].values()),'SUP refinement');m=r['modal'];need(m['nominal_strict_p_rel_l2_core']<=1e-3,'SUP mode comparison');need(set(m['metadata'])=={'modal_nominal','modal_strict'},'SUP modal levels');need(all(v['gamma_mismatch_at_match']<=1e-6 and min(v['mu_left'],v['mu_right'])>0 and max(v['left_far_amplitude'],v['right_far_amplitude'])<=1e-5 for v in m['metadata'].values()),'SUP mode certificate');need(all(v['ci']==r['root']['ci'] and v['cr']==r['root']['cr'] for v in m['metadata'].values()),'SUP eigenpair')
def main():
    ap=argparse.ArgumentParser();
    for k in ('sub','sup','recovery','review-plan','geometry','registry','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args(); out=a.out;need(not out.exists(),'refusing overwrite');
    for d in (a.sub,a.sup,a.recovery,a.geometry):check(d)
    pl=readj(a.review_plan);need(sha(a.review_plan)==readj(a.recovery/'PREFLIGHT.json')['plan_sha256'],'recovery plan hash');recplans={x['target_id']:x for x in pl['targets']};need(len(recplans)==43,'recovery population')
    out.mkdir(); (out/'PROVENANCE').mkdir(); (out/'AMBIGUOUS').mkdir();rows=[];aud=[];sources={};allfields={};unresolved=set();stats={}
    for reg,d,geom in [('SUB',a.sub,'SUBSONIC'),('SUP',a.sup,'SUPERSONIC')]:
        need(sha(d/'ORIGINAL_SHA256SUMS')==pl['sources'][reg]['original_manifest_sha256'] and sha(d/'PLAN.json')==pl['sources'][reg]['plan_sha256'],'original provenance '+reg)
        plan={t['target_id']:t for t in readj(d/'PLAN.json')};orig={};
        for l in (d/'RESULTS.jsonl').read_text().splitlines():
            x=json.loads(l);tid=x.get('target_id',x.get('target',{}).get('target_id'));need(tid not in orig,'duplicate receipt');orig[tid]=x
        receipts={r['target_id']:r for r in table(d/'MODE_EXPORT_RECEIPTS.csv')};geo={r['target_id']:r for r in table(a.geometry/f'P2_{geom}_GEOMETRY_CHECKED_1000.csv')};need(set(plan)==set(orig)==set(receipts)==set(geo) and len(geo)==1000,'population '+reg)
        man=manifest(d/'ORIGINAL_SHA256SUMS');z=dict(np.load(d/'REFERENCE_COMMON241.npz',allow_pickle=False));idx={str(t):i for i,t in enumerate(z['target_id'])};need(len(idx)==len(z['target_id']),'duplicate mode');
        for tid,t in sorted(plan.items()):
            o=orig[tid];r=receipts[tid];g=geo[tid];need(o['independent_of_pinn'] and r['batch_sha256']==man[r['batch']] and r['status']==o['status'],'receipt '+tid)
            need((o['target'] if reg=='SUB' else o['P2_target'])==t,'target '+tid)
            for k in ('Mach','alpha')+ (('eta',) if reg=='SUB' else ()):need(math.isclose(float(g[k]),float(t[k]),rel_tol=0,abs_tol=2e-15),'geometry '+tid)
            hist=None;selected=None;f=None;source='V1';tier='HISTORICAL_GUARD';original=o['status'];reason='';receipt=r['receipt_sha256'];res=None;comparison=None;agree_n=None;disagree_n=None;guard=None;candidate_index=None
            if original=='LOCAL_BRANCH_SCREEN_PASS':
                need(tid in idx,'missing mode '+tid);i=idx[tid];f=fields(z['y'],z['p'][i],z['q'][i],z['mask'][i],z['native_p_max'][i]);
                if reg=='SUB':
                    selected=o['strict']['L40'];subcheck(selected,o['strict_modal']);need(o['strict']['historical_compatible'] and o['strict']['witness_delta_ci']<=1e-6,'SUB branch');res=selected['residual_norm'];comparison=o['strict_modal']['nominal_strict_rel_l2'];agree_n=2;disagree_n=0;hist=o['historical']['ci'][2]
                else:
                    selected=o['root'];supcheck(o);need(o['historical_production_screen']=='SCREEN_PASS' and len(o['continuation_agreement'])==2 and all(v['delta_ci']<=1e-7 and v['delta_cr']<=1e-7 and v['relative_ci']<=.005 for v in o['continuation_agreement']),'SUP branch');res=max(v['solution']['residual'] for v in o['spectral'].values());comparison=o['modal']['nominal_strict_p_rel_l2_core'];agree_n=2;disagree_n=0;guard=True
            else:
                source='RECOVERY_V2';item=recplans[tid];rd=a.recovery/tid;v=readj(rd/'RESULT.json');need(v['target']==t==item['target'] and v['original_status']==original and item['original_receipt']==o and item['original_receipt_sha256']==v['original_receipt_sha256']==receipt and v['independent_of_pinn'] and v['no_replacement'],'recovery receipt '+tid)
                for name,h in v['files'].items():need(sha(rd/name)==h,'candidate file '+name)
                for w in item['additional_witnesses']:
                    wo=orig[w['id']];wr=receipts[w['id']];root=wo['strict']['L40'] if reg=='SUB' else wo['root'];need(wo['status']=='LOCAL_BRANCH_SCREEN_PASS' and wr['receipt_sha256']==w['receipt_sha256'] and root['ci']==w['ci'] and root['cr']==w['cr'],'witness '+tid)
                cs=[c for c in v['candidates'] if c['screen_pass']];need(cs,'no candidates '+tid);checked=[]
                for c in cs:
                    root=c['root'];fn=rd/c['mode'];m=np.load(fn,allow_pickle=False);ff=fields(m['y'],m['p'],m['q'],m['mask'],m['native_p_max']);need(float(m['cr'])==root['cr'] and float(m['ci'])==root['ci'],'candidate mode root');
                    if reg=='SUB':subcheck(root,c['modal']);res0=root['residual_norm'];comp0=c['modal']['nominal_strict_rel_l2']
                    else:supcheck(c['production']);need(c['production']['status']=='SCREEN_PASS','SUP candidate');res0=max(x['solution']['residual'] for x in c['production']['spectral'].values());comp0=c['production']['modal']['nominal_strict_p_rel_l2_core']
                    ag=[]
                    for tr in v['tracks']:
                        if tr['endpoint'] is None:continue
                        e=tr['endpoint'];dr=abs(e['cr']-root['cr']);di=abs(e['ci']-root['ci']);ag.append(dr<=1e-7 and di<=(1e-6 if reg=='SUB' else 1e-7) and (reg=='SUB' or di/max(abs(root['ci']),1e-12)<=.005))
                    need(sum(ag)==c['n_agree'] and len(ag)-sum(ag)==c['n_disagree'],'agreement '+tid)
                    historical_agree=sum(1 for tr,a0 in zip([tr for tr in v['tracks'] if tr['endpoint'] is not None],ag) if a0 and tr['witness']['source']=='HISTORICAL_CLASSICAL')
                    guard0=None if reg=='SUB' else abs(complex(root['cr'],root['ci'])-complex(t['seed_cr'],t['seed_ci']))<=.025
                    need(reg=='SUB' or guard0==c['original_guard_pass'],'guard '+tid)
                    aud.append(dict(target_id=tid,candidate_index=c['candidate_index'],cr=root['cr'],ci=root['ci'],residual=res0,modal_relative_error=comp0,agree=sum(ag),disagree=len(ag)-sum(ag),historical_agree=historical_agree,original_guard_pass=guard0,mode_sha256=sha(fn)))
                    checked.append((c,ff,res0,comp0,historical_agree,guard0))
                if v['status']=='MULTIPLE_NUMERIC_CANDIDATES_REVIEW':
                    need(tid=='P2_SUP_0571' and len(cs)==2 and abs(complex(cs[0]['root']['cr'],cs[0]['root']['ci'])-complex(cs[1]['root']['cr'],cs[1]['root']['ci']))>1e-6,'unexpected multiplicity');tier='UNRESOLVED_MULTIPLE_ROOTS';reason='two distinct certified roots; no primary label';unresolved.add(tid);shutil.copyfile(rd/'RESULT.json',out/'AMBIGUOUS'/'RESULT.json');
                    for c in cs:shutil.copyfile(rd/c['mode'],out/'AMBIGUOUS'/c['mode'])
                else:
                    need(v['status']=='CONSISTENT_CANDIDATE_REVIEW','review status');need(max(abs(complex(c['root']['cr'],c['root']['ci'])-complex(cs[0]['root']['cr'],cs[0]['root']['ci'])) for c in cs)<=1e-6,'distinct candidate roots');supported=[a0 for a0 in checked if a0[0]['n_agree']>=2 and a0[0]['n_disagree']==0 and a0[4]>=1 and (reg!='SUB' or a0[0]['historical_R2_delta_ci']<=1e-4)];need(supported,'no supported candidate '+tid)
                    c,f,res,comparison,_,guard=min(supported,key=lambda a0:a0[0]['candidate_index']);selected=c['root'];candidate_index=c['candidate_index'];agree_n=c['n_agree'];disagree_n=c['n_disagree'];hist=o['historical']['ci'][2] if reg=='SUB' else None;receipt=sha(rd/'RESULT.json');
                    if reg=='SUP' and not guard:tier='EXTENDED_CONTINUATION';reason='historical predictor distance >0.025; >=2 agreeing endpoints including historical witness; zero disagreeing endpoints'
            if selected is not None:allfields[tid]=f
            rows.append(dict(target_id=tid,regime=reg,Mach=t['Mach'],alpha=t['alpha'],eta=t.get('eta'),cr=None if selected is None else selected['cr'],ci=None if selected is None else selected['ci'],historical_R2_ci=hist,reference_status=tier,scoring_primary=int(selected is not None),scoring_conservative=int(tier=='HISTORICAL_GUARD'),source=source,original_status=original,candidate_index=candidate_index,continuations_agree=agree_n,continuations_disagree=disagree_n,original_sup_guard_pass=guard,spectral_residual=res,modal_refinement_error=comparison,receipt_sha256=receipt,reason=reason))
        stats[reg]=dict(Counter(r['reference_status'] for r in rows if r['regime']==reg));sources[reg]={'compact_manifest_sha256':sha(d/'SHA256SUMS'),'original_manifest_sha256':sha(d/'ORIGINAL_SHA256SUMS'),'original_plan_sha256':sha(d/'PLAN.json'),'receipts_sha256':sha(d/'MODE_EXPORT_RECEIPTS.csv')}
        shutil.copyfile(d/'SHA256SUMS',out/'PROVENANCE'/f'{reg}_COMPACT_SHA256SUMS');shutil.copyfile(d/'ORIGINAL_SHA256SUMS',out/'PROVENANCE'/f'{reg}_ORIGINAL_SHA256SUMS')
    need(stats=={'SUB':{'HISTORICAL_GUARD':1000},'SUP':{'HISTORICAL_GUARD':988,'EXTENDED_CONTINUATION':11,'UNRESOLVED_MULTIPLE_ROOTS':1}},str(stats));need(len(allfields)==1999 and len(rows)==2000 and unresolved=={'P2_SUP_0571'},'final population');
    write(out/'REFERENCE_POINTWISE.csv',rows);write(out/'RECOVERY_CANDIDATE_AUDIT.csv',aud)
    for reg in ('SUB','SUP'):
        rr=[r for r in rows if r['regime']==reg and r['scoring_primary']];ff=[allfields[r['target_id']] for r in rr];np.savez_compressed(out/f'{reg}_REFERENCE_COMMON241.npz',target_id=np.array([r['target_id'] for r in rr]),y=GRID,p=np.array([f[0] for f in ff]),q=np.array([f[1] for f in ff]),mask=np.array([f[2] for f in ff]),native_p_max=np.array([f[3] for f in ff]),cr=np.array([r['cr'] for r in rr]),ci=np.array([r['ci'] for r in rr]))
    registry=table(a.registry);need(len(registry)==501 and len({(r['regime'],r['configuration'],r['chart']) for r in registry})==501,'registry');shutil.copyfile(a.registry,out/'PROVENANCE'/'FROZEN_MODEL_REGISTRY.csv');
    for g in ('SUBSONIC','SUPERSONIC'):shutil.copyfile(a.geometry/f'P2_{g}_GEOMETRY_CHECKED_1000.csv',out/'PROVENANCE'/f'P2_{g}_GEOMETRY_CHECKED_1000.csv')
    dump(out/'RELEASE.json',dict(status='FROZEN_LOCAL_BRANCH_SCREEN_REFERENCE_SUITE',n_coordinates=2000,n_primary=1999,n_conservative=1988,counts=stats,unresolved=sorted(unresolved),source_manifests=sources,recovery_manifest_sha256=sha(a.recovery/'SHA256SUMS'),review_plan_sha256=sha(a.review_plan),model_registry_sha256=sha(a.registry),scientific_solver_calls=0,neural_inferences=0,no_replacement=True,global_branch_identity_proven=False,policy='Primary: local continuation supported, including 11 SUP guard extensions; conservative: exclude 11 SUP extensions. Multiple-root case excluded from scientific scoring, retained for inference and diagnostics. All 2000 coordinates stay frozen.'))
    shutil.copyfile(Path(__file__),out/'freeze_reference.py');
    print(json.dumps(readj(out/'RELEASE.json'),indent=2))
if __name__=='__main__':main()
