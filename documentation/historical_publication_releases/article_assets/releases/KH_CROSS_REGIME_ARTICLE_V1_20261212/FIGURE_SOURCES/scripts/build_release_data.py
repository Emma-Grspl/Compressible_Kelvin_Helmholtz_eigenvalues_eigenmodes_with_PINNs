#!/usr/bin/env python3
"""Static release builder: archived data aggregation and documentation only."""
import csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path('/Users/emma.grospellier/Documents/ARTICLE_KH')
REL=ROOT/'article_assets/releases/KH_CROSS_REGIME_ARTICLE_V1_20261212'
P3=ROOT/'documentation/cross_regime_audit/PHASE_3_FINAL_RECONCILIATION'
SUB=ROOT/'subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210'
CLOSE=ROOT/'subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_PROTOCOL_CLOSEOUT_V1_20261211'
MULTI=ROOT/'documentation/cross_regime_audit/P4_RANDOM_MULTISTART_NUMERIC_STOP_V2'
SUP=ROOT/'supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1'
SUPSH=ROOT/'supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv'

def rows(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def yes(v):return str(v).lower() in ('true','1','yes')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def wr(p,s):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s.rstrip()+'\n',encoding='utf-8')
def js(p,o):wr(p,json.dumps(o,indent=2,ensure_ascii=False,sort_keys=True))
def csvw(p,fields,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(data)
def esc(x):
    s=str(x)
    for a,b in [('\\','\\textbackslash{}'),('_','\\_'),('%','\\%'),('&','\\&'),('#','\\#')]:s=s.replace(a,b)
    return s
def bundle(base,fields,data,caption,label,main=True):
    csvw(base.with_suffix('.csv'),fields,data)
    wr(base.with_suffix('.md'),'| '+' | '.join(fields)+' |\n|'+'|'.join(['---']*len(fields))+'|\n'+'\n'.join('| '+' | '.join(str(r.get(k,'')) for k in fields)+' |' for r in data))
    tex=['% Caption is separate.','\\begin{table}[t]','\\centering','\\small','\\begin{tabular}{'+'l'*len(fields)+'}','\\toprule',' & '.join(esc(x) for x in fields)+' \\\\','\\midrule']
    tex+=[' & '.join(esc(r.get(k,'')) for k in fields)+' \\\\' for r in data]
    tex+=['\\bottomrule','\\end{tabular}',f'\\label{{{label}}}','\\end{table}']
    wr(base.with_suffix('.tex'),'\n'.join(tex));wr(REL/'CAPTIONS'/('main' if main else 'supplementary')/(base.name+'.tex'),caption)

def main():
    sd=rows(SUB/'PINN_DIRECT_FROZEN_BY_POINT.csv'); ss=rows(SUB/'PINN_SEEDED_SHOOTING_BY_POINT.csv'); sr=rows(SUB/'RANDOM_SEEDED_SHOOTING_BY_POINT.csv')
    direct={a:rows(SUP/f'POINTWISE_{a}_2000.csv') for a in ('REFERENCE','SEED_2345','SEED_3456')}; shoot=rows(SUPSH); multi=rows(MULTI/'NUMERIC_STOP_SUMMARY_6_PERMUTATIONS.csv')
    raw_random=rows(SUB/'RANDOM_SEEDED_SHOOTING_BY_POINT.csv'); random_lookup={(r['test_id'],r['config']):r for r in raw_random}; test_ids=sorted({r['test_id'] for r in raw_random}); multi_budget=[]
    for summary in multi:
        order=summary['order']; seeds=order.split('-')
        for budget in (1,2,3):
            attempts=accepted=joint=0; spectral_seconds=0.0; objective_calls=0
            for tid in test_ids:
                selected=None
                for seed in seeds[:budget]:
                    q=random_lookup[(tid,seed)]; attempts+=1; spectral_seconds+=float(q['solve_total_s']); objective_calls+=int(float(q['objective_calls']))
                    if yes(q['root_certified']) and yes(q['modal_numeric_C1_pass']): selected=q; break
                if selected is not None:
                    accepted+=1; joint+=yes(selected['joint_success'])
            multi_budget.append({'order':order,'budget':budget,'n_points':2000,'attempts_used':attempts,'mean_attempts_per_point':f'{attempts/2000:.4f}','accepted_roots_and_modes':accepted,'joint_success':joint,'joint_rate_pct':f'{100*joint/2000:.4f}','spectral_seconds_used':f'{spectral_seconds:.6f}','objective_calls_used':objective_calls,'modal_seconds_available':'N/A'})
    counts={'sub_direct':sum(yes(r['joint_success']) for r in sd),'sub_seeded':sum(yes(r['joint_success']) for r in ss),'sub_random':sum(yes(r['joint_success']) for r in sr),'sup_direct':sum(yes(r['joint_pass']) for q in direct.values() for r in q),'sup_seeded':sum(yes(r['joint_pass']) for r in shoot if r['method']=='PINN_SEEDED_SHOOTING'),'sup_random':sum(yes(r['joint_pass']) for r in shoot if r['method']=='RANDOM_SHOOTING')}
    assert counts=={'sub_direct':17878,'sub_seeded':17991,'sub_random':4580,'sup_direct':5602,'sup_seeded':5847,'sup_random':3079}
    assert all(int(r['accepted_roots'])==1954 and int(r['joint_success_after_selection'])==1953 for r in multi)

    matrix=[
    {'level':'ODE and matching residual','subsonic':'Riccati; [Delta kappa, Delta q]','supersonic':'same source SHA 655695d1...','status':'IDENTICAL_CORE'},
    {'level':'integrator','subsonic':'DOP853','supersonic':'DOP853','status':'IDENTICAL'},
    {'level':'optimizer','subsonic':'TRF, jac=3-point, scalar log(ci)','supersonic':'TRF, jac=3-point, (cr,ci)','status':'DIMENSION_ADAPTED'},
    {'level':'fallback policy','subsonic':'five starts; first certified','supersonic':'five starts; first certified','status':'IDENTICAL_POLICY'},
    {'level':'spectral domain','subsonic':'cr=0; 1e-12<ci<=1','supersonic':'cr>=0; 1e-12<ci<=0.20','status':'PHYSICAL_BRANCH_ADAPTATION'},
    {'level':'fresh root residual','subsonic':'<=1e-8','supersonic':'<=1e-8','status':'IDENTICAL_THRESHOLD'},
    {'level':'modal reconstruction','subsonic':'nominal/strict; fixed root','supersonic':'nominal/strict; fixed root','status':'SAME_PRINCIPLE'},
    {'level':'modal mismatch','subsonic':'both <=1e-6','supersonic':'both <1e-6','status':'LITERAL_INEQUALITY_DIFF'},
    {'level':'nominal/strict pressure','subsonic':'aligned rel-L2 <=1e-3','supersonic':'aligned rel-L2 <1e-3','status':'LITERAL_INEQUALITY_DIFF'},
    {'level':'decay/far-field','subsonic':'four mu>0; amplitude <=1e-5','supersonic':'four mu>0; amplitude <1e-5','status':'SAME_PRINCIPLE_LITERAL_DIFF'},
    {'level':'scientific spectral score','subsonic':'ci and alpha ci','supersonic':'cr, ci and alpha ci','status':'DIMENSION_ADAPTED'},
    {'level':'scientific modal score','subsonic':'Ep, Op, Oq on 241 points','supersonic':'same thresholds and grid','status':'HARMONIZED'}]
    csvw(P3/'NUMERICAL_CERTIFIERS_MATRIX.csv',list(matrix[0]),matrix)
    wr(P3/'NUMERICAL_CERTIFIERS_EXACT_COMPARISON.md',"""# Exact comparison of the numerical certifiers

## Verdict

The releases share the Riccati/DOP853 core, the normalized complex matching residual, TRF with a central three-point Jacobian, five fallbacks, first-certified stopping, a freshly evaluated residual threshold of `1e-8`, and fixed-root nominal/strict reconstruction. They are not complete logical copies: the subsonic branch fixes `c_r=0`, optimizes one variable, allows `c_i<=1`, and bundles fixed-root spectral checks; the supersonic branch optimizes `(c_r,c_i)`, selects `c_r>=0`, and uses `c_i<=0.20`. The modal wrappers also use non-strict inequalities in C1 and strict inequalities in the supersonic runtime.

## Verified sources and functions

- `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted/code/kh_sub_shooting_1d.py`, `solve_one`, SHA `d4e51272fa5eb70e4cd828c2b959e72c7f687435a3978474174ebed03bc1bad0`.
- `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted/code/kh_sub_modal_fixedroot_v1_1.py`, `reconstruct_one`, SHA `b7345620b58ed9a14c3bf07a7238897e5bf6afaf06539b4f804638bbc48e2118`.
- `supersonic/benchmarks/shooting/PIPELINE/p1_riccati_physical_v1.py`, SHA `655695d1fe44b2fd6094292cc587371674a7fc9029751d94943135d93fcad8cf`.
- `supersonic/.../S4AB_ABLATION_N130_JOINT_REF2000_V1_20261113/code/s4ab_joint_ref2000_v2.py`, `classical_mode`, SHA `d725ae...`, pinned by `MODAL_PLAN.json`.

Archived supersonic discrepancies are below `1.32e-5` against the `1e-3` limit and archived root residuals are below `9.83e-9`; there is no observed equality-boundary case. Complete raw C1 far-field magnitudes were not persisted, so full casewise literal equivalence is not established. `c_r>=0` is an archived numerical branch-selection rule, not a universal admissibility theorem. The eight C1 checks certify a numerical reconstruction; they are not S8, which is reference-based scientific scoring.
""")
    wr(P3/'COMMON_MODAL_MASK_AUDIT.md',"""# Common modal mask audit

The frozen scientific rule uses 241 equispaced points on `[-12,12]`, `|p_ref| >= 0.02 max|p_ref|`, at least 32 points, one complex pressure alignment factor, and thresholds `E_p<=0.35`, `O_p>=0.90`, `O_q>=0.80`. The subsonic shooting closeout and both supersonic paths normalize the cutoff by the native reference maximum. The final subsonic direct loader uses the interpolated common-grid maximum. This residual definition difference cannot be recomputed casewise because the 18,000 direct profiles were not archived.

Nevertheless, all 18,000 direct classifications were rescored on the common grid with zero changes, and the 24,000 shooting closeout records zero changes among initially scorable cases. The 10,257 initially unscorable cases reflected limited reference support, not shooting failures. Fixed-root reference extension scored all of them without changing any prior classification. Of 24,000 attempts, 1,419 have no certified root; 22,581 roots/modes are available; 22,571 pass jointly (12,314 immediate plus 10,257 extended), leaving 10 spectral scientific failures.

**Status:** frozen classifications verified; literal maximum-convention identity only partially verified.
""")
    timing=[
    {'regime':'subsonic','method':'direct historical','spectral_scope':'routing + spectral inference','modal_scope':'routing + native-grid field inference','threads':'4 Torch; 1 interop','scoring':'excluded','status':'PARTIAL_NOT_COMPARABLE'},
    {'regime':'subsonic','method':'PINN-seeded shooting','spectral_scope':'solve_total_s root phase','modal_scope':'not archived','threads':'historical environment','scoring':'excluded','status':'MODAL_TIMING_MISSING'},
    {'regime':'subsonic','method':'random multistart','spectral_scope':'sum archived solve_total_s','modal_scope':'not archived','threads':'historical environment','scoring':'excluded','status':'SPECTRAL_COST_ONLY'},
    {'regime':'supersonic','method':'direct nearest-anchor','spectral_scope':'warm inference; route preassigned','modal_scope':'241-grid inference','threads':'archived CPU protocol','scoring':'excluded','status':'VALID_WITHIN_SCOPE'},
    {'regime':'supersonic','method':'shooting','spectral_scope':'init/PINN/solve separated','modal_scope':'fixed-root reconstruction timed','threads':'Xeon Gold 6248','scoring':'excluded','status':'VALID_WITHIN_SCOPE'}]
    csvw(P3/'TIMING_SCOPE_COMPARISON.csv',list(timing[0]),timing)
    wr(P3/'AVAILABLE_TIMING_DATA_AUDIT.md',"""# Available timing data audit

The supersonic nearest-anchor direct benchmark is warm CPU, route-preassigned, checkpoint-preloaded and evaluated on 241 modal points; reference scoring is excluded. Supersonic shooting separates initialization, PINN inference, spectral solve and fixed-root modal reconstruction, stopping the modal timer before reference scoring.

The 18,000 subsonic direct records are valid historical three-repeat medians, but they use four Torch threads, include routing and evaluate a variable native grid (about 4,920 points in the archive). Subsonic `solve_total_s` times the spectral root search only; per-point modal durations are absent. Sequential multistart costs are therefore spectral-only sums. These records do not support a homogeneous cross-regime or end-to-end speedup.
""")
    plan="""# Minimal deterministic timing campaign plan — not executed

1. Use one declared CPU model and one physical core; set OMP, MKL and Torch threads to one.
2. Freeze/precompute routes, preload checkpoints, and record loading/routing separately.
3. Use a common 241-point modal grid and identical warm-up/repeat rules; preserve every repeat.
4. Direct PINN: time spectral inference, modal inference and total, excluding TEST scoring.
5. Shooting: time initialization, optional PINN inference, spectral solve, fixed-root modal reconstruction/certification and total, excluding TEST scoring.
6. Cover 18,000 direct subsonic points, 18,000 PINN-seeded points and modal-only timing for the 22,581 archived certified roots in the 24,000-attempt population.
7. Report median, IQR, P95, maximum, total CPU seconds and seconds per joint success with exact conditional populations.
8. Import the measurements into a new release; never overwrite V1.
"""
    wr(P3/'MINIMAL_TIMING_CAMPAIGN_PLAN.md',plan)
    wr(P3/'FINAL_SCIENTIFIC_BLOCKERS.md',"""# Final blockers and readiness split

## Scientific results readiness — READY WITH DOCUMENTED LIMITATIONS

Canonical counts, nearest-anchor provenance, scoring, numerical/scientific separation and the support-limited cases are verified. Manuscript drafting can begin. Avoid claims of complete certifier identity, a continuous branch through `M=1`, identical TEST populations, pristine FIX1 development holdout, or independent replication of the nine configurations/six orders.

## Computational benchmark readiness — NOT CLOSED

Subsonic modal shooting durations and a normalized one-thread, 241-grid direct benchmark are missing. No cross-regime end-to-end speedup or complete multistart cost is publishable from V1.
""")

    phys=[{'regime':'Subsonic','coordinates':'(M, eta); M<1','spectral_unknowns':'ci; cr=0','branch':'temporal subsonic','equation':'pressure/Riccati','observables':'ci, alpha ci, p, dp/dy','far_field':'decay both ends'},{'regime':'Supersonic','coordinates':'(M, alpha); 1<=M<=2 in FIX1','spectral_unknowns':'(cr,ci)','branch':'one selected supersonic branch','equation':'same pressure/Riccati core','observables':'cr, ci, alpha ci, p, dp/dy','far_field':'archived decay/radiation branch'}]
    bundle(REL/'TABLES/main/T01_PHYSICAL_PROBLEMS',list(phys[0]),phys,'Physical and spectral problems. The coordinates $\\eta$ and $\\alpha$ are not identified, and no continuation through $M=1$ is inferred.','tab:physical',True)
    arch=[{'regime':'Subsonic','atlas':'C50/N720 canonical','experts':'50 charts','anchors':'720; sensitivity 680/800','allocations':'chart-dependent','routing':'chart/domain','realizations':'3 per budget'},{'regime':'Supersonic','atlas':'nearest-anchor V1','experts':'17 per realization','anchors':'246 unique','allocations':'358 local','routing':'nearest TRAIN anchor among eligible','realizations':'3; 51 checkpoints'}]
    bundle(REL/'TABLES/main/T02_ARCHITECTURES_ATLASES',list(arch[0]),arch,'Regime-specific atlas designs. Expert counts are not a controlled capacity comparison.','tab:atlases',True)
    bundle(REL/'TABLES/main/T03_NUMERICAL_PROTOCOLS',list(matrix[0]),matrix,'Archived numerical protocols; identity is asserted only where explicitly verified.','tab:protocols',True)
    metrics=[{'metric':'root residual','definition':'fresh complex matching norm','subsonic':'<=1e-8','supersonic':'<=1e-8'},{'metric':'spectral score','definition':'absolute, regularized relative, omega_i','subsonic':'ci only','supersonic':'cr and ci'},{'metric':'pressure relative L2','definition':'single complex alignment','subsonic':'<=0.35','supersonic':'<=0.35'},{'metric':'pressure overlap','definition':'absolute normalized inner product','subsonic':'>=0.90','supersonic':'>=0.90'},{'metric':'physical derivative overlap','definition':'absolute normalized inner product','subsonic':'>=0.80','supersonic':'>=0.80'},{'metric':'grid and mask','definition':'241 points; 2% amplitude; >=32','subsonic':'direct max convention differs residually','supersonic':'native reference max'}]
    bundle(REL/'TABLES/main/T04_SCIENTIFIC_METRICS',list(metrics[0]),metrics,'Scientific metrics, grids, masks and thresholds. Missing quantities are never treated as zero.','tab:metrics',True)
    dc=Counter((int(r['budget']),int(r['seed'])) for r in sd if yes(r['joint_success'])); subres=[{'method':'Direct PINN','budget':f'N{b}','seed':s,'joint':n,'denominator':2000,'rate_pct':f'{n/20:.4f}'} for (b,s),n in sorted(dc.items())]
    subres += [{'method':'Direct PINN pooled','budget':'N680/N720/N800','seed':'3 each','joint':17878,'denominator':18000,'rate_pct':'99.3222'},{'method':'PINN-seeded shooting','budget':'three budgets','seed':'3 each','joint':17991,'denominator':18000,'rate_pct':'99.9500'},{'method':'Random shooting','budget':'independent','seed':'3 random','joint':4580,'denominator':6000,'rate_pct':'76.3333'}]
    bundle(REL/'TABLES/main/T05_SUBSONIC_RESULTS',list(subres[0]),subres,'Frozen subsonic results. The nine direct configurations are budget-by-seed sensitivity cases, not nine independent replicates.','tab:sub',True)
    supres=[]
    for a,q in direct.items():supres.append({'method':'Direct PINN','atlas':a,'spectral':sum(yes(r['s5_pass']) for r in q),'modal':sum(yes(r['modal_pass']) for r in q),'joint':sum(yes(r['joint_pass']) for r in q),'denominator':2000})
    supres += [{'method':'Direct total','atlas':'nearest-anchor','spectral':5611,'modal':5973,'joint':5602,'denominator':6000},{'method':'PINN-seeded shooting','atlas':'nearest-anchor','spectral':'archived S5','modal':'archived S8','joint':5847,'denominator':6000},{'method':'Random shooting','atlas':'routing-independent','spectral':'archived S5','modal':'archived S8','joint':3079,'denominator':6000}]
    bundle(REL/'TABLES/main/T06_SUPERSONIC_RESULTS',list(supres[0]),supres,'Frozen nearest-anchor results. Historical FIX1 routing is retained separately.','tab:sup',True)
    comp=[]
    for regime,vals,dens in [('Subsonic',[17878,17991,4580],[18000,18000,6000]),('Supersonic',[5602,5847,3079],[6000]*3)]:
        rr=100*vals[2]/dens[2]
        for m,n,d in zip(['Direct PINN','PINN-seeded shooting','Random shooting'],vals,dens):comp.append({'regime':regime,'method':m,'joint':f'{n}/{d}','rate_pct':f'{100*n/d:.4f}','gain_vs_random_pp':f'{100*n/d-rr:.4f}','qualification':'descriptive within regime'})
    bundle(REL/'TABLES/main/T07_METHOD_COMPARISON',list(comp[0]),comp,'Descriptive within-regime comparison; populations and parameterizations differ between regimes.','tab:comparison',True)
    bundle(REL/'TABLES/supplementary/S08_RANDOM_MULTISTART',list(multi_budget[0]),multi_budget,'Sequential random multistart for budgets one to three, stopping at the first numerically certified root and mode. The six orders reuse the same attempts and are correlated permutations. Costs are spectral only because modal durations were not archived.','tab:multistart',False)
    timtab=[{'regime':'Subsonic','method':'Direct historical','spectral':'available','modal':'native-grid available','total':'scope-specific','hardware':'4 Torch threads','status':'PARTIAL_TIMING_DATA'},{'regime':'Subsonic','method':'Shooting','spectral':'solve_total_s','modal':'N/A','total':'N/A','hardware':'historical','status':'PENDING_TIMING'},{'regime':'Supersonic','method':'Direct nearest-anchor','spectral':'0.383542 ms median','modal':'10.713851 ms median','total':'11.103860 ms median','hardware':'Xeon Gold 6248','status':'VALID_WITHIN_SCOPE'},{'regime':'Supersonic','method':'Shooting','spectral':'pointwise','modal':'pointwise','total':'pointwise','hardware':'Xeon Gold 6248','status':'VALID_WITHIN_SCOPE'}]
    bundle(REL/'TABLES/supplementary/S09_COSTS_TIMINGS',list(timtab[0]),timtab,'Available timing evidence and gaps. No cross-regime speedup is computed.','tab:timing',False)

    sp=Counter(r['category'] for r in rows(SUB/'PAIRED_DIRECT_VS_PINN_SEEDED.csv')); lookup={(r['atlas'],r['target_id']):yes(r['joint_pass']) for r in shoot if r['method']=='PINN_SEEDED_SHOOTING'}; trans=[]
    for a,q in direct.items():
        c=Counter()
        for r in q:
            d=yes(r['joint_pass']);h=lookup[a,r['target_id']];c['both' if d and h else 'direct_only' if d else 'hybrid_only' if h else 'neither']+=1
        trans.append({'regime':'Supersonic','configuration':a,**c,'net_gain':c['hybrid_only']-c['direct_only']})
    total={k:sum(r[k] for r in trans) for k in ('both','direct_only','hybrid_only','neither')};trans.append({'regime':'Supersonic','configuration':'TOTAL',**total,'net_gain':total['hybrid_only']-total['direct_only']});trans.append({'regime':'Subsonic','configuration':'9 configurations pooled','both':sp['BOTH'],'direct_only':sp['DIRECT_ONLY'],'hybrid_only':sp['SHOOTING_ONLY'],'neither':sp['NEITHER'],'net_gain':sp['SHOOTING_ONLY']-sp['DIRECT_ONLY']})
    assert trans[3]['both']==5548 and trans[3]['direct_only']==54 and trans[3]['hybrid_only']==299 and trans[3]['neither']==99
    trans.append({'regime':'Supersonic','configuration':'HISTORICAL_FIX1_TOTAL','both':5582,'direct_only':77,'hybrid_only':272,'neither':69,'net_gain':195})
    bundle(REL/'TABLES/supplementary/S10_PAIRED_TRANSITIONS',list(trans[0]),trans,'Paired direct-to-hybrid transitions within matching archived configurations and targets.','tab:transitions',False)

    sources=[SUB/'PINN_DIRECT_FROZEN_BY_POINT.csv',SUB/'PINN_SEEDED_SHOOTING_BY_POINT.csv',SUB/'RANDOM_SEEDED_SHOOTING_BY_POINT.csv',SUB/'PAIRED_DIRECT_VS_PINN_SEEDED.csv',CLOSE/'02_MODAL_COMMON/COMMON_MODE_METRICS_24000.csv',MULTI/'NUMERIC_STOP_SUMMARY_6_PERMUTATIONS.csv',MULTI/'NUMERIC_STOP_POINTWISE_12000.csv',*(SUP/f'POINTWISE_{a}_2000.csv' for a in direct),SUP/'MODEL_REGISTRY.csv',SUP/'ANCHOR_COORDINATES.csv',SUPSH,ROOT/'supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/DIRECT_TIMING_V1/REPORT.json',ROOT/'subsonic/experiments/results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/PINN_DIRECT_TIMING_V1_20261110/LATENCY_BY_POINT.csv']
    js(REL/'SOURCE_DATA_MANIFEST.json',{'schema':'KH_CROSS_REGIME_SOURCE_MANIFEST_V1','archived_data_only':True,'sources':[{'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size} for p in sources]})
    registry={'schema':'KH_CROSS_REGIME_FROZEN_RESULTS_V1','date':'2026-12-12','scientific_status':'FROZEN','computational_status':'PARTIAL','campaigns':[{'regime':'subsonic','release':'KH_SUB_P4_HARMONIZED_20261212_V1','method':'Direct PINN','n':18000,'joint':17878,'status':'CANONICAL'},{'regime':'subsonic','release':'KH_SUB_P4_HARMONIZED_20261212_V1','method':'PINN-seeded shooting','n':18000,'joint':17991,'status':'CANONICAL'},{'regime':'subsonic','release':'KH_SUB_P4_HARMONIZED_20261212_V1','method':'Random shooting','n':6000,'joint':4580,'status':'CANONICAL_BASELINE'},{'regime':'subsonic','release':'P4_RANDOM_MULTISTART_NUMERIC_STOP_V2','method':'Sequential multistart','n':2000,'numerical':1954,'joint':1953,'attempts_range':[2589,2664],'status':'CANONICAL_POSTPROCESSING'},{'regime':'supersonic','release':'NEAREST_ANCHOR_V1','method':'Direct PINN','n':6000,'joint':5602,'status':'CANONICAL'},{'regime':'supersonic','release':'NEAREST_ANCHOR_V1','method':'PINN-seeded shooting','n':6000,'joint':5847,'status':'CANONICAL'},{'regime':'supersonic','release':'NEAREST_ANCHOR_V1','method':'Random shooting','n':6000,'joint':3079,'status':'CANONICAL_BASELINE'},{'regime':'supersonic','release':'historical FIX1 routing','method':'Direct PINN','n':6000,'joint':5659,'status':'HISTORICAL_ONLY'},{'regime':'supersonic','release':'historical FIX1 routing','method':'PINN-seeded shooting','n':6000,'joint':5854,'status':'HISTORICAL_ONLY'}]}
    js(REL/'FROZEN_RESULTS_REGISTRY.json',registry);js(REL/'RELEASE_STATUS.json',{'release':'KH_CROSS_REGIME_ARTICLE_V1_20261212','scientific_results_readiness':'READY_WITH_DOCUMENTED_LIMITATIONS','computational_benchmark_readiness':'NOT_CLOSED','new_scientific_runs':False,'historical_files_modified':False})
    wr(REL/'FIGURE_SOURCES/data/HEADLINE_COUNTS.csv','regime,method,success,denominator\nsubsonic,Direct PINN,17878,18000\nsubsonic,PINN-seeded shooting,17991,18000\nsubsonic,Random shooting,4580,6000\nsupersonic,Direct PINN,5602,6000\nsupersonic,PINN-seeded shooting,5847,6000\nsupersonic,Random shooting,3079,6000')
    wr(REL/'PENDING_TIMING/TIMING_DATA_REQUIREMENTS.md',plan);csvw(REL/'PENDING_TIMING/PENDING_ASSETS.csv',['asset_id','missing_measurement','status'],[{'asset_id':'SF01','missing_measurement':'normalized subsonic direct 1-thread 241-grid timing','status':'PARTIAL_TIMING_DATA'},{'asset_id':'FUTURE_CF09','missing_measurement':'subsonic modal reconstruction/certification durations','status':'PENDING_TIMING'},{'asset_id':'FUTURE_CF09','missing_measurement':'same-hardware same-scope end-to-end times','status':'PENDING_TIMING'}]);wr(REL/'PENDING_TIMING/TIMING_ASSET_UPDATE_PLAN.md','# Timing asset update plan\n\nAfter explicit authorization, run the minimal campaign, import pointwise data into a new release, and retain V1 unchanged.')
    wr(REL/'README.md','# KH cross-regime article release V1 — 2026-12-12\n\nStatic release built only from archived data. Scientific results are frozen; computational timing closure is explicitly partial. No historical release, scientific result, checkpoint or manuscript file was modified. Use `SHA256SUMS` for verification.')

if __name__=='__main__':main()
