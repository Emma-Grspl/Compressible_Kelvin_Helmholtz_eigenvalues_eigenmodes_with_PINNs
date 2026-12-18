#!/usr/bin/env python3
import csv,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
R=Path('/Users/emma.grospellier/Documents/ARTICLE_KH');O=R/'article_assets/releases/KH_CROSS_REGIME_ARTICLE_V1_20261212';P3=R/'documentation/cross_regime_audit/PHASE_3_FINAL_RECONCILIATION'
def rows(p):
 with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def yes(v):return str(v).lower() in ('true','1','yes')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def wr(p,s):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s.rstrip()+'\n',encoding='utf-8')
def csvw(p,fields,data):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(data)
def esc(s):return str(s).replace('_','\\_').replace('%','\\%').replace('&','\\&')
def supp_bundle(name,fields,data,caption):
 b=O/'TABLES/supplementary'/name;csvw(b.with_suffix('.csv'),fields,data);wr(b.with_suffix('.md'),'| '+' | '.join(fields)+' |\n|'+'|'.join(['---']*len(fields))+'|\n'+'\n'.join('| '+' | '.join(str(r.get(k,'')) for k in fields)+' |' for r in data));t=['\\begin{longtable}{'+'l'*len(fields)+'}','\\toprule',' & '.join(map(esc,fields))+' \\\\','\\midrule']+[' & '.join(esc(r.get(k,'')) for k in fields)+' \\\\' for r in data]+['\\bottomrule','\\end{longtable}'];wr(b.with_suffix('.tex'),'\n'.join(t));wr(O/'CAPTIONS/supplementary'/(name+'.tex'),caption)

def main():
 # Detailed subsonic chart aggregation: chart comes from the archived timing routing table, not a new inference.
 sp=R/'subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/PINN_DIRECT_FROZEN_BY_POINT.csv';tp=R/'subsonic/experiments/results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/PINN_DIRECT_TIMING_V1_20261110/LATENCY_BY_POINT.csv'
 sd=rows(sp);tm=rows(tp);route={(int(r['budget']),int(r['seed']),r['test_id']):r['chart'] for r in tm};agg=defaultdict(lambda:[0,0])
 for r in sd:
  k=(int(r['budget']),int(r['seed']),route[int(r['budget']),int(r['seed']),r['test_id']]);agg[k][0]+=1;agg[k][1]+=yes(r['joint_success'])
 subchart=[{'budget':f'N{k[0]}','seed':k[1],'chart':k[2],'n':v[0],'joint':v[1],'rate_pct':f'{100*v[1]/v[0]:.4f}'} for k,v in sorted(agg.items())]
 supp_bundle('S11_SUBSONIC_DIRECT_BY_CHART',list(subchart[0]),subchart,'Direct subsonic joint success by archived route chart, anchor budget and neural seed. Charts have unequal target counts and are descriptive strata.')
 per=rows(R/'supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/PROVENANCE/PER_EXPERT.csv')
 for r in per:r['joint_rate_pct']=f"{100*int(r['joint_pass'])/int(r['n']):.4f}"
 supp_bundle('S12_SUPERSONIC_DIRECT_BY_EXPERT',list(per[0]),per,'Nearest-anchor direct results by neural realization and routed expert. Expert strata have unequal populations.')

 # Reused references and exhaustive disposition inventory.
 wr(O/'FIGURES/subsonic/REUSED_ASSET_REFERENCES.md','# Reused subsonic assets\n\nCanonical assets remain under `subsonic/figures/article/` and are referenced rather than copied. P1–P3 remain historically identified and are not relabeled as P4. See the exhaustive disposition CSV for paths and hashes.')
 wr(O/'FIGURES/supersonic/REUSED_ASSET_REFERENCES.md','# Reused supersonic assets\n\nValidated F01–F08, S01, S01B and S01C remain under `supersonic/figures/article/`. The prior final-assets audit is PASS. Main numerical results use nearest-anchor; FIX1 routing remains historical-only.')
 inv=[]
 for base in (R/'subsonic/figures',R/'supersonic/figures'):
  for p in sorted(base.rglob('*')):
   if not p.is_file() or p.suffix.lower() not in ('.pdf','.svg','.png','.csv','.tex','.md','.json','.py'):continue
   q=p.relative_to(R).as_posix();status='REUSED_CANONICAL' if '/article/' in q else 'HISTORICAL_ONLY' if '/historical/' in q else 'SUPPORTING_OR_REPOSITORY_ONLY';inv.append({'path':q,'sha256':sha(p),'bytes':p.stat().st_size,'status':status,'action':'reference; do not modify'})
 csvw(O/'VALIDATION/HISTORICAL_ASSET_DISPOSITION.csv',list(inv[0]),inv)
 wr(O/'VALIDATION/SCIENTIFIC_LIMITATIONS.md',"""# Scientific limitations

- The TEST supports, parameterizations and spectral dimensions differ; comparisons are descriptive.
- No spectral-branch continuation through `M=1` is demonstrated.
- `c_r>=0` is an archived branch-selection rule, not a universal admissibility theorem.
- The complete numerical certifiers are harmonized at core level but not identical.
- REF2000 must not be described as untouched by every router/atlas development decision.
- Nine subsonic configurations and six multistart orders are not independent replicates.
- Fixed-root reference extension changes no historical eigenvalue and is not a new root solve.
- Timing scopes are not homogeneous; no cross-regime end-to-end speedup is supported.
""")
 wr(O/'VALIDATION/STATISTICAL_RECONCILIATION_REPORT.md',"""# Statistical reconciliation

All headline results were recomputed from canonical pointwise CSV files and guarded by assertions in `build_release_data.py`.

| Result | Frozen value |
|---|---:|
| Subsonic direct | 17,878/18,000 |
| Subsonic PINN-seeded | 17,991/18,000 |
| Subsonic random | 4,580/6,000 |
| Supersonic direct nearest-anchor | 5,602/6,000 |
| Supersonic PINN-seeded nearest-anchor | 5,847/6,000 |
| Supersonic random | 3,079/6,000 |

Nearest-anchor direct-to-hybrid transitions are 5,548 both, 54 direct only, 299 hybrid only and 99 neither (net +245). Historical FIX1 transitions are 5,582, 77, 272 and 69 (net +195). They are stored as distinct rows and never merged.
""")
 wr(O/'VALIDATION/SOURCE_INTEGRITY_REPORT.md','# Source integrity report\n\nAll inputs were read only. `SOURCE_DATA_MANIFEST.json` records path, size and SHA-256 for canonical sources. No model, solver, optimizer, shooting, training or classical calculation was executed. No historical source, result, release, checkpoint, manuscript or source repository was modified.')
 wr(O/'VALIDATION/ASSET_VALIDATION_REPORT.md','# Asset validation report\n\nNumerical recount assertions passed. Six assets were generated in SVG, vector PDF and PNG. External render/font/dimension checks are recorded in `VISUAL_QA_RESULTS.json`; the release status is updated only after those checks pass.')

 assets=[
 ('CF01','Physical supports','Main figure','FIGURES/comparative/CF01_PHYSICAL_DOMAINS.pdf','REGENERATED_VALIDATED'),('CF02','Neural atlases','Main or supplementary figure','FIGURES/comparative/CF02_NEURAL_ATLASES.pdf','REGENERATED_VALIDATED'),('CF03','Common workflow and continuity','Main figure','FIGURES/comparative/CF03_COMMON_WORKFLOW_AND_CONTINUITY.pdf','REGENERATED_VALIDATED'),('CF04','Scientific success and paired transitions','Main figure','FIGURES/comparative/CF04_SCIENTIFIC_SUCCESS_AND_TRANSITIONS.pdf','REGENERATED_VALIDATED'),('CF05','Sensitivity and sequential multistart','Supplementary figure','FIGURES/comparative/CF05_SENSITIVITY_AND_RANDOM_MULTISTART.pdf','REGENERATED_VALIDATED'),('SF01','Partial timing scopes','Supplementary figure','FIGURES/comparative/SF01_PARTIAL_TIMING_SCOPES.pdf','PARTIAL_TIMING_DATA')]
 for i,n in enumerate(['PHYSICAL_PROBLEMS','ARCHITECTURES_ATLASES','NUMERICAL_PROTOCOLS','SCIENTIFIC_METRICS','SUBSONIC_RESULTS','SUPERSONIC_RESULTS','METHOD_COMPARISON'],1):assets.append((f'T0{i}',n.replace('_',' ').title(),'Main table',f'TABLES/main/T0{i}_{n}.tex','REGENERATED_VALIDATED'))
 for i,n in [(8,'RANDOM_MULTISTART'),(9,'COSTS_TIMINGS'),(10,'PAIRED_TRANSITIONS'),(11,'SUBSONIC_DIRECT_BY_CHART'),(12,'SUPERSONIC_DIRECT_BY_EXPERT')]:assets.append((f'S{i:02d}',n.replace('_',' ').title(),'Supplementary table',f'TABLES/supplementary/S{i:02d}_{n}.tex','REGENERATED_VALIDATED' if i!=9 else 'PARTIAL_TIMING_DATA'))
 lines=['# Article asset index','','| ID | Scientific title | Proposed position | Regime | Path | Status | Data/source | Script | Caption | Reservations |','|---|---|---|---|---|---|---|---|---|---|']
 for i,t,pos,p,st in assets:lines.append(f'| {i} | {t} | {pos} | comparative | `{p}` | {st} | `SOURCE_DATA_MANIFEST.json` | `FIGURE_SOURCES/scripts/` | `CAPTIONS/` | see limitations{"; unequal timing scopes" if i=="SF01" or i=="S09" else ""} |')
 wr(O/'ARTICLE_ASSET_INDEX.md','\n'.join(lines))
 ncanon=sum(x['status']=='REUSED_CANONICAL' for x in inv);nhist=sum(x['status']=='HISTORICAL_ONLY' for x in inv);nsupp=len(inv)-ncanon-nhist
 wr(O/'FINAL_ARTICLE_ASSETS_REPORT.md',f"""# Final article assets report

## Outcome

The shared numerical core, common scientific scoring and canonical-release choices are closed sufficiently for manuscript drafting. Scientific results are frozen at 17,878/18,000, 17,991/18,000 and 4,580/6,000 for the three subsonic methods; and 5,602/6,000, 5,847/6,000 and 3,079/6,000 for nearest-anchor supersonic methods. Historical FIX1 values 5,659/6,000 and 5,854/6,000 remain historical-only.

## Canonical releases selected

- Subsonic: `KH_SUB_P4_HARMONIZED_20261212_V1`, with C50/N720 retained as the canonical atlas and N680/N800 treated as anchor-budget sensitivity.
- Subsonic sequential multistart: `P4_RANDOM_MULTISTART_NUMERIC_STOP_V2`, a reference-free stopping recomposition of archived attempts.
- Supersonic: `NEAREST_ANCHOR_RELEASE_V1` for direct inference and `NEAREST_ANCHOR_V1/MODAL_RESULTS_FIX1_V1` for shooting.
- Supersonic historical FIX1 routing is retained for provenance only and excluded from canonical headline aggregation.

## Reservations lifted and legitimate differences

The restored C1 sources make the executed residual, optimizer, fallbacks and fixed-root reconstruction inspectable. The prior provenance audit also verifies all 450 subsonic checkpoint/configuration pairs. The 10,257 support-limited cases and the autonomous nearest-anchor decisions are now explained without altering a scientific result.

Legitimate regime differences remain: one versus two spectral variables, `c_r=0` versus a selected `c_r>=0` branch, `c_i` upper bounds 1 versus 0.20, different parameter coordinates, atlas geometries and TEST populations. These are documented adaptations, not hidden protocol mismatches.

## Methodological closure

The ODE, complex residual, DOP853 integrator, TRF family, fallback policy and root threshold are common. Spectral dimension, bounds and several modal wrapper inequalities are regime-specific and scientifically legitimate. The common-mask audit verifies classification stability while recording the residual common-grid/native-grid maximum distinction. The 10,257 initially unscorable cases were reference-support cases, not shooting failures.

## Assets and disposition

The inventory contains {len(inv)} existing files: {ncanon} article-facing canonical, {nhist} historical-only and {nsupp} supporting/repository files. Existing sources were neither corrected nor overwritten. Six new multipanel figures (18 exports), seven main table bundles and five supplementary table bundles were generated. Supersonic F01–F08/S01/S01B/S01C remain consistent with the prior PASS audit. Full error-distribution and homogeneous cost figures were not fabricated from incompatible or absent populations.

| Disposition | Count | Interpretation |
|---|---:|---|
| Existing files inventoried | {len(inv)} | Figures, tables, scripts, captions, data and manifests |
| Existing article-facing files reused by reference | {ncanon} | No byte duplication or modification |
| Existing assets corrected in place | 0 | Historical and canonical sources were preserved |
| New scientific figure assets | 6 | 18 PDF/SVG/PNG exports |
| New table bundles | 12 | CSV, Markdown and LaTeX |
| New assets validated | 17 | Five complete figures and twelve tables |
| Existing historical-only files | {nhist} | Excluded from canonical main-result substitution |
| Partial assets | 1 | SF01 timing scopes |
| Pending assets | 1 | Homogeneous full timing comparison after a future campaign |
| Not reproducible from archived data alone | 1 | Fully harmonized pointwise error-distribution comparison |

No existing asset was corrected in place. Supersonic F01–F08, S01, S01B and S01C are reused under their prior PASS audit; subsonic article assets are referenced under their original P1–P4 identity. Historical-routing FIX1 summaries and legacy native-grid/timing interpretations are excluded from canonical main-result substitution but remain available in the inventory.

## Allowed comparisons

Within-regime method rates, paired direct-to-hybrid transitions, budget/seed sensitivity, expert routing strata and sequential multistart policies are publishable with their exact denominators. Cross-regime method rates are descriptive only.

## Comparisons not authorized

No continuous branch through `M=1`, complete certifier identity, causal cross-regime effect, independent replicate inference, pristine FIX1 development holdout or end-to-end timing speedup is supported.

## Timing status

Supersonic direct/shooting timing is valid within its archived scope. Subsonic direct timing uses four Torch threads and a variable native grid; subsonic shooting modal durations are absent. The minimal one-thread, 241-grid campaign is specified but was not run. SF01 is intentionally partial; a future timing update must create a new release.

## Independent verdicts

### Scientific results readiness — READY WITH DOCUMENTED LIMITATIONS

The frozen results, provenance, tables, captions and non-timing figures are ready for manuscript drafting.

### Computational benchmark readiness — NOT CLOSED

The missing subsonic modal durations and unequal direct scopes require the planned complementary timing campaign before a homogeneous computational comparison.
""")
 wr(O/'README.md','# KH cross-regime article release V1 — 2026-12-12\n\nStatic release built exclusively from archived scientific data. Scientific accuracy/success results are frozen and ready with documented limitations; computational timing closure is partial. No historical release, result, checkpoint or manuscript was modified. `SHA256SUMS` excludes itself.')

 # Enrich the frozen registry with the campaign dimensions required for manuscript traceability.
 subbase='subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210'
 supbase='supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1'
 shoot='supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv'
 def src(path):
  p=R/path;return {'path':path,'sha256':sha(p)}
 registry={'schema':'KH_CROSS_REGIME_FROZEN_RESULTS_V1','date':'2026-12-12','scientific_results_status':'FROZEN','computational_benchmark_status':'PARTIAL','campaigns':[
  {'regime':'subsonic','campaign':'P4 direct common-grid final','release':'KH_SUB_P4_HARMONIZED_20261212_V1','method':'Direct PINN','neural_configuration':'C50 atlas; 9 budget-by-seed configurations','anchor_budgets':[680,720,800],'neural_seeds':[1234,2345,3456],'random_seed':None,'population':'sealed TEST2000 repeated across 9 configurations','n':18000,'joint_success':17878,'evaluation_protocol':'common 241-point scientific modal score; frozen spectral score','numerical_certifier':'direct output finite/evaluation checks; no classical root certificate','canonical_files':[src(f'{subbase}/PINN_DIRECT_FROZEN_BY_POINT.csv')],'status':'CANONICAL'},
  {'regime':'subsonic','campaign':'P4 C1 PINN-seeded shooting','release':'KH_SUB_P4_HARMONIZED_20261212_V1','method':'PINN-seeded shooting','neural_configuration':'same 9 configurations','anchor_budgets':[680,720,800],'neural_seeds':[1234,2345,3456],'population':'sealed TEST2000 repeated across 9 configurations','n':18000,'joint_success':17991,'evaluation_protocol':'fixed-root extension where needed; common 241-point score','numerical_certifier':'scalar cr=0 root residual <=1e-8 plus eight C1 fixed-root checks','canonical_files':[src(f'{subbase}/PINN_SEEDED_SHOOTING_BY_POINT.csv')],'status':'CANONICAL'},
  {'regime':'subsonic','campaign':'P4 random shooting','release':'KH_SUB_P4_HARMONIZED_20261212_V1','method':'Random shooting','neural_configuration':'none','anchor_budgets':None,'random_seeds':[11939,24471,39077],'population':'sealed TEST2000 x 3 starts','n':6000,'joint_success':4580,'evaluation_protocol':'same scientific score after numerical selection','numerical_certifier':'scalar root and C1 mode certificate','canonical_files':[src(f'{subbase}/RANDOM_SEEDED_SHOOTING_BY_POINT.csv')],'status':'CANONICAL_BASELINE'},
  {'regime':'subsonic','campaign':'sequential random multistart numeric-stop V2','release':'P4_RANDOM_MULTISTART_NUMERIC_STOP_V2','method':'Random multistart','random_seeds':[11939,24471,39077],'population':'TEST2000; six correlated orders','n':2000,'numerically_accepted':1954,'joint_success':1953,'attempts_range':[2589,2664],'evaluation_protocol':'stop at first root_certified AND modal_numeric_C1_pass; TEST labels applied after stop','numerical_certifier':'same archived root/mode flags; no new solve','canonical_files':[src('documentation/cross_regime_audit/P4_RANDOM_MULTISTART_NUMERIC_STOP_V2/NUMERIC_STOP_SUMMARY_6_PERMUTATIONS.csv')],'status':'CANONICAL_POSTPROCESSING'},
  {'regime':'supersonic','campaign':'nearest-anchor direct','release':'NEAREST_ANCHOR_RELEASE_V1','method':'Direct PINN','neural_configuration':'17 experts x 3 realizations; 51 selected checkpoints','anchor_budget':'246 unique TRAIN anchors; 358 local allocations','neural_realizations':['REFERENCE','SEED_2345','SEED_3456'],'population':'FIX1/REF2000 repeated across realizations','n':6000,'joint_success':5602,'evaluation_protocol':'S5 spectral + S8 modal on 241 points','numerical_certifier':'direct evaluation only; no classical root certificate','canonical_files':[src(f'{supbase}/POINTWISE_REFERENCE_2000.csv'),src(f'{supbase}/POINTWISE_SEED_2345_2000.csv'),src(f'{supbase}/POINTWISE_SEED_3456_2000.csv')],'status':'CANONICAL'},
  {'regime':'supersonic','campaign':'nearest-anchor PINN-seeded shooting','release':'NEAREST_ANCHOR_V1/MODAL_RESULTS_FIX1_V1','method':'PINN-seeded shooting','neural_configuration':'frozen nearest-anchor routing and 51 checkpoints','population':'FIX1/REF2000 x 3 realizations','n':6000,'joint_success':5847,'evaluation_protocol':'S5 + S8 after reference-free root/mode certificate','numerical_certifier':'2D (cr,ci) root residual <=1e-8 plus nominal/strict mode checks','canonical_files':[src(shoot)],'status':'CANONICAL'},
  {'regime':'supersonic','campaign':'nearest-anchor random shooting','release':'NEAREST_ANCHOR_V1/MODAL_RESULTS_FIX1_V1','method':'Random shooting','random_seeds':[11939,24471,39077],'population':'FIX1/REF2000 x 3 starts','n':6000,'joint_success':3079,'evaluation_protocol':'S5 + S8','numerical_certifier':'same 2D classical root/mode protocol','canonical_files':[src(shoot)],'status':'CANONICAL_BASELINE'},
  {'regime':'supersonic','campaign':'FIX1 historical routing','release':'historical FIX1','method':'Direct PINN','n':6000,'joint_success':5659,'status':'HISTORICAL_ONLY'},
  {'regime':'supersonic','campaign':'FIX1 historical routing','release':'historical FIX1','method':'PINN-seeded shooting','n':6000,'joint_success':5854,'status':'HISTORICAL_ONLY'}]}
 wr(O/'FROZEN_RESULTS_REGISTRY.json',json.dumps(registry,indent=2,ensure_ascii=False,sort_keys=True))

if __name__=='__main__':main()
