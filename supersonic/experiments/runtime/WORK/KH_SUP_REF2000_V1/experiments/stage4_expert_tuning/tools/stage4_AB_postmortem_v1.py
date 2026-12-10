#!/usr/bin/env python3
import json, sys
from pathlib import Path
import pandas as pd
import numpy as np

if len(sys.argv) != 3:
    raise SystemExit('Usage: s4_ab_postmortem_v1.py AUDIT_DIR OUT_DIR')
audit, out = map(Path, sys.argv[1:])
if out.exists():
    raise SystemExit('[STOP] Output already exists: ' + str(out))
summary = json.loads((audit/'00_SUMMARY.json').read_text())
a = pd.read_csv(audit/'stage3_baseline_ALL_CHART_PREDICTIONS.csv')
b = pd.read_csv(audit/'S4_AB_combined_ALL_CHART_PREDICTIONS.csv')
keys = ['target_id','chart']
assert len(a)==len(b)==3369
assert a.target_id.nunique()==b.target_id.nunique()==1989
assert not a.duplicated(keys).any() and not b.duplicated(keys).any()
a=a.set_index(keys).sort_index()
b=b.set_index(keys).sort_index()
assert a.index.equals(b.index), '[STOP] Chart/target keys changed'
for name in ('Mach','alpha','cr','ci'):
    assert np.allclose(a[name],b[name],atol=1e-12,rtol=0), '[STOP] Reference coordinates changed: '+name
assert a['source'].equals(b['source']), '[STOP] Reference provenance changed'
for ch in sorted(set(a.index.get_level_values('chart'))-{'C00','C01','C40','C41'}):
    assert np.allclose(a.xs(ch,level='chart')[['cr_pred','ci_pred']],
                       b.xs(ch,level='chart')[['cr_pred','ci_pred']],rtol=0,atol=1e-12), f'[STOP] Untuned chart predictions changed: {ch}'
ranges = summary['normalization_ranges']

def scored(frame):
    result=frame.reset_index().copy()
    for c in ('cr','ci'):
        result[c+'_pct'] = (result[c+'_pred']-result[c]).abs()*100/float(ranges[c])
        assert np.isfinite(result[c+'_pct']).all()
    result['both_pass']=(result.cr_pct<5)&(result.ci_pct<5)
    result['joint_pct']=result[['cr_pct','ci_pct']].max(axis=1)
    return result

base, new=scored(a),scored(b)
old_ok=base.groupby('target_id').both_pass.any()
new_ok=new.groupby('target_id').both_pass.any()
old_hard=set(old_ok.index[~old_ok]); new_hard=set(new_ok.index[~new_ok])
assert len(old_hard)==114 and len(new_hard)==56
resolved=old_hard-new_hard
regressed=new_hard-old_hard
persisting=old_hard&new_hard
best=new.sort_values(['joint_pct','chart']).drop_duplicates('target_id').set_index('target_id')
best['branch_uncertain']=best['source'].astype(str).str.contains('V3|UNCONFIRMED',regex=True,case=False)
fields=['Mach','alpha','source','chart','cr','cr_pred','cr_pct','ci','ci_pred','ci_pct','joint_pct','branch_uncertain']

def select(ids):
    return best.loc[sorted(ids),fields].reset_index().sort_values('joint_pct',ascending=False)

per_chart=[]
for ch in sorted(set(base.chart)):
    x=base[base.chart==ch]; y=new[new.chart==ch]
    per_chart.append({'chart':ch,'n':len(x),
                      **{f'{c}_{t}_{ver}':float(getattr(z[c+'_pct'],t)())
                         for ver,z in [('old',x),('new',y)] for c in ('cr','ci') for t in ('mean','max')},
                      'hard_coordinates_covered':int(new[(new.chart==ch)&new.target_id.isin(new_hard)].target_id.nunique())})
mach=[]
for m in sorted(best.Mach.unique()):
    ids=set(best.index[best.Mach==m])
    mach.append({'Mach':m,'hard_old':len(ids&old_hard), 'hard_new':len(ids&new_hard),
                 'resolved':len(ids&resolved),'regressed':len(ids&regressed),
                 'remaining_branch_uncertain':int(best.loc[sorted(ids&new_hard),'branch_uncertain'].sum())})

report={'baseline_hard':len(old_hard),'combined_hard':len(new_hard),
        'resolved_old_hard':len(resolved),'new_hard_regressions':len(regressed),
        'persisting_hard':len(persisting),
        'remaining_branch_uncertain':int(best.loc[sorted(new_hard),'branch_uncertain'].sum()),
        'unchanged_chart_predictions_verified':True,
        'reference_grid_identical':True,
        'note':'Oracle best chart used only for diagnostic ranking; not an inference router.'}
out.parent.mkdir(parents=True,exist_ok=True)
out.mkdir(exist_ok=False)
(out/'00_SUMMARY.json').write_text(json.dumps(report,indent=2)+'\n')
select(new_hard).to_csv(out/'01_REMAINING_HARD.csv',index=False)
select(resolved).to_csv(out/'02_RESOLVED.csv',index=False)
select(regressed).to_csv(out/'03_REGRESSIONS.csv',index=False)
pd.DataFrame(mach).to_csv(out/'04_BY_MACH.csv',index=False)
pd.DataFrame(per_chart).to_csv(out/'05_PER_CHART.csv',index=False)
new.nlargest(20,'ci_pct')[['target_id','chart','Mach','alpha','source','ci','ci_pred','ci_pct','cr_pct']].to_csv(out/'06_TOP_CI.csv',index=False)
new.nlargest(20,'cr_pct')[['target_id','chart','Mach','alpha','source','cr','cr_pred','cr_pct','ci_pct']].to_csv(out/'07_TOP_CR.csv',index=False)
print('===== TRANSITIONS =====')
print(json.dumps(report,indent=2))
print('\n===== HARD BY MACH =====')
print(pd.DataFrame(mach).query('hard_old>0 or hard_new>0').to_string(index=False))
print('\n===== REMAINING HARD: TOP 20 =====')
print(select(new_hard).head(20).to_string(index=False))
print('\n===== PER CHART =====')
print(pd.DataFrame(per_chart)[['chart','n','cr_max_old','cr_max_new','ci_max_old','ci_max_new','hard_coordinates_covered']].to_string(index=False))
print('[PASS] Independent, read-only Stage4 A/B postmortem:',out)
