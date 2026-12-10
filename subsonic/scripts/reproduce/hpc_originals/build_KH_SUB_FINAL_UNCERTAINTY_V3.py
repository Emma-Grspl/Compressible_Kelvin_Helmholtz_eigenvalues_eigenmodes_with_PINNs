#!/usr/bin/env python3
"""Build read-only P4 rescoring-aware uncertainty consolidation V3 from V2.

The original V1/V2 source, historical datasets, and frozen P4 files are untouched.
Only creates ~/KH_SUB_FINAL_UNCERTAINTY_V3.py, never overwrites it.
"""
from pathlib import Path
import hashlib
import re

v2 = Path.home() / 'KH_SUB_FINAL_UNCERTAINTY_V2.py'
v3 = Path.home() / 'KH_SUB_FINAL_UNCERTAINTY_V3.py'
assert v2.is_file(), f'Missing V2: {v2}'
assert not v3.exists(), f'V3 already exists; no overwrite: {v3}'
src = v2.read_text(encoding='utf-8')
assert "DIRECT_VS_HYBRID_PAIRED_AUDIT_V1_20261113/PAIRED_BY_POINT.csv" in src, 'Wrong V2 baseline'
assert src.count('def verify_master(') == 1 and src.count('def compute(') == 1, 'Unexpected V2 structure'
assert 'def apply_rescoring(' not in src, 'V2 already has a rescore function'

RESCORING = '''def apply_rescoring(p, allrows):
    """Integrate frozen V3 modal-coverage rescoring by exact config/TEST key.

    Keep original flags and modal metrics in original_* fields. Only accepted
    revised pointwise rows update final_* metrics / classifications; never
    alter ci_pred or the spectral errors calculated from the archived roots.
    """
    rescore_dir = p['p4'] / 'MODAL_COVERAGE_RESCORING_V3_20261113'
    chk(rescore_dir.is_dir(), 'missing rescoring directory '+str(rescore_dir))

    def boolean(value, ctx):
        val = str(value).strip().lower()
        chk(val in ('true', 'false', '1', '0'), 'invalid boolean '+ctx+': '+str(value))
        return val in ('true', '1')

    all_by_key = {}
    for r in allrows:
        key = (r['method'], str(r['budget']), int(r['seed']), r['test_id'])
        chk(key not in all_by_key, 'duplicate pointwise key '+str(key))
        all_by_key[key] = r
        orig = r.get('original_joint_success', '')
        chk(str(orig).strip().lower() in ('true', 'false', '1', '0'),
            'missing original joint-success '+str(key))
        r['final_joint_success'] = boolean(orig, str(key))
        h0 = r.get('original_historical_six_threshold_pass', '')
        r['final_historical_six_threshold_pass'] = (
            boolean(h0, str(key)) if str(h0).strip().lower() in
            ('true', 'false', '1', '0') else '')
        r['rescoring_applied'] = False
        r['rescoring_source_file'] = ''
        for field in ('p_rel','q_rel','p_overlap','q_overlap','rho_rel','u_rel',
                      'v_rel','gamma_rel','metric_success'):
            r['final_'+field] = r.get('original_'+field, '')

    revised_files = []
    audit = {}
    method_names = ('PINN_seeded_shooting', 'random_seeded_shooting')
    for method in method_names:
        budgets = BUDGETS if method == 'PINN_seeded_shooting' else (None,)
        for budget in budgets:
            for seed in SEEDS:
                if budget is None:
                    file = rescore_dir / f'rescored_random_seed{seed}.csv'
                    budget_key = 'NA'
                else:
                    file = rescore_dir / f'rescored_hybrid_N{budget}_seed{seed}.csv'
                    budget_key = str(budget)
                chk(file.is_file(), 'missing rescoring file '+str(file))
                cols, data = read_csv(file)
                required = {'test_id','ci_fixed','ci_ref','v2_joint_success',
                            'historical_six_threshold_pass','p_rel','q_rel',
                            'p_overlap','q_overlap','rho_rel','u_rel','v_rel',
                            'gamma_rel','metric_success'}
                chk(required <= set(cols), 'rescoring schema missing '+str(file)+
                    ': '+str(sorted(required - set(cols))))
                chk(bool(data), 'empty rescoring file '+str(file))
                changed_ids = set()
                for revised in data:
                    tid = revised['test_id']
                    chk(tid not in changed_ids, 'duplicate rescoring id '+str(file)+': '+tid)
                    changed_ids.add(tid)
                    key = (method,budget_key,seed,tid)
                    chk(key in all_by_key, 'unknown revised key '+str(key))
                    target = all_by_key[key]
                    chk(not target['rescoring_applied'], 'repeated revised key '+str(key))
                    ctx = 'RESCORE '+str(key)
                    chk(not boolean(target['original_joint_success'], ctx),
                        'rescoring includes originally successful point '+ctx)
                    chk(boolean(revised['v2_joint_success'], ctx),
                        'rescoring not final joint pass '+ctx)
                    chk(boolean(revised['historical_six_threshold_pass'],ctx),
                        'rescoring not final historical pass '+ctx)
                    chk(target['ci_pred'] != '',
                        'rescoring applies to missing original numerical root '+ctx)
                    ci_old = asf(target,'ci_pred',ctx)
                    ci_new = asf(revised,'ci_fixed',ctx)
                    ci_ref = asf(revised,'ci_ref',ctx)
                    chk(abs(ci_new-ci_old) <= 1e-8,
                        'rescoring changed ci root '+ctx+': '+str(ci_new-ci_old))
                    chk(abs(ci_ref-asf(target,'ci_ref_frozen',ctx)) <= 1e-8,
                        'rescoring ci_ref conflicts with frozen classical '+ctx)
                    if revised.get('seed') not in ('',None):
                        chk(asint(revised,'seed',ctx)==seed, 'rescoring seed mismatch '+ctx)
                    if revised.get('budget') not in ('',None):
                        expected_budget = 0 if budget is None else budget
                        chk(asint(revised,'budget',ctx)==expected_budget,
                            'rescoring budget mismatch '+ctx)
                    for fld in ('p_rel','q_rel','p_overlap','q_overlap',
                                'rho_rel','u_rel','v_rel','gamma_rel'):
                        target['final_'+fld] = asf(revised,fld,ctx)
                    target['final_metric_success'] = boolean(revised['metric_success'],ctx)
                    target['final_joint_success'] = True
                    target['final_historical_six_threshold_pass'] = True
                    target['rescoring_applied'] = True
                    target['rescoring_source_file'] = str(file)
                subset = [r for r in allrows
                          if r['method']==method and str(r['budget'])==budget_key
                          and int(r['seed'])==seed]
                chk(len(subset)==2000, 'rescoring configuration not 2000 '+str(file))
                old = sum(boolean(r['original_joint_success'],str(file)) for r in subset)
                final = sum(bool(r['final_joint_success']) for r in subset)
                chk(final-old==len(data),
                    'rescoring did not promote exactly its reviewed points '+str(file))
                audit[f'{method}|{budget_key}|{seed}'] = {
                    'original_joint_success':old,
                    'revised_records':len(data),
                    'final_joint_success':final,
                    'revised_source':str(file),
                    'revised_sha256':sha(file),
                }
                revised_files.append(file)
    chk(len(revised_files)==12, 'expected 12 distinct rescoring CSVs')
    chk(len({str(x) for x in revised_files})==12, 'duplicated rescoring file')
    chk(sum(x['revised_records'] for x in audit.values())==834,
        'rescoring pointwise count differs from frozen 629+205 updates')
    chk(sum(v['final_joint_success'] for k,v in audit.items()
            if k.startswith('PINN_seeded_shooting|'))==17978,
        'hybrid total differs from frozen publication table')
    chk(sum(v['final_joint_success'] for k,v in audit.items()
            if k.startswith('random_seeded_shooting|'))==5363,
        'random total differs from frozen publication table')
    return audit, revised_files

'''

VERIFY = '''def verify_master(p, allrows):
    """Strict 21-configuration pointwise comparison with frozen master table.

    Uses final_joint_success after incorporating the 12 targeted rescoring CSVs,
    while original_joint_success retains unchanged historical classifications.
    """
    cols, master = read_csv(p['master'])
    chk({'method','seed','n_joint_pass'} <= set(cols), 'master schema missing')
    chk(len(master)==29, 'master row count unexpected')
    grouped = defaultdict(list)
    for item in allrows:
        grouped[(item['method'],item['budget'],item['seed'])].append(item)
    chk(len(grouped)==21, 'expected 21 configurations')
    report = {}
    for (method,budget,seed), items in sorted(grouped.items()):
        chk(len(items)==2000, 'master verification non-2000 '+str((method,budget,seed)))
        matches=[]
        for r in master:
            if r['method']!=method or str(r.get('seed','')).strip()!=str(seed):
                continue
            if method != 'random_seeded_shooting':
                try:
                    if asint(r,'budget','MASTER') != budget: continue
                except (ValueError,RuntimeError):
                    continue
            matches.append(r)
        chk(len(matches)==1, 'master ambiguous '+str((method,budget,seed)))
        expected=asint(matches[0],'n_joint_pass','MASTER')
        final=sum(r['final_joint_success'] is True for r in items)
        chk(final==expected, 'final joint-success mismatch '+str((method,budget,seed))+
            ': '+str(final)+' != '+str(expected))
        old=sum(str(r['original_joint_success']).strip().lower() in ('true','1')
                for r in items)
        report[f'{method}|{budget}|{seed}'] = {
            'original_joint_pass':old,
            'rescoring_promoted':final-old,
            'final_joint_pass':final,
            'master_joint_pass':expected,
            'pass':True,
        }
    return report

'''

# Insert all new logic before the existing verify_master definition.
needle = 'def verify_master(p, allrows):'
assert src.count(needle)==1, 'Unexpected verify_master signature'
src=src.replace(needle, RESCORING+needle, 1)
pattern=r'(?ms)^def verify_master\([^\n]*\):.*?(?=^def compute\()'
src,n=re.subn(pattern, lambda _: VERIFY, src, count=1)
assert n==1, 'Failed to replace verify_master exactly once'

old='    allrows=direct+hybrid+random\n    master_audit=verify_master(p,allrows)'
new=('    allrows=direct+hybrid+random\n'
     '    rescore_audit,rescore_files=apply_rescoring(p,allrows)\n'
     '    print("RESCORE_PASS",len(rescore_files),"files",'
     'sum(v["revised_records"] for v in rescore_audit.values()),"points",flush=True)\n'
     '    master_audit=verify_master(p,allrows)')
assert src.count(old)==1, 'Unexpected compute callsite in V2'
src=src.replace(old,new,1)

old='    inputs.extend(Path(x) for x in source_random)'
new='    inputs.extend(Path(x) for x in source_random)\n    inputs.extend(rescore_files)'
assert src.count(old)==1, 'Missing source-manifest extension'
src=src.replace(old,new,1)

old="              'master_joint_success_audit':master_audit,"
new=("              'rescore_pointwise_audit':rescore_audit,\n"
     "              'rescore_policy':'original_ci_preserved; final scores promote only exact reviewed V3 points',\n"
     "              'master_joint_success_audit':master_audit,")
assert src.count(old)==1, 'Manifest needs unexpected adjustment'
src=src.replace(old,new,1)

# Export explicit original-vs-final scientific joint counts (separate from
# uncertainty-threshold classifications and source spectral values).
summary_line = "    write_csv_x(dest/'P4_SPECTRAL_UNCERTAINTY_CONFIGURATIONS_21.csv',config_summary)"
summary_extra = (summary_line + "\n" +
    "    joint_rows=[]\n" +
    "    for key,info in sorted(master_audit.items()):\n" +
    "        method,budget,seed=key.split('|')\n" +
    "        joint_rows.append({'method':method,'budget':budget,'seed':int(seed),\n" +
    "            'n_attempted':2000,'original_joint_pass':info['original_joint_pass'],\n" +
    "            'rescoring_promoted':info['rescoring_promoted'],\n" +
    "            'final_joint_pass':info['final_joint_pass'],\n" +
    "            'master_joint_pass':info['master_joint_pass']})\n" +
    "    chk(len(joint_rows)==21,'joint audit export must have 21 rows')\n" +
    "    write_csv_x(dest/'P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv',joint_rows)")
assert src.count(summary_line)==1, 'Unexpected uncertainty summary write'
src=src.replace(summary_line,summary_extra,1)

# All V3 changes are limited to the single copied script.
compile(src,str(v3),'exec')
with v3.open('x',encoding='utf-8') as f:
    f.write(src)
print('KH_SUB_FINAL_UNCERTAINTY_V3_BUILD_PASS')
print('V2_SHA256', hashlib.sha256(v2.read_bytes()).hexdigest())
print('V3_SHA256', hashlib.sha256(v3.read_bytes()).hexdigest())
print('V3_PATH',v3)
