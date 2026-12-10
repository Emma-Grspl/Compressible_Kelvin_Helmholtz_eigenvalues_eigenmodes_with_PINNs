#!/usr/bin/env python3
"""Build the KH subsonic uncertainty V2 from an audited, unchanged V1.

Does not run scientific calculations or change a frozen artifact.
"""
from pathlib import Path
from hashlib import sha256
import re

v1 = Path.home() / 'KH_SUB_FINAL_UNCERTAINTY_V1.py'
v2 = Path.home() / 'KH_SUB_FINAL_UNCERTAINTY_V2.py'
expected_v1 = '30819222cb3aa886e53ecc0d683a1b2ce6847c19dc7b9cf157d9ab5b4aceab05'
assert v1.is_file(), f'Missing {v1}'
actual = sha256(v1.read_bytes()).hexdigest()
assert actual == expected_v1, f'V1 SHA mismatch: {actual}'
assert not v2.exists(), f'V2 already exists: {v2}; refusing overwrite'

src = v1.read_text(encoding='utf-8')
old = "direct=p4/'PINN_GPU_FINAL_AUDIT_V1_20261112/POINTWISE_GPU_CPU.csv'"
new = "direct=p4/'DIRECT_VS_HYBRID_PAIRED_AUDIT_V1_20261113/PAIRED_BY_POINT.csv'"
assert src.count(old) == 1, 'Unexpected direct source path in V1'
src = src.replace(old, new, 1)

DIRECT = '''def all_direct(p,test):
    """Use frozen 18k direct/hybrid paired audit for direct spectral predictions.

    direct_success is retained as the published joint-success classification.
    A finite ci_direct remains valid for spectral error even when direct_success
    is False: these are NOT missing numerical predictions.
    """
    cols, rs = read_csv(p['direct'])
    required = {'budget', 'seed', 'test_id', 'ci_direct', 'ci_ref',
                'ci_direct_abs_error', 'direct_success'}
    chk(required <= set(cols), 'paired direct source columns missing: '
        + str(sorted(required - set(cols))))
    chk(len(rs) == 18000, f'direct row count {len(rs)}')
    seen, out = set(), []
    successes_by_budget = Counter()
    for r in rs:
        b = asint(r, 'budget', 'DIRECT')
        s = asint(r, 'seed', 'DIRECT')
        tid = r['test_id']
        key = (b, s, tid)
        chk(b in BUDGETS and s in SEEDS, 'unexpected direct config '+str(key))
        chk(key not in seen, 'duplicate direct key '+str(key))
        seen.add(key)
        ctx = f'DIRECT N{b} seed{s} {tid}'
        ci = asf(r, 'ci_direct', ctx)
        cref = asf(r, 'ci_ref', ctx)
        saved_error = asf(r, 'ci_direct_abs_error', ctx)
        chk(saved_error >= 0, ctx + ' negative saved error')
        chk(abs(abs(ci - cref) - saved_error) <= 1e-12,
            ctx + ' direct absolute error disagrees with ci_direct/ci_ref')
        flag = str(r['direct_success']).strip().lower()
        chk(flag in ('true','false','1','0'), ctx + ' invalid direct_success flag')
        if flag in ('true', '1'):
            successes_by_budget[b] += 1
        normalized = dict(r)
        normalized['ci_pred'] = r['ci_direct']
        # Direct audit success exactly reproduces the previously frozen P4
        # budget-level joint counts. Do NOT equate this with solver execution.
        normalized['joint_success'] = r['direct_success']
        result = method_records(normalized, 'PINN_direct_GPU', b, s, p['direct'], test)
        result['original_direct_success'] = r['direct_success']
        result['source_ci_direct_abs_error'] = saved_error
        out.append(result)
    chk(len(seen) == 18000, 'direct missing keys')
    for b in BUDGETS:
        for s in SEEDS:
            subset = {tid for bb, ss, tid in seen if bb == b and ss == s}
            chk(subset == set(test), f'direct TEST coverage not exact for N{b} seed{s}')
    chk(dict(successes_by_budget) == {680:5952,720:5959,800:5967},
        'paired direct joint counts differ from frozen published P4')
    return out

'''

MASTER = '''def verify_master(p, allrows):
    """Compare all 21 pointwise configurations with the frozen 29-row table.

    The random shooting budget is not a trained-PINN budget; its master-table
    budget label may be 0, NA or blank, and must not block the seed-level join.
    """
    cols, rr = read_csv(p['master'])
    chk({'method','seed','n_joint_pass'} <= set(cols), 'master schema missing')
    chk(len(rr) == 29, 'master row count unexpected')
    grouped = defaultdict(list)
    for r in allrows:
        grouped[(r['method'], r['budget'], r['seed'])].append(r)
    chk(len(grouped) == 21, f'expected 21 configurations, got {len(grouped)}')
    report = {}
    for (method,budget,seed), items in sorted(grouped.items()):
        chk(len(items) == 2000, f'incomplete configuration {method} {budget} {seed}')
        flags = [str(x.get('original_joint_success','')).strip().lower()
                 for x in items]
        chk(all(x in ('true','false','1','0') for x in flags),
            f'{method} {budget} {seed}: source joint flags missing/invalid')
        observed = sum(x in ('true','1') for x in flags)
        matches = []
        for master in rr:
            if master['method'] != method:
                continue
            if str(master.get('seed','')).strip() != str(seed):
                continue
            if method != 'random_seeded_shooting':
                try:
                    mb = asint(master, 'budget', 'MASTER')
                except (ValueError, RuntimeError):
                    continue
                if mb != budget:
                    continue
            matches.append(master)
        chk(len(matches) == 1,
            f'master configuration ambiguous/missing {method}, {budget}, {seed}: {len(matches)}')
        expected = asint(matches[0], 'n_joint_pass', 'MASTER')
        chk(observed == expected,
            f'joint-success mismatch {method} N{budget} seed{seed}: '
            f'{observed} != {expected}')
        report[f'{method}|{budget}|{seed}'] = {'n':len(items), 'n_joint_pass':observed,
                                               'master_count_matches':True}
    return report

'''

def replace_function(code, name, next_name, replacement):
    pat = rf'(?ms)^def {re.escape(name)}\([^\n]*\):.*?(?=^def {re.escape(next_name)}\()'
    code, n = re.subn(pat, lambda _: replacement, code, count=1)
    assert n == 1, f'Could not replace {name}() exactly once'
    return code

src = replace_function(src, 'all_direct', 'all_hybrid', DIRECT)
src = replace_function(src, 'verify_master', 'compute', MASTER)
compile(src, str(v2), 'exec')  # syntax check before creating a file
with v2.open('x', encoding='utf-8') as f:
    f.write(src)
print('KH_SUB_FINAL_UNCERTAINTY_V2_BUILD_PASS')
print('V1_SHA256', actual)
print('V2_SHA256', sha256(v2.read_bytes()).hexdigest())
print('V2_PATH', v2)
