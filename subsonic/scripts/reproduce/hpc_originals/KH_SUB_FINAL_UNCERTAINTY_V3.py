#!/usr/bin/env python3
"""Read-only propagation of frozen KH subsonic classical numerical uncertainties.

Actions:
  inspect : identify exact schemas and random-shooting source candidates, no writes
  compute : STRICT input validation; 9 direct + 9 seeded + 3 random individual
            configurations; 2000 TEST IDs each; P1/P2 best at 12 ref alphas.

Spectral intervals are deterministic triangle-inequality envelopes for the
empirical classical reference perturbations, NOT statistical confidence bands.
Modal norm compatibility is NOT presumed: report classical uncertainties beside
published modal metrics, without manufacturing a +/- bound.

Writes only new files under $SCRATCH, exclusively (never replaces outputs).
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

BUDGETS=(680,720,800)
SEEDS=(1234,2345,3456)
TEST_N=2000
SPECTRAL_ABS_THRESHOLD=0.01
SPECTRAL_REL_THRESHOLD=0.10
OMEGA_THRESHOLD=0.002


def read_csv(p):
    with p.open(newline='',encoding='utf-8-sig') as f:
        r=csv.DictReader(f)
        return r.fieldnames or [],list(r)

def first_columns(p):
    if not p.is_file(): return []
    with p.open(newline='',encoding='utf-8-sig') as f:
        return next(csv.reader(f),[])

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def asf(r,key,ctx):
    try:
        x=float(r[key])
        if not math.isfinite(x): raise ValueError('nonfinite')
        return x
    except (ValueError,TypeError,KeyError) as ex:
        raise ValueError(f'{ctx}: invalid {key}: {r.get(key)}') from ex

def asint(r,key,ctx):
    x=asf(r,key,ctx)
    if int(x)!=x:raise ValueError((ctx,key,x))
    return int(x)

def chk(cond,msg):
    if not cond:raise RuntimeError('STOP: '+str(msg))

def write_csv_x(p,rows):
    chk(bool(rows),'empty output '+str(p))
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader();w.writerows(rows)

def write_json_x(p,x):
    with p.open('x',encoding='utf-8') as f:
        json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def paths():
    w=Path(os.environ['WORK'])
    sc=Path(os.environ['SCRATCH'])
    run=sc/'KH_SUB_FINAL_V1_wBqD1X9g'
    p4=w/'C50_FINAL_PINN_VS_SHOOTING_V1_20261109'
    conv=run/'CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL/CLASSICAL_REFINEMENT_ALL_2012.csv'
    status=run/'CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL/CLASSICAL_REFINEMENT_STATUS.json'
    direct=p4/'DIRECT_VS_HYBRID_PAIRED_AUDIT_V1_20261113/PAIRED_BY_POINT.csv'
    hybrid=p4/'PINN_SEEDED_SHOOT_TEST2000_V1_20261111'
    p12spec=run/'p12_best/P12_BEST_SPECTRAL.csv'
    p12modal=run/'P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv'
    p1ref=run/'P1_BEST_VS_CLASSICAL_REFERENCE_V1.csv'
    master=p4/'FINAL_ARTICLE_MASTER_TABLE_V1_20261113/MASTER_SPECTRAL_MODAL_TIMING.csv'
    continuity_freeze=run/'CLASSICAL_CONTINUITY_V1/CLASSICAL_CONTINUITY_REVIEW_FREEZE_V1.json'
    p12_freeze=run/'P12_MODAL_INDEPENDENT_V2/P12_BEST_FINAL_FREEZE_MANIFEST.json'
    return locals()

def random_candidates(p4):
    found=[]
    if not p4.is_dir():return found
    # Walk only branches with random in path/name; skip known 18k direct/hybrid and timings
    for parent,dirs,files in os.walk(p4):
        dirs[:]=[d for d in dirs if d not in ('__pycache__','.git')]
        for name in files:
            if not name.lower().endswith('.csv'):continue
            path=Path(parent)/name
            if 'random' not in str(path.relative_to(p4)).lower():continue
            cols=first_columns(path)
            if 'test_id' in cols and ('ci_pred' in cols or 'ci' in cols):
                found.append((path,cols))
    return found

def inspect(a):
    p=paths()
    for k in ('conv','status','direct','p12spec','p12modal','p1ref','master','continuity_freeze','p12_freeze'):
        path=p[k];print('INPUT',k,'EXISTS',path.is_file(),'PATH',path)
        if path.suffix=='.csv' and path.is_file():
            cols,rows=read_csv(path)
            print('  ROWS',len(rows),'COLS',cols)
            if rows: print('  FIRST',str(rows[0])[:750])
    hy=p['hybrid']/'hybrid_N720_seed1234_chunk00.csv'
    print('HYBRID_SAMPLE',hy,'EXISTS',hy.is_file())
    if hy.is_file():
        cols,rs=read_csv(hy);print('  ROWS',len(rs),'COLS',cols)
    randoms=random_candidates(p['p4'])
    print('RANDOM_CANDIDATES',len(randoms))
    for f,cols in randoms[:35]:print(' RANDOM',f,'COLS',cols)
    print('INSPECTION_COMPLETE_NO_FILES_MODIFIED')

def classical(p):
    cols,rs=read_csv(p['conv'])
    chk(len(rs)==2012,f'classical row count {len(rs)}')
    chk({'point_id','kind','ci_R0','err_ci_reference_est','err_p_reference_est','pass_ci_and_all_fields'}<=set(cols),'classical schema differs')
    chk(all(r['status']=='COMPUTED' for r in rs),'classical computed failure')
    chk(all(r['pass_ci_and_all_fields']=='True' for r in rs),'classical convergence failure')
    test={r['point_id']:r for r in rs if r['kind']=='TEST'}
    p12={r['point_id']:r for r in rs if r['kind'] in ('P1','P2')}
    ids={f'T2000_{i:04d}' for i in range(TEST_N)}
    chk(set(test)==ids,'missing/duplicated classical TEST ids')
    chk(len(p12)==12,'missing P1/P2 classical ids')
    with p['status'].open() as f: status=json.load(f)
    chk(status['test_converged_ci_and_all_fields']==2000,'convergence status mismatch')
    return test,p12

def method_records(r,method,budget,seed,source,test):
    """Preserve all 2000 attempts, including numerical failures without a ci_pred."""
    ctx=f'{method},N{budget},s{seed},{r.get("test_id")}'
    chk(r.get('test_id') in test,ctx+' unknown TEST id')
    t=test[r['test_id']]
    frozen=asf(t,'ci_R0',ctx)
    if r.get('ci_ref') not in (None,''):
        cre=asf(r,'ci_ref',ctx)
        chk(abs(cre-frozen)<=1e-8,f'{ctx} ci_ref mismatch {cre} vs {frozen}')
    delta=asf(t,'err_ci_reference_est',ctx)
    chk(delta>=0,'negative classical error')
    alpha=asf(t,'alpha',ctx)
    d={'method':method,'budget':budget if budget is not None else 'NA','seed':seed,
       'test_id':r['test_id'],'ci_ref_frozen':frozen,'alpha':alpha,
       'ci_ref_numerical_error_est':delta,
       'classical_p_rel_l2_full_error_est':asf(t,'err_p_reference_est',ctx),
       'modal_margin_comparable':'NOT_ESTABLISHED_P4_SCORING_MASK_AND_NORMALIZATION',
       'source_file':str(source)}
    for col in ('p_rel','q_rel','rho_rel','u_rel','v_rel','gamma_rel','p_overlap','q_overlap',
                'joint_success','metric_success','numerical_success','optimizer_success','historical_six_threshold_pass'):
        if col in r: d['original_'+col]=r[col]
    for col in ('q','u','v','rho'):
        d[f'classical_{col}_rel_l2_full_error_est']=asf(t,f'err_{col}_reference_est',ctx)
    raw=r.get('ci_pred')
    try:
        cpred=float(raw)
        if not math.isfinite(cpred):raise ValueError('nonfinite')
    except (ValueError,TypeError):
        # Some unsuccessful shooting attempts have no converged eigenvalue.
        # Never invent a prediction or drop failed attempts from the denominator.
        indicators=[str(r.get(k,'')).strip().lower() for k in
                    ('numerical_success','optimizer_success','joint_success','success')]
        chk(any(x in ('false','0','no','failed') for x in indicators),
            f'{ctx} missing/nonfinite ci_pred without an explicit failure status')
        d.update({'ci_pred':'','ci_error_nominal':'','ci_error_lower':'','ci_error_upper':'',
                  'ci_rel_reg_lower':'','ci_rel_reg_upper':'',
                  'omega_abs_lower':'','omega_abs_upper':'',
                  'spectral_joint_robust':'NO_NUMERICAL_PREDICTION',
                  'spectral_ci_abs_uncertainty_flag':'NO_NUMERICAL_PREDICTION',
                  'spectral_ci_rel_uncertainty_flag':'NO_NUMERICAL_PREDICTION',
                  'spectral_omega_uncertainty_flag':'NO_NUMERICAL_PREDICTION'})
        return d
    err=abs(cpred-frozen)
    lo=max(0.,err-delta);hi=err+delta
    absc0=abs(frozen)
    denlo=max(0.05,max(0.,absc0-delta))
    denhi=max(0.05,absc0+delta)
    rel_lo=lo/denhi;rel_hi=hi/denlo
    omega_lo=abs(alpha)*lo;omega_hi=abs(alpha)*hi
    thresholds={
        'ci_abs':(lo,hi,SPECTRAL_ABS_THRESHOLD),
        'ci_rel_reg':(rel_lo,rel_hi,SPECTRAL_REL_THRESHOLD),
        'omega_abs':(omega_lo,omega_hi,OMEGA_THRESHOLD)
    }
    cats={k:('PASS_ROBUST' if h<=th else 'FAIL_ROBUST' if l>th else 'UNCERTAIN')
          for k,(l,h,th) in thresholds.items()}
    d.update({'ci_pred':cpred,'ci_error_nominal':err,
       'ci_error_lower':lo,'ci_error_upper':hi,
       'ci_rel_reg_lower':rel_lo,'ci_rel_reg_upper':rel_hi,
       'omega_abs_lower':omega_lo,'omega_abs_upper':omega_hi,
       'spectral_ci_abs_uncertainty_flag':cats['ci_abs'],
       'spectral_ci_rel_uncertainty_flag':cats['ci_rel_reg'],
       'spectral_omega_uncertainty_flag':cats['omega_abs'],
       'spectral_joint_robust':('PASS_ROBUST' if all(c=='PASS_ROBUST' for c in cats.values())
                                else 'FAIL_ROBUST' if any(c=='FAIL_ROBUST' for c in cats.values()) else 'UNCERTAIN')})
    return d

def all_direct(p,test):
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

def all_hybrid(p,test):
    out=[];seen=set()
    for b in BUDGETS:
        for s in SEEDS:
            for c in range(20):
                path=p['hybrid']/f'hybrid_N{b}_seed{s}_chunk{c:02d}.csv'
                chk(path.is_file(),'missing '+str(path))
                cols,rs=read_csv(path)
                chk(len(rs)==100,'hybrid non100 rows '+str(path))
                chk({'test_id','ci_pred'}<=set(cols),'hybrid columns missing '+str(path))
                for r in rs:
                    key=(b,s,r['test_id'])
                    chk(key not in seen,'hybrid duplicated key '+str(key));seen.add(key)
                    if r.get('budget') not in (None,''):
                        chk(asint(r,'budget','hybrid')==b,'wrong budget '+str(path))
                    if r.get('seed') not in (None,''):
                        chk(asint(r,'seed','hybrid')==s,'wrong seed '+str(path))
                    out.append(method_records(r,'PINN_seeded_shooting',b,s,path,test))
    chk(len(seen)==18000,'hybrid key count not 18000')
    for b in BUDGETS:
        for s in SEEDS:
            chk(sum(k[0]==b and k[1]==s for k in seen)==2000,f'hybrid config incomplete {b} {s}')
    return out

def random_file_rows(p):
    """Accept one canonical 6000-row CSV OR a non-overlapping set of random chunks.

    Fail closed on conflicting/duplicate source records, never silently take first.
    """
    candidates=random_candidates(p['p4'])
    combined=[];fragments=[]
    for f,cols in candidates:
        _,rs=read_csv(f)
        if 'ci_pred' not in cols or not rs: continue
        if 'seed' not in cols:
            match=re.search(r'(?:seed[_-]?|_s)(1234|2345|3456)(?:[^0-9]|$)',str(f),re.I)
            if not match:continue
            for r in rs:r['seed']=match.group(1)
        if any(r.get('seed') not in ('1234','2345','3456') for r in rs):continue
        if len(rs)==6000:
            counts=Counter(r['seed'] for r in rs)
            if set(counts)=={'1234','2345','3456'} and set(counts.values())=={2000}:
                combined.append((f,rs))
        else:
            fragments.append((f,rs))
    if len(combined)==1:return combined[0][1],[combined[0][0]]
    if len(combined)>1:
        raise RuntimeError('STOP: multiple 6000-row random candidates: '+str([str(x[0]) for x in combined]))
    # This only succeeds if all discoverable chunks together form exactly one
    # exhaustive, non-repeated 6000-row dataset.
    rows=[];sources=[];seen=set()
    for f,rs in fragments:
        for r in rs:
            key=(r['seed'],r['test_id'])
            if key in seen:
                raise RuntimeError('STOP: random source fragments overlap at '+str(key)+
                                   '; inspect source paths and remove ambiguity: '+str(f))
            seen.add(key)
            r['__random_source_path']=str(f)
            rows.append(r)
        sources.append(f)
    if len(rows)==6000 and len(seen)==6000:
        return rows,sources
    raise RuntimeError('STOP: canonical random pointwise records not unambiguously found: '
                       f'{len(rows)} records, {len(sources)} candidate sources. '
                       'Run inspect and supply the exact canonical source set.')

def all_random(p,test):
    rs,files=random_file_rows(p)
    seen=set();out=[]
    for r in rs:
        s=asint(r,'seed','RANDOM');key=(s,r['test_id'])
        chk(s in SEEDS,'random unexpected seed')
        chk(key not in seen,'duplicate random key '+str(key));seen.add(key)
        out.append(method_records(r,'random_seeded_shooting',None,s,Path(r.get('__random_source_path',str(files[0]))),test))
    chk(len(seen)==6000,'random missing keys')
    return out

def p12_results(p,ref):
    scol,sp=read_csv(p['p12spec']);mcol,mm=read_csv(p['p12modal']);chk(len(mm)==115,'modal best not 115')
    chk(len(sp)==1215,'spectral best not 1215')
    rows=[];seen=set()
    for m in mm:
        kind=m['project'];var=m['variant'];seed=asint(m,'seed','P12');al=asf(m,'alpha','P12')
        pair=[x for x in ref.values() if x['kind']==kind and abs(asf(x,'alpha','REF')-al)<1e-6]
        chk(len(pair)==1,f'P12 modal alpha ref ambiguous {kind} {al}')
        t=pair[0];c0=asf(t,'ci_R0','P12');delta=asf(t,'err_ci_reference_est','P12')
        hit=[x for x in sp if x['project']==kind and x['variant']==var and
             asint(x,'seed','P12SPEC')==seed and abs(asf(x,'alpha','P12SPEC')-al)<1e-6]
        chk(len(hit)==1,f'P12 spectral best alpha ambiguous {kind} {var} {seed} {al}: {len(hit)}')
        pred=asf(hit[0],'ci_pred','P12');err=abs(pred-c0)
        if hit[0].get('ci_ref') not in ('',None):
            chk(abs(asf(hit[0],'ci_ref','P12')-c0)<1e-6,f'P12 ci ref mismatch {kind} {al}')
        k=(kind,var,seed,round(al,8));chk(k not in seen,'duplicate P12');seen.add(k)
        result={'project':kind,'variant':var,'seed':seed,'alpha':al,'ci_pred':pred,
                'ci_ref_frozen':c0,'ci_error_nominal':err,'ci_ref_numerical_error_est':delta,
                'ci_error_lower':max(0,err-delta),'ci_error_upper':err+delta,
                'p_rel_l2_complex_optimal_gauge':asf(m,'p_rel_l2_complex_optimal_gauge','P12'),
                'gamma_rel_l2_full':asf(m,'gamma_rel_l2_full','P12'),
                'classical_p_rel_l2_full_error_est':asf(t,'err_p_reference_est','P12'),
                'modal_margin_comparable':'NOT_ESTABLISHED_DIFFERENT_DOMAIN_AND_INTERPOLATION'}
        rows.append(result)
    chk(len(rows)==115 and len(seen)==115,'P12 output cardinality')
    return rows

def apply_rescoring(p, allrows):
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

def verify_master(p, allrows):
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

def compute(a):
    p=paths();dest=a.out.resolve()
    chk(dest.is_relative_to(Path(os.environ['SCRATCH']).resolve()),'output must be on SCRATCH')
    chk(not dest.exists(),'output exists (never overwrite): '+str(dest))
    test,p12=classical(p)
    print('CLASSICAL_PROVENANCE_PASS TEST',len(test),'P12',len(p12),flush=True)
    direct=all_direct(p,test);print('DIRECT_PASS',len(direct),flush=True)
    hybrid=all_hybrid(p,test);print('HYBRID_PASS',len(hybrid),flush=True)
    random=all_random(p,test);print('RANDOM_PASS',len(random),flush=True)
    p12rows=p12_results(p,p12);print('P12_PASS',len(p12rows),flush=True)
    allrows=direct+hybrid+random
    rescore_audit,rescore_files=apply_rescoring(p,allrows)
    print("RESCORE_PASS",len(rescore_files),"files",sum(v["revised_records"] for v in rescore_audit.values()),"points",flush=True)
    master_audit=verify_master(p,allrows)
    print('MASTER_AUDIT',master_audit,flush=True)
    for key in ('continuity_freeze','p12_freeze'):
        chk(p[key].is_file(),'missing frozen source evidence '+str(p[key]))
    chk(len(allrows)==42000,'P4 total must be 42000')
    # Only now create outputs after every invariant and input source is verified.
    dest.mkdir(parents=True,exist_ok=False)
    write_csv_x(dest/'P4_POINTWISE_SPECTRAL_ERROR_BOUNDS_42000.csv',allrows)
    write_csv_x(dest/'P12_BEST_SPECTRAL_ERROR_BOUNDS_115.csv',p12rows)
    method_counts=Counter(r['method'] for r in allrows)
    totals=[]
    for method in ('PINN_direct_GPU','PINN_seeded_shooting','random_seeded_shooting'):
        rs=[x for x in allrows if x['method']==method]
        cats=Counter(r['spectral_joint_robust'] for r in rs)
        numeric=[r for r in rs if r['ci_error_nominal'] != '']
        totals.append({'method':method,'n':len(rs),'n_numeric_ci_predictions':len(numeric),
                       'n_no_numerical_prediction':cats['NO_NUMERICAL_PREDICTION'],
                       'spectral_pass_robust':cats['PASS_ROBUST'],
                       'spectral_fail_robust':cats['FAIL_ROBUST'],
                       'spectral_classification_uncertain':cats['UNCERTAIN'],
                       'ci_nominal_mean':sum(r['ci_error_nominal'] for r in numeric)/len(numeric) if numeric else '',
                       'ci_ref_uncertainty_mean':sum(r['ci_ref_numerical_error_est'] for r in rs)/len(rs),
                       'ci_ref_uncertainty_max':max(r['ci_ref_numerical_error_est'] for r in rs)})
    write_csv_x(dest/'P4_SPECTRAL_UNCERTAINTY_METHOD_SUMMARY.csv',totals)
    conf=defaultdict(list)
    for r in allrows:conf[(r['method'],r['budget'],r['seed'])].append(r)
    config_summary=[]
    for (method,budget,seed),items in sorted(conf.items()):
        nums=[r for r in items if r['ci_error_nominal']!='']
        chk(len(items)==2000,'config must have 2000 attempts')
        cases=Counter(r['spectral_joint_robust'] for r in items)
        config_summary.append({'method':method,'budget':budget,'seed':seed,
          'n_attempted':len(items),'n_ci_predictions':len(nums),
          'n_unavailable_prediction':cases['NO_NUMERICAL_PREDICTION'],
          'ci_mean_nominal':sum(r['ci_error_nominal'] for r in nums)/len(nums) if nums else '',
          'ci_mean_lower':sum(r['ci_error_lower'] for r in nums)/len(nums) if nums else '',
          'ci_mean_upper':sum(r['ci_error_upper'] for r in nums)/len(nums) if nums else '',
          'ci_max_nominal':max((r['ci_error_nominal'] for r in nums),default=''),
          'ci_max_lower':max((r['ci_error_lower'] for r in nums),default=''),
          'ci_max_upper':max((r['ci_error_upper'] for r in nums),default=''),
          'spectral_pass_robust':cases['PASS_ROBUST'],
          'spectral_fail_robust':cases['FAIL_ROBUST'],
          'spectral_uncertain':cases['UNCERTAIN']})
    chk(len(config_summary)==21,'expected 21 configurations')
    write_csv_x(dest/'P4_SPECTRAL_UNCERTAINTY_CONFIGURATIONS_21.csv',config_summary)
    joint_rows=[]
    for key,info in sorted(master_audit.items()):
        method,budget,seed=key.split('|')
        joint_rows.append({'method':method,'budget':budget,'seed':int(seed),
            'n_attempted':2000,'original_joint_pass':info['original_joint_pass'],
            'rescoring_promoted':info['rescoring_promoted'],
            'final_joint_pass':info['final_joint_pass'],
            'master_joint_pass':info['master_joint_pass']})
    chk(len(joint_rows)==21,'joint audit export must have 21 rows')
    write_csv_x(dest/'P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv',joint_rows)
    pg=defaultdict(list)
    for r in p12rows:pg[(r['project'],r['variant'])].append(r)
    p12summary=[]
    for (project,variant),rs in sorted(pg.items()):
        chk(len(rs)==(5 if project=='P1' else 55),'P12 group size mismatch')
        p12summary.append({'project':project,'variant':variant,'n_evaluations':len(rs),
          'ci_mean_nominal':sum(x['ci_error_nominal'] for x in rs)/len(rs),
          'ci_mean_lower':sum(x['ci_error_lower'] for x in rs)/len(rs),
          'ci_mean_upper':sum(x['ci_error_upper'] for x in rs)/len(rs),
          'p_nominal_mean':sum(x['p_rel_l2_complex_optimal_gauge'] for x in rs)/len(rs),
          'classical_p_numerical_error_mean_separate':sum(x['classical_p_rel_l2_full_error_est'] for x in rs)/len(rs),
          'modal_margin_status':'PENDING_SAME_METRIC_VERIFICATION'})
    write_csv_x(dest/'P12_BEST_UNCERTAINTY_SUMMARY_3.csv',p12summary)
    inputs=[p['conv'],p['status'],p['direct'],p['p12spec'],p['p12modal'],
            p['master'],p['continuity_freeze'],p['p12_freeze']]
    source_random=sorted({r['source_file'] for r in random})
    inputs.extend(Path(x) for x in source_random)
    inputs.extend(rescore_files)
    inputs.extend(p['hybrid']/f'hybrid_N{b}_seed{s}_chunk{c:02d}.csv'
                  for b in BUDGETS for s in SEEDS for c in range(20))
    manifest={'status':'POINTWISE_SPECTRAL_BOUNDS_COMPUTED_MODAL_COMPATIBILITY_PENDING',
              'n_test_reference':2000,'n_p12_reference':12,'n_p12_best_model_alpha':115,
              'n_p4_pointwise':len(allrows),'per_method':dict(method_counts),
              'meaning':'absolute ci error plus deterministic triangle inequality envelope of empirical frozen classical numerical estimate; not a statistical confidence interval',
              'relative_error_denominator':'max(abs(ci_ref),0.05), varying conservatively within numerical ci estimate',
              'modal_margin_status':'NOT_APPLIED: reference L2 full-domain differs from P4 masked modal-scoring; P12 V2 metric domain must also be checked',
              'frozen_test_and_model_files_modified':False,
              'script_sha256':sha(Path(__file__)),
              'input_sha256':{str(x):sha(x) for x in inputs},
              'source_random_csvs':source_random,
              'rescore_pointwise_audit':rescore_audit,
              'rescore_policy':'original_ci_preserved; final scores promote only exact reviewed V3 points',
              'master_joint_success_audit':master_audit,
              'outputs_sha256':{f.name:sha(f) for f in dest.glob('*.csv')}}
    write_json_x(dest/'FINAL_SPECTRAL_UNCERTAINTY_STATUS.json',manifest)
    print('UNCERTAINTY_COMPUTATION_COMPLETE',json.dumps({'n_p4':len(allrows),'n_p12':len(p12rows),'summary':totals}),flush=True)
    print('WARNING: MODAL +/- NOT ESTABLISHED; cannot freeze final article metrics yet',flush=True)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('inspect','compute'))
    a.add_argument('--out',type=Path,default=None)
    args=a.parse_args()
    if args.action=='inspect':inspect(args)
    else:
        chk(args.out is not None,'compute requires --out')
        compute(args)
if __name__=='__main__':main()
