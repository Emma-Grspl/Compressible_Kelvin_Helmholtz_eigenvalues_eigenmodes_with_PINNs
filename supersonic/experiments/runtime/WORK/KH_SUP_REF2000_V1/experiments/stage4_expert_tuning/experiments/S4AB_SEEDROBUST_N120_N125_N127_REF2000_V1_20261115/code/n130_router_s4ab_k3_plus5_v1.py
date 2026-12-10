#!/usr/bin/env python3
"""S4_AB frozen router: K3 on original TRAIN anchors + five geometric rules.

No TEST labels or metrics are consulted at inference. Refuses out-of-domain.
The choice of this router was made with REF2000 diagnostics: in-sample result.
"""
import csv, json, math, argparse
from functools import lru_cache
from pathlib import Path

CHARTS=('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32','C40','C41')
# Order matters. Half-open intervals exactly as tested in V6.
RULES=(
 ('C00_C01',1.0875,1.1125,.102,.112,'C00','C01'),
 ('C01_C11',1.1375,1.1625,.180,.200,'C01','C11'),
 ('C12_C02',1.1375,1.1625,.215,.235,'C12','C02'),
 ('C20_C10',1.4375,1.4625,.090,.100,'C20','C10'),
 ('C31_C30',1.6625,1.6875,.100,.110,'C31','C30'),
)
LOW={'mach_min':1.0,'mach_max':1.0875,'alpha_min':.1,'alpha_max':.22}
HIGH={'mach_min':1.0375,'mach_max':1.1625,'alpha_min':.1,'alpha_max':.22}

def _inside(m,a,b,tol=1.e-9):
    return b[0]-tol<=m<=b[1]+tol and b[2]-tol<=a<=b[3]+tol

class Router:
    def __init__(self, cfgroot):
        self.cfgroot=Path(cfgroot)
        self.domains={}; self.anchors={}
        for chart in CHARTS:
            c=json.loads((self.cfgroot/(chart+'.json')).read_text())
            b=tuple(float(c[k]) for k in ('mach_min','mach_max','alpha_min','alpha_max'))
            assert b[0]<b[1] and b[2]<b[3], chart
            p=self.cfgroot.parent/'reference_datasets'/(chart+'_anchors.csv')
            with p.open(newline='') as f:
                items=list(csv.DictReader(f))
            xy=set()
            for r in items:
                if 'usable_as_training_anchor' in r and r['usable_as_training_anchor'].strip().lower() not in ('true','1','yes'):
                    continue
                m,a=float(r['Mach']),float(r['alpha'])
                assert math.isfinite(m) and math.isfinite(a) and _inside(m,a,b),chart
                xy.add((m,a))
            assert xy, chart
            self.domains[chart]=b
            self.anchors[chart]=sorted(xy)
    def eligible(self,m,a):
        return tuple(c for c in CHARTS if _inside(m,a,self.domains[c]))
    def select(self,M,alpha):
        M=float(M); alpha=float(alpha)
        choices=self.eligible(M,alpha)
        if not choices: raise ValueError(f'Outside all chart supports: M={M}, alpha={alpha}')
        def rank(chart):
            m0,m1,a0,a1=self.domains[chart]
            distances=sorted(math.hypot((m-M)/(m1-m0),(a-alpha)/(a1-a0)) for m,a in self.anchors[chart])
            return (sum(distances[:3])/min(3,len(distances)),chart)
        primary=min(choices,key=rank)
        selected=primary; applied=[]
        for name,m0,m1,a0,a1,src,dst in RULES:
            if selected==src and m0<=M<m1 and a0<=alpha<a1 and dst in choices:
                selected=dst;applied.append(name)
        kind='base'
        if selected=='C00':
            if ((1.0<=M<1.0125) or (1.0625<=M<1.0875 and alpha>=.094)
                or (1.0875<=M<1.1375)):
                kind='target'
        elif selected=='C01':
            low=_inside(M,alpha,(LOW['mach_min'],LOW['mach_max'],LOW['alpha_min'],LOW['alpha_max']))
            high=_inside(M,alpha,(HIGH['mach_min'],HIGH['mach_max'],HIGH['alpha_min'],HIGH['alpha_max']))
            if 1.0375<=M<1.0625 and alpha>=.1325 and high:
                kind='HIGH_BEST'
            elif 1.0625<M<=1.0875 and alpha<=.120 and low:
                kind='LOW_BEST'
            elif 1.0875<M<=1.1625 and alpha<=.110:
                kind='base'
            elif low and (M<=1.0625 or not high):
                kind='LOW_BEST'
            elif high:
                kind='HIGH_BEST'
            elif 1.0125<=M<1.0375:
                kind='redist'
        return {'chart':selected,'checkpoint_kind':kind,'initial_k3_chart':primary,'rules_applied':applied}

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--configs',required=True,help='Restored payload/reference_configs directory')
    a.add_argument('--mach',type=float,required=True)
    a.add_argument('--alpha',type=float,required=True)
    x=a.parse_args()
    print(json.dumps(Router(x.configs).select(x.mach,x.alpha),indent=2))
