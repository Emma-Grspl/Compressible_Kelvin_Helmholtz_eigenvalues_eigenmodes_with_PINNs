#!/usr/bin/env python3
"""Create publication figures from archived coordinates and frozen counts."""
import csv,json,html,subprocess,statistics
from collections import Counter
from pathlib import Path
R=Path('/Users/emma.grospellier/Documents/ARTICLE_KH'); O=R/'article_assets/releases/KH_CROSS_REGIME_ARTICLE_V1_20261212'; F=O/'FIGURES/comparative'; C=O/'CAPTIONS'
PINK='#d45a9e';GREEN='#009e73';BLUE='#0072b2';GRAY='#73777c';INK='#111111';GRID='#d9dde2'
def rows(p):
 with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def yes(v):return str(v).lower() in ('true','1','yes')
def wr(p,s):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s.rstrip()+'\n',encoding='utf-8')
class S:
 def __init__(self,w=720,h=420):self.w=w;self.h=h;self.a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="7.2in" height="{h/100:.2f}in" viewBox="0 0 {w} {h}"><rect width="100%" height="100%" fill="white"/><style>text{{font-family:"DejaVu Sans",sans-serif;fill:#111}}.t{{font-size:9px}}.s{{font-size:10px}}.l{{font-size:12px}}.p{{font-size:13px;font-weight:bold}}.n{{font-size:9px;fill:#555}}</style>']
 def line(self,x1,y1,x2,y2,c=INK,w=1,d=None,o=1):self.a.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{c}" stroke-width="{w}" opacity="{o}"'+(f' stroke-dasharray="{d}"' if d else '')+'/>')
 def rect(self,x,y,w,h,fill='none',stroke=INK,sw=1,rx=0,o=1):self.a.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="{rx}" opacity="{o}"/>')
 def circle(self,x,y,r,fill,o=1):self.a.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" opacity="{o}"/>')
 def poly(self,pts,fill):self.a.append('<polygon points="'+' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)+f'" fill="{fill}"/>')
 def text(self,x,y,t,cl='s',anc='start',weight=None,rot=None):self.a.append(f'<text x="{x:.2f}" y="{y:.2f}" class="{cl}" font-family="DejaVu Sans" text-anchor="{anc}"'+(f' font-weight="{weight}"' if weight else '')+(f' transform="rotate({rot} {x} {y})"' if rot else '')+'>'+html.escape(str(t))+'</text>')
 def done(self):return '\n'.join(self.a+['</svg>'])
def axes(s,x,y,w,h,x0,x1,y0,y1,xlab,ylab):
 for i in range(5):
  yy=y+h-i*h/4;v=y0+i*(y1-y0)/4;s.line(x,yy,x+w,yy,GRID,.5);s.text(x-6,yy+3,f'{v:.2g}','t','end')
  xx=x+i*w/4;u=x0+i*(x1-x0)/4;s.text(xx,y+h+15,f'{u:.2g}','t','middle')
 s.line(x,y,x,y+h,INK,.8);s.line(x,y+h,x+w,y+h,INK,.8);s.text(x+w/2,y+h+31,xlab,'l','middle');s.text(x-37,y+h/2,ylab,'l','middle',rot=-90)
 return lambda a,b:(x+(a-x0)/(x1-x0)*w,y+h-(b-y0)/(y1-y0)*h)
def export(name,s):
 p=F/f'{name}.svg';wr(p,s.done());subprocess.run(['rsvg-convert','-f','pdf','-o',str(F/f'{name}.pdf'),str(p)],check=True);subprocess.run(['rsvg-convert','-f','png','-w','2304','-o',str(F/f'{name}.png'),str(p)],check=True)
def bar(s,x,base,w,pct,c,lab,val,scale=1.5):
 h=pct*scale;s.rect(x,base-h,w,h,c,c,0);s.text(x+w/2,base-h-5,val,'t','middle');s.text(x+w/2,base+14,lab,'t','middle')
def main():
 F.mkdir(parents=True,exist_ok=True)
 # Physical domains
 sub=rows(R/'subsonic/experiments/results/p4/article_metric_tables/TEST_PASS_MATRIX_2000x18.csv');sup=rows(R/'supersonic/classical/references/REF2000_CLASSICAL_2000.csv')
 s=S(720,390);s.text(25,24,'(a)','p');s.text(380,24,'(b)','p');a=axes(s,55,42,270,265,0,1,0,1,'M','η');b=axes(s,410,42,270,265,1,2,.05,.40,'M','α')
 for r in sub:s.circle(*a(float(r['Mach']),float(r['eta'])),1.2,PINK,.42)
 for r in sup:s.circle(*b(float(r['Mach']),float(r['alpha'])),1.2,GREEN,.42)
 s.text(190,55,'Subsonic TEST2000: (M, η)','s','middle',weight='bold');s.text(545,55,'Supersonic FIX1: (M, α)','s','middle',weight='bold');s.text(360,360,'Separate parameterizations; no inferred continuation across M = 1.','n','middle');export('CF01_PHYSICAL_DOMAINS',s)
 # Atlases
 atlas=json.load(open(R/'subsonic/experiments/results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01/atlas/ATLAS.json'));sa=rows(R/'subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/source/C50_N720_ANCHOR_BUDGET_ABLATION_V1/N800/data/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv');reg=rows(R/'supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/MODEL_REGISTRY.csv');aa=rows(R/'supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/ANCHOR_COORDINATES.csv')
 s=S(720,410);s.text(25,24,'(a)','p');s.text(380,24,'(b)','p');a=axes(s,55,43,275,275,0,1,0,1,'M','η');b=axes(s,405,43,275,275,1,2,.05,.40,'M','α')
 for m in atlas['models']:
  x1,y1=a(float(m['mach_min']),float(m['eta_max']));x2,y2=a(float(m['mach_max']),float(m['eta_min']));s.rect(x1,y1,x2-x1,y2-y1,'none',PINK,.65,o=.55)
 for r in sa[::3]:s.circle(*a(float(r['Mach']),float(r['eta'])),1,INK,.5)
 seen=set()
 for r in reg:
  if r['atlas']!='REFERENCE' or r['parent'] in seen:continue
  seen.add(r['parent']);x1,y1=b(float(r['mach_min']),float(r['alpha_max']));x2,y2=b(float(r['mach_max']),float(r['alpha_min']));s.rect(x1,y1,x2-x1,y2-y1,'none',GREEN,.8,o=.65)
 for r in aa:s.circle(*b(float(r['Mach']),float(r['alpha'])),1,INK,.5)
 s.text(192,55,'50 charts; canonical N720 atlas','s','middle',weight='bold');s.text(543,55,'17 experts; 246 unique / 358 allocations','s','middle',weight='bold');s.text(360,375,'Counts reflect regime-specific designs, not a controlled capacity comparison.','n','middle');export('CF02_NEURAL_ATLASES',s)
 # Workflow and continuity
 s=S(720,430);s.text(20,24,'(a)','p');s.text(20,260,'(b)','p')
 for x,t,c in [(30,'TRAIN anchors + physics',GRAY),(220,'PINN expert atlas',PINK),(410,'Autonomous routing',PINK)]:s.rect(x,45,145,42,'#fafafa',c,1.3,5);s.text(x+72,70,t,'s','middle',weight='bold')
 for x in (175,365):s.line(x,66,x+45,66,INK,1.3);s.poly([(x+45,66),(x+37,62),(x+37,70)],INK)
 for x,t,c,u in [(35,'Direct PINN',PINK,'spectral + modal fields'),(275,'PINN-seeded shooting',GREEN,'eigenvalue initialization only'),(525,'Random shooting',BLUE,'random spectral initialization')]:
  s.line(482,87,x+75,120,c,1.2);s.rect(x,120,160,43,'white',c,1.3,5);s.text(x+80,138,t,'s','middle',weight='bold');s.text(x+80,154,u,'n','middle');s.rect(x,178,160,32,'#fafafa',INK,1,4);s.text(x+80,198,'score' if x==35 else 'root + mode certificate','s','middle')
 s.rect(265,225,190,34,'white',INK,1.2,4);s.text(360,246,'TEST-reference scientific scoring','s','middle',weight='bold')
 stages=['P1–P2|PINN branch learning','P3|subsonic atlas','P4|PINN-seeded solver','Supersonic|experts + routing','Cross-regime|reliability audit']
 for i,t in enumerate(stages):
  x=24+i*138;u,v=t.split('|');s.rect(x,296,114,52,'#fafafa',[PINK,PINK,GREEN,BLUE,INK][i],1.2,5);s.text(x+57,316,u,'s','middle',weight='bold');s.text(x+57,333,v,'n','middle')
  if i<4:s.line(x+114,322,x+138,322,INK,1.1);s.poly([(x+138,322),(x+130,318),(x+130,326)],INK)
 s.text(360,390,'Certification is reference-free; TEST labels enter only the final scientific score.','n','middle');export('CF03_COMMON_WORKFLOW_AND_CONTINUITY',s)
 # Success and transitions
 s=S(720,440);s.text(20,24,'(a)','p');s.text(375,24,'(b)','p');s.text(20,255,'(c)','p');s.text(375,255,'(d)','p')
 for x,title,vals in [(45,'Subsonic (18k / 18k / 6k)',[(99.3222,'Direct',PINK,'17 878/18 000'),(99.95,'Seeded',GREEN,'17 991/18 000'),(76.3333,'Random',BLUE,'4 580/6 000')]),(400,'Supersonic nearest-anchor (6k each)',[(93.3667,'Direct',PINK,'5 602/6 000'),(97.45,'Seeded',GREEN,'5 847/6 000'),(51.3167,'Random',BLUE,'3 079/6 000')])]:
  s.text(x+130,46,title,'s','middle',weight='bold');s.line(x,215,x+260,215,INK,.8)
  for j,(pct,lab,col,val) in enumerate(vals):bar(s,x+20+j*82,215,48,pct,col,lab,val)
 sp=Counter(r['category'] for r in rows(R/'subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/PAIRED_DIRECT_VS_PINN_SEEDED.csv'));subvals=[sp['BOTH'],sp['DIRECT_ONLY'],sp['SHOOTING_ONLY'],sp['NEITHER']]
 supvals=[5548,54,299,99];labs=['Both','Direct only','Hybrid only','Neither'];cols=[GREEN,PINK,BLUE,GRAY]
 for off,vals,den in [(45,subvals,18000),(400,supvals,6000)]:
  for j,(v,l,c) in enumerate(zip(vals,labs,cols)):
   h=v/den*100;s.rect(off+j*70,405-h,48,h,c,c,0);s.text(off+24+j*70,399-h,f'{v:,}','t','middle');s.text(off+24+j*70,424,l,'t','middle')
 s.text(535,276,'nearest-anchor paired transitions','s','middle',weight='bold');export('CF04_SCIENTIFIC_SUCCESS_AND_TRANSITIONS',s)
 # Sensitivity + multistart
 sd=rows(R/'subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/PINN_DIRECT_FROZEN_BY_POINT.csv');dc=Counter((int(r['budget']),int(r['seed'])) for r in sd if yes(r['joint_success']));sh=rows(R/'supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv');dr={a:rows(R/f'supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/POINTWISE_{a}_2000.csv') for a in ('REFERENCE','SEED_2345','SEED_3456')};mu=rows(R/'documentation/cross_regime_audit/P4_RANDOM_MULTISTART_NUMERIC_STOP_V2/NUMERIC_STOP_SUMMARY_6_PERMUTATIONS.csv')
 s=S(720,420);s.text(20,24,'(a)','p');s.text(250,24,'(b)','p');s.text(490,24,'(c)','p')
 for i,b in enumerate((680,720,800)):
  s.text(65,84+i*63,f'N{b}','s','end')
  for j,se in enumerate((1234,2345,3456)):
   n=dc[b,se];s.rect(75+j*48,52+i*63,42,42,PINK,'white',1,o=.45+(n-1980)/30);s.text(96+j*48,78+i*63,n,'s','middle',weight='bold')
 for j,se in enumerate((1234,2345,3456)):s.text(96+j*48,260,se,'t','middle')
 s.text(143,280,'Neural seed','l','middle')
 for j,a in enumerate(dr):
  x=270+j*66;d=sum(yes(r['joint_pass']) for r in dr[a]);h=sum(yes(r['joint_pass']) for r in sh if r['method']=='PINN_SEEDED_SHOOTING' and r['atlas']==a);bar(s,x,235,22,d/20,PINK,'D',str(d),1.5);bar(s,x+25,235,22,h/20,GREEN,'H',str(h),1.5);s.text(x+23,258,a.replace('SEED_','S'),'t','middle')
 s.text(350,280,'Nearest-anchor realization','l','middle')
 raw=rows(R/'subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/RANDOM_SEEDED_SHOOTING_BY_POINT.csv');lk={(r['test_id'],r['config']):r for r in raw};tids=sorted({r['test_id'] for r in raw});orders=[r['order'] for r in mu]
 for i,b in enumerate((1,2,3)):
  x=540+i*60;nums=[];atts=[]
  for order in orders:
   n=0;na=0
   for tid in tids:
    selected=None
    for seed in order.split('-')[:b]:
     na+=1;q=lk[tid,seed]
     if yes(q['root_certified']) and yes(q['modal_numeric_C1_pass']):selected=q;break
    if selected and yes(selected['joint_success']):n+=1
   nums.append(n);atts.append(na)
  for k,n in enumerate(nums):s.circle(x+(k-2.5)*2.5,238-n/2000*160,2.4,GREEN,.7)
  s.text(x,260,b,'s','middle');s.text(x,281,f'{min(atts)}–{max(atts)}','t','middle')
 s.text(600,299,'attempts used','n','middle');s.text(600,326,'Budget 3: 1 954 numeric; 1 953 joint','s','middle',weight='bold');s.text(360,390,'Configurations and seed orders are not independent statistical replicates.','n','middle');export('CF05_SENSITIVITY_AND_RANDOM_MULTISTART',s)
 # Timing scope figure
 lat=rows(R/'subsonic/experiments/results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/PINN_DIRECT_TIMING_V1_20261110/LATENCY_BY_POINT.csv');spec=statistics.median(float(r['spectral_p50_ms_3rep']) for r in lat);full=statistics.median(float(r['full_p50_ms_3rep']) for r in lat);rep=json.load(open(R/'supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/DIRECT_TIMING_V1/REPORT.json'))['summaries']['POOLED']['all_attempts'];vals=[1000*rep[k]['median'] for k in ('spectral_seconds','modal_seconds','total_seconds')]
 s=S(720,360);s.text(20,24,'(a)','p');s.text(380,24,'(b)','p');s.text(185,48,'Subsonic historical direct timing','s','middle',weight='bold');s.text(545,48,'Supersonic nearest-anchor direct timing','s','middle',weight='bold')
 bar(s,80,270,65,spec,PINK,'spectral',f'{spec:.3f} ms',3);bar(s,200,270,65,full,GREEN,'full native-grid',f'{full:.3f} ms',3)
 for i,(l,v,c) in enumerate(zip(('spectral','modal 241','total'),vals,(PINK,GREEN,BLUE))):bar(s,405+i*88,270,54,v,c,l,f'{v:.3f} ms',11)
 s.text(185,315,'4 Torch threads; routing included; variable native grid','n','middle');s.text(545,315,'warm CPU; route preassigned; checkpoints preloaded','n','middle');s.text(360,343,'Independent panels only — no cross-regime speedup is inferred.','n','middle');export('SF01_PARTIAL_TIMING_SCOPES',s)
 caps={'CF01_PHYSICAL_DOMAINS':'Sampled evaluation supports for the subsonic and supersonic studies. The subsonic population is parameterized by $(M,\\eta)$ and the supersonic FIX1 population by $(M,\\alpha)$. Separate axes neither identify the coordinates nor infer a continuous branch across $M=1$.','CF02_NEURAL_ATLASES':'Regime-specific neural atlases and classical TRAIN anchors. Rectangles show local expert domains and points show archived anchor coordinates; the subsonic anchors are thinned only for display. Expert counts are descriptive design characteristics, not a controlled capacity comparison.','CF03_COMMON_WORKFLOW_AND_CONTINUITY':'Common workflow and documented sequence of contributions. Only the neural eigenvalue seeds classical shooting. Root and fixed-root modal certification are reference-free; TEST references enter only the final scientific score.','CF04_SCIENTIFIC_SUCCESS_AND_TRANSITIONS':'Frozen joint success and paired direct-to-hybrid transitions. Exact numerators and denominators are shown. The comparison is descriptive because TEST populations, spectral dimensions and atlases differ.','CF05_SENSITIVITY_AND_RANDOM_MULTISTART':'Sensitivity across subsonic budgets and seeds, supersonic nearest-anchor realizations, and sequential subsonic random multistart. Six orders reuse the same attempts and are correlated policy evaluations.','SF01_PARTIAL_TIMING_SCOPES':'Available direct-inference timing measurements. The two panels have different thread, routing and modal-grid scopes and do not define a cross-regime speedup.'}
 for k,v in caps.items():wr(C/('supplementary' if k.startswith('SF') else 'main')/(k+'.tex'),v)
if __name__=='__main__':main()
