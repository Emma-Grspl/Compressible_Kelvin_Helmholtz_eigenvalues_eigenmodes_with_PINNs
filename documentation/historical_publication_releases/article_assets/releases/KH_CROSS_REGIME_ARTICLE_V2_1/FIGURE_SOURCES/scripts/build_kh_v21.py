#!/usr/bin/env python3
"""Regenerate three KH editorial figures from the *bundled frozen V2 tables*.

No network, training, model loading, shooting, numerical solving, or new
scientific classification. Run from any directory:
    python3 FIGURE_SOURCES/scripts/build_kh_v21.py
Only the FIGURES/comparative directory under this V2.1 release is written.
Requirements: Python >=3.9, matplotlib, numpy.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np

RELEASE = Path(__file__).resolve().parents[2]
DATA = RELEASE / 'FIGURE_SOURCES' / 'data'
OUT = RELEASE / 'FIGURES' / 'comparative'

PINK = '#CC4C9A'  # PINN direct
GREEN = '#008B72' # PINN-seeded
BLUE = '#276FBF'  # random
ORANGE = '#B45F06' # subsonic multistart, regime identifier only
INK = '#18202B'
GRAY = '#626F7D'
LIGHT = '#F2F5F7'
GRID = '#DFE4E8'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10.5,
    'axes.labelsize': 11,
    'axes.titlesize': 11.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': INK,
    'text.color': INK,
    'axes.labelcolor': INK,
    'xtick.color': INK,
    'ytick.color': INK,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
    'savefig.facecolor': 'white',
})


def load(name):
    with (DATA / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def require(condition, explanation):
    if not condition:
        raise ValueError(f'FAILED: {explanation}')


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ('pdf', 'svg', 'png'):
        args = {'dpi': 320} if suffix == 'png' else {}
        fig.savefig(OUT / (name + '.' + suffix), bbox_inches='tight', pad_inches=0.16, **args)
    plt.close(fig)


def panel_letter(ax, letter):
    ax.text(-0.15, 1.075, f'({letter})', transform=ax.transAxes,
            fontweight='bold', fontsize=13.0, va='bottom', clip_on=False)


def label_figure_axes(ax, y_ticks, ylim, y_label='Joint success (%)'):
    ax.set_ylim(*ylim)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f'{v:g}%' for v in y_ticks])
    ax.set_ylabel(y_label, labelpad=9)
    ax.grid(axis='y', color=GRID, linewidth=.75, zorder=0)
    ax.tick_params(axis='both', length=0, pad=6)


# ── CF03: no shared numerical certificate for direct PINN ───────────────
def make_cf03():
    fig, ax = plt.subplots(figsize=(11.6, 6.2))
    fig.subplots_adjust(left=.055, right=.985, bottom=.08, top=.97)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    def box(x, y, w, h, words, edge, face='white', fontsize=10.4):
        patch = FancyBboxPatch((x, y-h/2), w, h,
                               boxstyle='round,pad=0.007,rounding_size=0.013',
                               linewidth=1.35, facecolor=face, edgecolor=edge,
                               transform=ax.transAxes, clip_on=False)
        ax.add_patch(patch)
        ax.text(x+w/2, y, words, transform=ax.transAxes, ha='center',
                va='center', fontsize=fontsize, fontweight='medium',
                linespacing=1.25, clip_on=False)
        return x, x+w

    def arr(x0, x1, y, color=GRAY):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle='-|>',
             mutation_scale=11, linewidth=1.6, color=color,
             transform=ax.transAxes, clip_on=False))

    # Top row: TRAIN data have no edge to TEST-reference scoring.
    ax.text(.009, .972, '(a)', transform=ax.transAxes, fontweight='bold', fontsize=14)
    ax.text(.074, .971, 'Atlas construction (TRAIN only)', transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='top')
    first = box(.11, .863, .205, .108, 'Classical TRAIN anchors\n+ physics constraints', GRAY, fontsize=11)
    second = box(.398, .863, .185, .108, 'PINN training', PINK, fontsize=11)
    third = box(.675, .863, .235, .108, 'Frozen neural atlas\n+ regime-specific routing', PINK, fontsize=10.6)
    arr(first[1]+.012, second[0]-.014, .863)
    arr(second[1]+.012, third[0]-.014, .863)
    ax.plot([.012, .985], [.739, .739], color=GRID, linewidth=1.2, transform=ax.transAxes)

    ax.text(.009, .698, '(b)', transform=ax.transAxes, fontweight='bold', fontsize=14)
    ax.text(.075, .698, 'Frozen TEST evaluation', transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='top')

    # Lanes: the direct method NEVER enters the classical certificate.
    # The two shooting paths share operations conceptually; their regime-specific
    # numerical details are deliberately not asserted identical.
    xs=[.156,.289,.487,.674,.858]
    ws=[.100,.158,.150,.147,.116]
    rows=[
       ('Direct PINN', .586, PINK, [
          'Physical\nparameters', 'Frozen expert\nselection',
          'Neural eigenvalue\n+ pressure mode', None, 'Scientific\nTEST scoring']),
       ('PINN-seeded', .404, GREEN, [
          'Physical\nparameters', 'Frozen expert\n+ eigenvalue seed',
          'Classical\nshooting', 'Root + modal\ncertification',
          'Scientific\nTEST scoring']),
       ('Random shooting', .222, BLUE, [
          'Physical\nparameters', 'Independent random\nspectral start',
          'Classical\nshooting', 'Root + modal\ncertification',
          'Scientific\nTEST scoring'])
    ]
    for lane, y, color, labels in rows:
        ax.text(.009, y, lane, transform=ax.transAxes, va='center',
                fontweight='bold', fontsize=10.7, color=color)
        coords=[]
        for x,w,label in zip(xs,ws,labels):
            coords.append((x,x+w))
            if label is not None:
                box(x,y,w,.115,label,color if x != xs[0] else GRAY,
                    LIGHT if x == xs[-1] else 'white', fontsize=9.4)
        if labels[3] is None:  # bypass certificate, direct to scoring
            for i,j in [(0,1),(1,2),(2,4)]:
                arr(coords[i][1]+.008,coords[j][0]-.011,y,color)
        else:
            for i in range(4):
                arr(coords[i][1]+.008,coords[i+1][0]-.011,y,color)

    ax.text(.51, .060,
            'Only shooting paths use classical root and modal certification. '
            'TEST references enter the final scientific score.',
            ha='center', transform=ax.transAxes, fontsize=9.35, color=GRAY)
    save(fig,'CF03_METHOD_WORKFLOW')


# ── CF05A: actual grouped budgets, no artificial connected trajectory ──
def make_cf05a():
    sub = load('T05_SUBSONIC_RESULTS.csv')
    sup = load('T06_SUPERSONIC_RESULTS.csv')
    paired = load('S10_PAIRED_TRANSITIONS.csv')
    submap = {}
    for r in sub:
        if r['method'] in ('Direct PINN','PINN-seeded shooting') and r['budget'] in ('N680','N720','N800'):
            key=(r['method'],r['budget'],int(r['seed']))
            require(key not in submap,'duplicate subsonic configuration')
            require(int(r['n'])==2000,'subsonic n != 2000')
            submap[key]=int(r['joint'])
    require(len(submap)==18,'expected exactly 18 subsonic method/config rows')
    require(sum(v for (m,_,_),v in submap.items() if m=='Direct PINN')==17878,'sub direct pooled != 17878')
    require(sum(v for (m,_,_),v in submap.items() if m=='PINN-seeded shooting')==17991,'sub seeded pooled != 17991')

    sup_direct={r['atlas']:int(r['joint']) for r in sup if r['method']=='Direct PINN'}
    sup_pairs={r['configuration']:r for r in paired if r['regime']=='Supersonic' and r['configuration'] in ('REFERENCE','SEED_2345','SEED_3456')}
    require(len(sup_direct)==len(sup_pairs)==3,'sup atlas rows mismatch')
    sup_seeded={k:int(r['both'])+int(r['hybrid_only']) for k,r in sup_pairs.items()}
    require(sum(sup_direct.values())==5602,'sup direct pooled != 5602')
    require(sum(sup_seeded.values())==5847,'sup seeded pooled != 5847')
    require(all(int(sup_pairs[k]['both'])+int(sup_pairs[k]['direct_only'])==sup_direct[k] for k in sup_pairs),'sup direct transitions do not agree')

    fig,(ax1,ax2) = plt.subplots(1,2,figsize=(11.5,4.7),gridspec_kw={'width_ratios':[1.16,1]})
    fig.subplots_adjust(left=.075,right=.975,bottom=.18,top=.80,wspace=.31)
    budgets=['N680','N720','N800']; seeds=[1234,2345,3456]
    for i,b in enumerate(budgets):
        for j,s in enumerate(seeds):
            xpos=i+[-.23,0,.23][j]
            dp=100*submap['Direct PINN',b,s]/2000
            hp=100*submap['PINN-seeded shooting',b,s]/2000
            ax1.plot(xpos-.025,dp,'o',ms=7,color=PINK, mec='white',mew=.7,zorder=4)
            ax1.plot(xpos+.025,hp,'s',ms=6.7,color=GREEN,mec='white',mew=.7,zorder=4)
        m=100*sum(submap['Direct PINN',b,s] for s in seeds)/(2000*3)
        ax1.plot([i-.305,i+.305],[m,m],color=PINK,ls='--',linewidth=1.15,alpha=.72)
        ax1.text(i,99.055,f'mean {m:.2f}%',ha='center',va='top',fontsize=8.5,color=PINK)
    ax1.set_xlim(-.48,2.48)
    ax1.set_xticks(range(3),budgets)
    label_figure_axes(ax1,[99,99.25,99.5,99.75,100],(98.98,100.08))
    ax1.set_xlabel('Classical anchor budget')
    ax1.text(.5,1.04,'Subsonic: three neural seeds per budget',transform=ax1.transAxes,
             ha='center',fontweight='medium',fontsize=11)
    ax1.legend(handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor=PINK,
          markeredgecolor='white',markersize=7,label='Direct PINN'),
          Line2D([0],[0],marker='s',color='none',markerfacecolor=GREEN,
          markeredgecolor='white',markersize=7,label='PINN-seeded shooting')],
          loc='lower center',bbox_to_anchor=(.50,1.095),ncol=2,frameon=False,fontsize=9.8)
    panel_letter(ax1,'a')

    labels=['REFERENCE','SEED_2345','SEED_3456']
    for i,key in enumerate(labels):
        d=100*sup_direct[key]/2000
        h=100*sup_seeded[key]/2000
        ax2.plot([i-.12,i+.12],[d,h],color='#AFB7BF',lw=1.2,zorder=2)
        ax2.plot(i-.12,d,marker='o',ms=7.5,color=PINK,mec='white',mew=.7,zorder=4)
        ax2.plot(i+.12,h,marker='s',ms=7.5,color=GREEN,mec='white',mew=.7,zorder=4)
        ax2.annotate(str(sup_direct[key]),(i-.12,d),xytext=(-8,-17),textcoords='offset points',
                     ha='center',va='center',fontsize=9,color=PINK)
        ax2.annotate(str(sup_seeded[key]),(i+.12,h),xytext=(8,12),textcoords='offset points',
                     ha='center',va='center',fontsize=9,color=GREEN)
    ax2.set_xlim(-.55,2.55)
    ax2.set_xticks(range(3), ['Reference','Seed 2345','Seed 3456'])
    label_figure_axes(ax2,[90,92,94,96,98,100],(89.9,100.25))
    ax2.set_xlabel('Nearest-anchor neural realization')
    ax2.text(.5,1.04,'Supersonic: frozen realizations',transform=ax2.transAxes,
             ha='center',fontweight='medium',fontsize=11)
    panel_letter(ax2,'b')

    fig.text(.5,.041,
       'Markers denote individual configurations; dashed lines indicate descriptive budget means. '
       'No independence or causal effect is inferred.',
       ha='center',fontsize=8.7,color=GRAY)
    save(fig,'CF05A_CONFIGURATION_SENSITIVITY')


# ── CF05B: clear success and attempt-count panels; no chart overlays ──
def make_cf05b():
    data=load('RANDOM_MULTISTART.csv')
    byreg=defaultdict(list)
    for r in data:
        require(int(r['budget']) in (1,2,3),'multistart budget not in 1,2,3')
        require(int(r['n'])==2000,'multistart n != 2000')
        require(0<=int(r['joint_success'])<=2000,'multistart success bounds')
        require(math.isclose(float(r['joint_rate_pct']),int(r['joint_success'])/20,abs_tol=1e-4),'incorrect rate')
        byreg[r['regime']].append(r)
    require(set(byreg)=={'Subsonic','Supersonic'},'missing multistart regime')
    for regime,rs in byreg.items():
        require(len(rs)==18,'expected six orders * three budgets per regime')
        require(all(sum(int(r['budget'])==k for r in rs)==6 for k in (1,2,3)), 'expected 6 orders per budget')
        orders={r['order'] for r in rs}
        require(len(orders)==6,'expected six seed permutations')
        require(all({int(r['budget']) for r in rs if r['order']==o}=={1,2,3} for o in orders),'permutation budgets incomplete')
        if regime=='Subsonic':
            require(all(int(r['joint_success'])==1953 and int(r['numerically_certified'])==1954 for r in rs if int(r['budget'])==3),'sub budget-3 counts mismatch')
    fig, axs=plt.subplots(2,2,figsize=(11.2,6.65),sharex='col',
          gridspec_kw={'height_ratios':[1.78,1.0]})
    fig.subplots_adjust(left=.075,right=.975,bottom=.15,top=.86,wspace=.28,hspace=.19)

    for col,(regime,color,ylim,yticks,attempt_ylim,att_ticks) in enumerate([
        ('Subsonic',ORANGE,(72,100),[75,80,85,90,95,100],(.94,1.40),[1.0,1.2,1.4]),
        ('Supersonic',BLUE,(45,90),[50,60,70,80,90],(.94,1.90),[1.0,1.4,1.8])
    ]):
        ax=axs[0,col]; axa=axs[1,col]; subset=byreg[regime]
        for k in (1,2,3):
            rr=sorted([r for r in subset if int(r['budget'])==k],key=lambda r:r['order'])
            success=np.array([float(r['joint_rate_pct']) for r in rr])
            attempts=np.array([float(r['mean_attempts']) for r in rr])
            jitter=np.linspace(-.11,.11,len(rr))
            ax.scatter(k+jitter,success,color=color,s=27,alpha=.61,edgecolors='white',linewidths=.35,zorder=3)
            ax.plot([k-.20,k+.20],[success.mean()]*2,color=INK,lw=2.1,zorder=4)
            axa.scatter(k+jitter,attempts,color=color,s=25,alpha=.61,edgecolors='white',linewidths=.35,zorder=3)
            axa.plot([k-.20,k+.20],[attempts.mean()]*2,color=INK,lw=2.1,zorder=4)
        ax.set_xlim(.65,3.35); axa.set_xlim(.65,3.35)
        ax.set_xticks([1,2,3]); axa.set_xticks([1,2,3])
        label_figure_axes(ax,yticks,ylim)
        axa.set_ylim(*attempt_ylim); axa.set_yticks(att_ticks)
        axa.set_ylabel('Mean starts used\nper TEST point',labelpad=9)
        axa.set_xlabel('Maximum starts, k')
        axa.grid(axis='y',color=GRID,linewidth=.75)
        for a in (ax,axa):
            a.tick_params(axis='both',length=0,pad=6)
        ax.text(.5,1.10,regime,transform=ax.transAxes,ha='center',fontweight='medium',fontsize=12)
        panel_letter(ax,'a' if col==0 else 'b')
        panel_letter(axa,'c' if col==0 else 'd')

    fig.text(.5,.055,
             'Six permutations reuse the same three starts; symbols show orders and black ticks their means. '
             'Certification rules and TEST supports differ.',
             ha='center',fontsize=8.7,color=GRAY)
    save(fig,'CF05B_RANDOM_MULTISTART')


if __name__=='__main__':
    make_cf03()
    make_cf05a()
    make_cf05b()
    print(f'V2.1 regenerated: {OUT}')
