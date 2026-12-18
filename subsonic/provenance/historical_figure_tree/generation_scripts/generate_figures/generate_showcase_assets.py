#!/usr/bin/env python3
"""Generate README/GitHub showcase visuals from validated frozen results."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image
import pandas as pd

from generate_core_assets import CLASSICAL, GRAY, PINN, PINN_DARK, RANDOM, SEEDED, ROOT, configure_style, export_figure

SHOW = ROOT / "assets/showcase"
SUMMARY = SHOW / "summary_diagrams"
PREVIEWS = SHOW / "previews"
THUMBS = SHOW / "thumbnails"
AUDIT = ROOT / "assets/full/audit_exports"


def ensure_dirs() -> None:
    for path in (SUMMARY, PREVIEWS, THUMBS, AUDIT): path.mkdir(parents=True, exist_ok=True)


def box(ax, xy, wh, text, color, *, fontsize=12, text_color="white", radius=.03, lw=1.0):
    patch=FancyBboxPatch(xy,*wh,boxstyle=f"round,pad=0.018,rounding_size={radius}",facecolor=color,edgecolor=color,linewidth=lw)
    ax.add_patch(patch); ax.text(xy[0]+wh[0]/2,xy[1]+wh[1]/2,text,ha="center",va="center",fontsize=fontsize,color=text_color,weight="bold")


def arrow(ax,start,end):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=16,color=GRAY,linewidth=1.6))


def banner() -> list[Path]:
    fig,ax=plt.subplots(figsize=(16,4.5)); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
    ax.text(.04,.82,"Learning subsonic Kelvin–Helmholtz instability",fontsize=25,weight="bold",color=CLASSICAL,va="center")
    ax.text(.04,.68,"Classical references · physics-informed neural networks · deterministic expert atlas",fontsize=14,color=GRAY,va="center")
    stages=[("P0","Classical\nreferences",CLASSICAL),("P1","Fixed-point\nPINNs",PINN),("P2","Spectral\nbranches",PINN_DARK),("P3","50-expert\natlas",PINN),("P4","Method\ncomparison",SEEDED)]
    xs=[.04,.23,.42,.61,.80]
    for idx,((part,text,color),x) in enumerate(zip(stages,xs)):
        box(ax,(x,.25),(.15,.25),f"{part}\n{text}",color,fontsize=13)
        if idx<4: arrow(ax,(x+.15,.375),(xs[idx+1],.375))
    ax.text(.96,.84,"720 TRAIN · 2,000 TEST",ha="right",fontsize=13,weight="bold",color=CLASSICAL)
    ax.text(.96,.72,"1,984 joint P3 successes",ha="right",fontsize=13,weight="bold",color=PINN)
    ax.text(.96,.60,"42,000 P4 evaluations",ha="right",fontsize=13,weight="bold",color=SEEDED)
    fig.tight_layout()
    return export_figure(fig,SUMMARY/"repository_banner",pdf=False)


def atlas_explainer() -> list[Path]:
    experts=pd.read_csv(ROOT/"data/p3/atlas_metadata/EXPERT_SUMMARY_50.tsv",sep="\t")
    counts=experts.family.value_counts().to_dict()
    fig,ax=plt.subplots(figsize=(15.5,6.2)); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
    ax.text(.5,.94,"How the P3 atlas routes a sealed TEST point",ha="center",fontsize=16,weight="bold")
    box(ax,(.03,.55),(.17,.20),"Input point\n$(M,\\eta)$\n$\\alpha=\\eta\\sqrt{1-M^2}$",CLASSICAL,fontsize=12)
    box(ax,(.28,.55),(.19,.20),"ATLAS.json\ndeterministic\nchart routing",PINN_DARK,fontsize=12)
    arrow(ax,(.20,.65),(.28,.65))
    family_specs=[("pQscaled",counts.get("pQscaled",0),"#8ECAE6",.82),("pq_etaaware",counts.get("pq_etaaware",0),PINN,.62),("pq_legacy",counts.get("pq_legacy",0),PINN_DARK,.42)]
    ax.text(.63,.88,"50 overlapping experts",ha="center",fontsize=14,weight="bold")
    for family,n,color,y in family_specs:
        ax.text(.52,y,f"{family} · {n}",ha="left",va="center",fontsize=12,weight="bold",color=CLASSICAL)
        for i in range(n):
            col=i%12; row=i//12
            ax.add_patch(Rectangle((.68+.018*col,y-.018-.032*row),.013,.022,facecolor=color,edgecolor=CLASSICAL,linewidth=.4))
    arrow(ax,(.47,.65),(.52,.65))
    box(ax,(.81,.55),(.16,.20),"Selected joint\nmodel_state.pt\nPINN inference",PINN,fontsize=12)
    arrow(ax,(.76,.65),(.81,.65))
    box(ax,(.37,.10),(.24,.17),"Frozen output\n$c_i$ and complex mode\n+ six-threshold audit",GRAY,fontsize=12)
    arrow(ax,(.89,.55),(.61,.27))
    ax.text(.5,.03,"The TEST point is routed and evaluated; it is never used to train the experts.",ha="center",fontsize=12,color=GRAY)
    fig.tight_layout()
    return export_figure(fig,SUMMARY/"p3_atlas_routing_explainer",pdf=False)


def result_cards() -> list[Path]:
    p2=pd.read_csv(ROOT/"results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_paired_summary.csv")
    p2_ci=float(p2.ci_mae_reduction_pct.mean()); p2_p=float(p2.p_rel_reduction_pct.mean())
    fig,ax=plt.subplots(figsize=(15.5,6.0)); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
    ax.text(.5,.93,"Validated results at a glance",ha="center",fontsize=16,weight="bold")
    cards=[
        ("P1","Physics-only fixed point","5 seeds","Checkpoint sensitivity\nremains visible",PINN),
        ("P2","Hybrid supervision",f"{p2_ci:.1f}%",f"mean spectral-MAE reduction\n{p2_p:.1f}% mean modal reduction",PINN_DARK),
        ("P3","50-expert atlas","1,984 / 2,000","historical joint successes\non sealed TEST",PINN),
        ("P4","Method audit","42,000", "frozen evaluations\n834 rescoring promotions",SEEDED),
    ]
    xs=[.03,.275,.52,.765]
    for (part,label,big,detail,color),x in zip(cards,xs):
        ax.add_patch(FancyBboxPatch((x,.20),.205,.58,boxstyle="round,pad=.018,rounding_size=.025",facecolor="white",edgecolor=color,linewidth=3))
        ax.text(x+.1025,.70,part,ha="center",fontsize=13,weight="bold",color=color)
        ax.text(x+.1025,.60,label,ha="center",fontsize=12,weight="bold",color=CLASSICAL)
        ax.text(x+.1025,.45,big,ha="center",fontsize=25,weight="bold",color=color)
        ax.text(x+.1025,.29,detail,ha="center",fontsize=11.5,color=GRAY)
    ax.text(.5,.08,"Counts and percentages are computed from frozen repository exports; no new scientific campaign is implied.",ha="center",fontsize=11,color=GRAY)
    fig.tight_layout()
    return export_figure(fig,SUMMARY/"validated_results_summary",pdf=False)


def readme_preview() -> list[Path]:
    sources=[
        (ROOT/"figures/main/training_schematics_p1_p2_p3.png","Training protocols"),
        (ROOT/"figures/main/p1_seed_sensitivity.png","P1 seed sensitivity"),
        (ROOT/"figures/main/p3_atlas_coverage_and_test_errors.png","P3 atlas performance"),
        (ROOT/"figures/main/p4_method_success_and_spectral_error.png","P4 method comparison"),
    ]
    fig,axes=plt.subplots(2,2,figsize=(16,9),constrained_layout=True)
    for ax,(path,title) in zip(axes.flat,sources):
        ax.imshow(plt.imread(path)); ax.axis("off"); ax.set_title(title,fontsize=14,weight="bold")
    fig.suptitle("Scientific workflow and validated results",fontsize=16,weight="bold")
    return export_figure(fig,PREVIEWS/"readme_scientific_overview",pdf=False)


def thumbnails() -> list[Path]:
    sources=[
        ROOT/"figures/main/training_schematics_p1_p2_p3.png",
        ROOT/"figures/main/p1_seed_sensitivity.png",
        ROOT/"figures/main/p2_best_spectral_branches.png",
        ROOT/"figures/main/p3_atlas_coverage_and_test_errors.png",
        ROOT/"figures/main/p3_three_family_mode_comparisons.png",
        ROOT/"figures/main/p4_method_success_and_spectral_error.png",
    ]
    outputs=[]
    for source in sources:
        with Image.open(source) as im:
            image=im.convert("RGB"); image.thumbnail((960,540),Image.Resampling.LANCZOS)
            canvas=Image.new("RGB",(960,540),"white")
            canvas.paste(image,((960-image.width)//2,(540-image.height)//2))
            output=THUMBS/f"{source.stem}_thumb.png"; canvas.save(output,optimize=True); outputs.append(output)
    return outputs


def sha(path: Path) -> str:
    h=hashlib.sha256();
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def manifest(paths: list[Path]) -> Path:
    rows=[{"relative_path":p.relative_to(ROOT).as_posix(),"size_bytes":p.stat().st_size,"sha256":sha(p),"generator":"scripts/generate_figures/generate_showcase_assets.py"} for p in sorted(set(paths))]
    dest=AUDIT/"GENERATED_SHOWCASE_ASSET_MANIFEST.csv"
    with dest.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return dest


def main() -> None:
    configure_style();ensure_dirs();outputs=[]
    for builder in (banner,atlas_explainer,result_cards,readme_preview,thumbnails):
        created=builder();outputs.extend(created);print(builder.__name__,len(created),flush=True)
    dest=manifest(outputs);print(json.dumps({"status":"PASS","generated_files":len(outputs),"manifest":str(dest)},indent=2))


if __name__=="__main__":main()
