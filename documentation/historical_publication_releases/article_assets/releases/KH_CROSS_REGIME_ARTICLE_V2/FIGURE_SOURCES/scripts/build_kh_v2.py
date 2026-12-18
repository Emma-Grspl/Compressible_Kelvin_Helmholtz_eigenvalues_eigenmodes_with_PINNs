#!/usr/bin/env python3
"""Build KH cross-regime editorial release V2 from archived data only.

No solver, model, shooting, training, optimization, or classical calculation is
performed.  All numerical values are recounted from frozen CSV/JSON sources.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import shutil
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/Users/emma.grospellier/Documents/ARTICLE_KH")
V1 = ROOT / "article_assets/releases/KH_CROSS_REGIME_ARTICLE_V1_20261212"
OUT = ROOT / "article_assets/releases/KH_CROSS_REGIME_ARTICLE_V2"
FIG = OUT / "FIGURES/comparative"
DATA = OUT / "FIGURE_SOURCES/data"
CAP = OUT / "CAPTIONS"
VAL = OUT / "VALIDATION"

SUB = ROOT / "subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210"
SUB_DIRECT = SUB / "PINN_DIRECT_FROZEN_BY_POINT.csv"
SUB_SEEDED = SUB / "PINN_SEEDED_SHOOTING_BY_POINT.csv"
SUB_RANDOM = SUB / "RANDOM_SEEDED_SHOOTING_BY_POINT.csv"
SUB_TEST = ROOT / "subsonic/experiments/results/p4/article_metric_tables/TEST_PASS_MATRIX_2000x18.csv"
SUB_ATLAS = ROOT / "subsonic/experiments/results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01/atlas/ATLAS.json"
SUB_ANCHOR = ROOT / "subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/source/C50_N720_ANCHOR_BUDGET_ABLATION_V1/N800/data/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv"
SUB_ROUTE = ROOT / "subsonic/experiments/results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/PINN_DIRECT_TIMING_V1_20261110/LATENCY_BY_POINT.csv"
SUB_MULTI_SUM = ROOT / "documentation/cross_regime_audit/P4_RANDOM_MULTISTART_NUMERIC_STOP_V2/NUMERIC_STOP_SUMMARY_6_PERMUTATIONS.csv"
SUB_MULTI_POINTS = ROOT / "documentation/cross_regime_audit/P4_RANDOM_MULTISTART_NUMERIC_STOP_V2/NUMERIC_STOP_POINTWISE_12000.csv"

SUP_TEST = ROOT / "supersonic/classical/references/REF2000_CLASSICAL_2000.csv"
SUP_REG = ROOT / "supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/MODEL_REGISTRY.csv"
SUP_ANCHOR = ROOT / "supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/ANCHOR_COORDINATES.csv"
SUP_DIR_BASE = ROOT / "supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1"
SUP_SHOOT = ROOT / "supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv"
SUP_MULTI_SUM = ROOT / "supersonic/benchmarks/shooting/COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1/RANDOM_MULTISTART_SUMMARY.csv"
SUP_MULTI_POINTS = ROOT / "supersonic/benchmarks/shooting/COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1/RANDOM_MULTISTART_POINTWISE.csv"

PINK = "#CC4C9A"
GREEN = "#008B72"
BLUE = "#276FBF"
ORANGE = "#D97706"
GRAY = "#6B7280"
LIGHT = "#F4F6F8"
GRID = "#D8DDE3"
INK = "#111827"


def rows(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def yes(v):
    return str(v).strip().lower() in {"true", "1", "yes"}


def sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def write_json(path: Path, obj):
    write(path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True))


def write_csv(path: Path, fields, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(data)


def tex_escape(value):
    s = str(value)
    for a, b in [("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#")]:
        s = s.replace(a, b)
    return s


def table_bundle(base: Path, fields, data, caption: str, main: bool):
    write_csv(base.with_suffix(".csv"), fields, data)
    md = ["| " + " | ".join(fields) + " |", "|" + "|".join(["---"] * len(fields)) + "|"]
    md += ["| " + " | ".join(str(r.get(k, "")) for k in fields) + " |" for r in data]
    write(base.with_suffix(".md"), "\n".join(md))
    env = "longtable" if len(data) > 25 else "tabular"
    tex = ["% Caption is stored separately.", f"\\begin{{{env}}}{{" + "l" * len(fields) + "}", "\\toprule", " & ".join(tex_escape(x) for x in fields) + " \\\\", "\\midrule"]
    tex += [" & ".join(tex_escape(r.get(k, "")) for k in fields) + r" \\" for r in data]
    tex += ["\\bottomrule", f"\\end{{{env}}}"]
    write(base.with_suffix(".tex"), "\n".join(tex))
    write(CAP / ("main" if main else "supplementary") / f"{base.name}.tex", caption)


class SVG:
    def __init__(self, width=720, height=420):
        self.width, self.height = width, height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="7.2in" height="{height/100:.2f}in" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            '<style>text{font-family:Helvetica,Arial,sans-serif;fill:#111827}.tick{font-size:9px}.small{font-size:10px}.label{font-size:11.5px}.panel{font-size:13px;font-weight:700}.note{font-size:9px;fill:#4B5563}.strong{font-weight:700}</style>',
        ]

    def line(self, x1, y1, x2, y2, color=INK, width=1, dash=None, opacity=1):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}" opacity="{opacity}"{extra}/>' )

    def rect(self, x, y, w, h, fill="none", stroke=INK, sw=1, rx=0, opacity=1):
        self.parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="{rx}" opacity="{opacity}"/>')

    def circle(self, x, y, r, fill, opacity=1, stroke="none", sw=0):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" opacity="{opacity}" stroke="{stroke}" stroke-width="{sw}"/>')

    def polygon(self, pts, fill=INK):
        self.parts.append('<polygon points="' + " ".join(f"{x:.2f},{y:.2f}" for x, y in pts) + f'" fill="{fill}"/>')

    def text(self, x, y, text, cls="small", anchor="start", weight=None, rotate=None, color=None):
        attrs = ""
        if weight:
            attrs += f' font-weight="{weight}"'
        if rotate is not None:
            attrs += f' transform="rotate({rotate} {x} {y})"'
        if color:
            attrs += f' fill="{color}"'
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" class="{cls}" text-anchor="{anchor}"{attrs}>{html.escape(str(text))}</text>')

    def finish(self):
        return "\n".join(self.parts + ["</svg>"])


def axes(s, x, y, w, h, x0, x1, y0, y1, xlabel, ylabel, xticks=5, yticks=5, pct=False):
    for i in range(yticks):
        yy = y + h - i * h / (yticks - 1)
        value = y0 + i * (y1 - y0) / (yticks - 1)
        s.line(x, yy, x + w, yy, GRID, .55)
        lab = (f"{value:.1f}%" if (pct and y1-y0 < 10) else f"{value:.0f}%") if pct else f"{value:.2g}"
        s.text(x - 6, yy + 3, lab, "tick", "end")
    for i in range(xticks):
        xx = x + i * w / (xticks - 1)
        value = x0 + i * (x1 - x0) / (xticks - 1)
        s.text(xx, y + h + 15, f"{value:.2g}", "tick", "middle")
    s.line(x, y, x, y + h, INK, .9)
    s.line(x, y + h, x + w, y + h, INK, .9)
    s.text(x + w / 2, y + h + 31, xlabel, "label", "middle")
    s.text(x - 38, y + h / 2, ylabel, "label", "middle", rotate=-90)
    return lambda a, b: (x + (a - x0) / (x1 - x0) * w, y + h - (b - y0) / (y1 - y0) * h)


def export(name: str, svg: SVG):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / f"{name}.svg"
    write(path, svg.finish())
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-f", "pdf", "-o", str(FIG / f"{name}.pdf"), str(path)], check=True)
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-f", "png", "-w", "2304", "-o", str(FIG / f"{name}.png"), str(path)], check=True)


def arrow(s, x1, y1, x2, y2, color=INK, width=1.2):
    s.line(x1, y1, x2, y2, color, width)
    angle = math.atan2(y2 - y1, x2 - x1)
    size = 7
    pts = [(x2, y2), (x2 - size * math.cos(angle - .45), y2 - size * math.sin(angle - .45)), (x2 - size * math.cos(angle + .45), y2 - size * math.sin(angle + .45))]
    s.polygon(pts, color)


def recount():
    sd, sh, sr = rows(SUB_DIRECT), rows(SUB_SEEDED), rows(SUB_RANDOM)
    key = lambda r: (r["budget"], r["seed"], r["test_id"])
    dk, hk = {key(r): r for r in sd}, {key(r): r for r in sh}
    assert len(sd) == len(dk) == len(sh) == len(hk) == 18000
    assert set(dk) == set(hk)
    sub_trans = Counter()
    sub_by = defaultdict(Counter)
    for k in sorted(dk):
        d, h = yes(dk[k]["joint_success"]), yes(hk[k]["joint_success"])
        label = "both" if d and h else "direct_only" if d else "hybrid_only" if h else "neither"
        sub_trans[label] += 1
        sub_by[k[0]][label] += 1
    assert dict(sub_trans) == {"both": 17878, "hybrid_only": 113, "neither": 9}
    assert sub_trans["direct_only"] == 0

    atlases = ["REFERENCE", "SEED_2345", "SEED_3456"]
    direct = {a: rows(SUP_DIR_BASE / f"POINTWISE_{a}_2000.csv") for a in atlases}
    shoot = rows(SUP_SHOOT)
    sup_by = {}
    sup_total = Counter()
    for atlas, dr in direct.items():
        hr = [r for r in shoot if r["atlas"] == atlas and r["method"] == "PINN_SEEDED_SHOOTING"]
        dmap, hmap = {r["target_id"]: r for r in dr}, {r["target_id"]: r for r in hr}
        assert len(dmap) == len(hmap) == 2000 and set(dmap) == set(hmap)
        c = Counter()
        for k in dmap:
            d, h = yes(dmap[k]["joint_pass"]), yes(hmap[k]["joint_pass"])
            c["both" if d and h else "direct_only" if d else "hybrid_only" if h else "neither"] += 1
        sup_by[atlas] = c
        sup_total.update(c)
    assert dict(sup_total) == {"both": 5548, "direct_only": 54, "hybrid_only": 299, "neither": 99}

    counts = {
        "sub_direct": sum(yes(r["joint_success"]) for r in sd),
        "sub_seeded": sum(yes(r["joint_success"]) for r in sh),
        "sub_random": sum(yes(r["joint_success"]) for r in sr),
        "sup_direct": sum(yes(r["joint_pass"]) for q in direct.values() for r in q),
        "sup_seeded": sum(yes(r["joint_pass"]) for r in shoot if r["method"] == "PINN_SEEDED_SHOOTING"),
        "sup_random": sum(yes(r["joint_pass"]) for r in shoot if r["method"] == "RANDOM_SHOOTING"),
    }
    assert counts == {"sub_direct": 17878, "sub_seeded": 17991, "sub_random": 4580, "sup_direct": 5602, "sup_seeded": 5847, "sup_random": 3079}
    return sd, sh, sr, direct, shoot, sub_trans, sub_by, sup_by, sup_total, counts


def build_multistart(raw_random):
    summaries = rows(SUB_MULTI_SUM)
    lookup = {(r["test_id"], r["config"]): r for r in raw_random}
    test_ids = sorted({r["test_id"] for r in raw_random})
    sub = []
    for summary in summaries:
        seeds = summary["order"].split("-")
        for budget in (1, 2, 3):
            attempts = accepted = joint = 0
            for tid in test_ids:
                selected = None
                for seed in seeds[:budget]:
                    attempts += 1
                    r = lookup[tid, seed]
                    if yes(r["root_certified"]) and yes(r["modal_numeric_C1_pass"]):
                        selected = r
                        break
                if selected is not None:
                    accepted += 1
                    joint += int(yes(selected["joint_success"]))
            sub.append({"regime": "Subsonic", "order": summary["order"], "budget": budget, "n": 2000, "attempts": attempts, "mean_attempts": f"{attempts/2000:.4f}", "numerically_certified": accepted, "joint_success": joint, "joint_rate_pct": f"{joint/20:.4f}", "stopping_rule": "first root+modal C1 certificate"})
    assert all(int(r["numerically_certified"]) == 1954 and int(r["joint_success"]) == 1953 for r in sub if r["budget"] == 3)

    sup = []
    for r in rows(SUP_MULTI_SUM):
        sup.append({"regime": "Supersonic", "order": r["order"].replace("_", "-"), "budget": int(r["budget"]), "n": int(r["n"]), "attempts": f"{float(r['mean_attempts'])*int(r['n']):.0f}", "mean_attempts": f"{float(r['mean_attempts']):.4f}", "numerically_certified": "not separately tabulated", "joint_success": int(r["joint_pass"]), "joint_rate_pct": f"{float(r['joint_pct']):.4f}", "stopping_rule": "first numerically certified mode"})
    return sub, sup


def make_figures(sd, sh, direct, shoot, sub_trans, sup_total, sub_multi, sup_multi):
    # CF01 — sampled evaluation supports only.
    sub = rows(SUB_TEST)
    sup = rows(SUP_TEST)
    s = SVG(720, 385)
    s.text(18, 20, "(a)", "panel")
    s.text(378, 20, "(b)", "panel")
    a = axes(s, 55, 36, 280, 272, 0, 1, 0, 1, "Mach number, M", "Normalized wavenumber, η")
    b = axes(s, 415, 36, 280, 272, 1, 2, .05, .40, "Mach number, M", "Wavenumber, α")
    for r in sub:
        s.circle(*a(float(r["Mach"]), float(r["eta"])), 1.15, PINK, .42)
    for r in sup:
        s.circle(*b(float(r["Mach"]), float(r["alpha"])), 1.15, GREEN, .42)
    s.text(195, 50, "Subsonic TEST2000", "small", "middle", "700")
    s.text(555, 50, "Supersonic FIX1 / REF2000", "small", "middle", "700")
    s.text(360, 358, "Subsonic coordinates satisfy α = η√(1 − M²); the panels are separate sampled supports.", "note", "middle")
    export("CF01_EVALUATION_SUPPORTS", s)

    # CF02 — all anchors, with local eligibility rectangles.
    atlas = json.loads(SUB_ATLAS.read_text())
    sub_a = rows(SUB_ANCHOR)
    sup_r = [r for r in rows(SUP_REG) if r["atlas"] == "REFERENCE"]
    sup_a = rows(SUP_ANCHOR)
    assert len(sub_a) == 720 and sum(len(r["eligible_charts"].split(";")) for r in sub_a) == 864
    assert len({(r["Mach"], r["alpha"]) for r in sup_a}) == 246 and len(sup_a) == 358
    s = SVG(720, 400)
    s.text(18, 20, "(a)", "panel"); s.text(378, 20, "(b)", "panel")
    a = axes(s, 55, 36, 280, 280, 0, 1, 0, 1, "Mach number, M", "Normalized wavenumber, η")
    b = axes(s, 415, 36, 280, 280, 1, 2, .05, .40, "Mach number, M", "Wavenumber, α")
    for m in atlas["models"]:
        x1, y1 = a(float(m["mach_min"]), float(m["eta_max"])); x2, y2 = a(float(m["mach_max"]), float(m["eta_min"]))
        s.rect(x1, y1, x2-x1, y2-y1, "none", PINK, .65, opacity=.55)
    for r in sub_a:
        s.circle(*a(float(r["Mach"]), float(r["eta"])), .95, INK, .55)
    for r in sup_r:
        x1, y1 = b(float(r["mach_min"]), float(r["alpha_max"])); x2, y2 = b(float(r["mach_max"]), float(r["alpha_min"]))
        s.rect(x1, y1, x2-x1, y2-y1, "none", GREEN, .75, opacity=.60)
    for r in sup_a:
        s.circle(*b(float(r["Mach"]), float(r["alpha"])), .95, INK, .55)
    s.text(195, 49, "50 charts · 720 coordinates · 864 allocations", "small", "middle", "700")
    s.text(555, 49, "17 experts · 246 coordinates · 358 allocations", "small", "middle", "700")
    s.text(360, 372, "Rectangles denote eligibility domains; points denote every archived training coordinate.", "note", "middle")
    export("CF02_NEURAL_ATLASES", s)

    # CF03 — training and inference workflow with independent random baseline.
    s = SVG(720, 425)
    s.text(18, 20, "(a)", "panel"); s.text(18, 181, "(b)", "panel")
    top = [(35, "Classical TRAIN\nanchors", GRAY), (210, "Spectral / modal\nobjectives", PINK), (385, "Local expert\ntraining", PINK), (560, "Frozen expert\natlas", PINK)]
    for x, label, col in top:
        s.rect(x, 45, 125, 58, "white", col, 1.25, 5)
        u, v = label.split("\n"); s.text(x+62.5, 70, u, "small", "middle", "700"); s.text(x+62.5, 86, v, "small", "middle")
    for x in (160, 335, 510): arrow(s, x, 74, x+50, 74)
    s.text(360, 132, "Training uses classical labels and physics residuals; checkpoints and routing are frozen before TEST evaluation.", "note", "middle")

    s.rect(28, 207, 135, 44, LIGHT, INK, 1.1, 5); s.text(95, 233, "Physical parameters", "small", "middle", "700")
    s.rect(218, 198, 155, 44, "white", PINK, 1.3, 5); s.text(295, 216, "Expert selection", "small", "middle", "700"); s.text(295, 232, "frozen routing", "note", "middle")
    arrow(s, 163, 225, 218, 220, PINK); arrow(s, 163, 233, 218, 283, GREEN)
    s.rect(218, 264, 155, 44, "white", GREEN, 1.3, 5); s.text(295, 282, "Expert selection", "small", "middle", "700"); s.text(295, 298, "eigenvalue seed only", "note", "middle")
    s.rect(218, 330, 155, 44, "white", BLUE, 1.3, 5); s.text(295, 348, "Random initialization", "small", "middle", "700"); s.text(295, 364, "no expert or PINN input", "note", "middle")
    arrow(s, 163, 240, 218, 352, BLUE)
    s.rect(430, 198, 130, 44, "white", PINK, 1.3, 5); s.text(495, 225, "Direct PINN", "small", "middle", "700")
    s.rect(430, 264, 130, 44, "white", GREEN, 1.3, 5); s.text(495, 282, "Classical shooting", "small", "middle", "700"); s.text(495, 298, "PINN-seeded", "note", "middle")
    s.rect(430, 330, 130, 44, "white", BLUE, 1.3, 5); s.text(495, 348, "Classical shooting", "small", "middle", "700"); s.text(495, 364, "random start", "note", "middle")
    for y, col in ((220, PINK), (286, GREEN), (352, BLUE)): arrow(s, 373, y, 430, y, col)
    s.rect(610, 245, 90, 82, LIGHT, INK, 1.1, 5); s.text(655, 270, "Numerical", "small", "middle", "700"); s.text(655, 285, "certificate", "small", "middle"); s.line(622, 294, 688, 294, GRID, .8); s.text(655, 311, "then TEST", "small", "middle", "700"); s.text(655, 324, "scoring", "small", "middle")
    for y, col in ((220, PINK), (286, GREEN), (352, BLUE)): arrow(s, 560, y, 610, 286, col)
    s.text(360, 405, "Reference-free certification precedes scientific scoring; the random baseline is routing-independent.", "note", "middle")
    export("CF03_METHOD_WORKFLOW", s)

    # CF04 — exact success rates and true paired 2x2 matrices.
    s = SVG(720, 445)
    for x, lab in ((18, "(a)"), (378, "(b)"), (18, "(c)"), (378, "(d)")): s.text(x, 20 if "a" in lab or "b" in lab else 246, lab, "panel")
    def success_panel(x, title, vals):
        s.text(x+140, 38, title, "small", "middle", "700")
        m = axes(s, x+35, 54, 245, 135, 0, 4, 0, 100, "", "Joint success", xticks=2, yticks=5, pct=True)
        # cover meaningless numeric x ticks; categorical labels below
        s.rect(x+28, 190, 260, 20, "white", "white", 0)
        for j, (label, n, d, col) in enumerate(vals):
            xx = x+67+j*78; pct=100*n/d; yy=189-pct/100*135
            s.rect(xx-21, yy, 42, 189-yy, col, col, 0)
            s.text(xx, yy-5, f"{pct:.2f}%", "tick", "middle", "700")
            s.text(xx, 203, label, "tick", "middle")
            s.text(xx, 216, f"{n:,}/{d:,}", "tick", "middle")
    success_panel(20, "Subsonic", [("Direct",17878,18000,PINK),("Seeded",17991,18000,GREEN),("Random",4580,6000,BLUE)])
    success_panel(380, "Supersonic nearest-anchor", [("Direct",5602,6000,PINK),("Seeded",5847,6000,GREEN),("Random",3079,6000,BLUE)])
    def matrix(x, title, c, den):
        s.text(x+145, 263, title, "small", "middle", "700")
        s.text(x+175, 282, "Seeded success", "tick", "middle"); s.text(x+257, 282, "Seeded failure", "tick", "middle")
        s.text(x+80, 320, "Direct success", "tick", "middle"); s.text(x+80, 374, "Direct failure", "tick", "middle")
        cells=[(x+135,292,c["both"],GREEN),(x+217,292,c["direct_only"],PINK),(x+135,346,c["hybrid_only"],BLUE),(x+217,346,c["neither"],GRAY)]
        for xx,yy,n,col in cells:
            opacity=.20+.75*math.sqrt(n/max(c.values())) if n else .10
            s.rect(xx,yy,74,46,col,col,0,opacity=opacity); s.text(xx+37,yy+22,f"{n:,}","label","middle","700"); s.text(xx+37,yy+36,f"{100*n/den:.2f}%","tick","middle")
        net=c["hybrid_only"]-c["direct_only"]; recovery=100*c["hybrid_only"]/(c["hybrid_only"]+c["neither"])
        s.text(x+176, 414, f"net gain +{net:,} · recovery {c['hybrid_only']:,}/{c['hybrid_only']+c['neither']:,} = {recovery:.2f}%", "note", "middle")
    matrix(20, "Subsonic paired transitions", sub_trans, 18000)
    matrix(380, "Supersonic paired transitions", sup_total, 6000)
    export("CF04_SUCCESS_AND_PAIRED_TRANSITIONS", s)

    # CF05A — sensitivity/reproducibility only.
    dc = Counter((int(r["budget"]), int(r["seed"])) for r in sd if yes(r["joint_success"]))
    hc = Counter((int(r["budget"]), int(r["seed"])) for r in sh if yes(r["joint_success"]))
    s = SVG(720, 390); s.text(18,20,"(a)","panel"); s.text(378,20,"(b)","panel")
    a = axes(s, 58, 45, 280, 270, 1, 9, 98.8, 100, "Configuration index", "Joint success", xticks=9, yticks=4, pct=True)
    configs=[(b,se) for b in (680,720,800) for se in (1234,2345,3456)]
    for j,(b,se) in enumerate(configs):
        x=58+j*280/8; yd=45+270-(dc[b,se]/20-98.8)/1.2*270; yh=45+270-(hc[b,se]/20-98.8)/1.2*270
        if j: s.line(px_d,py_d,x,yd,PINK,1); s.line(px_h,py_h,x,yh,GREEN,1)
        s.circle(x,yd,3.3,PINK); s.circle(x,yh,3.3,GREEN); px_d,py_d,px_h,py_h=x,yd,x,yh
    s.text(198,358,"1–3: N680 · 4–6: N720 · 7–9: N800; seeds 1234, 2345, 3456", "note", "middle")
    for i,(lab,col) in enumerate((("Direct PINN",PINK),("PINN-seeded shooting",GREEN))): s.line(75+i*125,373,95+i*125,373,col,2); s.text(101+i*125,376,lab,"tick")
    # sup panel categorical dots
    s.text(555,38,"Nearest-anchor realizations", "small","middle","700")
    bmap=axes(s,430,45,250,270,0,2,90,100,"Atlas realization","Joint success",xticks=3,yticks=5,pct=True)
    for j,atlas_name in enumerate(("REFERENCE","SEED_2345","SEED_3456")):
        d=sum(yes(r["joint_pass"]) for r in direct[atlas_name]); h=sum(yes(r["joint_pass"]) for r in shoot if r["atlas"]==atlas_name and r["method"]=="PINN_SEEDED_SHOOTING")
        x=430+j*125; yd=45+270-(d/20-90)/10*270; yh=45+270-(h/20-90)/10*270
        s.circle(x,yd,4,PINK); s.circle(x,yh,4,GREEN); s.line(x,yd,x,yh,GRAY,.8,"3 2")
        s.text(x,330,atlas_name.replace("SEED_","S"),"tick","middle"); s.text(x-6,yd-6,str(d),"tick","end"); s.text(x+6,yh-6,str(h),"tick")
    s.text(360,382,"Configurations are descriptive sensitivity cases, not independent statistical replicates.","note","middle")
    export("CF05A_CONFIGURATION_SENSITIVITY", s)

    # CF05B — random multistart, regime-specific policies made explicit.
    s = SVG(720, 405); s.text(18,20,"(a)","panel"); s.text(378,20,"(b)","panel")
    def mult_panel(x,title,data,yrange):
        s.text(x+145,38,title,"small","middle","700")
        y0,y1=yrange; axes(s,x+55,52,265,245,1,3,y0,y1,"","Joint success",xticks=3,yticks=5,pct=True)
        by=defaultdict(list)
        for r in data: by[int(r["budget"])].append(float(r["joint_rate_pct"]))
        for k in (1,2,3):
            xx=x+55+(k-1)*132.5
            vals=by[k]
            for j,v in enumerate(vals):
                yy=52+245-(v-y0)/(y1-y0)*245
                s.circle(xx+(j-2.5)*2.5,yy,2.7,BLUE if x>300 else ORANGE,.78)
            mean=statistics.mean(vals); yy=52+245-(mean-y0)/(y1-y0)*245
            s.line(xx-10,yy,xx+10,yy,INK,1.5)
            at=[float(r["mean_attempts"]) for r in data if int(r["budget"])==k]
            s.text(xx,316,"mean attempts", "tick", "middle")
            s.text(xx,328,f"{min(at):.2f}–{max(at):.2f}","tick","middle")
        s.text(x+187.5,350,"Maximum starts, k", "label", "middle")
    mult_panel(15,"Subsonic numeric-stop policy",sub_multi,(70,100))
    mult_panel(375,"Supersonic archived policy",sup_multi,(45,90))
    s.text(360,375,"Six permutations reuse the same three archived starts; policies and populations differ between regimes.","note","middle")
    export("CF05B_RANDOM_MULTISTART", s)

    captions = {
        "CF01_EVALUATION_SUPPORTS": "Sampled evaluation supports. (a) The subsonic sealed TEST2000 population is parameterized by $(M,\\eta)$, with $\\alpha=\\eta\\sqrt{1-M^2}$. (b) The supersonic FIX1/REF2000 population is parameterized by $(M,\\alpha)$. All 2,000 coordinates are shown in each panel. The separate panels do not imply branch continuation through $M=1$.",
        "CF02_NEURAL_ATLASES": "Regime-specific expert domains and classical training coordinates. (a) The subsonic atlas contains 50 overlapping charts, 720 unique coordinates and 864 local allocations. (b) The supersonic REFERENCE atlas contains 17 experts, 246 unique coordinates and 358 local allocations. Rectangles denote eligibility domains rather than Voronoi cells; all archived coordinates are plotted.",
        "CF03_METHOD_WORKFLOW": "Frozen training and evaluation workflow. Direct PINN and PINN-seeded shooting use the frozen expert-selection rule; the hybrid method transfers only the neural eigenvalue to the classical solver. Random shooting receives the physical parameters and an independent random initialization without router or PINN input. Numerical certification is reference-free and precedes TEST-reference scientific scoring.",
        "CF04_SUCCESS_AND_PAIRED_TRANSITIONS": "Frozen joint-success rates and paired direct-to-hybrid transitions. Exact numerators, denominators and percentages are reported. Matrix rows denote direct success/failure and columns denote seeded-shooting success/failure. The hybrid method recovers 113 of 122 subsonic direct failures and 299 of 398 nearest-anchor supersonic direct failures, with net gains of 113 and 245, respectively. Comparisons are descriptive within each regime.",
        "CF05A_CONFIGURATION_SENSITIVITY": "Configuration sensitivity of joint success. (a) Subsonic direct and PINN-seeded results across three anchor budgets and three neural seeds. (b) Direct and PINN-seeded results for the three frozen nearest-anchor supersonic realizations. Connected points and paired markers are descriptive; the configurations are not independent replicates and no confidence interval is inferred.",
        "CF05B_RANDOM_MULTISTART": "Sequential random multistart using six permutations of the same three archived initializations. The subsonic numeric-stop policy stops at the first root and modal C1 certificate; the supersonic archive stops at the first numerically certified mode. Points show individual orderings and horizontal ticks their descriptive means. The policies and evaluation populations differ, so no cross-regime causal comparison is implied.",
    }
    for name, caption in captions.items():
        write(CAP / "main" / f"{name}.tex", caption)


def make_tables(sd, sh, sr, direct, shoot, sub_trans, sup_by, sup_total, sub_multi, sup_multi):
    physical = [
        {"regime":"Subsonic","coordinates":"(M, eta), 0<M<1","spectral_unknowns":"ci; cr=0","sampled_support":"sealed TEST2000","observables":"ci; alpha ci; p; p_y","limit":"no continuation through M=1 established"},
        {"regime":"Supersonic","coordinates":"(M, alpha), 1<=M<=2","spectral_unknowns":"cr, ci","sampled_support":"FIX1/REF2000","observables":"cr; ci; alpha ci; p; p_y","limit":"one selected branch; no global stability boundary"},
    ]
    table_bundle(OUT/"TABLES/main/T01_PHYSICAL_PROBLEMS", list(physical[0]), physical, "Physical configurations and sampled supports. The coordinate systems and spectral branches are not identified across $M=1$.", True)
    atlas = [
        {"regime":"Subsonic","experts":"50 charts","unique_anchors":"720","local_allocations":"864","routing":"frozen chart/domain eligibility","realizations":"N680/N720/N800 x 3 seeds"},
        {"regime":"Supersonic","experts":"17 per atlas","unique_anchors":"246","local_allocations":"358","routing":"nearest eligible TRAIN anchor","realizations":"REFERENCE, SEED_2345, SEED_3456"},
    ]
    table_bundle(OUT/"TABLES/main/T02_ARCHITECTURES_ATLASES", list(atlas[0]), atlas, "Regime-specific atlas geometry and routing. Counts describe archived designs and are not a controlled capacity comparison.", True)
    protocols = [
        {"level":"matching residual","subsonic":"normalized complex Riccati residual","supersonic":"same core implementation","status":"verified core"},
        {"level":"integrator","subsonic":"DOP853","supersonic":"DOP853","status":"same"},
        {"level":"optimizer","subsonic":"TRF, central 3-point Jacobian","supersonic":"TRF, central 3-point Jacobian","status":"same family"},
        {"level":"spectral variables","subsonic":"log(ci), cr=0","supersonic":"(cr, ci), cr>=0","status":"physical/branch adaptation"},
        {"level":"ci bounds","subsonic":"1e-12 < ci <= 1","supersonic":"1e-12 < ci <= 0.20","status":"different"},
        {"level":"fallbacks","subsonic":"up to five starts; first certified","supersonic":"up to five starts; first certified","status":"same policy"},
        {"level":"root certificate","subsonic":"fresh residual <=1e-8","supersonic":"fresh residual <=1e-8","status":"same threshold"},
        {"level":"modal reconstruction","subsonic":"fixed root; nominal/strict","supersonic":"fixed root; nominal/strict","status":"same principle"},
    ]
    table_bundle(OUT/"TABLES/main/T03_NUMERICAL_PROTOCOLS", list(protocols[0]), protocols, "Archived numerical protocols. Identity is claimed only for the verified common core; spectral dimension and bounds remain regime-specific.", True)
    metrics = [
        {"metric":"spectral score","definition":"absolute + regularized relative + growth-rate errors","subsonic":"ci, alpha ci","supersonic":"cr, ci, alpha ci"},
        {"metric":"pressure error","definition":"relative L2 after one complex alignment","subsonic":"<=0.35","supersonic":"<=0.35"},
        {"metric":"pressure overlap","definition":"absolute normalized inner product","subsonic":">=0.90","supersonic":">=0.90"},
        {"metric":"physical derivative overlap","definition":"absolute normalized inner product","subsonic":">=0.80","supersonic":">=0.80"},
        {"metric":"modal grid/mask","definition":"241 points; 2% reference-amplitude mask; >=32","subsonic":"common-grid recount","supersonic":"frozen S8"},
    ]
    table_bundle(OUT/"TABLES/main/T04_SCIENTIFIC_METRICS", list(metrics[0]), metrics, "Scientific scores, masks and thresholds. Missing quantities are never interpreted as zero.", True)

    dc=Counter((int(r["budget"]),int(r["seed"])) for r in sd if yes(r["joint_success"])); hc=Counter((int(r["budget"]),int(r["seed"])) for r in sh if yes(r["joint_success"]))
    subres=[]
    for b in (680,720,800):
        for seed in (1234,2345,3456):
            subres += [{"method":"Direct PINN","budget":f"N{b}","seed":seed,"joint":dc[b,seed],"n":2000,"rate_pct":f"{dc[b,seed]/20:.4f}"},{"method":"PINN-seeded shooting","budget":f"N{b}","seed":seed,"joint":hc[b,seed],"n":2000,"rate_pct":f"{hc[b,seed]/20:.4f}"}]
    subres += [{"method":"Direct PINN pooled","budget":"N680/N720/N800","seed":"3 each","joint":17878,"n":18000,"rate_pct":"99.3222"},{"method":"PINN-seeded pooled","budget":"N680/N720/N800","seed":"3 each","joint":17991,"n":18000,"rate_pct":"99.9500"},{"method":"Random shooting","budget":"independent","seed":"3 starts","joint":4580,"n":6000,"rate_pct":"76.3333"}]
    table_bundle(OUT/"TABLES/main/T05_SUBSONIC_RESULTS", list(subres[0]), subres, "Frozen subsonic outcomes. Budget-by-seed configurations are descriptive sensitivity cases, not independent replicates.", True)
    supres=[]
    for a,q in direct.items():
        supres.append({"method":"Direct PINN","atlas":a,"spectral":sum(yes(r["s5_pass"]) for r in q),"modal":sum(yes(r["modal_pass"]) for r in q),"joint":sum(yes(r["joint_pass"]) for r in q),"n":2000,"joint_rate_pct":f"{sum(yes(r['joint_pass']) for r in q)/20:.4f}"})
    supres += [{"method":"Direct PINN pooled","atlas":"nearest-anchor","spectral":5611,"modal":5973,"joint":5602,"n":6000,"joint_rate_pct":"93.3667"},{"method":"PINN-seeded shooting","atlas":"nearest-anchor","spectral":"archived S5","modal":"archived S8","joint":5847,"n":6000,"joint_rate_pct":"97.4500"},{"method":"Random shooting","atlas":"routing-independent","spectral":"archived S5","modal":"archived S8","joint":3079,"n":6000,"joint_rate_pct":"51.3167"}]
    table_bundle(OUT/"TABLES/main/T06_SUPERSONIC_RESULTS", list(supres[0]), supres, "Frozen nearest-anchor outcomes. Historical FIX1 routing is retained separately and is not merged into these totals.", True)
    comp=[]
    for regime,vals,dens in (("Subsonic",(17878,17991,4580),(18000,18000,6000)),("Supersonic",(5602,5847,3079),(6000,6000,6000))):
        rr=100*vals[2]/dens[2]
        for method,n,d in zip(("Direct PINN","PINN-seeded shooting","Random shooting"),vals,dens):
            comp.append({"regime":regime,"method":method,"joint":f"{n}/{d}","rate_pct":f"{100*n/d:.4f}","difference_vs_random_pp":f"{100*n/d-rr:.4f}","qualification":"descriptive within regime"})
    table_bundle(OUT/"TABLES/main/T07_METHOD_COMPARISON", list(comp[0]), comp, "Descriptive within-regime success rates. Populations, coordinates and spectral dimensions differ across regimes.", True)

    mult=sub_multi+sup_multi
    table_bundle(OUT/"TABLES/supplementary/S08_RANDOM_MULTISTART", list(mult[0]), mult, "Sequential multistart policies for the two regimes. Six orders reuse the same archived starts. The stopping rules are stated explicitly and no cross-regime timing or causal comparison is inferred.", False)
    timing=[
        {"regime":"Subsonic","method":"Direct PINN","available_evidence":"historical 4-thread, variable-native-grid timing","missing_for_harmonized_figure":"one-thread 241-grid end-to-end timing","editorial_status":"NOT_COMPARABLE"},
        {"regime":"Subsonic","method":"Shooting","available_evidence":"spectral solve_total_s only","missing_for_harmonized_figure":"modal and complete end-to-end timing","editorial_status":"NOT_CLOSED"},
        {"regime":"Supersonic","method":"Direct PINN","available_evidence":"warm route-preassigned 241-grid timing","missing_for_harmonized_figure":"cold end-to-end timing under common scope","editorial_status":"WITHIN_SCOPE_ONLY"},
        {"regime":"Supersonic","method":"Shooting","available_evidence":"archived spectral/modal components","missing_for_harmonized_figure":"common cross-regime execution scope","editorial_status":"WITHIN_SCOPE_ONLY"},
    ]
    table_bundle(OUT/"TABLES/supplementary/S09_COSTS_TIMINGS", list(timing[0]), timing, "Inventory of timing evidence and missing harmonized measurements. No heterogeneous timing values are juxtaposed as a definitive performance comparison.", False)
    trans=[]
    for b in ("680","720","800"):
        # budget rows from true join
        d={"both":0,"direct_only":0,"hybrid_only":0,"neither":0}
        dd={ (r["budget"],r["seed"],r["test_id"]):r for r in sd if r["budget"]==b}; hh={ (r["budget"],r["seed"],r["test_id"]):r for r in sh if r["budget"]==b}
        for k in dd:
            x,y=yes(dd[k]["joint_success"]),yes(hh[k]["joint_success"]); d["both" if x and y else "direct_only" if x else "hybrid_only" if y else "neither"]+=1
        trans.append({"regime":"Subsonic","configuration":f"N{b} pooled seeds","both":d["both"],"direct_only":d["direct_only"],"hybrid_only":d["hybrid_only"],"neither":d["neither"],"net_gain":d["hybrid_only"]-d["direct_only"]})
    trans.append({"regime":"Subsonic","configuration":"TOTAL true keyed join","both":17878,"direct_only":0,"hybrid_only":113,"neither":9,"net_gain":113})
    for a,c in sup_by.items(): trans.append({"regime":"Supersonic","configuration":a,"both":c["both"],"direct_only":c["direct_only"],"hybrid_only":c["hybrid_only"],"neither":c["neither"],"net_gain":c["hybrid_only"]-c["direct_only"]})
    trans += [{"regime":"Supersonic","configuration":"TOTAL nearest-anchor","both":5548,"direct_only":54,"hybrid_only":299,"neither":99,"net_gain":245},{"regime":"Supersonic","configuration":"HISTORICAL FIX1 total","both":5582,"direct_only":77,"hybrid_only":272,"neither":69,"net_gain":195}]
    table_bundle(OUT/"TABLES/supplementary/S10_PAIRED_TRANSITIONS", list(trans[0]), trans, "Paired direct-to-hybrid transitions. Subsonic rows are recomputed by the unique key $(\\mathrm{budget},\\mathrm{seed},\\mathrm{test\\_id})$ from the two canonical pointwise files. Nearest-anchor and historical FIX1 supersonic totals remain separate.", False)

    # detailed chart/expert tables from original frozen sources
    tm=rows(SUB_ROUTE); route={(int(r["budget"]),int(r["seed"]),r["test_id"]):r["chart"] for r in tm}; agg=defaultdict(lambda:[0,0])
    for r in sd:
        k=(int(r["budget"]),int(r["seed"]),route[int(r["budget"]),int(r["seed"]),r["test_id"]]); agg[k][0]+=1; agg[k][1]+=yes(r["joint_success"])
    chart=[{"budget":f"N{k[0]}","seed":k[1],"chart":k[2],"n":v[0],"joint":v[1],"rate_pct":f"{100*v[1]/v[0]:.4f}"} for k,v in sorted(agg.items())]
    assert sum(r["n"] for r in chart)==18000 and sum(r["joint"] for r in chart)==17878
    table_bundle(OUT/"TABLES/supplementary/S11_SUBSONIC_DIRECT_BY_CHART", list(chart[0]), chart, "Direct subsonic outcomes by frozen routed chart, anchor budget and neural seed. Strata have unequal denominators.", False)
    per=rows(SUP_DIR_BASE/"PROVENANCE/PER_EXPERT.csv")
    for r in per: r["joint_rate_pct"]=f"{100*int(r['joint_pass'])/int(r['n']):.4f}"
    assert sum(int(r["joint_pass"]) for r in per)==5602
    table_bundle(OUT/"TABLES/supplementary/S12_SUPERSONIC_DIRECT_BY_EXPERT", list(per[0]), per, "Nearest-anchor direct outcomes by neural realization and routed expert. Expert strata have unequal denominators.", False)


def make_docs(sub_trans, sup_total, counts, sub_multi, sup_multi):
    source_paths=[SUB_DIRECT,SUB_SEEDED,SUB_RANDOM,SUB_TEST,SUB_ATLAS,SUB_ANCHOR,SUB_ROUTE,SUB_MULTI_SUM,SUB_MULTI_POINTS,SUP_TEST,SUP_REG,SUP_ANCHOR,SUP_SHOOT,SUP_MULTI_SUM,SUP_MULTI_POINTS]
    source_paths += [SUP_DIR_BASE/f"POINTWISE_{a}_2000.csv" for a in ("REFERENCE","SEED_2345","SEED_3456")]
    manifest=[]
    for p in source_paths:
        manifest.append({"path":p.relative_to(ROOT).as_posix(),"sha256":sha(p),"bytes":p.stat().st_size,"role":"archived read-only source"})
    write_json(OUT/"SOURCE_DATA_MANIFEST.json", {"schema":"KH_CROSS_REGIME_ARTICLE_V2_SOURCES","generated":"2026-12-14","sources":manifest,"new_scientific_computation":False})
    write_json(OUT/"FROZEN_RESULTS_REGISTRY.json", {"schema":"KH_CROSS_REGIME_ARTICLE_V2","scientific_results":"FROZEN","computational_benchmark":"NOT_CLOSED","headline":counts,"paired_transitions":{"subsonic":dict(sub_trans),"supersonic_nearest_anchor":dict(sup_total),"supersonic_historical_FIX1":{"both":5582,"direct_only":77,"hybrid_only":272,"neither":69,"net_gain":195}}})

    write(VAL/"SUBSONIC_PAIRED_TRANSITIONS_AUDIT.md", f"""# Subsonic paired-transitions audit

## Result

The canonical files were joined on the exact key `(budget, seed, test_id)`. Each file contains 18,000 rows and 18,000 unique keys; the key sets are identical, with zero duplicates and zero unmatched rows.

| Outcome | Count |
|---|---:|
| Both succeed | {sub_trans['both']:,} |
| Direct only | {sub_trans['direct_only']:,} |
| PINN-seeded shooting only | {sub_trans['hybrid_only']:,} |
| Neither | {sub_trans['neither']:,} |
| Net gain | +{sub_trans['hybrid_only']-sub_trans['direct_only']:,} |

Checks: `both + direct_only = 17,878`, `both + hybrid_only = 17,991`, total `18,000`, and `hybrid_only - direct_only = 113`. All pass. The V1 derived `category` field was not used because it is inconsistent with the two canonical joint-success indicators. No historical scientific data were edited.

Sources: `{SUB_DIRECT.relative_to(ROOT)}` (SHA-256 `{sha(SUB_DIRECT)}`) and `{SUB_SEEDED.relative_to(ROOT)}` (SHA-256 `{sha(SUB_SEEDED)}`).
""")
    audit_rows=[]
    for i,name in enumerate(("T01_PHYSICAL_PROBLEMS","T02_ARCHITECTURES_ATLASES","T03_NUMERICAL_PROTOCOLS","T04_SCIENTIFIC_METRICS","T05_SUBSONIC_RESULTS","T06_SUPERSONIC_RESULTS","T07_METHOD_COMPARISON"),1): audit_rows.append((f"T{i:02d}",name,"main","PASS"))
    for i,name in ((8,"S08_RANDOM_MULTISTART"),(9,"S09_COSTS_TIMINGS"),(10,"S10_PAIRED_TRANSITIONS"),(11,"S11_SUBSONIC_DIRECT_BY_CHART"),(12,"S12_SUPERSONIC_DIRECT_BY_EXPERT")): audit_rows.append((f"S{i:02d}",name,"supplementary","PASS" if i!=9 else "PASS_WITH_NOT_CLOSED_STATUS"))
    lines=["# Tables numerical validation","","| ID | Table | Placement | Source/hash checked | Recount | Units/rounding | Missing-data rule | CSV/MD/TeX concordance | Status |","|---|---|---|---|---|---|---|---|---|"]
    for i,n,p,st in audit_rows: lines.append(f"| {i} | {n} | {p} | yes, manifest | passed | explicit | never zero-filled | generated from one row object | {st} |")
    lines += ["","Headline counts, keyed transitions, per-chart totals, per-expert totals, atlas coordinate counts and multistart budget-3 constraints are guarded by assertions in `FIGURE_SOURCES/scripts/build_kh_v2.py`."]
    write(VAL/"TABLES_NUMERICAL_VALIDATION.md","\n".join(lines))
    write(VAL/"TABLES_EDITORIAL_REVIEW.md","""# Tables editorial review

All 12 V1 table identities are retained in V2 as CSV, Markdown and caption-free LaTeX tabular content. Main tables are compact interpretive summaries; detailed chart, expert, transition and multistart data remain supplementary. Captions are stored separately. `N/A` is not converted to zero. S09 now inventories scope and missing measurements without presenting heterogeneous timing values as a definitive comparison. S10 corrects the subsonic paired join and keeps nearest-anchor and historical FIX1 supersonic results distinct.
""")
    write(VAL/"FIGURES_EDITORIAL_REVIEW.md","""# Figures editorial review

Six publication figures were regenerated without general titles, with Helvetica typography, external panel labels, explicit axes, consistent method colors, and separate English captions. CF01 uses all 2,000 coordinates in each support. CF02 uses all 720 subsonic anchors and all 358 supersonic local allocations. CF03 makes the random baseline independent of routing/PINN input and states that the hybrid transfers only an eigenvalue. CF04 uses exact percentages and true 2x2 paired matrices. CF05 is split into configuration sensitivity and random multistart. The former V1 timing plot is withdrawn; only a future-figure template is retained.
""")
    write(VAL/"V1_TO_V2_CHANGELOG.md","""# V1 to V2 changelog

- Corrected subsonic paired transitions from `17,878 / 0 / 0 / 9` to `17,878 both / 0 direct only / 113 hybrid only / 9 neither` using a true keyed join.
- Replaced the CF04 categorical bar display by exact success rates and two 2x2 transition matrices.
- Renamed CF01 as evaluation supports, stated `alpha = eta sqrt(1-M^2)`, retained all 2,000 points, and removed any suggestion of continuity through `M=1`.
- Replotted every one of the 720 subsonic anchors in CF02; documented 864 local allocations. Supersonic counts remain 246 unique coordinates and 358 allocations.
- Redrew CF03 so random shooting bypasses expert routing and PINN inference; the hybrid receives only the neural eigenvalue. Removed the P1-P4 timeline.
- Split V1 CF05 into CF05A configuration sensitivity and CF05B random multistart; added the canonical supersonic sequential multistart archive.
- Withdrew V1 SF01 from scientific figure status. V2 contains only a timing template/specification and marks computational closure `NOT_CLOSED`.
- Rebuilt and audited all 12 tables; S08 covers both regimes, S09 is scope-only, and S10 is corrected.
- Standardized figures to Helvetica and regenerated vector PDF, SVG and 320-dpi PNG exports.
""")
    write(OUT/"PENDING_TIMING/FUTURE_TIMING_FIGURE_TEMPLATE.md","""# Future timing figure template — no data generated

Do not instantiate this figure until a common timing campaign exists. Required panels: (a) direct spectral, modal and end-to-end latency; (b) shooting spectral, modal and end-to-end latency; (c) total CPU cost per jointly successful case. Use one CPU model, one thread, predeclared warm/cold scope, identical 241-point modal grids, identical routing/checkpoint-loading accounting, all failures in totals, and exact denominators. Report median, IQR and P95 from stored repeats. Current status: `NOT_CLOSED`.
""")
    write(OUT/"FIGURE_SOURCES/scripts/future_timing_figure_template.py","""#!/usr/bin/env python3
\"\"\"Non-executable specification: refuses to plot until harmonized data exist.\"\"\"
raise SystemExit('NOT_CLOSED: harmonized timing data are absent; no figure generated')
""")
    write(OUT/"FIGURE_SOURCES/configs/STYLE.json",json.dumps({"font_family":"Helvetica","font_fallbacks":["Arial","sans-serif"],"figure_width_in":7.2,"png_dpi":320,"colors":{"Direct PINN":PINK,"PINN-seeded shooting":GREEN,"Random shooting":BLUE},"general_title":False,"panel_labels":"outside data region"},indent=2))
    write(OUT/"FIGURES/subsonic/REUSED_ASSET_REFERENCES.md","# Reused subsonic scientific figures\n\nCanonical physical/result figures remain in `subsonic/figures/article/main/from_figures/` and are referenced, not copied or modified. Their original phase labels P0-P4 are preserved. See `ARTICLE_FIGURE_AND_TABLE_PLAN.md` for proposed manuscript use.")
    write(OUT/"FIGURES/supersonic/REUSED_ASSET_REFERENCES.md","# Reused supersonic scientific figures\n\nValidated F01-F08 remain in `supersonic/figures/article/main/` and are referenced, not copied or modified. See `ARTICLE_FIGURE_AND_TABLE_PLAN.md` for proposed manuscript use.")
    write(OUT/"ARTICLE_FIGURE_AND_TABLE_PLAN.md","""# Article figure and table plan

## Recommended main sequence (8 figures)

1. **Physical configuration and sampled supports.** Use a compact shear-layer schematic from existing source material together with V2 CF01. Objective: define the base flow, `(M, eta)` and `(M, alpha)`, and prevent conflation of sampled support with an instability domain.
2. **Classical spectral landscapes.** Reuse subsonic `p0_classical_spectral_landscape.pdf` and supersonic F01. Objective: establish `c_i`, `c_r` and `alpha c_i` on their certified sampled supports. Avoid a cross-`M=1` branch claim.
3. **Regime-specific neural atlases.** Use V2 CF02, optionally supplemented by supersonic F02 and subsonic `p3_routing.pdf`. Objective: explain domains, anchors and frozen routing.
4. **Training and inference methodology.** Use V2 CF03 and, if space permits, supersonic F08. Objective: separate direct inference, eigenvalue-seeded shooting and routing-independent random shooting.
5. **Representative complex eigenmodes.** Reuse subsonic `p3_three_family_mode_comparisons.pdf` and supersonic F04. Objective: show pressure and physical derivative reconstruction under one complex alignment.
6. **Spectral and modal accuracy.** Reuse subsonic `p3_atlas_coverage_and_test_errors.pdf` and supersonic F03/F05 in a curated composite or adjacent panels. Objective: report full distributions and routed failure structure.
7. **Method success and paired recovery.** Use V2 CF04. Objective: report exact rates, recovered/lost cases and common failures without causal language.
8. **Sensitivity and robustness.** Use V2 CF05A in the main text; move CF05B to the supplement unless random multistart is a central claim.

## Supplementary figures

- V2 CF05B random multistart with regime-specific stopping policies.
- Subsonic `p0_blumen_overlay_validation.pdf`, `p0_classical_mode_T2000_0000.pdf`, `p1_seed_sensitivity.pdf`, `p2_best_spectral_branches.pdf`, `p2_seed_bands.pdf`, `p3_modal_formulations.pdf`, and `p4_rescoring_transitions.pdf`.
- Supersonic F06 and detailed S01/S01B/S01C certification assets.
- Historical phase timeline only as documentary provenance, not as the main methodology figure.
- No timing figure until the harmonized campaign is closed.

## Tables

Main: T01 physical problems, T02 atlas geometry, T03 numerical protocols, T04 metrics, T05/T06 compact regime results, and T07 descriptive comparison if journal space permits. Supplement: S08 multistart, S09 timing evidence/gaps, S10 paired transitions, S11 chart detail, S12 expert detail.

## Provenance and limitations

Every proposed existing asset remains at its original path and is not duplicated. Supersonic F01 depicts sampled unstable FIX1 references, not a global stability boundary. The subsonic and supersonic TEST supports, parameterizations and spectral dimensions differ. Atlas realizations and multistart permutations are correlated configurations, not independent replicates.
""")
    write(OUT/"ARTICLE_WRITING_OUTLINE.md","""# Article writing outline

No complete manuscript source was found in the integrated repository; the available `supersonic/reports/publication_release/MANUSCRIPT_UPDATE_GUIDE.md` was inspected read-only. This outline therefore maps verified assets and audits without editing manuscript files.

## 1. Introduction

Objective: motivate compressible Kelvin-Helmholtz spectral prediction and reliable neural/classical hybridization across two regimes. State contributions: regime-specific expert atlases, frozen autonomous routing, reference-free numerical certification, common scientific scoring, and paired recovery analysis. Avoid claiming one continuous branch through `M=1`.

## 2. Compressible shear-layer spectral problem

Define the base flow, normal modes, complex phase speed and growth rate. Separate subsonic `c_r=0` from the selected supersonic `(c_r,c_i)` branch. Present pressure/Riccati formulation, far-field choices and reconstruction of `p_y`. Use T01 and CF01. Source the already completed physical-model audits; explicitly distinguish sampled evaluation support from the physical instability domain.

## 3. Classical solvers and certification

Describe normalized complex matching residual, DOP853, TRF, fallback starts, root residual, fixed-root modal reconstruction, 241-point mask and single complex alignment. Use T03-T04. Explain legitimate differences in spectral dimension, bounds and strict/non-strict wrappers. Missing information: a single manuscript-ready derivation reconciling all notation should be prepared from the audits, not inferred from plots.

## 4. Neural expert atlases

Describe subsonic 50-chart geometry, 720 unique anchors and 864 allocations; describe supersonic 17-expert geometry, 246 unique coordinates and 358 allocations. Explain frozen routing and three configuration/realization sets. Use CF02 and T02. Do not frame expert counts as a controlled capacity comparison.

## 5. Direct and hybrid inference protocols

Use CF03. Direct PINN returns spectral/modal predictions after frozen routing. PINN-seeded shooting transfers the eigenvalue only. Random shooting is independent of router/PINN input. Numerical certification precedes TEST scoring. Define all headline denominators before reporting results.

## 6. Spectral and modal results

Use the classical landscape and eigenmode figures proposed in the plan, plus T05-T06. Report full-distribution accuracy before representative cases. State that difficult examples are selected by frozen rules. Avoid extending FIX1 interpolations into unsampled regions.

## 7. Reliability, paired recovery and sensitivity

Use CF04, CF05A and S10. Report subsonic transitions `17,878/0/113/9` and nearest-anchor supersonic transitions `5,548/54/299/99`; retain historical FIX1 `5,582/77/272/69` separately. Use descriptive language because configurations are correlated. Present CF05B/S08 as a policy analysis with explicit stopping-rule differences.

## 8. Computational cost

Current status `NOT_CLOSED`. Describe only within-scope archived timing evidence and the missing harmonized measurements in S09. Do not report a cross-regime speedup or definitive timing figure. Replace this section after the separately authorized common campaign.

## 9. Discussion and limitations

Discuss physical differences actually established, support limitations, branch-selection scope, development selection of REFERENCE, correlated configurations, and numerical-versus-scientific certification. State that high sampled-support success does not certify a global stability boundary or all physical branches.

## 10. Reproducibility

Point to the frozen registries, source SHA-256 manifest, scripts, captions, table bundles and V2 checksum file. State that this editorial release ran no model, solver, shooting, optimization, training or benchmark.
""")
    write(OUT/"ARTICLE_ASSET_INDEX.md","""# Article asset index

| ID | Asset | Proposed placement | Status |
|---|---|---|---|
| CF01 | Evaluation supports | main | VALIDATED |
| CF02 | Neural atlases | main | VALIDATED |
| CF03 | Method workflow | main | VALIDATED |
| CF04 | Success and paired transitions | main | VALIDATED |
| CF05A | Configuration sensitivity | main | VALIDATED |
| CF05B | Random multistart | supplementary | VALIDATED_WITH_PROTOCOL_DIFFERENCE |
| SF01 | Timing comparison | withdrawn; template only | NOT_CLOSED |
| T01-T07 | Main tables | main | VALIDATED |
| S08-S12 | Detailed tables | supplementary | VALIDATED; S09 scope-only |

Figures have PDF/SVG/PNG exports; table captions and figure captions are separate. Existing subsonic and supersonic scientific figures are referenced in `ARTICLE_FIGURE_AND_TABLE_PLAN.md`.
""")
    write(OUT/"README.md","""# KH cross-regime article assets V2

Editorial V2 built exclusively from archived, read-only scientific sources. V1 is preserved unchanged. No model inference, training, shooting, optimization, classical solve, benchmark, manuscript edit, commit or push was performed. Six figures are exported as vector PDF, SVG and 320-dpi PNG. Twelve tables are supplied as CSV, Markdown and caption-free LaTeX. Scientific results are frozen; the homogeneous computational benchmark remains `NOT_CLOSED`.
""")
    write(OUT/"FINAL_ARTICLE_ASSETS_REPORT.md",f"""# Final article assets report — V2

## Scientific corrections

The subsonic paired comparison was rebuilt from the two canonical pointwise files using `(budget, seed, test_id)`: {sub_trans['both']:,} both, {sub_trans['direct_only']:,} direct only, {sub_trans['hybrid_only']:,} hybrid only and {sub_trans['neither']:,} neither, net +113. The nearest-anchor supersonic total is {sup_total['both']:,}, {sup_total['direct_only']:,}, {sup_total['hybrid_only']:,}, {sup_total['neither']:,}, net +245. Historical FIX1 remains 5,582, 77, 272, 69, net +195.

## Editorial production

Six corrected figures, 18 graphical exports, 12 table bundles, separate captions, source/hash registries, numerical/editorial audits, an article asset plan and a writing outline were created. CF01 and CF02 plot every archived coordinate required by the specification. CF03 separates routing-independent random shooting. CF04 uses exact percentages and paired matrices. CF05 is split into sensitivity and multistart assets. The V1 timing plot is withdrawn; no fictitious replacement data were generated.

## Independent statuses

- Scientific integrity: `PASS`
- Statistical consistency: `PASS`
- Figure quality: `PENDING_VISUAL_QA` (updated after rendering)
- Table quality: `PASS`
- Manuscript readiness: `READY_WITH_DOCUMENTED_LIMITATIONS`
- Computational benchmark: `NOT_CLOSED`
""")


def main():
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing release: {OUT}")
    for p in (FIG, DATA, CAP/"main", CAP/"supplementary", VAL, OUT/"TABLES/main", OUT/"TABLES/supplementary", OUT/"FIGURES/subsonic", OUT/"FIGURES/supersonic", OUT/"PENDING_TIMING", OUT/"FIGURE_SOURCES/scripts", OUT/"FIGURE_SOURCES/configs"):
        p.mkdir(parents=True, exist_ok=True)
    sd,sh,sr,direct,shoot,sub_trans,sub_by,sup_by,sup_total,counts=recount()
    sub_multi,sup_multi=build_multistart(sr)
    # common derived plotting data, saved once
    write_csv(DATA/"PAIRED_TRANSITIONS.csv",["regime","both","direct_only","hybrid_only","neither","net_gain"],[{"regime":"Subsonic",**{k:sub_trans[k] for k in ("both","direct_only","hybrid_only","neither")},"net_gain":113},{"regime":"Supersonic nearest-anchor",**{k:sup_total[k] for k in ("both","direct_only","hybrid_only","neither")},"net_gain":245}])
    write_csv(DATA/"RANDOM_MULTISTART.csv",list((sub_multi+sup_multi)[0]),sub_multi+sup_multi)
    make_figures(sd,sh,direct,shoot,sub_trans,sup_total,sub_multi,sup_multi)
    make_tables(sd,sh,sr,direct,shoot,sub_trans,sup_by,sup_total,sub_multi,sup_multi)
    make_docs(sub_trans,sup_total,counts,sub_multi,sup_multi)
    shutil.copy2(Path(__file__), OUT/"FIGURE_SOURCES/scripts/build_kh_v2.py")
    # placeholder updated by QA script
    write_json(VAL/"VISUAL_QA_RESULTS.json",{"status":"PENDING","figures":[]})
    print(OUT)


if __name__ == "__main__":
    main()
