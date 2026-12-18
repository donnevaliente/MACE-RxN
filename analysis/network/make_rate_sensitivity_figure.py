#!/usr/bin/env python3
"""make_rate_sensitivity_figure.py - SI figure: how the converted Tg depends on the rate shift S (K per decade).

Converted Tg = Tg_MD - S * n, with n = 12.52 decades (DSC basis, 10 K/min) or 8.72 decades (DMA basis, 10 Hz).
(a) converted Tg minus the experimental value against S for every system with an experiment; the line crosses
    zero at the S that experiment would need. Shaded: the 2-5 K/decade range; dashed: the fixed 3 K/decade.
(b) the S each experiment requires, S* = (Tg_MD - Tg_exp) / n, with a bar from the MD 95 % interval (mobility
    onset: +-12.5 K plateau resolution) and the experimental spread.
Inputs: <dir>/tg_v2.json (analyze_tg_v2.py). Usage (from MD_test/analysis_v2):
  ../../.venv/Scripts/python.exe make_rate_sensitivity_figure.py --out ../manuscript_figures/review_2026-12-17/figS_rate_sensitivity
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import plots_v2 as pv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..")
N_DSC, N_DMA10 = 12.52, 8.72

# label, dir (None = value given), basis, MD Tg K (None = from json), MD range K (None = CI95), exp degC, exp +-, group
ROWS = [
    ("Bis-GMA 61 % vs DSC (this work)", "bpagma_gen53/conv60", "DSC", None, None, 126.0, 5.2, "network"),
    ("Bis-GMA 65 % vs DSC (this work)", "bpagma_gen53/ext65/conv65", "DSC", None, None, 126.0, 5.2, "network"),
    ("vinyl ester 85 % vs DSC (datasheet)", "vinylester_gen53/ext/conv85", "DSC", None, None, 120.0, 0.0, "network"),
    ("PBD-TAIC 60:40, PBD onset vs DSC (this work)", None, "DSC", 250.0, (237.5, 262.5), -49.7, 6.7, "network"),
    ("Bis-GMA 61 % vs DMA 10 Hz (lit., 40 % conv.)", "bpagma_gen53/conv60", "DMA10", None, None, 171.0, 0.0, "lit"),
    ("Bis-GMA/TEGDMA 60:40 vs DMA 10 Hz (lit.)", "bgtg_gen53/w6040/conv60", "DMA10", None, None, 181.0, 0.0, "lit"),
    ("Bis-GMA, uncured vs DSC onset (lit.)", "uncured_gen53/bisgma", "DSC", None, None, -6.6, 0.0, "monomer"),
    ("Bis-GMA/TEGDMA 50:50, uncured vs DSC onset (lit.)", "uncured_gen53/bgtg5050", "DSC", None, None, -61.0, 0.0,
     "monomer"),
]
GCOL = {"network": pv.BLUE, "lit": pv.ORANGE, "monomer": pv.AQUA}
GNAME = {"network": "cured networks vs DSC", "lit": "vs DMA of another laboratory", "monomer": "uncured monomers"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pv.style()
    rows = []
    for lab, d, basis, tg, rng, ex, exe, grp in ROWS:
        if d is not None:
            js = json.load(open(os.path.join(DATA, d, "tg_v2.json"), encoding="utf-8"))
            tg = js["Tg_bilinear_K"]
            rng = tuple(js["Tg_bilinear_CI95_K"])
        n = N_DSC if basis == "DSC" else N_DMA10
        exK = ex + 273.15
        s_star = (tg - exK) / n
        s_lo, s_hi = (rng[0] - exK - exe) / n, (rng[1] - exK + exe) / n
        rows.append((lab, tg, n, exK, s_star, s_lo, s_hi, grp))
        print(f"{lab:52s} Tg_MD {tg:6.1f} K  n {n:5.2f}  S* {s_star:5.2f}  [{s_lo:5.2f}, {s_hi:5.2f}]  "
              f"dev@S=3 {tg - 3 * n - exK:+6.1f} K")

    fig, ax = plt.subplots(1, 2, figsize=(16.0, 6.6), layout="constrained", gridspec_kw={"width_ratios": [1.0, 1.15]})
    A, B = ax
    S = np.linspace(0, 8, 81)
    for X in (A, B):
        X.axvspan(2, 5, color=pv.GRID, alpha=0.9, lw=0, zorder=0)
        X.axvline(3, color=pv.INK2, lw=1.6, ls="--", zorder=1)
    A.axhline(0, color=pv.INK, lw=1.2)
    styles = ["-", "--", ":", "-."]
    seen = {}
    for lab, tg, n, exK, s_star, s_lo, s_hi, grp in rows:
        k = seen.get(grp, 0); seen[grp] = k + 1
        A.plot(S, tg - S * n - exK, color=GCOL[grp], lw=2.2, ls=styles[k % 4], label=lab)
    A.set_xlim(0, 8); A.set_ylim(-85, 185)
    A.set_xlabel("rate shift S (K per decade)"); A.set_ylabel("converted Tg − experiment (K)")
    A.set_title("deviation from experiment against S", loc="left")
    A.text(3.08, -58, "fixed S = 3", fontsize=pv.FS(8), va="bottom", color=pv.INK2)
    A.text(2.05, -80, "range 2–5", fontsize=pv.FS(8), va="bottom", color=pv.INK2)
    pv.legend_in(A, loc="upper right", fontsize=pv.FS(6.5))

    y = np.arange(len(rows))[::-1]
    for yi, (lab, tg, n, exK, s_star, s_lo, s_hi, grp) in zip(y, rows):
        B.plot([s_lo, s_hi], [yi, yi], color=GCOL[grp], lw=3.0, alpha=0.45, solid_capstyle="butt")
        B.plot([s_star], [yi], "o", ms=10, color=GCOL[grp], mec=pv.INK, mew=1.2, zorder=4)
        B.text(s_star, yi + 0.28, f"{s_star:.1f}", ha="center", va="bottom", fontsize=pv.FS(7.5), color=pv.INK)
    B.set_yticks(y); B.set_yticklabels([r[0] for r in rows], fontsize=pv.FS(7))
    B.set_xlim(-6, 12)
    B.set_xlabel("S that matches the experiment (K per decade)")
    B.set_title("S required by each experiment", loc="left")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=9, color=GCOL[g], mec=pv.INK, label=GNAME[g]) for g in GCOL]
    h.append(Line2D([], [], color=pv.INK2, lw=3, alpha=0.45, label="from MD 95 % interval and exp. spread"))
    pv.legend_in(B, handles=h, loc="lower right", bbox_to_anchor=(1.0, 0.25), fontsize=pv.FS(7))
    B.set_ylim(-0.6, len(rows) - 0.2)
    pv.save(fig, a.out + ".png")


if __name__ == "__main__":
    main()
