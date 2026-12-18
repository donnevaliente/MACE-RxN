#!/usr/bin/env python3
"""make_smc_3d_figure.py - classic 3D shape-memory cycle (strain, temperature, axial stress), one panel per network.

Each stage in its own colour: 1 stretch at T_prog, 2 cool under load, 3 unload at T_fix, 4 stress-free reheating
+ hold. The light line on the floor is the strain-temperature projection (fixing and recovery read from it).
Signals are 0.1 ps rows; strain and T are smoothed over 5 ps, the noisy axial stress of a ~3,400-atom box over
20 ps, each stage on its own so the unloading step is not smeared.
Usage:
  python make_smc_3d_figure.py --run DIR LABEL [--run ...] --out ../manuscript_figures/figS_smc3d [--ncol 3]
Reads DIR/smc_v2.dat (step stage T eps sxx syy szz rho V ly lz) and DIR/smc_v2_metrics.json.
Axial stress = sxx - (syy + szz)/2 (MPa), as analyze_smc_v2.py.
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import plots_v2 as pv

STAGES = {1: "1 stretch at T$_{prog}$", 2: "2 cool under load", 3: "3 unload at T$_{fix}$",
          4: "4 reheat stress-free + hold"}
W_EPS, W_SIG, STRIDE = 51, 201, 10        # 5 ps, 20 ps running means; plot every 1 ps


def smooth_shrink(y, w):
    """Running mean whose window shrinks at the ends (no edge padding: one noisy last sample must not
    dominate the first and last w/2 points of a stage)."""
    k = np.ones(int(w) | 1)
    return np.convolve(y, k, mode="same") / np.convolve(np.ones_like(y), k, mode="same")


def load(d):
    x = np.loadtxt(os.path.join(d, "smc_v2.dat"), comments="#")
    m = json.load(open(os.path.join(d, "smc_v2_metrics.json"), encoding="utf-8"))
    st = x[:, 1].astype(int)
    sig = x[:, 4] - 0.5 * (x[:, 5] + x[:, 6])
    out = {}
    for s in (1, 2, 3, 4):
        k = st == s
        if k.sum() < 3:
            continue
        out[s] = (smooth_shrink(100 * x[k, 3], W_EPS)[::STRIDE], smooth_shrink(x[k, 2], W_EPS)[::STRIDE],
                  smooth_shrink(sig[k], W_SIG)[::STRIDE])
    return out, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=2, action="append", metavar=("DIR", "LABEL"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ncol", type=int, default=3)
    a = ap.parse_args()
    pv.style()
    data = [(lab,) + load(d) for d, lab in a.run]
    zmin = min(min(v[2].min() for v in seg.values()) for _, seg, _ in data)
    zmax = max(max(v[2].max() for v in seg.values()) for _, seg, _ in data)
    zlo, zhi = 50 * np.floor(min(zmin, -50) / 50), 50 * np.ceil(zmax / 50)
    n = len(data)
    nrow = int(np.ceil((n + 1) / a.ncol))          # one extra cell for the legend
    fig = plt.figure(figsize=(6.4 * a.ncol, 5.9 * nrow), layout="constrained")
    col = dict(zip((1, 2, 3, 4), pv.SERIES))
    for i, (lab, seg, m) in enumerate(data):
        ax = fig.add_subplot(nrow, a.ncol, i + 1, projection="3d")
        prev = None
        for s, (e, T, sg) in seg.items():
            if prev is not None:                       # join the stages
                e, T, sg = np.r_[prev[0], e], np.r_[prev[1], T], np.r_[prev[2], sg]
            ax.plot(e, T, np.zeros_like(e), color=pv.MUTED, lw=1.4, zorder=1)
            ax.plot(e, T, sg, color=col[s], lw=2.4, zorder=3)
            prev = (e[-1:], T[-1:], sg[-1:])
        e0 = seg[1]
        ax.scatter([e0[0][0]], [e0[1][0]], [e0[2][0]], s=40, color=pv.INK, depthshade=False, zorder=5)
        e4 = seg[max(seg)]
        ax.scatter([e4[0][-1]], [e4[1][-1]], [e4[2][-1]], s=55, facecolor="white", edgecolor=pv.INK,
                   linewidth=1.6, depthshade=False, zorder=5)
        ax.set_xlim(0, 32); ax.set_zlim(zlo, zhi)
        ax.set_xlabel("strain (%)", labelpad=8); ax.set_ylabel("T (K)", labelpad=10)
        ax.set_zlabel("axial stress (MPa)", labelpad=10)
        ax.view_init(elev=18, azim=-60); ax.set_proj_type("ortho")
        Tl = ax.get_ylim()
        ax.plot([0, 32, 32, 0, 0], [Tl[0], Tl[0], Tl[1], Tl[1], Tl[0]], [0] * 5, color=pv.INK2, lw=0.9, ls=(0, (3, 3)))
        ax.set_ylim(Tl)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1, 1, 1, 0))
            axis._axinfo["grid"].update(color=pv.GRID, linewidth=0.7)
        ax.tick_params(labelsize=pv.FS(7.5), pad=2)
        rf = m.get("Rf_thermal_corrected_pct"); rr = m.get("Rr_pct")
        ax.set_title(f"{lab}\n" + r"R$_f$" + f" {rf:.0f} %, " + r"R$_r$" + f" {rr:.0f} %"
                     + ("" if m.get("recovery_converged") else " (still rising)"), loc="left", fontsize=pv.FS(9))
    lg = fig.add_subplot(nrow, a.ncol, n + 1)
    lg.axis("off")
    h = [Line2D([], [], color=col[s], lw=3, label=STAGES[s]) for s in (1, 2, 3, 4)]
    h += [Line2D([], [], color=pv.MUTED, lw=2, label="strain–T path on the zero-stress plane (dashed frame)"),
          Line2D([], [], ls="", marker="o", ms=8, color=pv.INK, label="start"),
          Line2D([], [], ls="", marker="o", ms=9, mfc="white", mec=pv.INK, mew=1.6, label="end of hold")]
    lg.legend(handles=h, loc="center", frameon=False, fontsize=pv.FS(9),
              title=r"R$_f$ fixity (thermal-contraction corrected)" + "\n" + r"R$_r$ recovery of programmed strain",
              title_fontsize=pv.FS(8))
    fig.canvas.draw()                  # 3D axes get their final positions only after a draw (panel letters)
    pv.save(fig, a.out + ".png")


if __name__ == "__main__":
    main()
