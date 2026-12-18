#!/usr/bin/env python3
"""make_workflow_schematic.py - new manuscript Figure 1 (co-author comments C53/C55, 2026-12-17).

(a) Workflow: pretrained MACE-OFF24 -> our wB97X-D3 reference data -> transfer learning by multihead fine-tuning
    with replay -> validation -> reactive cure MD -> network properties -> rate conversion -> experiment, with the
    feedback of condensed-phase / active-learning frames from MD into the data, and the OPLS-AA baseline.
(b) Architectures: single-head sequential fine-tuning (Gen 1-3b) against the two-head model with replay
    (Gen 4 onward, MACE-RxN). Only facts stated in the manuscript are drawn (no layer counts).
Usage (from MD_test/analysis_v2):
  ../../.venv/Scripts/python.exe make_workflow_schematic.py --out ../manuscript_figures/review_2026-12-17/fig1_workflow
"""
import argparse

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import plots_v2 as pv

FILL = {"base": "#e8eef8", "data": "#fdf0e6", "train": "#e4f4ee", "val": "#f3f2ee", "md": "#eef3fb",
        "exp": "#fbf3dc", "opls": "#f6eaea"}
EDGE = {"base": pv.BLUE, "data": pv.ORANGE, "train": pv.AQUA, "val": pv.INK2, "md": pv.BLUE, "exp": "#b8860b",
        "opls": "#a04040"}


def box(ax, x, y, w, h, title, body, kind, fs_t=9.0, fs_b=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                fc=FILL[kind], ec=EDGE[kind], lw=2.0, transform=ax.transAxes, zorder=2))
    ax.text(x + 0.012, y + h - 0.02, title, transform=ax.transAxes, va="top", ha="left",
            fontsize=pv.FS(fs_t), weight="bold", color=pv.INK, zorder=3)
    ax.text(x + 0.012, y + h - 0.085, body, transform=ax.transAxes, va="top", ha="left",
            fontsize=pv.FS(fs_b), weight="normal", color=pv.INK, linespacing=1.3, zorder=3)


def arrow(ax, p, q, text=None, rad=0.0, color=None, ls="-", toff=(0, 0.02), fs=7.2, ha="center"):
    a = FancyArrowPatch(p, q, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=20, lw=2.0,
                        color=color or pv.INK, connectionstyle=f"arc3,rad={rad}", ls=ls, zorder=4)
    ax.add_patch(a)
    if text:
        ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text, transform=ax.transAxes,
                ha=ha, va="bottom", fontsize=pv.FS(fs), weight="normal", color=pv.INK2, zorder=3)


def panel_a(ax):
    ax.set_axis_off()
    ax.set_title("(a)  Workflow", loc="left")
    W, H = 0.225, 0.30
    y1, y2 = 0.62, 0.06
    xs = [0.008, 0.261, 0.514, 0.767]
    box(ax, xs[0], y1, W, H, "1  Pretrained model",
        "MACE-OFF24 medium\nSPICE, ωB97M-D3(BJ)\n10 elements\nclosed-shell,\nnon-reactive only", "base")
    box(ax, xs[1], y1, W, H, "2  Reference data (this work)",
        "UKS ωB97X-D3/def2-TZVP\nreaction paths and scans,\nradicals, dimers, clusters,\nnetwork fragments from MD\n4,686 train / 549 valid. frames", "data")
    box(ax, xs[2], y1, W, H, "3  Transfer learning",
        "multihead fine-tuning\nwith replay\nDefault head: our data\npt_head: 47,500 replayed\nMACE-OFF23 frames", "train")
    box(ax, xs[3], y1, W, H, "4  Validation",
        "held-out reactions\nMACE-OFF23 test set\n(forgetting), liquid densities,\nNVE energy drift,\nthree-seed committee", "val")
    box(ax, xs[3], y2, W, H, "5  Reactive cure MD",
        "LAMMPS, Default head\nradical addition cycles\n→ crosslinked networks\nPBD-TAIC, Bis-GMA,\nBis-GMA/TEGDMA, vinyl ester", "md")
    box(ax, xs[2], y2, W, H, "6  Network properties",
        "Tg: specific volume and\nsegmental mobility\ntensile modulus, yield\nshape-memory cycle\n(OPLS-AA on the same topology)", "md")
    box(ax, xs[1], y2, W, H, "7  Rate conversion",
        "MD: cooling 5.6 × 10¹¹ K s⁻¹,\nstrain rate 10⁹ s⁻¹\n→ laboratory time scales\nfixed 3 K per decade (2–5)\nDSC and DMA bases", "exp")
    box(ax, xs[0], y2, W, H, "8  Experiment",
        "DSC of cured resins\n(this work)\ndatasheet and literature\nDSC / DMA values", "exp")
    for i in range(3):
        arrow(ax, (xs[i] + W + 0.004, y1 + H / 2), (xs[i + 1] - 0.004, y1 + H / 2))
    arrow(ax, (xs[3] + W / 2, y1 - 0.006), (xs[3] + W / 2, y2 + H + 0.006))
    for i in (3, 2, 1):
        arrow(ax, (xs[i] - 0.004, y2 + H / 2), (xs[i - 1] + W + 0.004, y2 + H / 2))
    # feedback: frames harvested from MD go back into the data
    arrow(ax, (xs[3] + 0.03, y2 + H + 0.006), (xs[1] + W / 2, y1 - 0.006), rad=-0.04, color=pv.ORANGE, ls="--",
          text="new frames from MD (active learning, condensed phase)", toff=(-0.20, -0.04), fs=7.0)


def head_stack(ax, x0, y0, w, title, sub, heads, note):
    ax.text(x0, y0 + 0.97, title, transform=ax.transAxes, fontsize=pv.FS(9), weight="bold", va="top")
    ax.text(x0, y0 + 0.905, sub, transform=ax.transAxes, fontsize=pv.FS(7.3), weight="normal", va="top",
            color=pv.INK2)
    bx = [("atomic positions, elements", "#ffffff", pv.INK2, 0.70),
          ("element embedding", FILL["base"], pv.BLUE, 0.56),
          ("equivariant message passing\n(shared body, 6.0 Å cutoff)", FILL["base"], pv.BLUE, 0.38)]
    hh = 0.10
    for t, fc, ec, y in bx:
        ax.add_patch(FancyBboxPatch((x0, y0 + y), w, hh, boxstyle="round,pad=0.006,rounding_size=0.012",
                                    fc=fc, ec=ec, lw=1.8, transform=ax.transAxes))
        ax.text(x0 + w / 2, y0 + y + hh / 2, t, transform=ax.transAxes, ha="center", va="center",
                fontsize=pv.FS(7.3), weight="normal")
    for ya, yb in ((0.70, 0.56 + hh), (0.56, 0.38 + hh)):
        arrow(ax, (x0 + w / 2, y0 + ya - 0.003), (x0 + w / 2, y0 + yb + 0.003))
    n = len(heads)
    hw = (w - 0.02 * (n - 1)) / n
    for k, (t, fc, ec, out) in enumerate(heads):
        hx = x0 + k * (hw + 0.02)
        arrow(ax, (x0 + w / 2, y0 + 0.38 - 0.003), (hx + hw / 2, y0 + 0.20 + hh + 0.003))
        ax.add_patch(FancyBboxPatch((hx, y0 + 0.20), hw, hh, boxstyle="round,pad=0.006,rounding_size=0.012",
                                    fc=fc, ec=ec, lw=1.8, transform=ax.transAxes))
        ax.text(hx + hw / 2, y0 + 0.20 + hh / 2, t, transform=ax.transAxes, ha="center", va="center",
                fontsize=pv.FS(7.3), weight="bold")
        ax.text(hx + hw / 2, y0 + 0.185, out, transform=ax.transAxes, ha="center", va="top",
                fontsize=pv.FS(6.8), weight="normal", color=pv.INK2, linespacing=1.25)
    ax.text(x0, y0 + 0.005, note, transform=ax.transAxes, fontsize=pv.FS(6.8), weight="normal", va="bottom",
            color=pv.INK, linespacing=1.3)


def panel_b(ax):
    ax.set_axis_off()
    ax.set_title("(b)  Model architectures", loc="left")
    head_stack(ax, 0.008, 0.0, 0.43, "Single head (Gen 1–3b)", "sequential fine-tuning, one data set",
               [("readout", FILL["train"], pv.AQUA, "E, F = −∇E\nour ωB97X-D3 data")],
               "elements truncated to H C N O F;\ngeneral chemistry is forgotten")
    head_stack(ax, 0.53, 0.0, 0.46, "Two heads with replay (Gen 4 → MACE-RxN)", "one shared body, two output heads",
               [("Default head", FILL["train"], pv.AQUA, "our ωB97X-D3 data\n→ used in all MD"),
                ("pt_head", FILL["data"], pv.ORANGE, "replayed MACE-OFF23\ndata, original labels")],
               "all 10 elements kept; replay\nregularizes the shared body")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pv.style()
    fig = plt.figure(figsize=(17.0, 11.5), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.78])
    panel_a(fig.add_subplot(gs[0]))
    panel_b(fig.add_subplot(gs[1]))
    pv.save(fig, a.out + ".png", panels=False, letters=False)


if __name__ == "__main__":
    main()
