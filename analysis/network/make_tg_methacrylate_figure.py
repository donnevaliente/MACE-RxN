#!/usr/bin/env python3
"""
make_tg_methacrylate_figure.py - manuscript Figure 9 (Section 3.9): glass transition of the methacrylate / vinyl
ester networks, in the plots_v2 style (bold, 600 dpi PNG + PDF, panels/ export).
  (a) neat Bis-GMA at 61 % and 65 % conversion, (b) Bis-GMA/TEGDMA 60:40 at 61 %, (c) vinyl ester at 85 %:
      specific volume (real masses, plateau mean +- s.e.) with the bilinear glass / rubber fit at the reported Tg.
  (d) Tg as simulated and rate-converted (3 K/decade, bar 2-5) on the basis of the experiment it is compared with,
      including the uncured monomers, against the experimental values.
Inputs: <dir>/tg_v2.json + <dir>/tg_v2_binned.csv written by analyze_tg_v2.py.
Usage (local, from MD_test/analysis_v2):
  ../../.venv/Scripts/python.exe make_tg_methacrylate_figure.py </dev/null
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plots_v2 as pv  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

DATA = os.path.abspath(os.environ.get("UMLIP_DATA", os.path.join(HERE, "..")))
OUT = os.path.abspath(os.environ.get("UMLIP_FIGS", os.path.join(HERE, "..", "manuscript_figures")))
os.makedirs(OUT, exist_ok=True)

BG61, BG65 = "bpagma_gen53/conv60", "bpagma_gen53/ext65/conv65"
BGTG, VE = "bgtg_gen53/w6040/conv60", "vinylester_gen53/ext/conv85"
UNC_BG, UNC_BGTG = "uncured_gen53/bisgma", "uncured_gen53/bgtg5050"
OFFSET_65 = 0.02      # cm3/g, vertical shift of the 65 % curve in panel (a) so the two curves do not overlap

# panel (d) rows: (dir, label, basis, experiment (lo, hi) degC, experiment note)
ROWS = [
    (UNC_BG, "Bis-GMA, uncured\n(DSC onset)", "DSC", (-6.6, -6.6), "DSC onset"),
    (BG61, "Bis-GMA, 61 %\n(DSC)", "DSC", (120.8, 131.2), "DSC, this work (126.0 ± 5.2)"),
    (BG65, "Bis-GMA, 65 %\n(DSC)", "DSC", (120.8, 131.2), "DSC, this work (126.0 ± 5.2)"),
    (UNC_BGTG, "Bis-GMA/TEGDMA 50:50,\nuncured (DSC onset)", "DSC", (-61.0, -61.0), "DSC onset"),
    (BGTG, "Bis-GMA/TEGDMA 60:40,\n61 % (DMA, 10 Hz)", "DMA10", (181.0, 181.0), "DMA 10 Hz"),
    (VE, "Vinyl ester, 85 %\n(DSC, datasheet)", "DSC", (120.0, 120.0), "DSC, datasheet"),
]


def load(d):
    with open(os.path.join(DATA, d, "tg_v2.json")) as fh:
        js = json.load(fh)
    b = np.genfromtxt(os.path.join(DATA, d, "tg_v2_binned.csv"), delimiter=",", names=True)
    fac = js.get("mass_factor_real_over_run", 1.0)
    v = b["v_cm3_g_real_mass"] if "v_cm3_g_real_mass" in b.dtype.names else b["v_cm3_g"]
    return js, b["T_K"], v, b["sem"] / fac


def bilinear(T, v, Tg):
    """Continuous bilinear fit with the break fixed at the reported Tg -> (v0, a_g, a_r)."""
    A = np.column_stack([np.ones_like(T), np.minimum(T - Tg, 0.0), np.maximum(T - Tg, 0.0)])
    return np.linalg.lstsq(A, v, rcond=None)[0]


def basis_values(js, basis):
    """(value at 3 K/decade, (min, max) over 2-5 K/decade) in degC; DMA10 = DMA basis at 10 Hz (one decade less)."""
    rc = js["Tg_rate_converted"]
    S = rc["S_K_per_decade"]
    if basis == "DSC":
        vals = rc["DSC_K"]
    elif basis == "DMA10":
        vals = [d + s for d, s in zip(rc["DMA_K"], S)]
    else:
        vals = rc["DMA_K"]
    vals = [x - 273.15 for x in vals]
    return vals[S.index(3.0)], (min(vals), max(vals))


def draw_volume(ax, d, label, offset=0.0, marker="o", mfc="white", fit_labels=True, tg_text_y=0.97):
    js, T, v, e = load(d)
    Tg = js["Tg_bilinear_K"]
    c0, c1 = js["Tg_bilinear_CI95_K"]
    v = v + offset
    v0, a_g, a_r = bilinear(T, v, Tg)
    ax.errorbar(T, v, e, fmt=marker, ms=6.5, color=pv.INK, mfc=mfc, mew=1.8, elinewidth=1.4, capsize=0, zorder=4,
                label=label)
    lo, hi = T.min(), T.max()
    Tgl, Trr = np.linspace(lo, Tg, 40), np.linspace(Tg, hi, 40)
    ax.plot(Tgl, v0 + a_g * (Tgl - Tg), color=pv.BLUE, zorder=3, label="glass fit" if fit_labels else None)
    ax.plot(Trr, v0 + a_r * (Trr - Tg), color=pv.ORANGE, zorder=3, label="rubber fit" if fit_labels else None)
    ax.axvline(Tg, color=pv.INK2, lw=1, ls=(0, (2, 2)), zorder=2)
    return js, Tg, (c0, c1)


def finish_volume(ax, title):
    ax.set_xlabel("temperature (K)")
    ax.set_ylabel("specific volume (cm$^3$/g)")
    sec = ax.secondary_xaxis("top", functions=(lambda k: k - 273.15, lambda c: c + 273.15))
    sec.set_xlabel("temperature (°C)", fontsize=pv.FS(8.5), color=pv.INK)
    sec.tick_params(labelsize=pv.FS(8), colors=pv.INK)
    ax.set_title(title, loc="left", fontsize=pv.FS(9), pad=34)
    pv.legend_in(ax, loc="lower right", markerscale=1.0)


def tg_note(Tg, ci, broad):
    return (f"$T_g$ = {Tg:.0f} K ({Tg - 273.15:.0f} °C)\n95% CI {ci[0]:.0f}–{ci[1]:.0f} K"
            + ("\n(broad transition)" if broad else ""))


def main():
    pv.style()
    fig, axs = plt.subplots(2, 2, figsize=(14.0, 11.0), layout="constrained")
    (aa, ab), (ac, ad) = axs

    # (a) Bis-GMA 61 % and 65 %
    js61, Tg61, ci61 = draw_volume(aa, BG61, "61 %", marker="o", mfc="white")
    js65, Tg65, ci65 = draw_volume(aa, BG65, f"65 % (+{OFFSET_65:.2f} cm$^3$/g)", offset=OFFSET_65,
                                   marker="s", mfc=pv.INK, fit_labels=False)
    aa.text(0.03, 0.97, f"61 %: {tg_note(Tg61, ci61, False)}\n65 %: {tg_note(Tg65, ci65, False)}",
            transform=aa.transAxes, fontsize=pv.FS(8), ha="left", va="top", bbox=pv.BOX, zorder=6)
    finish_volume(aa, "Bis-GMA")

    # (b) Bis-GMA/TEGDMA 60:40, (c) vinyl ester
    for ax, d, lab, title in ((ab, BGTG, "61 %", "Bis-GMA/TEGDMA 60:40"),
                              (ac, VE, "85 %", "Vinyl ester (45 wt % styrene)")):
        js, Tg, ci = draw_volume(ax, d, lab)
        ax.text(0.03, 0.97, tg_note(Tg, ci, js.get("Tg_broad_CI_over_80K", False)), transform=ax.transAxes,
                fontsize=pv.FS(8), ha="left", va="top", bbox=pv.BOX, zorder=6)
        finish_volume(ax, title)

    # (d) Tg comparison
    y = np.arange(len(ROWS))[::-1]
    for yi, (d, lab, basis, (elo, ehi), enote) in zip(y, ROWS):
        js = load(d)[0]
        md = js["Tg_bilinear_K"] - 273.15
        val, (blo, bhi) = basis_values(js, basis)
        ax = ad
        ax.plot(md, yi + 0.18, "o", color=pv.MUTED, ms=6.5, mfc="white", mew=1.6, zorder=3)
        ax.plot([blo, bhi], [yi, yi], color=pv.BLUE, lw=4, alpha=0.35, solid_capstyle="round", zorder=2)
        ax.plot(val, yi, "o", color=pv.BLUE, ms=7.5, mfc="white", mew=1.8, zorder=3)
        if ehi > elo:   # mean +- SD: bar plus a diamond at the mean (Bis-GMA 126.0 +- 5.2 C, n = 3)
            ax.errorbar(0.5 * (elo + ehi), yi - 0.18, xerr=0.5 * (ehi - elo), fmt="D", color=pv.ORANGE, ms=7,
                        elinewidth=2, capsize=5, capthick=2, zorder=3)
        else:
            ax.plot(elo, yi - 0.18, "D", color=pv.ORANGE, ms=7, zorder=3)
        # the basis is that of the experiment named in the row label; the caption explains
        ax.annotate(f"{val:.0f} °C".replace("-", "−"), xy=(max(bhi, ehi, md), yi), xytext=(10, 0),
                    textcoords="offset points", fontsize=pv.FS(8), color=pv.INK, ha="left", va="center")
    ax = ad
    ax.plot([], [], "o", color=pv.MUTED, mfc="white", mew=1.6, label="MD, as simulated")
    ax.plot([], [], "o", color=pv.BLUE, mfc="white", mew=1.8, label="converted\n(3 K/decade;\nbar 2–5)")
    ax.plot([], [], "D", color=pv.ORANGE, label="experiment")
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in ROWS], fontsize=pv.FS(7.5))
    ax.set_ylim(-0.7, len(ROWS) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-80, 420)       # free band right of 250 C holds the legend
    ax.set_xticks(np.arange(-50, 251, 50))
    ax.set_xlabel("$T_g$ (°C)")
    ax.set_title("Simulated vs experimental $T_g$", loc="left", fontsize=pv.FS(9))
    ax.legend(loc="upper right", fontsize=pv.FS(7.5), frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}".replace("-", "−")))

    pv.save(fig, os.path.join(OUT, "fig9_tg_methacrylates.png"))


if __name__ == "__main__":
    main()
