#!/usr/bin/env python3
"""
make_mech_figures.py - manuscript tension figures in the plots_v2 style (bold, 600 dpi PNG + PDF, panels/ export).
  fig4_tension        : MLIP (gen 5.3 r10) networks - direction-averaged stress-strain, E, yield/peak, and the
                        slow-test (lab-rate) basis = rubbery network modulus (phantom-affine range) vs the ML value.
  fig6_opls_vs_mlip   : PBD-TAIC 60:40, OPLS-AA vs MLIP on the same cured network - x/y/z curves, E, yield, peak.
Inputs (paths mirror MD_test/): <dir>/stress_strain_{x,y,z}.dat, <dir>/mech_v2_{x,y,z}.json, <dir>/netmod_v2.json
Usage (local): UMLIP_DATA=../plot_data UMLIP_FIGS=../manuscript_figures ../../.venv/Scripts/python.exe make_mech_figures.py
A network appears only when all three directions have mech_v2_<d>.json (finished + analysed).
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
OUT = os.path.abspath(os.environ.get("UMLIP_FIGS", os.path.join(HERE, "results")))
os.makedirs(OUT, exist_ok=True)
DIRS = ("x", "y", "z")
# composition is ordinal within a family: one hue per family, darker = richer in the first component
NETS = [("dvbpc/gen53/dvbpc6040", "DVB-PC 60:40", "#0b3a75"),
        ("dvbpc/gen53/dvbpc7030", "DVB-PC 70:30", pv.BLUE),
        ("dvbpc/gen53/dvbpc8020", "DVB-PC 80:20", "#7fb0ea"),
        ("pbd_taic_gen53/pbdc6040bp", "PBD-TAIC 60:40", "#a8401a"),
        ("pbd_taic_gen53/pbdc7030bp", "PBD-TAIC 70:30", pv.ORANGE)]
OPLS = "opls_aa/runs/pbdc6040"
ML_E = None   # optional reference modulus (MPa)


def smooth(y, w):
    w = max(3, int(w) | 1)
    yp = np.pad(y, (w // 2, w // 2), mode="edge")
    return np.convolve(yp, np.ones(w) / w, mode="valid")


def curve(d, ax):
    """strain, raw and smoothed uniaxial stress (MPa) as in analyze_mechanics_v2 (s_d - (s_1 + s_2)/2)."""
    a = np.loadtxt(os.path.join(DATA, d, f"stress_strain_{ax}.dat"), comments="#")
    ex, s = a[:, 1], a[:, 2] - 0.5 * (a[:, 3] + a[:, 4])
    return ex, s, smooth(s, max(5, len(ex) // 60))


def mech(d):
    p = [os.path.join(DATA, d, f"mech_v2_{a}.json") for a in DIRS]
    return [json.load(open(f)) for f in p] if all(os.path.exists(f) for f in p) else None


def netmod_range(d):
    p = os.path.join(DATA, d, "netmod_v2.json")
    if not os.path.exists(p):
        return None
    st = json.load(open(p))["structures"]
    v = st.get("cured_v2.data") or next(iter(st.values()))
    vals = [v[m][k] for m in ("simple", "multi") for k in ("E_phantom_MPa", "E_affine_MPa")]
    return min(vals), max(vals), v


def is_peak(j):
    return "peak" in j.get("yield_method", "")


def dir_points(ax, x0, vals, color, w):
    """the three directions as labelled dots on top of a bar"""
    for k, (a, v) in enumerate(zip(DIRS, vals)):
        xx = x0 + (k - 1) * w * 0.28
        ax.plot(xx, v, "o", ms=7, mfc="white", mec=pv.INK, mew=1.6, zorder=5)
        ax.text(xx, v, a, ha="center", va="center", fontsize=pv.FS(5.2), fontweight="bold", zorder=6)


def fig4():
    nets = [(d, lab, c, mech(d)) for d, lab, c in NETS]
    nets = [n for n in nets if n[3] is not None]
    fig, axs = plt.subplots(2, 2, figsize=(14, 11), layout="constrained")
    # (a) direction-averaged curves
    ax = axs[0, 0]
    grid = np.linspace(0, 0.30, 301)
    for d, lab, c, J in nets:
        cs = [curve(d, a) for a in DIRS]
        ys = np.mean([np.interp(grid, ex, ss) for ex, s, ss in cs], axis=0)
        lo = np.min([np.interp(grid, ex, ss) for ex, s, ss in cs], axis=0)
        hi = np.max([np.interp(grid, ex, ss) for ex, s, ss in cs], axis=0)
        ax.fill_between(grid * 100, lo, hi, color=c, alpha=0.12, lw=0)
        ax.plot(grid * 100, ys, color=c, lw=2.6, label=lab)
        ey = np.mean([j["yield_strain"] for j in J]); sy = np.mean([j["yield_MPa"] for j in J])
        ax.plot(ey * 100, sy, "o", ms=10, color=c, mec="white", mew=2, zorder=6)
    ax.plot([], [], "o", ms=10, color=pv.INK2, mec="white", mew=2, label="mean yield (x, y, z)")
    ax.axhline(0, color=pv.MUTED, lw=1)
    ax.set_xlim(0, 30)
    ax.set_xlabel("Engineering strain (%)")
    ax.set_ylabel("Uniaxial stress (MPa)")
    ax.set_title("Stress-strain, mean of x, y, z (band = range)", loc="left")
    pv.legend_in(ax, loc="lower right", fontsize=pv.FS(7.2))
    xs = np.arange(len(nets)); w = 0.62
    ticks = [lab.replace(" ", "\n", 1) for _, lab, _, _ in nets]
    # (b) Young's modulus at the MD rate
    ax = axs[0, 1]
    for i, (d, lab, c, J) in enumerate(nets):
        E = [j["E_MPa"] / 1e3 for j in J]
        ax.bar(i, np.mean(E), w, color=c, alpha=0.85, zorder=3)
        ax.text(i, max(E) + 0.18, f"{np.mean(E):.2f}", ha="center", va="bottom", fontsize=pv.FS(8),
                fontweight="bold")
        dir_points(ax, i, E, c, w)
    ax.set_xticks(xs, ticks)
    ax.set_ylabel("Young's modulus E (GPa)")
    ax.set_ylim(0, 4.6)
    ax.set_title("Glassy E at the MD rate (300 K, $10^{9}$ s$^{-1}$)", loc="left")
    ax.text(0.98, 0.97, "bar = mean, dots = x, y, z\nE = mean of 0-3 % and 0-5 % fits", transform=ax.transAxes,
            ha="right", va="top", fontsize=pv.FS(7), bbox=pv.BOX)
    # (c) yield and peak stress
    ax = axs[1, 0]
    for i, (d, lab, c, J) in enumerate(nets):
        Y = [j["yield_MPa"] for j in J]; P = [j["peak_stress_MPa"] for j in J]
        ax.bar(i - w / 4, np.mean(Y), w / 2, color=c, alpha=0.85, zorder=3)
        ax.bar(i + w / 4, np.mean(P), w / 2, color="white", ec=c, lw=2.2, hatch="///", zorder=3)
        dir_points(ax, i - w / 4, Y, c, w / 2)
        dir_points(ax, i + w / 4, P, c, w / 2)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=pv.INK2, label="yield (tangent construction)"),
                       Patch(fc="white", ec=pv.INK2, lw=2, hatch="///", label="peak stress")],
              loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    ax.set_xticks(xs, ticks)
    ax.set_ylabel("Stress (MPa)")
    ax.set_ylim(0, 1.3 * max(max(j["peak_stress_MPa"] for j in J) for *_, J in nets))
    ax.set_title("Yield and peak stress (MD rate)", loc="left")
    # (d) slow-test basis: rubbery network modulus
    ax = axs[1, 1]
    for i, (d, lab, c, J) in enumerate(nets):
        r = netmod_range(d)
        if r is None:
            continue
        lo, hi, v = r
        ax.bar(i, hi - lo, w, bottom=lo, color=c, alpha=0.85, zorder=3)
        ax.text(i, 0.5 * (lo + hi), f"{lo:.0f}-{hi:.0f}", ha="center", va="center", fontsize=pv.FS(8), fontweight="bold",
                color="white", zorder=6)
        ax.text(i, lo - 0.8, f"$M_c$ {v['multi']['Mc_g_mol']:.0f}-{v['simple']['Mc_g_mol']:.0f}", ha="center",
                va="top", fontsize=pv.FS(6.2))
    if ML_E is not None:
        ax.axhline(ML_E, color=pv.INK, lw=1.8, ls=(0, (5, 3)), zorder=4,
                   label=f"reference, DVB-PC 60:40 ({ML_E:.0f} MPa)")
        pv.legend_in(ax, loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=pv.FS(7))
    ax.set_xticks(xs, ticks)
    ax.set_xlim(-0.6, len(nets) - 0.4)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Rubbery modulus E (MPa)")
    ax.set_title("Slow-test basis: network modulus (298 K)", loc="left")
    ax.text(0.02, 0.97, "bar = phantom (3ξkT/V) to affine (3νkT/V)\n$M_c$ in g/mol", transform=ax.transAxes,
            ha="left", va="top", fontsize=pv.FS(7), bbox=pv.BOX)
    pv.save(fig, os.path.join(OUT, "fig4_tension.png"))
    print("fig4 networks:", [lab for _, lab, _, _ in nets])


def fig6():
    sysm = [("MACE-RxN", "pbd_taic_gen53/pbdc6040bp", pv.BLUE), ("OPLS-AA", OPLS, pv.ORANGE)]
    J = {lab: mech(d) for lab, d, _ in sysm}
    fig, axs = plt.subplots(2, 3, figsize=(17, 10.5), layout="constrained")
    for k, a in enumerate(DIRS):
        ax = axs[0, k]
        for (lab, d, c) in sysm:
            ex, s, ss = curve(d, a)
            j = J[lab][k]
            ax.plot(ex * 100, s, color=c, lw=0.6, alpha=0.22)
            ax.plot(ex * 100, ss, color=c, lw=2.6, label=f"{lab}: E {j['E_MPa'] / 1e3:.2f} GPa")
            ax.plot(j["yield_strain"] * 100, j["yield_MPa"], "o" if not is_peak(j) else "D", ms=10, color=c,
                    mec="white", mew=2, zorder=6)
        ax.axhline(0, color=pv.MUTED, lw=1)
        ax.set_xlim(0, 30); ax.set_ylim(-120, 420)
        ax.set_xlabel("Engineering strain (%)")
        ax.set_ylabel("Uniaxial stress (MPa)")
        ax.set_title(f"Tension along {a}", loc="left")
        pv.legend_in(ax, loc="upper left", fontsize=pv.FS(7))
    axs[0, 2].plot([], [], "o", ms=9, color=pv.INK2, mec="white", label="yield (tangent)")
    axs[0, 2].plot([], [], "D", ms=9, color=pv.INK2, mec="white", label="yield = peak stress")
    pv.legend_in(axs[0, 2], loc="upper left", fontsize=pv.FS(7))
    cats = list(DIRS) + ["mean"]
    xs = np.arange(len(cats)); w = 0.38
    for ax, key, scale, ylab, title in [(axs[1, 0], "E_MPa", 1e3, "Young's modulus E (GPa)", "Modulus"),
                                        (axs[1, 1], "yield_MPa", 1, "Yield stress (MPa)", "Yield"),
                                        (axs[1, 2], "peak_stress_MPa", 1, "Peak stress (MPa)", "Peak stress")]:
        top = 0
        for m, (lab, d, c) in enumerate(sysm):
            v = [j[key] / scale for j in J[lab]]
            v = v + [float(np.mean(v))]
            top = max(top, max(v))
            ax.bar(xs + (m - 0.5) * w, v, w * 0.92, color=c, label=lab, zorder=3)
            star = [key == "yield_MPa" and is_peak(j) for j in J[lab]] + [False]
            for xx, vv, st in zip(xs + (m - 0.5) * w, v, star):
                ax.text(xx, vv, (f"{vv:.2f}" if scale > 1 else f"{vv:.0f}") + ("*" if st else ""), ha="center",
                        va="bottom", fontsize=pv.FS(6.4), fontweight="bold")
        if key == "yield_MPa":
            ax.text(0.02, 0.97, "* no tangent yield: peak stress", transform=ax.transAxes, ha="left", va="top",
                    fontsize=pv.FS(6.6), bbox=pv.BOX)
        ax.set_xticks(xs, cats)
        ax.set_ylim(0, top * 1.3)
        ax.set_ylabel(ylab)
        ax.set_title(title + " by direction", loc="left")
        pv.legend_in(ax, loc="upper right", ncol=1, fontsize=pv.FS(7))
    pv.save(fig, os.path.join(OUT, "fig6_opls_vs_mlip_tension.png"))
    print("fig6 done")


def figS_directions():
    """SI: tension along x, y and z for every cured box (5 MACE-RxN networks + the OPLS-AA model of PBD-TAIC 60:40)."""
    systems = [(d, lab) for d, lab, _ in NETS] + [(OPLS, "PBD-TAIC 60:40, OPLS-AA")]
    systems = [(d, lab, mech(d)) for d, lab in systems]
    systems = [s for s in systems if s[2] is not None]
    fig, axs = plt.subplots(2, 3, figsize=(17, 10.5), layout="constrained", sharex=True, sharey=True)
    for ax, (d, lab, J) in zip(axs.flat, systems):
        for a, c, j in zip(DIRS, pv.SERIES, J):
            ex, s, ss = curve(d, a)
            ax.plot(ex * 100, s, color=c, lw=0.5, alpha=0.2)
            ax.plot(ex * 100, ss, color=c, lw=2.4,
                    label=f"{a}: E {j['E_0_3pct_MPa'] / 1e3:.2f} / {j['E_0_5pct_MPa'] / 1e3:.2f} GPa")
            ax.plot(j["yield_strain"] * 100, j["yield_MPa"], "D" if is_peak(j) else "o", ms=9, color=c,
                    mec="white", mew=1.8, zorder=6)
            ax.plot(j["peak_strain"] * 100, j["peak_stress_MPa"], "^", ms=9, color=c, mec="white", mew=1.8, zorder=6)
        ax.axhline(0, color=pv.MUTED, lw=1)
        ax.set_xlim(0, 30); ax.set_ylim(-120, 450)
        ax.set_title(pv.model_label(lab), loc="left")
        pv.legend_in(ax, loc="lower right", fontsize=pv.FS(6.6))
    for ax in axs.flat[len(systems):]:
        ax.set_visible(False)
    for ax in axs[1, :]:
        ax.set_xlabel("Engineering strain (%)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Uniaxial stress (MPa)")
    k = axs.flat[0]
    k.plot([], [], "o", ms=8, color=pv.INK2, mec="white", label="yield (tangent)")
    k.plot([], [], "D", ms=8, color=pv.INK2, mec="white", label="yield = peak")
    k.plot([], [], "^", ms=8, color=pv.INK2, mec="white", label="peak stress")
    pv.legend_in(k, loc="lower right", fontsize=pv.FS(6.6))
    pv.save(fig, os.path.join(OUT, "figS_tension_directions.png"))
    print("figS_directions:", [s[1] for s in systems])


if __name__ == "__main__":
    pv.style()
    fig4()
    fig6()
    figS_directions()
