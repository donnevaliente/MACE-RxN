#!/usr/bin/env python3
"""make_smc_strainT_figure.py - shape-memory cycle drawn as strain against temperature (the usual SMP plot).

One row per network:
(a) strain against temperature through the four stages, each stage in its own colour (1 stretch at T_prog,
    2 cool under load, 3 unload at T_fix, 4 stress-free reheating + hold at T_prog), with the PBD mobility onset
    and the main volume bend marked; programmed, fixed and end-of-hold strains labelled.
(b) recovered fraction of the fixed strain against temperature on reheating (thermal expansion removed; from
    analyze_smc_v2.py, smc_v2_metrics_recovery_T.csv).
Usage:
  python make_smc_strainT_figure.py --run DIR LABEL ONSET_K BEND_K [--run ...] --out ../manuscript_figures/fig4_smc_strainT
Reads DIR/smc_v2.dat (0.1 ps rows: step stage T eps ...), DIR/smc_v2_metrics.json, DIR/smc_v2_metrics_recovery_T.csv.
Strain and T are smoothed over 5 ps within each stage (shrinking window at the stage ends).
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import plots_v2 as pv

W = 51  # 5 ps running mean
STAGES = {1: "1  stretch at $T_{prog}$", 2: "2  cool under load", 3: "3  unload at $T_{fix}$",
          4: "4  reheat stress-free, hold at $T_{prog}$"}


def smooth_shrink(y, w):
    k = np.ones(int(w) | 1)
    return np.convolve(y, k, mode="same") / np.convolve(np.ones_like(y), k, mode="same")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=4, action="append", metavar=("DIR", "LABEL", "ONSET_K", "BEND_K"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pv.style()
    col = dict(zip((1, 2, 3, 4), pv.SERIES))
    n = len(a.run)
    fig, ax = plt.subplots(n, 2, figsize=(15.0, 5.6 * n), layout="constrained", squeeze=False,
                           gridspec_kw={"width_ratios": [1.25, 1.0]})
    for row, (d, label, onset, bend) in enumerate(a.run):
        onset, bend = float(onset), float(bend)
        x = np.loadtxt(os.path.join(d, "smc_v2.dat"), comments="#")
        m = json.load(open(os.path.join(d, "smc_v2_metrics.json"), encoding="utf-8"))
        rc = np.loadtxt(os.path.join(d, "smc_v2_metrics_recovery_T.csv"), delimiter=",", skiprows=1)
        st = x[:, 1].astype(int)

        # (a) strain against temperature
        A = ax[row, 0]
        A.axvspan(onset - 12.5, onset + 12.5, color=pv.AQUA, alpha=0.12, lw=0)
        A.axvline(onset, color=pv.AQUA, lw=1.5, ls=":")
        A.axvline(bend, color=pv.ORANGE, lw=1.5, ls=":")
        A.text(onset - 2, 1.0, f"PBD onset\n{onset:.0f} K", ha="right", va="bottom", bbox=pv.BOX,
               fontsize=pv.FS(7.5), color=pv.INK2)
        A.text(bend - 2, 1.0, f"main bend\n{bend:.0f} K", ha="right", va="bottom", bbox=pv.BOX,
               fontsize=pv.FS(7.5), color=pv.INK2)
        Tp, Tf = m["T_prog_K"], m["T_fix_K"]
        # Isothermal stages are drawn at their set temperature (the thermostat fluctuates by +-5 K); the stretch
        # and the final hold both happen at T_prog and are drawn DX K to either side of it so both stay visible.
        DX = 4.0
        T4 = smooth_shrink(x[st == 4, 2], W)
        i_hold = int(np.argmax(T4 >= Tp - 2.0)) if (T4 >= Tp - 2.0).any() else len(T4)
        prev = None
        segs = []
        for s in (1, 2, 3, 4):
            k = st == s
            if k.sum() < 3:
                continue
            T = smooth_shrink(x[k, 2], W)
            e = smooth_shrink(100 * x[k, 3], W)
            if s == 1:
                T = np.full_like(T, Tp - DX)
            elif s == 3:
                T = np.full_like(T, Tf)
            if s == 4:
                segs.append((s, T[:i_hold], e[:i_hold], "-"))
                segs.append((s, np.full(len(T) - i_hold, Tp + DX), e[i_hold:], "-"))
            else:
                segs.append((s, T, e, "-"))
        for s, T, e, ls in segs:
            if prev is not None:
                T, e = np.r_[prev[0], T], np.r_[prev[1], e]
            A.plot(T, e, color=col[s], lw=2.4, ls=ls, zorder=3)
            prev = (T[-1:], e[-1:])
            i = len(T) // 2
            j = min(i + max(len(T) // 30, 3), len(T) - 1)
            if abs(T[j] - T[i]) + abs(e[j] - e[i]) > 0.3:
                A.annotate("", xy=(T[j], e[j]), xytext=(T[i], e[i]), zorder=4,
                           arrowprops=dict(arrowstyle="-|>", color=col[s], lw=2.0, mutation_scale=18))
        for val, txt, Tx, ha, va in ((100 * m["eps_m"], "programmed", Tp - DX, "right", "top"),
                                     (100 * m["eps_u"], "fixed", Tf, "left", "center"),
                                     (100 * m["eps_p_end"], "end of hold", Tp + DX, "right", "center")):
            A.plot([Tx], [val], "o", ms=7, mfc="white", mec=pv.INK, mew=1.5, zorder=5)
            dx = -8 if ha == "right" else 6
            dy = -1.2 if va == "top" else 0
            A.text(Tx + dx, val + dy, f"{txt} {val:.1f} %", ha=ha, va=va, fontsize=pv.FS(7.5), color=pv.INK,
                   bbox=pv.BOX, zorder=6)
        A.set_xlim(Tf - 15, Tp + 20)
        A.set_ylim(-1, 34)
        A.set_xlabel("temperature (K)"); A.set_ylabel("strain (%)")
        A.set_title(f"{label}: strain–temperature cycle", loc="left")
        if row == 0:
            h = [Line2D([], [], color=col[s], lw=3, label=STAGES[s]) for s in (1, 2, 3, 4)]
            A.legend(handles=h, loc="center left", fontsize=pv.FS(7.5), frameon=True, framealpha=0.9)

        # (b) recovered fraction against temperature on reheating
        B = ax[row, 1]
        B.axvspan(onset - 12.5, onset + 12.5, color=pv.AQUA, alpha=0.15, lw=0)
        B.axvline(onset, color=pv.AQUA, lw=1.6, ls=":", label=f"PBD mobility onset {onset:.0f} K")
        B.axvline(bend, color=pv.ORANGE, lw=1.6, ls=":", label=f"main volume bend {bend:.0f} K")
        B.axhline(0, color=pv.INK2, lw=1.0)
        B.plot(rc[:, 0], 100 * rc[:, 1], "o-", color=pv.BLUE, ms=6, lw=2.0, label="recovered on the reheating ramp")
        rr = m.get("Rr_pct")
        B.text(0.03, 0.96, f"fixity {m['Rf_thermal_corrected_pct']:.0f} % (thermal-contraction corrected)\n"
               f"after 300 ps at {Tp:.0f} K: {rr:.0f} % of the\nprogrammed strain recovered"
               + (", levelled off" if m.get("recovery_converged") else ", still rising"),
               transform=B.transAxes, va="top", fontsize=pv.FS(7.5), bbox=pv.BOX)
        B.set_xlabel("temperature on reheating (K)"); B.set_ylabel("recovered fraction of fixed strain (%)")
        B.set_ylim(-5, 40)
        B.set_title("recovery against temperature", loc="left")
        pv.legend_in(B, loc="upper left", bbox_to_anchor=(0.0, 0.80))
    pv.save(fig, a.out + ".png")


if __name__ == "__main__":
    main()
