#!/usr/bin/env python3
"""make_smc_si_figure.py - SI figure of a shape-memory cycle against the two PBD-TAIC transitions.

(a) strain against time through the four stages (stretch at T_prog, cool under load, unload at T_fix, stress-free
    reheating + hold), with the moments the reheating passes the PBD mobility onset and the main volume bend;
(b) recovered fraction of the fixed strain against temperature on reheating (thermal expansion removed; from
    analyze_smc_v2.py, smc_v2_metrics_recovery_T.csv), with both transitions marked.
Usage (one row per network):
  python make_smc_si_figure.py --run DIR LABEL ONSET_K BEND_K [--run ...] --out ../manuscript_figures/figS_smc_pbdtaic
Reads DIR/smc_v2.dat (0.1 ps per row), DIR/smc_v2_metrics.json and DIR/smc_v2_metrics_recovery_T.csv.
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import plots_v2 as pv

DT_PS = 0.1
STAGE_NAME = {1: "stretch", 2: "cool under load", 3: "unload", 4: "reheat, free"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=4, action="append", metavar=("DIR", "LABEL", "ONSET_K", "BEND_K"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs=2, default=["PBD onset", "main bend"], metavar=("ONSET_NAME", "BEND_NAME"),
                    help="labels of the two marked temperatures; ONSET_K = nan skips the first (e.g. DVB-PC: MD Tg only)")
    a = ap.parse_args()
    n_on, n_bd = a.names
    pv.style()
    n = len(a.run)
    fig, ax = plt.subplots(n, 2, figsize=(15.0, 5.4 * n), layout="constrained", squeeze=False,
                           gridspec_kw={"width_ratios": [1.35, 1.0]})
    for row, (d, label, onset, bend) in enumerate(a.run):
        onset, bend = float(onset), float(bend)
        x = np.loadtxt(os.path.join(d, "smc_v2.dat"), comments="#")
        m = json.load(open(os.path.join(d, "smc_v2_metrics.json")))
        rc = np.loadtxt(os.path.join(d, "smc_v2_metrics_recovery_T.csv"), delimiter=",", skiprows=1)
        t = np.arange(len(x)) * DT_PS
        st, T, eps = x[:, 1].astype(int), x[:, 2], 100 * x[:, 3]

        # (a) strain against time (one marked T: label above the curve, taller axis)
        ytop, ylab = (37.0, 25.0) if not np.isnan(onset) else (40.0, 30.3)
        A = ax[row, 0]
        for s in (2, 4):
            w = t[st == s]
            A.axvspan(w.min(), w.max(), color=pv.GRID, lw=0, zorder=0)
        for s in (1, 2, 3, 4):
            w = t[st == s]
            A.text((w.min() + w.max()) / 2, ytop - 1.7, str(s), ha="center", va="center", fontsize=pv.FS(10), color=pv.INK2)
        A.plot(t, eps, color=pv.RAW, lw=0.7)
        A.plot(t, pv.smooth(eps, 51), color=pv.BLUE, lw=2.2, label="strain (5 ps running mean)")
        A.axhline(100 * m["eps_m"], color=pv.INK2, lw=1.2, ls="--", label=f"programmed {100 * m['eps_m']:.1f} %")
        A.axhline(100 * m["eps_u"], color=pv.ORANGE, lw=1.6, ls="--", label=f"fixed {100 * m['eps_u']:.1f} %")
        A.axhline(100 * m["eps_p_end"], color=pv.AQUA, lw=1.6, ls="--",
                  label=f"end of hold {100 * m['eps_p_end']:.1f} %")
        # moments the stress-free reheating passes the two transitions
        rh = (st == 4) & (np.arange(len(x)) < np.argmax(np.where(st == 4, T, 0)))
        for Tm, col, txt in ((onset, pv.AQUA, f"{n_on} {onset:.0f} K"), (bend, pv.ORANGE, f"{n_bd} {bend:.0f} K")):
            if np.isnan(Tm):
                continue
            k = np.where(rh & (pv.smooth(T, 51) >= Tm))[0]
            if len(k):
                A.axvline(t[k[0]], color=col, lw=1.4, ls=":")
                A.text(t[k[0]], ylab, txt, rotation=90, ha="right", va="bottom", fontsize=pv.FS(7.5), color=pv.INK2)
        A.set_xlabel("time (ps)"); A.set_ylabel("strain (%)")
        A.set_ylim(0, ytop)
        A.set_title(f"{label}: " + r"T$_{prog}$" + f" {m['T_prog_K']:.0f} K, " + r"T$_{fix}$" + f" {m['T_fix_K']:.0f} K", loc="left")
        pv.legend_in(A, loc="lower right", ncol=2, fontsize=pv.FS(8))

        # (b) recovered fraction against temperature on reheating
        B = ax[row, 1]
        if not np.isnan(onset):
            B.axvspan(onset - 12.5, onset + 12.5, color=pv.AQUA, alpha=0.15, lw=0)
            B.axvline(onset, color=pv.AQUA, lw=1.6, ls=":",
                      label=("PBD mobility onset" if n_on == "PBD onset" else n_on) + f" {onset:.0f} K")
        B.axvline(bend, color=pv.ORANGE, lw=1.6, ls=":",
                  label=("main volume bend" if n_bd == "main bend" else n_bd) + f" {bend:.0f} K")
        B.axhline(0, color=pv.INK2, lw=1.0)
        B.plot(rc[:, 0], 100 * rc[:, 1], "o-", color=pv.BLUE, ms=6, lw=2.0, label="recovered, reheating ramp")
        rr = m.get("Rr_pct")
        B.text(0.03, 0.96, f"fixity {m['Rf_thermal_corrected_pct']:.0f} % (thermal-contraction corrected)\n"
               f"after 300 ps at {m['T_prog_K']:.0f} K: {rr:.0f} % of the\n"
               "programmed strain recovered"
               + (", levelled off" if m.get("recovery_converged") else ", still rising"),
               transform=B.transAxes, va="top", fontsize=pv.FS(7.5), bbox=pv.BOX)
        B.set_xlabel("temperature on reheating (K)"); B.set_ylabel("recovered fraction of fixed strain (%)")
        B.set_ylim(-5, 40)
        B.set_title("recovery against temperature", loc="left")
        pv.legend_in(B, loc="center left")
    pv.save(fig, a.out + ".png")


if __name__ == "__main__":
    main()
