#!/usr/bin/env python3
"""
tg_twobreak_v2.py - test for two transitions in a stepwise-cooling dilatometry run (PBD-TAIC:
the lab Tg is sub-ambient, so the ~200 K bend in the glassy branch must be checked against the upper kink).

Reads tg_stepwise_seed*.dat (fix print: step T vol rho P PE Tset) in a run folder, takes plateau means per seed,
and fits v(T) with one break and with two breaks (continuous piecewise-linear, grid search over plateau
temperatures). Break uncertainty: bootstrap that resamples the seeds independently at every plateau.
Writes <out>.png/.pdf (+ panels/) and <out>.json.

  python tg_twobreak_v2.py <run_dir> --label "PBD-TAIC 70:30 (MACE-RxN)" [--data cured_v2.data] [--out tg_twobreak_v2]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plots_v2 as P  # noqa: E402

MIN_GAP = 75.0      # K between the two breaks
EDGE = 2            # plateaus kept outside each break (no break on the first/last two plateaus)


def plateau_means(run_dir):
    seeds = sorted(glob.glob(os.path.join(run_dir, "tg_stepwise_seed*.dat")))
    per = []
    for f in seeds:
        a = np.loadtxt(f, comments="#")
        Ts = np.unique(a[:, 6])
        per.append({t: (1.0 / a[a[:, 6] == t, 3]).mean() for t in Ts})
    T = np.array(sorted(set.intersection(*[set(p) for p in per])))
    V = np.array([[p[t] for t in T] for p in per])          # seeds x plateaus, run-mass cm3/g
    return T, V, [os.path.basename(s) for s in seeds]


def design(T, breaks):
    return np.c_[tuple([np.ones_like(T), T] + [np.clip(T - b, 0, None) for b in breaks])]


def fit(T, v, breaks):
    A = design(T, breaks)
    c, *_ = np.linalg.lstsq(A, v, rcond=None)
    return ((A @ c - v) ** 2).sum(), c


def best_one(T, v):
    cand = T[EDGE:-EDGE]
    return min((fit(T, v, [b])[0], b) for b in cand)


def best_two(T, v):
    cand = T[EDGE:-EDGE]
    return min((fit(T, v, [b1, b2])[0], b1, b2) for b1 in cand for b2 in cand if b2 - b1 >= MIN_GAP)


def local_alpha(T, v):
    al = np.full(len(T), np.nan)
    for i in range(1, len(T) - 1):
        al[i] = np.polyfit(T[i - 1:i + 2], v[i - 1:i + 2], 1)[0] / v[i] * 1e4
    return al


def compute(run_dir, data="cured_v2.data", nboot=400, label=""):
    """Fits + seed bootstrap. Returns (res for the json, d = arrays the figure needs)."""
    T, V, files = plateau_means(run_dir)
    fac = P.mass_factor(os.path.join(run_dir, data)) or 1.0
    V = V / fac                                              # real-mass specific volume
    v, se = V.mean(0), V.std(0, ddof=1) / np.sqrt(V.shape[0])
    n = len(T)

    r0 = fit(T, v, [])[0]
    r1, b1 = best_one(T, v)
    r2, lo, hi = best_two(T, v)
    _, c2 = fit(T, v, [lo, hi])
    alpha_seg = np.cumsum(c2[1:]) / v[0] * 1e4
    F10 = (r0 - r1) / (r1 / (n - 3)); F21 = (r1 - r2) / (r2 / (n - 5))
    prof_T = T[EDGE:-EDGE]
    prof = []
    for t in prof_T:
        ok = [fit(T, v, [t, u])[0] for u in prof_T if u - t >= MIN_GAP]
        prof.append(min(ok) / r2 if ok else np.nan)
    prof = np.array(prof)

    rng = np.random.default_rng(7)
    boot = []
    for _ in range(nboot):
        idx = rng.integers(0, V.shape[0], size=(V.shape[0], n))
        vb = np.take_along_axis(V, idx, axis=0).mean(0)
        _, l_, h_ = best_two(T, vb)
        boot.append((l_, h_))
    boot = np.array(boot)
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    seed_breaks = [best_two(T, V[i])[1:] for i in range(V.shape[0])]

    res = {"label": label, "files": files, "mass_factor_real_over_run": fac, "T_K": T.tolist(),
           "one_break_K": float(b1), "two_breaks_K": [float(lo), float(hi)],
           "lower_break_CI95_K": ci(boot[:, 0]), "upper_break_CI95_K": ci(boot[:, 1]),
           "lower_break_bootstrap_hist": {str(int(t)): int((boot[:, 0] == t).sum()) for t in np.unique(boot[:, 0])},
           "alpha_segments_1e-4_per_K": [round(x, 3) for x in alpha_seg],
           "F_one_vs_none": round(F10, 1), "F_two_vs_one": round(F21, 1),
           "per_seed_two_breaks_K": [[float(x), float(y)] for x, y in seed_breaks],
           "note": "F values assume independent plateau means (optimistic); breaks restricted to plateau temperatures"}
    d = dict(T=T, V=V, v=v, se=se, b1=b1, lo=lo, hi=hi, c2=c2, alpha_seg=alpha_seg, prof_T=prof_T, prof=prof,
             r1=r1, r2=r2, nboot=nboot)
    return res, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("--label", default="")
    ap.add_argument("--data", default="cured_v2.data", help="data file for the real/run mass factor")
    ap.add_argument("--out", default="tg_twobreak_v2"); ap.add_argument("--nboot", type=int, default=400)
    a = ap.parse_args()
    res, d = compute(a.run_dir, a.data, a.nboot, a.label)
    out = os.path.join(a.run_dir, a.out)
    with open(out + ".json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))

    P.style()
    fig, axs = plt_axes()
    draw(axs, res, d)
    fig.suptitle(P.model_label(a.label), x=0.01, y=1.10, ha="left", fontsize=P.FS(11))
    fig.text(0.01, -0.06, "(a) shaded: bootstrap 95 % range of each break (seeds resampled per plateau).   "
             "(b) 3-plateau windows; bars = slopes of the two-break fit.   "
             "(c) line: misfit with the upper break re-optimised; bars: how often the bootstrap picks each lower break.",
             fontsize=P.FS(7.5), color=P.INK2, ha="left", va="top")
    P.save(fig, out + ".png")


def draw(axs, res, d, title_pad=58, prefix=""):
    """Dilatometry with one/two breaks, local alpha_V, lower-break misfit profile -> the three axes in axs."""
    T, V, v, se = d["T"], d["V"], d["v"], d["se"]
    b1, lo, hi, c2, alpha_seg = d["b1"], d["lo"], d["hi"], d["c2"], d["alpha_seg"]
    prof_T, prof, r1, r2 = d["prof_T"], d["prof"], d["r1"], d["r2"]
    ax = axs[0]
    for i in range(V.shape[0]):
        ax.plot(T, V[i], "o", ms=4, color=P.RAW, zorder=1, label="seeds" if i == 0 else None)
    ax.errorbar(T, v, yerr=se, fmt="o", mfc="white", mec=P.INK, ecolor=P.INK, mew=1.8, ms=7, zorder=4,
                label="mean of 3 seeds ± s.e.")
    Tf = np.linspace(T[0], T[-1], 400)
    _, c1 = fit(T, v, [b1])
    ax.plot(Tf, design(Tf, [b1]) @ c1, "--", color=P.MUTED, lw=2.0, zorder=2, label=f"one break ({b1:.0f} K)")
    yf = design(Tf, [lo, hi]) @ c2
    for (t0, t1), col in zip([(T[0], lo), (lo, hi), (hi, T[-1])], [P.BLUE, P.AQUA, P.ORANGE]):
        m = (Tf >= t0) & (Tf <= t1)
        ax.plot(Tf[m], yf[m], color=col, lw=2.8, zorder=3)
    ax.plot([], [], color=P.AQUA, lw=2.8, label=f"two breaks ({lo:.0f} / {hi:.0f} K)")
    for t, (c_lo, c_hi), col in [(lo, res["lower_break_CI95_K"], P.BLUE), (hi, res["upper_break_CI95_K"], P.ORANGE)]:
        ax.axvspan(c_lo, c_hi, color=col, alpha=0.10, lw=0, zorder=0)
        ax.axvline(t, color=col, ls=":", lw=1.6, zorder=0)
    ax.set_xlabel("temperature (K)"); ax.set_ylabel("specific volume (cm$^3$/g)")
    ax.set_title(f"{prefix}Dilatometry, one vs two breaks", loc="left", pad=title_pad)
    P.legend_in(ax, loc="upper left")
    top = ax.secondary_xaxis("top", functions=(lambda k: k - 273.15, lambda c: c + 273.15))
    top.set_xlabel("temperature (°C)")

    ax = axs[1]
    for i in range(V.shape[0]):
        ax.plot(T, local_alpha(T, V[i]), "-o", ms=4, lw=1.2, color=P.RAW, zorder=1,
                label="each seed" if i == 0 else None)
    ax.plot(T, local_alpha(T, v), "-o", color=P.INK, mfc="white", mew=1.8, ms=7, zorder=3, label="seed mean")
    for (t0, t1), col, s in zip([(T[0], lo), (lo, hi), (hi, T[-1])], [P.BLUE, P.AQUA, P.ORANGE], alpha_seg):
        ax.hlines(s, t0, t1, color=col, lw=3.0, zorder=2)
        ax.text((t0 + t1) / 2, s + 0.25, f"{s:.2f}", color=col, ha="center", va="bottom", fontsize=P.FS(8),
                bbox=P.BOX, zorder=5)
    for t, col in [(lo, P.BLUE), (hi, P.ORANGE)]:
        ax.axvline(t, color=col, ls=":", lw=1.6, zorder=0)
    ax.set_xlabel("temperature (K)"); ax.set_ylabel(r"local $\alpha_V$ (10$^{-4}$ K$^{-1}$)")
    ax.set_title(f"{prefix}Thermal expansion coefficient", loc="left", pad=title_pad)
    P.legend_in(ax, loc="upper left")

    ax = axs[2]
    ax.plot(prof_T, prof, "-o", color=P.BLUE, mfc="white", mew=1.8, ms=7)
    ax.axhline(1.0, color=P.MUTED, lw=1.2)
    ax.axhline(r1 / r2, color=P.MUTED, ls="--", lw=1.4)
    ax.text(prof_T[-1], r1 / r2, "  one break only", color=P.INK2, va="bottom", ha="right", fontsize=P.FS(8))
    ax2 = ax.twinx()
    hist = res["lower_break_bootstrap_hist"]
    ax2.bar([float(k) for k in hist], [100.0 * c / d["nboot"] for c in hist.values()], width=14, color=P.AQUA,
            alpha=0.45, zorder=0)
    ax2.set_ylabel("bootstrap picks (%)", color=P.AQUA); ax2.grid(False); ax2.spines["right"].set_visible(True)
    ax2.tick_params(axis="y", colors=P.AQUA)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_xlabel("lower break temperature (K)"); ax.set_ylabel("misfit / best two-break misfit")
    ax.set_title(f"{prefix}Where is the lower break?", loc="left", pad=title_pad)
    ax.set_xlim(T[0], T[-1])
    ax.set_ylim(0.9, max(2.6, r1 / r2 + 0.6))


def plt_axes():
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(19.5, 6.2), gridspec_kw={"wspace": 0.38})
    return fig, axs


if __name__ == "__main__":
    main()
