#!/usr/bin/env python3
"""
liquid_extend_analysis.py - density of the 1 ns MACE-RxN liquids (PI review B10, 2026-12-03). Local, on mirrored data.

For each liquid, joins liquid_series.txt (0-130 ps at 1 atm) and liquid_ext_series_seg*.txt (130-1000 ps, from
in.liquid_extend), converts volume to density (real masses, boxes/build_info.json) and reports
  - the paper value: mean over 30-130 ps (as analyse_liquids.py), standard error from 5 blocks
  - the mean over the last 500 ps (500-1000 ps), standard error from 5 blocks
  - the linear drift over 130-1000 ps (g cm-3 per ns) with its OLS standard error
  - the deviation from experiment of both means
Writes liquid_extend_results.json and figure liquid_extend_density.png/.pdf (density against time).
    ../../.venv/Scripts/python.exe liquid_extend_analysis.py </dev/null
"""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIQS = ("chlorobenzene", "benzene", "fluorobenzene")
TAG = "gen53r10-dense"
EXP = {"benzene": 0.8737, "fluorobenzene": 1.024, "chlorobenzene": 1.101}    # same values as analyse_liquids.py


def series(run):
    parts = [os.path.join(run, "liquid_series.txt")]
    segs = glob.glob(os.path.join(run, "liquid_ext_series_seg*.txt"))
    parts += sorted(segs, key=lambda p: int(re.search(r"seg(\d+)", p).group(1)))
    d = np.vstack([np.loadtxt(p, ndmin=2) for p in parts if os.path.exists(p)])
    d = d[np.argsort(d[:, 0], kind="stable")]
    _, keep = np.unique(d[:, 0], return_index=True)        # a resumed segment may repeat its first step
    return d[keep]


def block(x, n=5):
    b = [c.mean() for c in np.array_split(x, n)]
    return float(np.mean(x)), float(np.std(b, ddof=1) / np.sqrt(n))


def main():
    info = json.load(open(os.path.join(HERE, "boxes", "build_info.json")))
    out = {}
    for liq in LIQS:
        run = os.path.join(HERE, "runs", f"{liq}_{TAG}")
        if not os.path.exists(os.path.join(run, "liquid_series.txt")):
            continue
        d = series(run)
        t = d[:, 0] / 1000.0
        rho = info[liq]["mass_amu"] * 1.66054 / d[:, 1]
        r = {"t_end_ps": round(float(t[-1]), 1), "exp": EXP[liq]}
        m, se = block(rho[(t >= 30) & (t <= 130)])
        r["rho_30_130"] = [round(m, 4), round(se, 4)]
        if t[-1] >= 990:
            m, se = block(rho[t >= 500])
            r["rho_500_1000"] = [round(m, 4), round(se, 4)]
        sel = t >= 130
        if sel.sum() > 100:
            x, y = t[sel] / 1000.0, rho[sel]
            A = np.vstack([x, np.ones_like(x)]).T
            coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
            s2 = float(res[0]) / (len(x) - 2) if len(res) else 0.0
            se_slope = np.sqrt(s2 / np.sum((x - x.mean()) ** 2))
            r["drift_g_cm3_per_ns_130_end"] = [round(float(coef[0]), 4), round(float(se_slope), 4)]
        for k in ("rho_30_130", "rho_500_1000"):
            if k in r:
                r["err_pct_" + k[4:]] = round(100 * (r[k][0] - EXP[liq]) / EXP[liq], 1)
        r["_t"], r["_rho"] = t, rho
        out[liq] = r
        print(liq, {k: v for k, v in r.items() if not k.startswith("_")})
    if not out:
        print("no runs found"); return
    json.dump({k: {a: b for a, b in v.items() if not a.startswith("_")} for k, v in out.items()},
              open(os.path.join(HERE, "liquid_extend_results.json"), "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "font.weight": "bold", "axes.labelweight": "bold", "axes.linewidth": 1.5})
    fig, axs = plt.subplots(1, len(out), figsize=(5 * len(out), 4.2), squeeze=False)
    for ax, (liq, r) in zip(axs[0], out.items()):
        t, rho = r["_t"], r["_rho"]
        w = 50                                                    # 5 ps running mean
        sm = np.convolve(rho, np.ones(w) / w, mode="valid")
        ax.plot(t, rho, color="0.8", lw=0.6)
        ax.plot(t[w - 1:], sm, color="C0", lw=2, label="MACE-RxN (5 ps mean)")
        ax.axhline(r["exp"], color="k", ls="--", lw=1.5, label=f"experiment {r['exp']:.3f}")
        ax.axvspan(0, 30, color="0.93", zorder=0)
        ax.set_xlabel("time at 1 atm (ps)"); ax.set_ylabel("density (g cm$^{-3}$)")
        ax.set_title(liq, fontweight="bold")
        ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"liquid_extend_density.{ext}"), dpi=300)
    print("-> liquid_extend_results.json, liquid_extend_density.png/.pdf")


if __name__ == "__main__":
    main()
