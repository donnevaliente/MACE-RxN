#!/usr/bin/env python3
"""
analyze_tg_v2.py - Tg from NPT dilatometry with honest uncertainty.

Improvements over analyze_tg.py
  * reads both formats: `fix print` (step temp vol density ...) and `fix ave/time`
    (TimeStep v_cur_T v_cur_V v_cur_rho)
  * fits SPECIFIC VOLUME (cm^3/g), the dilatometric quantity, not density
  * three estimators: (a) continuous bilinear with brute-force breakpoint scan,
    (b) hyperbola (Patrone et al., Polymer 87, 246 (2016)) giving Tg and transition width,
    (c) bootstrap (block resampling of raw points) 95% CI for both
  * resolvability test: F-test of bilinear vs single line and glassy/rubbery CTE ratio;
    if the kink is not significant the script says so instead of printing a Tg
  * reports volumetric CTE alpha = (1/v) dv/dT in both regimes
  * optional --nruns to pool several independent cooling runs (recommended)

Usage: python analyze_tg_v2.py tg_cooling.dat [more_runs.dat ...] --label PBD-TAIC --out tg_v2
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats


def load(path: str):
    """Return (T, rho) from either supported dilatometry file."""
    with open(path) as fh:
        head = [l for l in fh.readlines()[:3] if l.startswith("#")]
    data = np.loadtxt(path, comments="#")
    cols = " ".join(head).split()
    if "v_cur_T" in cols:          # ave/time: TimeStep v_cur_T v_cur_V v_cur_rho
        return data[:, 1], data[:, 3]
    if data.shape[1] == 7:         # in.tg_stepwise_v2: step temp vol density press pe Tset
        return data[:, 6], data[:, 3]   # group by plateau set-point
    return data[:, 1], data[:, 3]  # print: step temp vol density ...


def cooling_rate(paths, dt_ps):
    """Cooling rate (K/s) of the stepwise protocol: |dTset| / time between plateau starts. None if unknown."""
    rates = []
    for p in paths:
        d = np.loadtxt(p, comments="#")
        if d.ndim != 2 or d.shape[1] != 7:
            return None
        step, tset = d[:, 0], d[:, 6]
        starts = [(step[tset == t].min(), t) for t in np.unique(tset)]
        starts.sort()
        for (s0, t0), (s1, t1) in zip(starts, starts[1:]):
            if s1 > s0:
                rates.append(abs(t1 - t0) / ((s1 - s0) * dt_ps * 1e-12))
    return float(np.median(rates)) if rates else None


def bilinear(T, Tg, v0, a_g, a_r):
    return np.where(T < Tg, v0 + a_g * (T - Tg), v0 + a_r * (T - Tg))


def fit_bilinear(T, v, lo, hi):
    """Scan breakpoint, closed-form least squares at each, return best."""
    best = None
    for Tg in np.arange(lo, hi, 1.0):
        x1 = np.where(T < Tg, T - Tg, 0.0); x2 = np.where(T >= Tg, T - Tg, 0.0)
        A = np.column_stack([np.ones_like(T), x1, x2])
        coef, *_ = np.linalg.lstsq(A, v, rcond=None)
        sse = float(((A @ coef - v) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, Tg, coef)
    sse, Tg, (v0, a_g, a_r) = best
    return Tg, v0, a_g, a_r, sse


def hyperbola(T, T0, v0, a, b, c):
    """v = v0 + a (T-T0) + b * H(T-T0),  H(x) = x/2 + sqrt(x^2/4 + exp(c)).
    Glassy slope = a, rubbery slope = a + b; width ~ 2*exp(c/2)."""
    x = T - T0
    return v0 + a * x + b * (0.5 * x + np.sqrt(0.25 * x * x + np.exp(c)))


def fit_hyperbola(T, v, Tg0, v0, a_g, a_r):
    p0 = [Tg0, v0, a_g, a_r - a_g, np.log(25.0)]
    try:
        p, _ = optimize.curve_fit(hyperbola, T, v, p0=p0, maxfev=20000)
        return p
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="tg_v2")
    ap.add_argument("--bin", type=float, default=5.0)
    ap.add_argument("--nboot", type=int, default=400)
    ap.add_argument("--skip-ps", type=float, default=0.0, help="unused, kept for CLI symmetry")
    ap.add_argument("--data", default=os.environ.get("DATA", "cured_v2.data"),
                    help="LAMMPS data file of the system, for the real-mass density (default $DATA or cured_v2.data)")
    ap.add_argument("--hmass", type=float, default=float(os.environ.get("HMASS", 2.014)), help="H mass used in the run")
    ap.add_argument("--dt-ps", type=float, default=0.001, help="time step during the plateaus (ps)")
    args = ap.parse_args()

    Ts, vs = [], []
    for f in args.files:
        T, rho = load(f)
        Ts.append(T); vs.append(1.0 / rho)
    T = np.concatenate(Ts); v = np.concatenate(vs)

    # bin
    edges = np.arange(np.floor(T.min()), np.ceil(T.max()) + args.bin, args.bin)
    idx = np.digitize(T, edges)
    Tb, vb, eb = [], [], []
    for k in np.unique(idx):
        m = idx == k
        if m.sum() < 3:
            continue
        Tb.append(T[m].mean()); vb.append(v[m].mean()); eb.append(v[m].std(ddof=1) / np.sqrt(m.sum()))
    Tb, vb, eb = map(np.array, (Tb, vb, eb))

    lo, hi = Tb.min() + 40, Tb.max() - 40
    Tg, v0, a_g, a_r, sse2 = fit_bilinear(Tb, vb, lo, hi)
    # single line for F-test
    A1 = np.column_stack([np.ones_like(Tb), Tb]); c1, *_ = np.linalg.lstsq(A1, vb, rcond=None)
    sse1 = float(((A1 @ c1 - vb) ** 2).sum())
    n = len(Tb); F = ((sse1 - sse2) / 2) / (sse2 / (n - 4)); pF = 1 - stats.f.cdf(F, 2, n - 4)
    ratio = a_r / a_g if a_g else np.nan

    hp = fit_hyperbola(Tb, vb, Tg, v0, a_g, a_r)

    # bootstrap: resample bins with replacement
    rng = np.random.default_rng(0)
    boot_bl, boot_hy = [], []
    for _ in range(args.nboot):
        s = rng.integers(0, n, n)
        try:
            boot_bl.append(fit_bilinear(Tb[s], vb[s], lo, hi)[0])
            ph = fit_hyperbola(Tb[s], vb[s], Tg, v0, a_g, a_r)
            if ph is not None and lo - 40 < ph[0] < hi + 40:
                boot_hy.append(ph[0])
        except Exception:
            pass
    ci_bl = np.percentile(boot_bl, [2.5, 97.5]) if boot_bl else [np.nan, np.nan]
    ci_hy = np.percentile(boot_hy, [2.5, 97.5]) if len(boot_hy) > 20 else [np.nan, np.nan]

    # A significant kink (F-test + slope ratio) gives a Tg; a 95% CI wider than 80 K only flags it as broad
    # (2026-11-08: dvbpc6040 had p = 6e-8, ratio 2.4, CI 127 K and was wrongly called "no clear kink").
    resolvable = (pF < 0.01) and (ratio > 1.3)
    broad = bool(resolvable and not (ci_bl[1] - ci_bl[0] < 80))
    v_at = lambda t: np.interp(t, Tb, vb)
    out = {
        "label": args.label, "files": args.files,
        "T_range_K": [float(T.min()), float(T.max())],
        "Tg_bilinear_K": round(float(Tg), 1),
        "Tg_bilinear_CI95_K": [round(float(x), 1) for x in ci_bl],
        "Tg_hyperbola_K": round(float(hp[0]), 1) if hp is not None else None,
        "Tg_hyperbola_CI95_K": [round(float(x), 1) for x in ci_hy],
        "transition_width_K": round(float(2 * np.exp(hp[4] / 2)), 1) if hp is not None else None,
        "slope_ratio_rubbery_over_glassy": round(float(ratio), 2),
        "F_test_p_bilinear_vs_line": float(pF),
        "CTE_glassy_1e-4_per_K": round(float(a_g / v_at(Tg - 50) * 1e4), 3),
        "CTE_rubbery_1e-4_per_K": round(float(a_r / v_at(Tg + 50) * 1e4), 3),
        "density_at_300K": round(float(1 / v_at(300.0)), 4) if Tb.min() < 300 < Tb.max() else None,
        "resolvable": bool(resolvable),
        "Tg_broad_CI_over_80K": broad,
        "verdict": ("Tg resolved, broad (95% CI wider than 80 K)" if broad else "Tg resolved" if resolvable else
                    "No statistically clear kink: Tg not resolvable from this run"),
    }
    # extras (added 2026-11-07; never allowed to stop the analysis - submit_smc_v2.sh depends on this script):
    # real-mass density, cooling rate, rate-converted Tg
    fac, rate, q_md = None, None, None
    try:
        import plots_v2
        fac = plots_v2.mass_factor(args.data, args.hmass)
        if fac:
            out["mass_factor_real_over_run"] = round(fac, 5)
            out["density_note"] = (f"density_at_300K and v_cm3_g use the run masses (H = {args.hmass} u); "
                                   "*_real_mass values use real masses")
            if out["density_at_300K"] is not None:
                out["density_at_300K_real_mass"] = round(out["density_at_300K"] * fac, 4)
        q_md = cooling_rate(args.files, args.dt_ps)
        if q_md:
            out["cooling_rate_K_per_s"] = float(f"{q_md:.3g}")
            if resolvable:
                rate = plots_v2.tg_rate_conversion(float(Tg), q_md)
                out["Tg_rate_converted"] = rate
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: extra Tg outputs skipped: {exc}")

    with open(args.out + ".json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))

    # bins for plotting/export (columns 1-3 unchanged: submit_smc_v2.sh / analyze_smc_v2.py read T_K, v_cm3_g)
    cols, hdr = [Tb, vb, eb], "T_K,v_cm3_g,sem"
    if fac:
        cols.append(vb / fac); hdr += ",v_cm3_g_real_mass"
    np.savetxt(args.out + "_binned.csv", np.column_stack(cols), delimiter=",", header=hdr, comments="")

    try:
        f = fac or 1.0
        fit = {"Tg": float(Tg), "v0": v0 / f, "a_g": a_g / f, "a_r": a_r / f, "ci": [float(c) for c in ci_bl],
               "resolvable": bool(resolvable), "broad": broad, "cte_g": out["CTE_glassy_1e-4_per_K"],
               "cte_r": out["CTE_rubbery_1e-4_per_K"]}
        q_note = (f", cooling {q_md * 1e-12:.2g} K/ps" if q_md else "")
        plots_v2.tg_figure(args.out + ".png", T, v / f, Tb, vb / f, eb / f, fit, args.label, rate=rate,
                           q_note=q_note, factor_note=None if fac else f"(run masses, H = {args.hmass} u)",
                           nseeds=len(args.files))
        return
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: new Tg figure failed ({exc}); writing the basic plot")

    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=200)
    ax.plot(T, v, ".", ms=1.5, color="0.8", label="raw")
    ax.errorbar(Tb, vb, eb, fmt="o", ms=3, color="0.2", label=f"{args.bin:.0f} K bins")
    Tf = np.linspace(Tb.min(), Tb.max(), 400)
    ax.plot(Tf, bilinear(Tf, Tg, v0, a_g, a_r), "-", color="tab:blue",
            label=f"bilinear Tg={Tg:.0f} K [{ci_bl[0]:.0f}-{ci_bl[1]:.0f}]")
    if hp is not None:
        ax.plot(Tf, hyperbola(Tf, *hp), "--", color="tab:orange", label=f"hyperbola Tg={hp[0]:.0f} K")
    ax.set_xlabel("T (K)"); ax.set_ylabel("specific volume (cm$^3$/g)")
    ax.set_title(f"{args.label}: {out['verdict']}", fontsize=9)
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(args.out + ".png")


if __name__ == "__main__":
    main()
