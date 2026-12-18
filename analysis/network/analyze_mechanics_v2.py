#!/usr/bin/env python3
"""
analyze_mechanics_v2.py - uniaxial tension analysis with noise-aware fits.

Improvements over analyze_mechanics.py
  * uses the deviatoric axial stress  s = sxx - (syy+szz)/2  so a residual hydrostatic
    pressure (often +-100 MPa in a 3k-atom MLIP box) does not shift the curve
  * Young's modulus: least-squares slope + block-bootstrap CI on the raw points of TWO windows, 0-3 % and 0-5 %
   ; E_MPa = their mean, E_range_MPa = the two values (MD stress noise ~50 MPa, and the curve
    already bends between 3 and 5 %, so a single window is not robust)
  * Poisson ratio from true strains  nu = -d ln(Ly Lz)^(1/2) / d ln Lx  (0..5% and full range)
  * volumetric strain dV/V0 vs strain: >0 growth with nu<0.5 = dilatation / cavitation
  * yield = tangent construction: elastic line (mean modulus fit) x flow line (raw stress, 10-20 % strain), with a
    block-bootstrap CI; fallback = peak stress when the curve stiffens instead of yielding
    (2026-11-08; the old "peak within 0-15 %" picked the window edge while the curve was still rising).
    Peak stress = maximum of the running mean over the whole test.
  * toughness (area to max strain) and strain-hardening slope after yield
Accepts `fix ave/time` files with columns: step strain_x sxx syy szz strain_y strain_z T V
and the SMC file (stage 1) via --smc to get the rubbery-state modulus at T_prog.

Usage: python analyze_mechanics_v2.py stress_strain.dat --label "DVB-PC 40/60" --out mech_dvbpc
       python analyze_mechanics_v2.py smc_cycle.dat --smc --label "PBD-TAIC 420K" --out mech_pbd
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def smooth(y, w):
    w = max(3, int(w) | 1)
    k = np.ones(w) / w
    yp = np.pad(y, (w // 2, w // 2), mode="edge")
    return np.convolve(yp, k, mode="valid")


def slope_ci(x, y, nblock=10, nboot=500, rng=np.random.default_rng(1)):
    A = np.column_stack([x, np.ones_like(x)])
    s0 = np.linalg.lstsq(A, y, rcond=None)[0][0]
    blocks = np.array_split(np.arange(len(x)), nblock)
    bs = []
    for _ in range(nboot):
        pick = np.concatenate([blocks[i] for i in rng.integers(0, nblock, nblock)])
        bs.append(np.linalg.lstsq(A[pick], y[pick], rcond=None)[0][0])
    return s0, np.percentile(bs, [2.5, 97.5])


def tangent_yield(ex, s, fits, ss, flow=(0.10, 0.20), nblock=10, nboot=400, rng=np.random.default_rng(2)):
    """Yield point by the tangent construction: intersection of the elastic line (mean of the modulus fits) and a
    least-squares line through the raw stress in the flow region (default 10-20 % strain). Robust to the ~50 MPa
    stress noise of a ~3k-atom box, unlike the peak or 0.2 %-offset definitions. If the flow line is not clearly
    softer than the elastic line (k_flow >= 0.5 E: the curve stiffens instead of yielding), the yield falls back to
    the peak stress (maximum of the running mean ss), provided that maximum is not at the end of the test."""
    E = float(np.mean([f["E"] for f in fits])); be = float(np.mean([f["b"] for f in fits]))
    em = ex <= max(f["eps"] for f in fits)
    fm = (ex >= flow[0]) & (ex <= flow[1])
    if fm.sum() > 20:
        kf, bf = np.polyfit(ex[fm], s[fm], 1)
        if kf < 0.5 * E:
            ey = (bf - be) / (E - kf)
            if 0.005 < ey < flow[1]:
                ie, iff = np.where(em)[0], np.where(fm)[0]
                be_bl, bf_bl = np.array_split(ie, nblock), np.array_split(iff, nblock)
                eb, sb = [], []
                for _ in range(nboot):
                    pe = np.concatenate([be_bl[i] for i in rng.integers(0, nblock, nblock)])
                    pf = np.concatenate([bf_bl[i] for i in rng.integers(0, nblock, nblock)])
                    k1, b1 = np.polyfit(ex[pe], s[pe], 1); k2, b2 = np.polyfit(ex[pf], s[pf], 1)
                    if k1 > k2:
                        e2 = (b2 - b1) / (k1 - k2); eb.append(e2); sb.append(k1 * e2 + b1)
                return {"method": f"tangent: elastic line x flow line {flow[0]*100:.0f}-{flow[1]*100:.0f} %",
                        "strain": float(ey), "stress": float(E * ey + be), "a": be, "k1": E, "k2": float(kf - E),
                        "flow_slope": float(kf),
                        "strain_ci": [float(v) for v in np.percentile(eb, [2.5, 97.5])] if eb else [np.nan] * 2,
                        "stress_ci": [float(v) for v in np.percentile(sb, [2.5, 97.5])] if sb else [np.nan] * 2}
    ip = int(np.argmax(ss))
    if ex[ip] < ex.max() - 0.02:
        return {"method": "peak stress (flow line not softer than elastic line: no tangent yield)",
                "strain": float(ex[ip]), "stress": float(ss[ip]), "a": None, "k1": None, "k2": None,
                "strain_ci": [np.nan] * 2, "stress_ci": [np.nan] * 2}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--smc", action="store_true", help="file is smc_cycle.dat; use stage 1")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="mech_v2")
    ap.add_argument("--eps-fit", type=float, nargs="+", default=[0.03, 0.05],
                    help="upper strain of the modulus fit window(s); E_MPa = mean over the windows")
    args = ap.parse_args()

    raw = open(args.file).read().splitlines()
    hdr = " ".join(l for l in raw[:3] if l.startswith("#"))
    d = np.loadtxt(args.file, comments="#")
    if args.smc:
        if "v_stage_id" in hdr:   # ave/time SMC: step stage T eps sxx eps_y eps_z rho V
            d = d[d[:, 1] == 1]
            ex, sxx, ey, ez, T, V = d[:, 3], d[:, 4], d[:, 5], d[:, 6], d[:, 2], d[:, 8]
            syy = szz = None
        else:                      # print SMC: step stage T eps sxx rho V
            d = d[d[:, 1] == 1]
            ex, sxx, T, V = d[:, 3], d[:, 4], d[:, 2], d[:, 6]
            ey = ez = syy = szz = None
    else:
        ex, sxx, syy, szz, ey, ez, T, V = (d[:, i] for i in range(1, 9))

    s = sxx - 0.5 * (syy + szz) if syy is not None else sxx - np.median(sxx[ex < 0.005])
    n = len(ex)
    w = max(5, n // 60)
    ss = smooth(s, w)

    fits = []
    for ef in args.eps_fit:
        mm_ = ex <= ef
        Ei, Ei_ci = slope_ci(ex[mm_], s[mm_])
        fits.append({"eps": ef, "E": float(Ei), "ci": [float(v) for v in Ei_ci],
                     "b": float(np.mean(s[mm_] - Ei * ex[mm_]))})
    E = float(np.mean([f["E"] for f in fits]))
    E_ci = [min(f["ci"][0] for f in fits), max(f["ci"][1] for f in fits)]
    m = ex <= max(args.eps_fit)
    out = {"label": args.label, "file": args.file, "T_mean_K": round(float(T.mean()), 1),
           "max_strain": round(float(ex.max()), 3),
           "stress_definition": "sxx-(syy+szz)/2" if syy is not None else "sxx - sxx(eps<0.5%)",
           "E_MPa": round(float(E), 0), "E_CI95_MPa": [round(float(v), 0) for v in E_ci],
           "E_range_MPa": [round(min(f["E"] for f in fits), 0), round(max(f["E"] for f in fits), 0)],
           **{f"E_0_{int(round(f['eps'] * 100))}pct_MPa": round(f["E"], 0) for f in fits},
           **{f"E_0_{int(round(f['eps'] * 100))}pct_CI95_MPa": [round(v, 0) for v in f["ci"]] for f in fits},
           "residual_hydrostatic_MPa_at_eps0": round(float(np.mean((sxx + (syy if syy is not None else 0) + (szz if szz is not None else 0))[ex < 0.005] / 3)), 1) if syy is not None else None}

    if ey is not None:
        lnx = np.log1p(ex); lnl = 0.5 * (np.log1p(ey) + np.log1p(ez))
        mm = ex <= 0.05
        out["poisson_0_5pct"] = round(float(-np.polyfit(lnx[mm], lnl[mm], 1)[0]), 3)
        out["poisson_full"] = round(float(-np.polyfit(lnx, lnl, 1)[0]), 3)
    dV = V / V[: max(3, n // 100)].mean() - 1
    out["dV_over_V0_at_max_strain"] = round(float(smooth(dV, w)[-1]), 3)

    yb = tangent_yield(ex, s, fits, ss)
    if yb is not None:
        out["yield_MPa"] = round(yb["stress"], 1); out["yield_strain"] = round(yb["strain"], 3)
        out["yield_CI95_MPa"] = [round(v, 1) for v in yb["stress_ci"]]
        out["yield_strain_CI95"] = [round(v, 3) for v in yb["strain_ci"]]
        out["yield_method"] = yb["method"]
    ip = int(np.argmax(ss))
    out["peak_stress_MPa"] = round(float(ss[ip]), 1); out["peak_strain"] = round(float(ex[ip]), 3)
    out["peak_at_max_strain"] = bool(ex[ip] > ex.max() - 0.01)
    out["yield_peak_MPa"] = out.get("yield_MPa", out["peak_stress_MPa"])        # old key, kept for old readers
    out["yield_peak_strain"] = out.get("yield_strain", out["peak_strain"])
    out["stress_at_max_strain_MPa"] = round(float(ss[-1]), 1)
    out["toughness_MJ_m3"] = round(float(np.trapezoid(ss, ex)), 1)
    post = ex > max(0.1, out["yield_peak_strain"] + 0.02)
    if post.sum() > 10:
        out["hardening_slope_MPa"] = round(float(np.polyfit(ex[post], ss[post], 1)[0]), 0)
    out["noise_std_MPa"] = round(float(np.std(s - ss)), 1)

    with open(args.out + ".json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    step = max(1, n // 300)
    np.savetxt(args.out + "_curve.csv",
               np.column_stack([ex[::step], ss[::step], smooth(dV, w)[::step]]),
               delimiter=",", header="strain,stress_smoothed_MPa,dV_over_V0", comments="")

    try:  # publication figure (plots_v2.py); the basic plot below is the fallback
        import plots_v2
        plots_v2.tensile_figure(args.out + ".png", ex, s, ss, E, E_ci, fits, max(args.eps_fit),
                                yb, smooth(dV, w),
                                out.get("poisson_0_5pct"), args.label, out["T_mean_K"],
                                out.get("residual_hydrostatic_MPa_at_eps0"))
        return
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: new tension figure failed ({exc}); writing the basic plot")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), dpi=200)
    ax[0].plot(ex * 100, s, ".", ms=1, color="0.8")
    ax[0].plot(ex * 100, ss, color="0.15", lw=1.5, label="smoothed")
    xx = np.linspace(0, 0.06, 10)
    for f in fits:
        ax[0].plot(xx * 100, f["E"] * xx + f["b"], "--", label=f"E(0-{f['eps']*100:.0f}%) = {f['E']/1000:.2f} GPa")
    ax[0].set_xlabel("strain (%)"); ax[0].set_ylabel("deviatoric stress (MPa)"); ax[0].legend()
    ax[1].plot(ex * 100, smooth(dV, w) * 100, color="tab:red")
    ax[1].set_xlabel("strain (%)"); ax[1].set_ylabel("dV/V0 (%)")
    fig.suptitle(args.label); fig.tight_layout(); fig.savefig(args.out + ".png")


if __name__ == "__main__":
    main()
