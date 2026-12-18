#!/usr/bin/env python3
"""
analyze_smc_v2.py - shape-memory cycle metrics with cavitation and convergence checks.

Improvements over analyze_smc.py
  * reads both SMC formats (fix print: step stage T eps sxx rho V ; fix ave/time with ey, ez)
  * thermal-contraction-corrected fixity: the fixed strain at T_fix is measured against the
    length an UNSTRAINED sample would have at T_fix, from the dilatometry curve (--tg-binned)
       eps_th = (v(T_fix)/v(T_prog))^(1/3) - 1 ;  eps_u* = (1+eps_u)/(1+eps_th) - 1
  * cavitation flag: density change during Stage 1 (isothermal) and dV/V0 vs strain
  * recovery convergence: exponential fit of strain during the final isothermal hold;
    reports eps_p(final), eps_p(t->inf) and whether the hold was long enough
  * stage-averaged stresses (noise-aware) and incomplete-run handling
Usage: python analyze_smc_v2.py smc_cycle.dat --tg-binned tg_v2_binned.csv --label PBD-TAIC --out smc_v2
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit


def load(path):
    hdr = " ".join(l for l in open(path).read().splitlines()[:3] if l.startswith("#"))
    d = np.loadtxt(path, comments="#")
    if "v_stage_id" in hdr:  # step stage T eps sxx ey ez rho V
        return dict(step=d[:, 0], stage=d[:, 1], T=d[:, 2], eps=d[:, 3], sxx=d[:, 4],
                    ey=d[:, 5], ez=d[:, 6], rho=d[:, 7], V=d[:, 8])
    if d.shape[1] >= 9:      # v2 print: step stage T eps sxx syy szz rho V ly lz
        out = dict(step=d[:, 0], stage=d[:, 1], T=d[:, 2], eps=d[:, 3], sxx=d[:, 4] - 0.5 * (d[:, 5] + d[:, 6]),
                   rho=d[:, 7], V=d[:, 8])
        if d.shape[1] >= 11:
            out["ey"] = d[:, 9] / d[0, 9] - 1; out["ez"] = d[:, 10] / d[0, 10] - 1
        return out
    return dict(step=d[:, 0], stage=d[:, 1], T=d[:, 2], eps=d[:, 3], sxx=d[:, 4], rho=d[:, 5], V=d[:, 6])


def tail_mean(x, frac=0.1):
    n = max(3, int(len(x) * frac))
    return float(np.mean(x[-n:]))


def recovery_temperatures(T, eps, eps_u, T_fix, vfun=None, dT=10.0):
    """Shape-recovery temperatures from the stage-4 reheating ramp (SMC around the MD Tg checks the
    model). Strain is binned in dT windows; with vfun (specific volume vs T from the cooling run) the isotropic thermal
    expansion since T_fix is removed. Recovered fraction r(T) = (eps_u - eps(T)) / eps_u (0 = still fixed, 1 = back to
    the original length). Returns the bin curve and the first temperatures where r reaches 0.1 / 0.5 / 0.9 (None if
    not reached during the ramp; the isothermal hold at T_prog then completes the recovery)."""
    T = np.asarray(T, float); eps = np.asarray(eps, float)
    if vfun is not None:
        eps = (1 + eps) / ((vfun(T) / vfun(T_fix)) ** (1 / 3)) - 1
    edges = np.arange(np.floor(T.min() / dT) * dT, T.max() + dT, dT)
    Tc, ec = [], []
    for lo in edges[:-1]:
        k = (T >= lo) & (T < lo + dT)
        if k.sum() >= 3:
            Tc.append(float(T[k].mean())); ec.append(float(eps[k].mean()))
    Tc, ec = np.array(Tc), np.array(ec)
    r = (eps_u - ec) / eps_u if eps_u else np.full_like(ec, np.nan)
    # 3-bin moving average so one noisy bin cannot set the crossing
    rs = np.convolve(r, np.ones(3) / 3, mode="same") if len(r) >= 3 else r
    out = {"thermal_corrected": vfun is not None, "bin_K": dT}
    for q in (0.1, 0.5, 0.9):
        hit = np.where(rs >= q)[0]
        out[f"T_rec{int(q * 100)}_K"] = None
        if len(hit):
            i = hit[0]
            if i > 0 and rs[i] != rs[i - 1]:   # linear interpolation between bins
                out[f"T_rec{int(q * 100)}_K"] = round(float(Tc[i - 1] + (q - rs[i - 1]) * (Tc[i] - Tc[i - 1]) / (rs[i] - rs[i - 1])), 1)
            else:
                out[f"T_rec{int(q * 100)}_K"] = round(float(Tc[i]), 1)
    out["r_at_ramp_end"] = round(float(rs[-1]), 3) if len(rs) else None
    return out, Tc, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--tg-binned", help="T_K,v_cm3_g csv from analyze_tg_v2.py for thermal correction")
    ap.add_argument("--tg-json", default="tg_v2.json", help="analyze_tg_v2.py output; gives the MD Tg for the recovery check")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="smc_v2")
    ap.add_argument("--dt-ps", type=float, default=None, help="ps per step (auto from T ramp if omitted)")
    ap.add_argument("--data", default=os.environ.get("DATA", "cured_v2.data"),
                    help="LAMMPS data file, for the real-mass density in the figure (default $DATA or cured_v2.data)")
    ap.add_argument("--hmass", type=float, default=float(os.environ.get("HMASS", 2.014)), help="H mass used in the run")
    a = ap.parse_args()
    D = load(a.file)
    st = D["stage"]
    have = sorted(int(s) for s in set(st.astype(int)))
    res = {"label": a.label, "file": a.file, "stages_present": have}

    s1 = st == 1
    T_prog = float(np.median(D["T"][s1]))
    rho0 = float(np.mean(D["rho"][s1][:5]))
    res["T_prog_K"] = round(T_prog, 1)
    res["rho_start_stage1"] = round(rho0, 4)
    eps_m = tail_mean(D["eps"][s1], 0.05)
    res["eps_m"] = round(eps_m, 4)
    rho_end1 = tail_mean(D["rho"][s1], 0.05)
    res["stage1_density_change_pct"] = round(100 * (rho_end1 / rho0 - 1), 2)
    vol_strain = rho0 / rho_end1 - 1
    res["stage1_dV_over_V0_pct"] = round(100 * vol_strain, 2)
    if "ey" in D:
        lnx = np.log1p(D["eps"][s1]); lnl = 0.5 * (np.log1p(D["ey"][s1]) + np.log1p(D["ez"][s1]))
        res["stage1_poisson"] = round(float(-np.polyfit(lnx, lnl, 1)[0]), 3)
    else:
        # nu from volume: (1+eps)(1+e_lat)^2 = V/V0  -> e_lat
        e_lat = np.sqrt((1 + vol_strain) / (1 + eps_m)) - 1
        res["stage1_poisson_from_volume"] = round(float(-np.log1p(e_lat) / np.log1p(eps_m)), 3)
    res["cavitation_flag"] = bool(res["stage1_dV_over_V0_pct"] > 3.0)
    res["stage1_mean_stress_last10pct_MPa"] = round(tail_mean(D["sxx"][s1], 0.1), 1)

    if 2 in have:
        s2 = st == 2
        T_fix = float(np.median(D["T"][s2][-max(3, s2.sum() // 6):]))
        res["T_fix_K"] = round(T_fix, 1)
        res["stage2_mean_stress_end_MPa"] = round(tail_mean(D["sxx"][s2], 0.1), 1)
    if 3 in have:
        s3 = st == 3
        eps_u = tail_mean(D["eps"][s3], 0.25)
        res["eps_u"] = round(eps_u, 4)
        res["Rf_pct"] = round(100 * eps_u / eps_m, 1)
        if a.tg_binned:
            tb = np.loadtxt(a.tg_binned, delimiter=",", skiprows=1)
            o = np.argsort(tb[:, 0])
            v = lambda t: np.interp(t, tb[o, 0], tb[o, 1])
            eps_th = (v(T_fix) / v(T_prog)) ** (1 / 3) - 1
            eps_u_c = (1 + eps_u) / (1 + eps_th) - 1
            res["eps_thermal_Tprog_to_Tfix"] = round(float(eps_th), 4)
            res["eps_u_thermal_corrected"] = round(float(eps_u_c), 4)
            res["Rf_thermal_corrected_pct"] = round(float(100 * eps_u_c / eps_m), 1)
    if 4 in have:
        s4 = st == 4
        T4 = D["T"][s4]; e4 = D["eps"][s4]; step4 = D["step"][s4]
        hold = np.abs(T4 - T_prog) < 15
        # isothermal hold = last contiguous block near T_prog
        idx = np.where(hold)[0]
        if len(idx) > 20:
            start = idx[0]
            for k in range(len(idx) - 1, 0, -1):
                if idx[k] - idx[k - 1] > 5:
                    start = idx[k]; break
            th = step4[start:]; eh = e4[start:]
            dt = a.dt_ps or 0.001
            t = (th - th[0]) * dt
            eps_p = tail_mean(eh, 0.15)
            res["eps_p_end"] = round(eps_p, 4)
            try:
                f = lambda t, ei, A, tau: ei + A * np.exp(-t / tau)
                p, _ = curve_fit(f, t, eh, p0=[eps_p, eh[0] - eps_p, max(t[-1] / 3, 1)], maxfev=20000)
                res["eps_p_extrapolated"] = round(float(p[0]), 4)
                res["recovery_tau_ps"] = round(float(p[2]), 1)
                res["hold_length_ps"] = round(float(t[-1]), 1)
                res["recovery_converged"] = bool(t[-1] > 3 * p[2] and p[2] > 0)
            except Exception:
                res["recovery_converged"] = None
            res["Rr_pct"] = round(100 * (eps_m - eps_p) / eps_m, 1)
            if "eps_u" in res:
                res["Rr_from_fixed_pct"] = round(100 * (res["eps_u"] - eps_p) / res["eps_u"], 1)
            if res.get("eps_p_extrapolated") is not None and res.get("recovery_converged") is False:
                res["Rr_extrapolated_pct"] = round(100 * (eps_m - res["eps_p_extrapolated"]) / eps_m, 1)
        # recovery temperatures on the heating ramp (before the isothermal hold) vs the MD Tg
        if "eps_u" in res:
            ramp = np.arange(len(T4)) < (start if len(idx) > 20 else len(T4))
            if ramp.sum() > 20:
                vf = None
                if a.tg_binned:
                    tb = np.loadtxt(a.tg_binned, delimiter=",", skiprows=1); o = np.argsort(tb[:, 0])
                    vf = lambda t: np.interp(t, tb[o, 0], tb[o, 1])
                rec, Tc, rc = recovery_temperatures(T4[ramp], e4[ramp], res["eps_u"], res.get("T_fix_K", T4[0]), vf)
                if a.tg_json and os.path.exists(a.tg_json):
                    tg = json.load(open(a.tg_json)).get("Tg_bilinear_K")
                    rec["Tg_MD_K"] = tg
                    for q in (10, 50, 90):
                        if tg and rec[f"T_rec{q}_K"] is not None:
                            rec[f"T_rec{q}_minus_Tg_K"] = round(rec[f"T_rec{q}_K"] - tg, 1)
                res["recovery_vs_T"] = rec
                np.savetxt(a.out + "_recovery_T.csv", np.c_[Tc, rc], delimiter=",", fmt="%.4f",
                           header="T_K,recovered_fraction", comments="")
        res["rho_min_stage4"] = round(float(D["rho"][s4].min()), 4)
    res["rho_min_all"] = round(float(D["rho"].min()), 4)
    res["rho_drop_max_pct"] = round(100 * (D["rho"].min() / rho0 - 1), 1)

    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))

    # compact series for plotting / docs
    step = max(1, len(st) // 400)
    np.savetxt(a.out + "_series.csv",
               np.column_stack([np.arange(len(st))[::step], st[::step], D["T"][::step], D["eps"][::step], D["rho"][::step]]),
               delimiter=",", header="i,stage,T_K,strain,density", comments="")

    try:  # publication figures (plots_v2.py): time axis, named stages, real-mass density, strain-T loop
        import plots_v2
        fac = plots_v2.mass_factor(a.data, a.hmass)
        rho = D["rho"] * (fac or 1.0)
        note = None if fac else f"(run masses, H = {a.hmass} u)"
        t_ps = D["step"] * (a.dt_ps or 0.001)
        plots_v2.smc_figure(a.out + ".png", t_ps, st.astype(int), D["T"], D["eps"], D["sxx"], rho, res, a.label, note)
        plots_v2.smc_loop_figure(a.out + "_loop.png", st.astype(int), D["T"], D["eps"], D["sxx"], res, a.label)
        return
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: new SMC figures failed ({exc}); writing the basic plot")
    fig, ax = plt.subplots(4, 1, figsize=(8, 9), sharex=True, dpi=200)
    x = np.arange(len(st))
    for k, (key, lab) in enumerate([("eps", "strain"), ("T", "T (K)"), ("sxx", "axial stress (MPa)"), ("rho", "density (g/cm$^3$)")]):
        ax[k].plot(x, D[key], lw=0.8, color="0.2")
        ax[k].set_ylabel(lab)
        for s in have:
            m = np.where(st == s)[0]
            ax[k].axvspan(m[0], m[-1], alpha=0.06 * s, color="tab:blue")
    ax[0].set_title(f"{a.label}  Rf={res.get('Rf_thermal_corrected_pct', res.get('Rf_pct','-'))}%  Rr={res.get('Rr_pct','-')}%")
    ax[-1].set_xlabel("record index")
    fig.tight_layout(); fig.savefig(a.out + ".png")


if __name__ == "__main__":
    main()
