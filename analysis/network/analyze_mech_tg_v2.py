#!/usr/bin/env python3
"""
analyze_mech_tg_v2.py - mechanical Tg from the modulus-temperature sweep, plus rate conversion of both Tg values.

Input:  mech_tg/T<T>/mech_v2_{x,y,z}.json  (from slurm/submit_mech_tg_v2.sh)
        tg_v2.json                          (dilatometry, analyze_tg_v2.py), optional
Output: mech_tg_v2.json, mech_tg_v2.png, printed table

Mechanical Tg (two definitions, as for DMA storage-modulus curves):
  * inflection: midpoint of a logistic fit of log10 E(T) between the glassy and rubbery levels
  * onset:      intersection of the glassy tangent (lowest 3 T) with the steepest-descent tangent
  95 % CI by bootstrap: at each T one of the three directions is drawn at random.

Rate conversion to the experimental time scale (MD is 10^9-10^12 times faster than DSC / DMA):
  Tg_exp ~= Tg_MD - S * log10(rate_MD / rate_exp)
  S = shift per decade of rate. 3 K/decade is the value most MD studies of polymer glasses use; 2 and 5 K/decade
  bracket the reported range. The WLF form with the universal constants (C1 = 17.44, C2 = 51.6 K) is also printed,
  but it diverges as log10(ratio) approaches C1 and is not reliable beyond ~10 decades.
  Dilatometry rate: cooling rate of the stepwise protocol (dT per plateau / plateau time) vs DSC (default 10 K/min).
  Mechanical rate:  loading frequency ERATE / (2 pi EPS) vs DMA (default 1 Hz).
  Every Tg is converted to BOTH experimental bases through the relaxation time it probes:
    DSC at q_exp: tau_DSC = TAU_DSC (100 s, the usual Tg definition at 10 K/min)
    DMA at f_exp: tau_DMA = 1 / (2 pi f_exp)
    MD dilatometry: tau = TAU_DSC * q_exp / q_MD ;  MD tension: tau = 1 / (2 pi f_MD)
  decades = log10(tau_exp / tau_MD). The "average" column is the mean of the DSC- and DMA-basis values
  (for reference data that mixes DSC and DMA Tg values).
"""
import argparse
import glob
import json
import math
import os
import re

import numpy as np

C1, C2 = 17.44, 51.6


def wlf_shift(decades):
    return C2 * decades / (C1 - decades) if decades < C1 else float("nan")


def rate_table_bases(tg_md, ci, tau_md, tau_dsc, tau_dma):
    """Tg converted to the DSC basis, the DMA basis and the average of the two."""
    d_dsc, d_dma = math.log10(tau_dsc / tau_md), math.log10(tau_dma / tau_md)
    out = {"tau_MD_s": tau_md, "decades_DSC": round(d_dsc, 2), "decades_DMA": round(d_dma, 2),
           "DSC": rate_table(tg_md, ci, d_dsc), "DMA": rate_table(tg_md, ci, d_dma), "average": {}}
    for k in out["DSC"]:
        if k.startswith("linear"):
            a, b = out["DSC"][k], out["DMA"][k]
            out["average"][k] = {"Tg_C": round(0.5 * (a["Tg_C"] + b["Tg_C"]), 1),
                                 "CI95_C": [round(0.5 * (x + y), 1) for x, y in zip(a["CI95_C"], b["CI95_C"])]
                                 if a.get("CI95_C") else None}
    return out


def rate_table(tg_md, ci, decades):
    rows = {}
    for S in (2.0, 3.0, 5.0):
        d = S * decades
        rows[f"linear_{S:g}K_per_decade"] = {"shift_K": round(d, 1), "Tg_K": round(tg_md - d, 1),
                                            "Tg_C": round(tg_md - d - 273.15, 1),
                                            "CI95_C": [round(c - d - 273.15, 1) for c in ci] if ci else None}
    w = wlf_shift(decades)
    rows["WLF_universal"] = {"shift_K": round(w, 1), "Tg_K": round(tg_md - w, 1), "Tg_C": round(tg_md - w - 273.15, 1),
                             "note": "unreliable beyond ~10 decades"}
    return rows


def logistic(T, lg, lr, tg, w):
    return lr + (lg - lr) / (1.0 + np.exp((T - tg) / w))


def fit_mech(T, E):
    from scipy.optimize import curve_fit
    y = np.log10(np.clip(E, 1.0, None))
    p0 = [y[:3].mean(), y[-3:].mean(), T[np.argmin(np.abs(y - 0.5 * (y[:3].mean() + y[-3:].mean())))], 25.0]
    p, _ = curve_fit(logistic, T, y, p0=p0, bounds=([0, 0, T.min(), 3], [5, 5, T.max(), 200]), maxfev=20000)
    tg_infl = p[2]
    # onset: glassy tangent (lowest 3 T, linear in E) x tangent at the steepest point of the logistic
    g = np.polyfit(T[:3], y[:3], 1)
    slope_infl = -(p[0] - p[1]) / (4 * p[3])
    y_infl = 0.5 * (p[0] + p[1])
    tg_onset = (y_infl - slope_infl * tg_infl - g[1]) / (g[0] - slope_infl)
    return p, tg_infl, tg_onset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dir", nargs="?", default="mech_tg")
    ap.add_argument("--tg-json", default="tg_v2.json")
    ap.add_argument("--q-md", type=float, default=None, help="MD cooling rate K/s (default from stepwise protocol)")
    ap.add_argument("--dT", type=float, default=25.0); ap.add_argument("--t-plateau-ps", type=float, default=45.0)
    ap.add_argument("--q-exp", type=float, default=10.0 / 60.0, help="experimental cooling/heating rate K/s (10 K/min)")
    ap.add_argument("--erate", type=float, default=1e9, help="MD strain rate 1/s (ERATE1 0.001/ps)")
    ap.add_argument("--eps", type=float, default=0.04)
    ap.add_argument("--f-exp", type=float, default=1.0, help="DMA frequency Hz")
    ap.add_argument("--tau-dsc", type=float, default=100.0, help="relaxation time at the DSC Tg, s")
    ap.add_argument("--E-exp-MPa", type=float, default=None, help="reference modulus to compare, e.g. an experimental value")
    ap.add_argument("--Tg-ref-C", type=float, default=None, help="reference Tg to compare, e.g. an experimental value")
    ap.add_argument("--out", default="mech_tg_v2")
    a = ap.parse_args()

    res = {}
    q_md = a.q_md or a.dT / (a.t_plateau_ps * 1e-12)
    dec_dil = math.log10(q_md / a.q_exp)
    f_md = a.erate / (2 * math.pi * a.eps)
    dec_mech = math.log10(f_md / a.f_exp)
    res["rates"] = {"q_MD_K_per_s": q_md, "q_exp_K_per_s": a.q_exp, "decades_dilatometry": round(dec_dil, 2),
                    "f_MD_Hz": f_md, "f_exp_Hz": a.f_exp, "decades_mechanical": round(dec_mech, 2),
                    "tau_DSC_s": a.tau_dsc, "tau_DMA_s": 1 / (2 * math.pi * a.f_exp)}
    tau_dil = a.tau_dsc * a.q_exp / q_md
    tau_mech = 1 / (2 * math.pi * f_md)
    bases = lambda tg, ci, tau: rate_table_bases(tg, ci, tau, a.tau_dsc, 1 / (2 * math.pi * a.f_exp))

    if os.path.exists(a.tg_json):
        tj = json.load(open(a.tg_json))
        tg, ci = tj["Tg_bilinear_K"], tj.get("Tg_bilinear_CI95_K")
        res["dilatometry"] = {"Tg_MD_K": tg, "Tg_MD_C": round(tg - 273.15, 1), "CI95_K": ci,
                              "rate_converted": rate_table(tg, ci, dec_dil),
                              "bases": bases(tg, ci, tau_dil)}

    per_T = {}
    for d in sorted(glob.glob(os.path.join(a.sweep_dir, "T*"))):
        m = re.search(r"T(\d+)$", d)
        if not m:
            continue
        Es = [json.load(open(f))["E_MPa"] for f in sorted(glob.glob(os.path.join(d, "mech_v2_*.json")))]
        if Es:
            per_T[int(m.group(1))] = Es
    if per_T:
        T = np.array(sorted(per_T), float)
        Em = np.array([np.mean(per_T[int(t)]) for t in T])
        Es = np.array([np.std(per_T[int(t)]) / max(1, len(per_T[int(t)]) - 1) ** 0.5 for t in T])
        res["E_vs_T"] = {int(t): {"E_mean_MPa": round(float(e), 0), "sem": round(float(s), 0), "n": len(per_T[int(t)])}
                         for t, e, s in zip(T, Em, Es)}
        complete = len(T) >= 6 and all(len(per_T[int(t)]) >= 2 for t in T)
        if complete:
            p, ti, to = fit_mech(T, Em)
            rng = np.random.default_rng(7); bi, bo = [], []
            for _ in range(500):
                Eb = np.array([rng.choice(per_T[int(t)]) for t in T])
                try:
                    _, x, y = fit_mech(T, Eb); bi.append(x); bo.append(y)
                except Exception:
                    pass
            ci_i = [float(v) for v in np.percentile(bi, [2.5, 97.5])] if bi else None
            ci_o = [float(v) for v in np.percentile(bo, [2.5, 97.5])] if bo else None
            res["mechanical"] = {
                "E_glassy_MPa": round(10 ** p[0], 0), "E_rubbery_MD_rate_MPa": round(10 ** p[1], 0),
                "Tg_inflection_K": round(ti, 1), "Tg_inflection_CI95_K": [round(v, 1) for v in ci_i] if ci_i else None,
                "Tg_onset_K": round(to, 1), "Tg_onset_CI95_K": [round(v, 1) for v in ci_o] if ci_o else None,
                "rate_converted_inflection": rate_table(ti, ci_i, dec_mech),
                "rate_converted_onset": rate_table(to, ci_o, dec_mech),
                "bases_inflection": bases(ti, ci_i, tau_mech), "bases_onset": bases(to, ci_o, tau_mech)}
            try:
                import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(5.5, 4), dpi=200)
                for t in T:
                    ax.plot([t] * len(per_T[int(t)]), per_T[int(t)], ".", color="0.7")
                ax.errorbar(T, Em, yerr=Es, fmt="o", color="k", ms=4, label="mean of x, y, z")
                TT = np.linspace(T.min(), T.max(), 200)
                ax.plot(TT, 10 ** logistic(TT, *p), "-", color="tab:blue", label=f"Tg,mech = {ti:.0f} K (inflection)")
                ax.axvline(to, ls=":", color="tab:orange", label=f"onset {to:.0f} K")
                if "dilatometry" in res:
                    ax.axvline(res["dilatometry"]["Tg_MD_K"], ls="--", color="tab:red",
                               label=f"Tg,dil = {res['dilatometry']['Tg_MD_K']:.0f} K")
                ax.set_yscale("log"); ax.set_xlabel("T (K)"); ax.set_ylabel("E (MPa)"); ax.legend(fontsize=7)
                fig.tight_layout(); fig.savefig(a.out + ".png")
            except Exception as e:
                print("plot skipped:", e)
        else:
            res["mechanical"] = "sweep incomplete"

    if a.E_exp_MPa or a.Tg_ref_C:
        res["reference"] = {"E_MPa": a.E_exp_MPa, "Tg_C": a.Tg_ref_C}
    json.dump(res, open(a.out + ".json", "w"), indent=1)

    r = res["rates"]
    print(f"rates: dilatometry q_MD {r['q_MD_K_per_s']:.2e} K/s vs {r['q_exp_K_per_s']:.3g} K/s -> {r['decades_dilatometry']} decades;"
          f" mechanical f_MD {r['f_MD_Hz']:.2e} Hz vs {r['f_exp_Hz']:g} Hz -> {r['decades_mechanical']} decades")
    def show(name, tgk, rows):
        print(f"{name}: MD {tgk:.1f} K ({tgk - 273.15:.1f} C)")
        for k, v in rows.items():
            print(f"   {k:28s} shift {v['shift_K']:6.1f} K -> {v['Tg_C']:6.1f} C" + (f"  CI {v['CI95_C']}" if v.get("CI95_C") else ""))
    if "dilatometry" in res:
        show("Tg dilatometry", res["dilatometry"]["Tg_MD_K"], res["dilatometry"]["rate_converted"])
    if "E_vs_T" in res:
        print("E(T): " + ", ".join(f"{t} K {v['E_mean_MPa']:.0f}+/-{v['sem']:.0f} (n={v['n']})" for t, v in res["E_vs_T"].items()))
    if isinstance(res.get("mechanical"), dict):
        mm = res["mechanical"]
        show("Tg mechanical (inflection)", mm["Tg_inflection_K"], mm["rate_converted_inflection"])
        show("Tg mechanical (onset)", mm["Tg_onset_K"], mm["rate_converted_onset"])
        print(f"E glassy {mm['E_glassy_MPa']:.0f} MPa, rubbery level at MD rate {mm['E_rubbery_MD_rate_MPa']:.0f} MPa")
    def show_bases(name, b):
        print(f"{name}: tau_MD {b['tau_MD_s']:.1e} s -> {b['decades_DSC']} decades to DSC, {b['decades_DMA']} to DMA")
        print(f"   {'shift':16s} {'DSC basis C':>12s} {'DMA basis C':>12s} {'average C':>10s}   average CI95")
        for k in b["average"]:
            ci = b["average"][k].get("CI95_C")
            print(f"   {k.replace('linear_', ''):16s} {b['DSC'][k]['Tg_C']:12.1f} {b['DMA'][k]['Tg_C']:12.1f} "
                  f"{b['average'][k]['Tg_C']:10.1f}   {ci if ci else ''}")
    print("--- both experimental bases (DSC 10 K/min = tau %g s; DMA %g Hz) ---" % (a.tau_dsc, a.f_exp))
    if "dilatometry" in res:
        show_bases("Tg dilatometry", res["dilatometry"]["bases"])
    if isinstance(res.get("mechanical"), dict):
        show_bases("Tg mechanical (inflection)", res["mechanical"]["bases_inflection"])
        show_bases("Tg mechanical (onset)", res["mechanical"]["bases_onset"])
    if a.Tg_ref_C:
        print(f"reference Tg {a.Tg_ref_C} C, reference E {a.E_exp_MPa} MPa")


if __name__ == "__main__":
    main()
