#!/usr/bin/env python3
"""
committee_analysis.py - three-seed committee of the final model (gen 5.3 r10, seeds 42/43/44; same data, different
seed). Answers two questions for the manuscript (section 3.5) and the SI:
  1. How reproducible is fine-tuning? per-seed force MAE per test set + reaction errors (eval_results.json).
  2. Is the committee force spread a usable uncertainty signal? per-configuration spread vs the error of seed 42,
     Spearman rank correlation per set, and the error in bins of spread.
Inputs: <DATA>/validation/eval_results.json, <DATA>/validation/parity/gen53r10_s4{2,3,4}[_pt].npz
Outputs: <FIGS>/figS_committee(.png/.pdf + panels/), <FIGS>/committee_summary.json, a printed table.
Usage (local):  UMLIP_DATA=../plot_data UMLIP_FIGS=../manuscript_figures/ft ../../.venv/Scripts/python.exe committee_analysis.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis_v2"))
import plots_v2 as pv  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

DATA = os.path.abspath(os.environ.get("UMLIP_DATA", os.path.join(HERE, "..")))
OUT = os.path.abspath(os.environ.get("UMLIP_FIGS", os.path.join(HERE, "figs")))
os.makedirs(OUT, exist_ok=True)
R = json.load(open(os.path.join(DATA, "validation", "eval_results.json")))
SEEDS = (42, 43, 44)
# test-set groups shown in the figure (sets as written by eval_models.py); head used for each group
GROUPS = [("Own validation", ("ours_valid", "cond_valid", "cond52_valid"), ""),
          ("Held-out reactions", ("rxn_test",), ""),
          ("MACE-OFF23, Default head", ("maceoff",), ""),
          ("MACE-OFF23, pt_head", ("maceoff",), "_pt")]


def load(seed, head):
    z = np.load(os.path.join(DATA, "validation", "parity", f"gen53r10_s{seed}{head}.npz"))
    return {k: z[k] for k in z.files}


def per_config(z_list):
    """per-configuration force MAE of the first model and committee spread (mean over atoms of |std vector|)."""
    nat = z_list[0]["nat"]
    F = np.stack([z["F_pred"] for z in z_list])            # (n_models, 3*N_atoms) in eV/A
    ref = z_list[0]["F_ref"]
    err = np.abs(F[0] - ref)
    errm = np.abs(F.mean(0) - ref)
    sd = F.std(0, ddof=0).reshape(-1, 3)                    # per atom, per component
    sd_atom = np.linalg.norm(sd, axis=1)
    edges = np.r_[0, np.cumsum(nat)]
    n = len(nat)
    e_cfg, em_cfg, s_cfg, smax_cfg = (np.empty(n) for _ in range(4))
    for i in range(n):
        a, b = edges[i], edges[i + 1]
        e_cfg[i] = err[3 * a:3 * b].mean()
        em_cfg[i] = errm[3 * a:3 * b].mean()
        s_cfg[i] = sd_atom[a:b].mean()
        smax_cfg[i] = sd_atom[a:b].max()
    return 1e3 * e_cfg, 1e3 * em_cfg, 1e3 * s_cfg, 1e3 * smax_cfg


def seed_metrics():
    rows = {}
    for s in SEEDS:
        m, mp = f"gen53r10_s{s}", f"gen53r10_s{s}_pt"
        z, zp = load(s, ""), load(s, "_pt")
        fset = np.repeat(z["set"], 3 * z["nat"])
        r = {}
        for name, sets, head in GROUPS:
            zz = zp if head else z
            k = np.isin(fset, sets)
            r[name] = 1e3 * float(np.abs(zz["F_pred"][k] - zz["F_ref"][k]).mean())
        rx = R.get(m, {}).get("rxn_test", {}).get("reactions", {})
        r["held-out |dEa| (kcal/mol)"] = float(np.mean([abs(v.get("Ea_err", np.nan)) for v in rx.values()])) if rx else np.nan
        r["held-out |ddE| (kcal/mol)"] = float(np.mean([abs(v.get("dE_err", np.nan)) for v in rx.values()])) if rx else np.nan
        r["_rxn_keys"] = sorted(next(iter(rx.values())).keys()) if rx else []
        rows[s] = r
    return rows


def main():
    pv.style()
    rows = seed_metrics()
    names = [g[0] for g in GROUPS]
    print("per-seed force MAE (meV/A):")
    print(f"{'seed':>5} " + " | ".join(f"{n:>26}" for n in names) + " | held-out |dEa| |ddE|")
    for s in SEEDS:
        r = rows[s]
        print(f"{s:>5} " + " | ".join(f"{r[n]:26.1f}" for n in names)
              + f" | {r['held-out |dEa| (kcal/mol)']:.2f} {r['held-out |ddE| (kcal/mol)']:.2f}")
    print("reaction keys available:", rows[42]["_rxn_keys"])

    zs = [load(s, "") for s in SEEDS]
    zps = [load(s, "_pt") for s in SEEDS]
    e, em, sp, spmax = per_config(zs)
    ep, emp, spp, spmaxp = per_config(zps)
    cset = zs[0]["set"]
    summ = {"per_seed": {str(s): {k: v for k, v in rows[s].items() if not k.startswith("_")} for s in SEEDS},
            "groups": {}}
    data = []
    for name, sets, head in GROUPS:
        k = np.isin(cset, sets)
        E, EM, S, SM = (ep, emp, spp, spmaxp) if head else (e, em, sp, spmax)
        rho, p = spearmanr(S[k], E[k])
        rho_max, _ = spearmanr(SM[k], E[k])
        d = {"n_configs": int(k.sum()), "spearman_rho": float(rho), "spearman_p": float(p),
             "spearman_rho_maxatom": float(rho_max),
             "median_spread_meVA": float(np.median(S[k])), "median_error_meVA": float(np.median(E[k])),
             "error_over_spread_median": float(np.median(E[k] / S[k])),
             "F_MAE_seed42": float(E[k].mean()), "F_MAE_committee_mean": float(EM[k].mean())}
        summ["groups"][name] = d
        data.append((name, S[k], E[k]))
        print(f"{name:28s} n={d['n_configs']:5d}  rho={rho:+.2f} (max-atom {rho_max:+.2f})  "
              f"median spread {d['median_spread_meVA']:.1f}  median err {d['median_error_meVA']:.1f}  "
              f"err/spread {d['error_over_spread_median']:.1f}  MAE s42 {d['F_MAE_seed42']:.1f} -> "
              f"committee mean {d['F_MAE_committee_mean']:.1f}")
    # pooled Default-head ranking: can the spread tell in-domain (own) from out-of-domain (MACE-OFF) configs?
    kin = np.isin(cset, GROUPS[0][1] + GROUPS[1][1])
    kout = cset == "maceoff"
    lab = np.r_[np.zeros(kin.sum()), np.ones(kout.sum())]
    scr = np.r_[sp[kin], sp[kout]]
    order = np.argsort(scr)
    ranks = np.empty(len(scr)); ranks[order] = np.arange(1, len(scr) + 1)
    n1, n0 = lab.sum(), len(lab) - lab.sum()
    auc = float((ranks[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    summ["auc_spread_maceoff_vs_own_default"] = auc
    print(f"AUC (spread separates MACE-OFF23 from own+reaction configs, Default head): {auc:.2f}")
    json.dump(summ, open(os.path.join(OUT, "committee_summary.json"), "w"), indent=1)

    # ------------------------------------------------------------------ figure
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.8), layout="constrained")
    # (a) per-seed force MAE by test set
    ax = axs[0]
    x = np.arange(len(names))
    w = 0.26
    for j, s in enumerate(SEEDS):
        vals = [rows[s][n] for n in names]
        ax.bar(x + (j - 1) * w, vals, w * 0.92, color=pv.SERIES[j], label=f"seed {s}", zorder=3)
    for i, n in enumerate(names):
        v = [rows[s][n] for s in SEEDS]
        ax.text(i, max(v) + 2.5, f"{np.mean(v):.1f}\n±{np.std(v, ddof=1):.1f}", ha="center", va="bottom",
                fontsize=pv.FS(7.5), fontweight="bold")
    ax.set_xticks(x, ["Own\nvalid.", "Held-out\nreactions", "MO23\nDefault", "MO23\npt_head"])
    ax.set_ylabel("Force MAE (meV/Å)")
    ax.set_ylim(0, 1.45 * max(max(rows[s][n] for n in names) for s in SEEDS))
    ax.set_title("Seed-to-seed reproducibility", loc="left")
    ax.text(0.02, 0.88, "MO23 = MACE-OFF23 test set", transform=ax.transAxes, ha="left", va="top", fontsize=pv.FS(7), bbox=pv.BOX)
    pv.legend_in(ax, loc="upper left", ncol=3)
    # (b) per-configuration spread vs error
    ax = axs[1]
    for j, (name, S, E) in enumerate(data):
        rho = summ["groups"][name]["spearman_rho"]
        ax.scatter(S, E, s=10 if len(S) > 1000 else 18, color=pv.SERIES[j], alpha=0.35 if len(S) > 1000 else 0.7,
                   lw=0, label=f"{name} (ρ = {rho:+.2f})", zorder=3 if len(S) > 1000 else 4, rasterized=True)
    lo = min(np.percentile(S, 0.5) for _, S, _ in data)
    hi = max(np.percentile(E, 99.8) for _, _, E in data)
    ax.plot([lo, hi], [lo, hi], color=pv.INK2, lw=1.2, ls=(0, (3, 3)), zorder=2)
    ax.text(hi * 0.9, hi * 0.45, "error = spread", rotation=0, fontsize=pv.FS(7.5), color=pv.INK2, ha="right",
            bbox=pv.BOX)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi * 1.2); ax.set_ylim(lo, hi * 1.2)
    ax.set_xlabel("Committee force spread (meV/Å)")
    ax.set_ylabel("Force MAE, seed 42 (meV/Å)")
    ax.set_title("Spread vs error per configuration", loc="left")
    pv.legend_in(ax, loc="lower right", fontsize=pv.FS(7.2), markerscale=2.0)
    # (c) error in quintiles of spread, per group
    ax = axs[2]
    for j, (name, S, E) in enumerate(data):
        if len(S) < 25:
            continue
        q = np.quantile(S, np.linspace(0, 1, 6))
        idx = np.clip(np.searchsorted(q, S, side="right") - 1, 0, 4)
        xs = np.array([np.median(S[idx == b]) for b in range(5)])
        ys = np.array([np.median(E[idx == b]) for b in range(5)])
        y1 = np.array([np.percentile(E[idx == b], 25) for b in range(5)])
        y2 = np.array([np.percentile(E[idx == b], 75) for b in range(5)])
        ax.fill_between(xs, y1, y2, color=pv.SERIES[j], alpha=0.15, lw=0)
        ax.plot(xs, ys, "-o", color=pv.SERIES[j], ms=8, lw=2, label=name)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Committee force spread (meV/Å), quintile median")
    ax.set_ylabel("Force MAE, seed 42 (meV/Å)")
    ax.set_title("Error rises with spread", loc="left")
    ax.text(0.97, 0.05, f"AUC MACE-OFF vs own = {auc:.2f}", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=pv.FS(7.5), bbox=pv.BOX)
    pv.legend_in(ax, loc="upper left", fontsize=pv.FS(7.2))
    pv.save(fig, os.path.join(OUT, "figS_committee.png"))
    print("wrote", os.path.join(OUT, "figS_committee.png"))


if __name__ == "__main__":
    main()
