#!/usr/bin/env python3
"""
summarize_system_v2.py - identical end-of-pipeline analysis for every system.

Run inside a system folder after cure / Tg / tension / SMC have finished (submit_report_v2.sh does this).
Collects whatever exists and writes
  network_v2.csv            bond stability, crosslinks, gel (largest + percolating), cycle rank, Rg, voids
                            for: reference, start, every cure cycle, cured, glass after Tg, deformed, SMC stages
  bond_stability_tg_v2.csv  bond events along the hottest trajectory (stepwise Tg, seed 1)
  smc_traj_v2.csv           voids / orientation / bonds along the SMC trajectory
  system_summary_v2.json/.md  one table per property, same layout for every system

Usage: python summarize_system_v2.py --system dvbpc --ref dvbpc_box.data --start dvbpc_hypercured.data \
          --cured dvbpc_cured_v2.data --label "DVB-PC 40:60"
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(args):
    print(">>", " ".join(args), flush=True)
    r = subprocess.run([PY] + args, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
    return r.returncode == 0


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--cured", required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    S = {"label": a.label, "system": a.system, "folder": os.getcwd()}

    # 1. structures -------------------------------------------------------------------------
    files = [a.start] + sorted(glob.glob("cure_v2_c*.data"), key=lambda f: int(f.split("_c")[-1].split(".")[0]))
    files += [a.cured, "tg_v2_glass_seed1.data", "tensile_v2_x_deformed.data", "smc_v2_stage1_programmed.data",
              "smc_v2_stage2_fixed.data", "smc_v2_stage3_unloaded.data", "smc_v2_complete.data"]
    seen, uniq = set(), []
    for f in files:
        if os.path.exists(f) and f not in seen and os.path.abspath(f) != os.path.abspath(a.ref):
            seen.add(f); uniq.append(f)
    run([os.path.join(HERE, "analyze_network.py"), "--system", a.system, "--ref", a.ref, *uniq,
         "--voids", "--out", "network_v2.csv"])
    # 2. trajectories -----------------------------------------------------------------------
    if os.path.exists("traj_tg_v2_seed1.lammpstrj"):
        run([os.path.join(HERE, "analyze_network.py"), "--system", a.system, "--ref", a.ref, a.cured,
             "--dump", "traj_tg_v2_seed1.lammpstrj", "--every", "4", "--out", "bond_stability_tg_v2.csv"])
    if os.path.exists("traj_smc_v2.lammpstrj"):
        run([os.path.join(HERE, "analyze_network.py"), "--system", a.system, "--ref", a.ref, a.cured,
             "--dump", "traj_smc_v2.lammpstrj", "--every", "3", "--voids", "--out", "smc_traj_v2.csv"])
    # 3. Tg -----------------------------------------------------------------------------------
    if not os.path.exists("tg_v2.json") and glob.glob("tg_stepwise_seed*.dat"):
        run([os.path.join(HERE, "analyze_tg_v2.py"), *sorted(glob.glob("tg_stepwise_seed*.dat")),
             "--label", a.label, "--out", "tg_v2"])
    S["tg"] = jload("tg_v2.json")
    # 4. mechanics (average x, y, z) ----------------------------------------------------------
    mech = {d: jload(f"mech_v2_{d}.json") for d in "xyz"}
    mech = {d: m for d, m in mech.items() if m}
    if mech:
        keys = ["E_MPa", "poisson_0_5pct", "poisson_full", "yield_peak_MPa", "stress_at_max_strain_MPa",
                "dV_over_V0_at_max_strain", "toughness_MJ_m3", "noise_std_MPa"]
        S["mechanics"] = {"directions": sorted(mech)}
        for k in keys:
            v = [m[k] for m in mech.values() if m.get(k) is not None]
            if v:
                S["mechanics"][k] = {"mean": round(float(np.mean(v)), 3),
                                     "sd": round(float(np.std(v, ddof=1)), 3) if len(v) > 1 else None,
                                     "values": v}
    # 5. SMC ------------------------------------------------------------------------------------
    S["smc"] = jload("smc_v2_metrics.json")
    if os.path.exists("smc_v2_Tprog.txt"):
        S["smc_T_prog_K"] = float(open("smc_v2_Tprog.txt").read().strip())
    # 6. network table ---------------------------------------------------------------------------
    net = pd.read_csv("network_v2.csv") if os.path.exists("network_v2.csv") else None
    if net is not None:
        cols = [c for c in ["file", "density", "formed", "broken", "broken_CC", "new_CH", "overcoord", "CC_max_A",
                            "crosslinks", "cycle_rank", "gel_largest", "gel_percolating", "wrap_dim_largest",
                            "conversion", "unpaired_e", "void_void_fraction", "void_largest_void_A3"] if c in net]
        rg = [c for c in net.columns if c.startswith("Rg_")]
        S["network"] = net[cols + rg].to_dict(orient="records")
    if os.path.exists("bond_stability_tg_v2.csv"):
        b = pd.read_csv("bond_stability_tg_v2.csv")
        S["bond_stability_tg"] = {"frames": len(b) - 1, "max_CC_A": float(b.CC_max_A.max()),
                                  "broken_CC_max": int(b.broken_CC.max()), "overcoord_max": int(b.overcoord.max()),
                                  "net_new_bonds": int(b.formed.iloc[-1] - b.formed.iloc[0]),
                                  "net_broken_bonds": int(b.broken.iloc[-1] - b.broken.iloc[0])}
    with open("system_summary_v2.json", "w") as fh:
        json.dump(S, fh, indent=2, default=str)

    # markdown ---------------------------------------------------------------------------------
    L = [f"# {a.label} - v2 summary", ""]
    if net is not None:
        L += ["## Network / bond stability", "", net[cols].to_markdown(index=False), "",
              "## Chain dimensions (Rg, A; aniso = Rg_x^2 / mean(Rg_y^2, Rg_z^2))", "",
              net[["file"] + rg].to_markdown(index=False), ""]
    if S.get("bond_stability_tg"):
        L += ["## Bond stability along the stepwise-Tg trajectory", "", json.dumps(S["bond_stability_tg"], indent=1), ""]
    if S["tg"]:
        t = S["tg"]
        L += ["## Tg (stepwise, pooled seeds)", "",
              f"- verdict: {t['verdict']}", f"- Tg bilinear: {t['Tg_bilinear_K']} K, CI95 {t['Tg_bilinear_CI95_K']}",
              f"- Tg hyperbola: {t['Tg_hyperbola_K']} K, width {t['transition_width_K']} K",
              f"- CTE glass / rubber: {t['CTE_glassy_1e-4_per_K']} / {t['CTE_rubbery_1e-4_per_K']} x1e-4 /K", ""]
    if S.get("mechanics"):
        L += ["## Tension (mean +- sd over x, y, z)", ""]
        for k, v in S["mechanics"].items():
            if isinstance(v, dict):
                L.append(f"- {k}: {v['mean']} +- {v['sd']}")
        L.append("")
    if S["smc"]:
        L += ["## Shape-memory cycle", "", f"- T_prog: {S.get('smc_T_prog_K')} K"]
        L += [f"- {k}: {v}" for k, v in S["smc"].items() if k not in ("label", "file")]
    # figures (plots_v2.py; never allowed to stop the report) ----------------------------------
    try:
        sys.path.insert(0, HERE)
        import plots_v2
        if os.path.exists("cure_progress_v2.csv"):
            plots_v2.cure_figure("cure_progress_v2.csv", a.label, "cure_progress_v2.png")
        plots_v2.overview_figure(a.label, "overview_v2.png")
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: figures skipped: {exc}")
    figs = [("overview_v2.png", "one-page overview: cure, Tg, tension x/y/z, shape-memory path"),
            ("cure_progress_v2.png", "network growth and consumption of radicals / C=C per cure cycle"),
            ("tg_v2.png", "dilatometry fit, Tg with 95% CI, rate-converted Tg (DSC / DMA / average)"),
            ("mech_v2_x.png", "tension x: stress-strain with modulus fit and yield; volume change"),
            ("mech_v2_y.png", "tension y"), ("mech_v2_z.png", "tension z"),
            ("smc_v2_metrics.png", "shape-memory cycle vs time: strain, T, stress, density per stage"),
            ("smc_v2_metrics_loop.png", "shape-memory strain-temperature and stress-strain paths")]
    have = [(f, d) for f, d in figs if os.path.exists(f)]
    if have:
        L += ["", "## Figures", ""] + [f"- `{f}`: {d}" for f, d in have]
    open("system_summary_v2.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
