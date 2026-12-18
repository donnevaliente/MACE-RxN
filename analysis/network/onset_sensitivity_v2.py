#!/usr/bin/env python3
"""
onset_sensitivity_v2.py - sensitivity of the PBD-TAIC mobility onset to its free parameters (PI review B2, 2026-12-02).

Reads the mirrored mobility_tg_v2.json of each PBD-TAIC run and recomputes the onset of MSD/T with
mobility_tg_v2.onset() for thresholds 1.1-1.5 x the cold-glass level, lags 5/10/20 ps (50 ps was not stored),
2-4 cold plateaus as the baseline, and for each seed alone. Onsets are converted to the DSC basis with the paper's
fixed shift (12.5 decades x 3 K/decade = 37.5 K).

Local:  ../../.venv/Scripts/python.exe onset_sensitivity_v2.py </dev/null   -> results/onset_sensitivity_v2.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mobility_tg_v2 import table, mean_se, onset

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = {"PBD-TAIC 60:40": "../pbd_taic_gen53/pbdc6040bp/mobility_tg_v2.json",
        "PBD-TAIC 70:30": "../pbd_taic_gen53/pbdc7030bp/mobility_tg_v2.json",
        "PBD-TAIC 60:40 OPLS-AA": "../opls_aa/runs/pbdc6040/mobility_tg_v2.json"}   # mobility_tg_opls.py (12-03)
RISES = (0.10, 0.20, 0.30, 0.40, 0.50)
LAGS = (5, 10, 20)
SHIFT_DSC = 12.5 * 3.0


def dsc(t):
    return None if t is None else round(t - SHIFT_DSC - 273.15, 1)


def main():
    out = {}
    for name, rel in RUNS.items():
        if not os.path.exists(os.path.join(HERE, rel)):
            print(f"{name}: {rel} not there yet, skipped"); continue
        res = json.load(open(os.path.join(HERE, rel)))
        r = {}
        for g in ("PBD_C", "TAIC_heavy"):
            grid = {}
            for lag in LAGS:
                T, M = table(res, "msd_A2", g, lag)
                m, _ = mean_se(M / T)
                grid[str(lag)] = {f"{1 + x:.1f}": onset(T, m, rise=x)[0] for x in RISES}
                grid[str(lag)]["base2"] = onset(T, m, base_n=2)[0]
                grid[str(lag)]["base4"] = onset(T, m, base_n=4)[0]
            T, M = table(res, "msd_A2", g, 20)
            seeds = [onset(T, M[i] / T)[0] for i in range(M.shape[0])]
            vals = [v for lag in grid.values() for k, v in lag.items() if v is not None]
            r[g] = {"grid_K": grid, "per_seed_K_lag20_1.2": seeds,
                    "default_K": grid["20"]["1.2"], "range_K": [min(vals), max(vals)],
                    "range_DSC_C": [dsc(min(vals)), dsc(max(vals))]}
        out[name] = r
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "onset_sensitivity_v2.json"), "w"), indent=1)
    for name, r in out.items():
        for g, v in r.items():
            print(f"{name:15s} {g:11s} default {v['default_K']} K | seeds {v['per_seed_K_lag20_1.2']} | "
                  f"all variants {v['range_K'][0]:.0f}-{v['range_K'][1]:.0f} K (DSC basis {v['range_DSC_C'][0]} to {v['range_DSC_C'][1]} C)")
            for lag, row in v["grid_K"].items():
                print(f"{'':28s} lag {lag:>2} ps: " + "  ".join(f"{k}:{'-' if x is None else int(x)}" for k, x in row.items()))


if __name__ == "__main__":
    main()
