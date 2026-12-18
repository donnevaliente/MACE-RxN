#!/usr/bin/env python3
"""
analyse_liquids.py - mean density (real masses) of every finished run vs experiment -> liquid_density_results.txt

Drops the first 30 ps at 1 atm; error bar = standard error from 5 blocks.
Experimental densities at 25 C (liquids at 1 atm). Verify each against a primary source before publication:
  benzene 0.8737 (CRC), styrene 0.901, m-divinylbenzene ~0.93 (technical DVB mixture 0.914), TAIC 1.159,
  fluorobenzene 1.024, hexafluorobenzene 1.612.
"""
import glob
import json
import os

import numpy as np

EXP = {"benzene": 0.8737, "styrene": 0.901, "mDVB": 0.93, "TAIC": 1.159, "fluorobenzene": 1.024, "C6F6": 1.612,
       "chlorobenzene": 1.101, "MMP": 1.077, "TMPMP": 1.21}   # chlorobenzene at 25 C (1.106 at 20 C); verify against CRC before publication
info = json.load(open("boxes/build_info.json"))
rows = []
for run in sorted(glob.glob("runs/*_*")):
    liq, tag = os.path.basename(run).rsplit("_", 1)
    f = os.path.join(run, "liquid_series.txt")
    if not os.path.exists(f):
        continue
    d = np.loadtxt(f)                      # step V T P, every 100 steps = 0.1 ps
    t = d[:, 0] / 1000.0
    d = d[t >= 30.0]
    if len(d) < 50:
        continue
    rho = info[liq]["mass_amu"] * 1.66054 / d[:, 1]
    blocks = np.array_split(rho, 5)
    se = np.std([b.mean() for b in blocks], ddof=1) / np.sqrt(5)
    done = os.path.exists(os.path.join(run, "liquid_final.data"))
    rows.append((liq, tag, rho.mean(), se, d[:, 2].mean(), (t[t >= 30][-1] - 30), done))

with open("liquid_density_results.txt", "w") as fh:
    hdr = f"{'liquid':13s} {'model':6s} {'rho MD':>7s} {'+-':>6s} {'rho exp':>7s} {'error %':>7s} {'T avg':>6s} {'ps used':>7s} done"
    print(hdr); fh.write(hdr + "\n")
    for liq, tag, r, se, T, ps, done in rows:
        line = (f"{liq:13s} {tag:6s} {r:7.3f} {se:6.3f} {EXP[liq]:7.3f} {100 * (r - EXP[liq]) / EXP[liq]:7.1f} "
                f"{T:6.1f} {ps:7.0f} {'yes' if done else 'no'}")
        print(line); fh.write(line + "\n")
