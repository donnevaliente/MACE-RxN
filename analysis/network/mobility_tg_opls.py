#!/usr/bin/env python3
"""
mobility_tg_opls.py - the MSD/T and P2 mobility analysis of mobility_tg_v2.py, applied to the OPLS-AA Tg runs of the
same PBD-TAIC 60:40 network (PI review B2/B9, 2026-12-03: compare like with like).

The OPLS model (opls_aa/opls_build.py) keeps the MACE-RxN atoms 1..N in their order and appends the closed-shell
capping H after them, so the component labels are those of the MLIP run (build_info.json + species .xyz) plus
'cap' for the extra H. OPLS atom types are mapped to elements from the masses of the OPLS data file. The
trajectory traj_opls_tg_seed<k>.lammpstrj (in.opls_tg_stepwise: dump every 5000 steps = 5 ps from the T_hi hold
to the end of the cooling) and tg_stepwise_seed<k>.dat give the plateau windows, exactly as for the MLIP runs.
Output: <opls_run_dir>/mobility_tg_v2.json, same layout as the MLIP file, so onset_sensitivity_v2.py and the
plot code read it unchanged.

Cluster (trajectories are not mirrored):
    python mobility_tg_opls.py <opls_run_dir> <mlip_run_dir> <opls_data_file> [--seeds 1 2 3] [--traj traj_opls_tg_seed{s}.lammpstrj]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import network_tools as nt
import mobility_tg_v2 as mob

MASS2EL = {1: "H", 12: "C", 14: "N", 16: "O", 32: "S"}


def type_elements(data_file):
    """{type: element} from the Masses section of a LAMMPS data file."""
    out, on = {}, False
    with open(data_file) as fh:
        for raw in fh:
            line = raw.split("#")[0].strip()
            if line == "Masses":
                on = True; continue
            if on:
                if not line:
                    continue
                p = line.split()
                if len(p) != 2 or not p[0].isdigit():
                    break
                out[int(p[0])] = MASS2EL[int(round(float(p[1])))]
    if not out:
        raise SystemExit(f"no Masses section in {data_file}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("opls_dir"); ap.add_argument("mlip_dir"); ap.add_argument("opls_data")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--traj", default="traj_opls_tg_seed{s}.lammpstrj")
    ap.add_argument("--out", default="mobility_tg_v2")
    ap.add_argument("--mlip-data", dest="mlip_data", default="cured_v2.data")
    a = ap.parse_args()

    comp_mlip = mob.species_of_atoms(a.mlip_dir)
    el_mlip = nt.read_data(os.path.join(a.mlip_dir, a.mlip_data)).el   # MLIP type map, read before the switch
    if len(el_mlip) != len(comp_mlip):
        raise SystemExit(f"{a.mlip_data}: {len(el_mlip)} atoms, build_info {len(comp_mlip)}")
    nt.TYPE2EL = type_elements(a.opls_data)          # iter_dump -> _finish looks this global up at call time
    res = {"run_dir": os.path.abspath(a.opls_dir), "force_field": "OPLS-AA", "mlip_dir": os.path.abspath(a.mlip_dir),
           "lags_ps": list(mob.LAGS_PS), "seeds": {}}
    for s in a.seeds:
        traj = os.path.join(a.opls_dir, a.traj.format(s=s))
        dat = os.path.join(a.opls_dir, f"tg_stepwise_seed{s}.dat")
        if not (os.path.exists(traj) and os.path.exists(dat)):
            print(f"seed {s}: missing {traj} or {dat}, skipped", flush=True); continue
        win = mob.plateau_windows(dat)
        bucket = {t: [] for t in win}
        comp = el = None
        nfr = 0
        for fr in nt.iter_dump(traj):
            nfr += 1
            if el is None:
                ncap = fr.n - len(comp_mlip)
                if ncap < 0 or np.any(fr.el[:len(comp_mlip)] != el_mlip):
                    raise SystemExit(f"{traj}: atoms 1..{len(comp_mlip)} do not match the MLIP element order")
                if np.any(fr.el[len(comp_mlip):] != "H"):
                    raise SystemExit(f"{traj}: atoms beyond the MLIP count are not all H (caps expected)")
                comp = np.concatenate([comp_mlip, np.array(["cap"] * ncap)])
                el = fr.el
                print(f"seed {s}: {fr.n} atoms = {len(comp_mlip)} MLIP + {ncap} cap H", flush=True)
            for t, (lo, hi) in win.items():
                if lo <= fr.step <= hi:
                    bucket[t].append(fr); break
        per = {}
        for t in sorted(bucket, reverse=True):
            frs = bucket[t]
            if len(frs) < 2:
                continue
            r = per[f"{t:.0f}"] = mob.analyse_window(frs, comp, el)
            print(f"seed {s} T {t:5.0f} K frames {len(frs)}  MSD20 PBD_C {r['msd_A2']['PBD_C'].get('20', float('nan')):.3f}"
                  f"  TAIC {r['msd_A2']['TAIC_heavy'].get('20', float('nan')):.3f} A2", flush=True)
            bucket[t] = None
        res["seeds"][str(s)] = per
        print(f"seed {s}: {nfr} frames read, {len(per)} plateaus analysed", flush=True)
    path = os.path.join(a.opls_dir, a.out + ".json")
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
