#!/usr/bin/env python3
"""
composition_v2.py - is there PBD-rich / TAIC-rich segregation in the PBD-TAIC boxes? (PI review B2, 2026-12-02)

For every heavy atom of PBD (or TAIC), the heavy atoms of OTHER original molecules within a sphere of radius R are
counted; the local fraction of the same component, divided by its fraction among all heavy atoms, is the
enrichment E(R). E = 1 is random mixing at that scale, E > 1 segregation. Computed for the uncured, equilibrated
mixture and for the cured network of each formulation (same atoms, same box size within a few %), so the change
on curing is visible even though a finite box and chain packing bias the absolute value. Molecule identity comes
from the species blocks of build_info.json (atoms are written molecule by molecule in build order).

Local:  ../../.venv/Scripts/python.exe composition_v2.py </dev/null   -> results/composition_v2.json
"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import network_tools as nt
from mobility_tg_v2 import xyz_natoms

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = {"PBD-TAIC 60:40": "../pbd_taic_gen53/pbdc6040bp", "PBD-TAIC 70:30": "../pbd_taic_gen53/pbdc7030bp"}
RADII = (5.0, 7.5, 10.0, 12.5)


def labels(run):
    info = json.load(open(os.path.join(run, "build_info.json")))
    comp, mol, m = [], [], 0
    for f, n in info["counts"].items():
        kind = "PBD" if f.startswith("pbd") else "TAIC" if f.startswith("taic") else "BP" if f.startswith("bp") else "other"
        na = xyz_natoms(os.path.join(run, f))
        for _ in range(n):
            comp += [kind] * na; mol += [m] * na; m += 1
    return np.array(comp), np.array(mol)


def enrichment(fr, comp, mol):
    heavy = fr.el != "H"
    idx = np.where(heavy)[0]
    x, c, mo = fr.x[idx], comp[idx], mol[idx]
    tree = cKDTree(x, boxsize=fr.box)
    out = {}
    for R in RADII:
        nb = tree.query_ball_point(x, R)
        res = {}
        for k in ("PBD", "TAIC"):
            glob = np.mean(c == k)
            loc = []
            for i in np.where(c == k)[0]:
                j = np.array([q for q in nb[i] if mo[q] != mo[i]], int)
                if len(j):
                    loc.append(np.mean(c[j] == k))
            res[k] = round(float(np.mean(loc) / glob), 3)
        out[f"{R:g}"] = res
    return out


def main():
    out = {}
    for name, rel in RUNS.items():
        run = os.path.join(HERE, rel)
        comp, mol = labels(run)
        r = {}
        for state, f in (("uncured (equilibrated)", "pbd_taic_bp_equil.data"), ("cured", "cured_v2.data")):
            fr = nt.read_data(os.path.join(run, f))
            if fr.n != len(comp):
                raise SystemExit(f"{f}: {fr.n} atoms vs {len(comp)} labels")
            r[state] = enrichment(fr, comp, mol)
        out[name] = r
        for state, e in r.items():
            print(f"{name:15s} {state:22s} " + "  ".join(f"R={R}: PBD {v['PBD']:.3f} TAIC {v['TAIC']:.3f}" for R, v in e.items()))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "composition_v2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
