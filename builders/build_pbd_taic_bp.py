#!/usr/bin/env python3
"""
build_pbd_taic_bp.py - PBD:TAIC box at a weight ratio WITH intact benzophenone (BP), for the gen 5.3 production
runs that are compared with the experiments:
  * PBD:TAIC 60:40 and 70:30 wt, ~3 wt% BP of the total mass.
  * BP is placed as intact ground-state molecules (the MLIP cannot represent triplet BP; S0 BP is fine).
  * Initiation is not simulated (photo-initiation is far slower than MD): radicals are pre-seeded on PBD and TAIC
    exactly as in build_pbd_taic_wt.py (same radical variants and fractions), so the method matches earlier builds.

Same packing as build_pbd_taic_wt.py (random orientation, low-density cubic box, min heavy-atom distance 2.0 A);
submit_init_v2.sh then compresses it to L_target (0.92 g/cm3).

Usage (in a folder holding pbd_1/pbd_m1/pbd_2/taic_1/taic_2/taic_3/bp_monomer.xyz):
  python build_pbd_taic_bp.py --wt-pbd 0.60 --wt-bp 0.03 [--total 90] [--box 50] [--seed 7]
"""
import argparse
import json

import numpy as np
from scipy.spatial import cKDTree

MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999}
TYPE = {"H": 1, "C": 2, "N": 3, "O": 4}
PBD = {"pbd_1.xyz": 0.22, "pbd_m1.xyz": 0.22, "pbd_2.xyz": 0.56}
TAIC = {"taic_1.xyz": 0.18, "taic_2.xyz": 0.37, "taic_3.xyz": 0.45}
RAD = {"pbd_1.xyz": 1, "pbd_m1.xyz": 1, "pbd_2.xyz": 2, "taic_1.xyz": 1, "taic_2.xyz": 2, "taic_3.xyz": 3}
BP = "bp_monomer.xyz"


def read_xyz(p):
    L = [l.split() for l in open(p) if l.strip()]
    n = int(L[0][0])
    el = [r[0].capitalize() for r in L[2:2 + n]]
    x = np.array([[float(v) for v in r[1:4]] for r in L[2:2 + n]])
    return el, x - x.mean(0)


def mw(el):
    return sum(MASS[e] for e in el)


def rand_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wt-pbd", type=float, required=True, help="PBD weight fraction of PBD+TAIC (0.60, 0.70)")
    ap.add_argument("--wt-bp", type=float, default=0.03, help="BP weight fraction of the TOTAL mass")
    ap.add_argument("--total", type=int, default=90, help="PBD + TAIC molecules (as the earlier builds)")
    ap.add_argument("--box", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="pbd_taic_bp_init.data")
    ap.add_argument("--pbd-species", default=None,
                    help="pbd_species.json from make_pbd_oligomers.py (real PBD); default: the old 3 PBD species")
    a = ap.parse_args()
    global PBD
    if a.pbd_species:
        sp = json.load(open(a.pbd_species))
        PBD = {f: v["fraction"] for f, v in sp.items()}
        RAD.update({f: v["radicals"] for f, v in sp.items()})
    mols = {f: read_xyz(f) for f in list(PBD) + list(TAIC) + [BP]}
    assert sorted(mols[BP][0]) == sorted(["C"] * 13 + ["H"] * 10 + ["O"]), "bp_monomer.xyz is not C13H10O"
    mw_pbd = sum(PBD[f] * mw(mols[f][0]) for f in PBD)
    mw_taic = sum(TAIC[f] * mw(mols[f][0]) for f in TAIC)
    n_pbd_mol = a.wt_pbd / mw_pbd; n_taic_mol = (1 - a.wt_pbd) / mw_taic
    n_pbd = int(round(a.total * n_pbd_mol / (n_pbd_mol + n_taic_mol))); n_taic = a.total - n_pbd
    counts = {}
    for grp, n in ((PBD, n_pbd), (TAIC, n_taic)):
        fs = list(grp); c = [int(round(n * grp[f])) for f in fs]; c[-1] = n - sum(c[:-1])
        counts.update(dict(zip(fs, c)))
    m_pbd = sum(counts[f] * mw(mols[f][0]) for f in PBD); m_taic = sum(counts[f] * mw(mols[f][0]) for f in TAIC)
    mw_bp = mw(mols[BP][0])
    n_bp = max(1, int(round(a.wt_bp / (1 - a.wt_bp) * (m_pbd + m_taic) / mw_bp)))
    counts[BP] = n_bp
    m_bp = n_bp * mw_bp

    rng = np.random.default_rng(a.seed)
    order = [f for f in counts for _ in range(counts[f])]
    rng.shuffle(order)
    order = sorted(order, key=lambda f: list(counts).index(f))   # keep species blocks contiguous (like packmol)
    E, X = [], []
    for f in order:
        el, x0 = mols[f]
        for _ in range(20000):
            x = x0 @ rand_rot(rng).T + rng.uniform(0, a.box, 3)
            x %= a.box
            if X:
                tree = cKDTree(np.array(X), boxsize=a.box)
                if tree.query(x, k=1)[0].min() < 2.0:
                    continue
            E += el; X += list(x); break
        else:
            raise RuntimeError("could not place molecule; increase --box")
    X = np.array(X)
    total_mass = m_pbd + m_taic + m_bp
    with open(a.out, "w", newline="\n") as fh:
        fh.write(f"PBD:TAIC {a.wt_pbd*100:.0f}:{(1-a.wt_pbd)*100:.0f} wt + {n_bp} BP ({100*m_bp/total_mass:.2f} wt%)"
                 f" (H=1 C=2 N=3 O=4)\n\n{len(E)} atoms\n4 atom types\n\n")
        for d in "xyz":
            fh.write(f"0.0 {a.box} {d}lo {d}hi\n")
        fh.write("\nMasses\n\n1 1.008\n2 12.011\n3 14.007\n4 15.999\n\nAtoms # atomic\n\n")
        for i, (e, p) in enumerate(zip(E, X), 1):
            fh.write(f"{i} {TYPE[e]} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
    L_target = (total_mass / 6.02214076e23 / 0.92 * 1e24) ** (1 / 3)   # box edge at 0.92 g/cm3
    info = {"counts": counts, "n_pbd": n_pbd, "n_taic": n_taic, "n_bp": n_bp, "atoms": len(E),
            "wt_pbd_of_resin_pct": round(100 * m_pbd / (m_pbd + m_taic), 2),
            "wt_taic_of_resin_pct": round(100 * m_taic / (m_pbd + m_taic), 2),
            "wt_bp_of_total_pct": round(100 * m_bp / total_mass, 2),
            "wt_total_pct_pbd_taic_bp": [round(100 * m / total_mass, 2) for m in (m_pbd, m_taic, m_bp)],
            "mass_amu": round(total_mass, 2),
            "radicals_seeded": sum(RAD[f] * counts[f] for f in RAD),
            "L_target_0p92_A": round(L_target, 2), "seed": a.seed}
    json.dump(info, open("build_info.json", "w"), indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
