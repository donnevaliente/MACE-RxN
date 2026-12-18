#!/usr/bin/env python3
"""
cap_radicals_v2.py - put an H on every carbon radical of a cured box, so that the C=C conversion stays fixed during
the Tg runs (BPAGMA, conversion-controlled cure at 40 % and 60 %; residual radicals otherwise keep
reacting at T_hi, as in the DVB-PC Tg runs). This models termination by chain transfer / disproportionation
(both give a saturated chain end) without moving any heavy atom.

H position: 1.09 A from the radical carbon. For a 3-coordinate (sp2) carbon along the normal of its plane, on the
side with more room; otherwise opposite the sum of the bond vectors. New atoms get ids max_id+1... and type 1 (H).
With --ref, an augmented copy of the uncured reference is written too (new H placed next to its parent's reference
position), so tools that map atom ids to molecules (molecule_map) keep working.

Usage:  python cap_radicals_v2.py cure_v2_conv40.data --out bpagma_conv40_capped.data \
            --ref bpagma_init.data --ref-out bpagma_init_capped40.data
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import network_tools as nt  # noqa: E402

MASS = {1: 1.008, 2: 12.011, 3: 14.007, 4: 15.999}


def cap_direction(fr, G, c):
    nbr = list(G.neighbors(c))
    v = np.array([nt.mic(fr.x[j] - fr.x[c], fr.box) for j in nbr])
    if len(nbr) == 3:
        n = np.cross(v[1] - v[0], v[2] - v[0]); n /= np.linalg.norm(n)
        best = None
        for s in (1, -1):
            p = fr.x[c] + 1.09 * s * n
            d = np.linalg.norm(nt.mic(fr.x - p, fr.box), axis=1)
            d[[c] + nbr] = np.inf
            if best is None or d.min() > best[0]:
                best = (d.min(), s * n)
        return best[1], best[0]
    u = -v.sum(0)
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(v[0], [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    p = fr.x[c] + 1.09 * u
    d = np.linalg.norm(nt.mic(fr.x - p, fr.box), axis=1); d[[c] + nbr] = np.inf
    return u, d.min()


EL2TYPE = {"H": 1, "C": 2, "N": 3, "O": 4}


def write_data(path, fr, title):
    """atom_style atomic; Frame coordinates are already wrapped and shifted so the box starts at 0."""
    lo = np.zeros(3); hi = fr.box
    x = np.mod(fr.x, fr.box)
    with open(path, "w", newline="\n") as fh:
        fh.write(f"{title}\n\n{fr.n} atoms\n4 atom types\n\n")
        for k, ax in enumerate("xyz"):
            fh.write(f"{lo[k]:.10f} {hi[k]:.10f} {ax}lo {ax}hi\n")
        fh.write("\nMasses\n\n" + "".join(f"{t} {m}\n" for t, m in MASS.items()) + "\nAtoms # atomic\n\n")
        for i in range(fr.n):
            fh.write(f"{int(fr.ids[i])} {EL2TYPE[fr.el[i]]} {x[i, 0]:.8f} {x[i, 1]:.8f} {x[i, 2]:.8f}\n")


def add_atoms(fr, new_ids, pos):
    types = [EL2TYPE[e] for e in fr.el] + [1] * len(new_ids)
    return nt._finish(list(fr.ids) + list(new_ids), types, np.vstack([fr.x, np.array(pos).reshape(-1, 3)]).tolist(),
                      np.zeros(3), fr.box)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--out", required=True)
    ap.add_argument("--ref"); ap.add_argument("--ref-out")
    a = ap.parse_args()
    fr = nt.read_data(a.data); G = nt.build_bonds(fr)
    n_unp, rad, _, over = nt.unpaired_electrons(fr, G)
    rad = [int(r) for r in rad if fr.el[r] == "C"]
    other = n_unp - len(rad)
    start = int(fr.ids.max()) + 1
    new_ids, pos, dirs, closest = [], [], [], []
    for k, c in enumerate(rad):
        u, dmin = cap_direction(fr, G, c)
        new_ids.append(start + k); pos.append(fr.x[c] + 1.09 * u); dirs.append(u); closest.append(dmin)
    out = add_atoms(fr, new_ids, pos)
    write_data(a.out, out, f"cap_radicals_v2: {a.data} + {len(rad)} H caps")
    G2 = nt.build_bonds(out)
    n2, rad2, _, over2 = nt.unpaired_electrons(out, G2)
    print(f"radical carbons capped: {len(rad)} (non-carbon unpaired left alone: {other}); "
          f"closest contact of a new H to other atoms: {min(closest) if closest else float('nan'):.2f} A; "
          f"after capping: unpaired {n2}, over-coordinated {len(over2)} (before {len(over)})")
    if a.ref:
        ref = nt.read_data(a.ref)
        rpos = {int(i): k for k, i in enumerate(ref.ids)}
        rp = [ref.x[rpos[int(fr.ids[c])]] + 1.09 * u for c, u in zip(rad, dirs)]
        rout = add_atoms(ref, new_ids, rp)
        write_data(a.ref_out, rout, f"cap_radicals_v2: reference {a.ref} + {len(rad)} H caps")
        print(f"augmented reference -> {a.ref_out}")


if __name__ == "__main__":
    main()
