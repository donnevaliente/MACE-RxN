#!/usr/bin/env python3
"""
thiolene_restraints_v2.py - restraint-steered TOPOLOGICAL thiol-ene cure (option 1).
The radical thiyl steps failed the DFT check, so no radicals are simulated. Each reacting pair is driven to the
closed-shell step-growth product in one cure cycle (lammps/in.cure_step_v2, ELEM="H C N O S"):
    R-S-H  +  CH2=CR'R''   ->   R-S-CH2-CHR'R''        (anti-Markovnikov, as the radical mechanism gives)
with two restraints per pair: S...C1 (the =CH2 carbon) -> 1.82 A and H(S)...C2 (the other alkene carbon) -> 1.10 A.
Taking the H from the same thiol gives the same network as the real chain transfer (H atoms are indistinguishable).
Pairs: thiol S (one H, one C) to a non-aromatic C=C =CH2 carbon within --dmax, each S and each ene once per cycle,
closest first; pairs on the same molecule or fewer than --min-sep bonds apart in the current network are skipped
(no 5-endo ring on the thiol's own vinyl ether). --report-only prints one RESULT line:
    RESULT sh=<thiol S-H left> vinyls=<C=C left> radicals=<n> overcoord=<n> gel=<perc. fraction> largest=..
           wrapdim=.. clusters=.. density=<real-mass g/cm3>
Usage: python thiolene_restraints_v2.py current.data --ref thiolene_init.data [--max-pairs 30] [--dmax 6.0]
"""
import argparse
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import network_tools as nt  # noqa: E402

R_SC, R_CH = 1.82, 1.10


def thiols(fr, G):
    """thiol S -> its H (S with exactly one H and one C neighbour; the thiocarbamate S has two C)."""
    out = {}
    for i in G:
        if fr.el[i] != "S":
            continue
        nb = list(G[i]); h = [j for j in nb if fr.el[j] == "H"]; c = [j for j in nb if fr.el[j] == "C"]
        if len(h) == 1 and len(c) == 1 and len(nb) == 2:
            out[i] = h[0]
    return out


def enes(fr, G):
    """non-aromatic C=C as (C1 = the CH2 end, C2 = the other carbon)."""
    _, _, pi, _ = nt.unpaired_electrons(fr, G)
    arom = nt.aromatic_atoms(fr, G)
    out = []
    for i, j in pi:
        if fr.el[i] != "C" or fr.el[j] != "C" or i in arom or j in arom:
            continue
        nh = {k: sum(fr.el[m] == "H" for m in G[k]) for k in (i, j)}
        c1 = max((i, j), key=lambda k: nh[k])
        if nh[c1] == 2:
            out.append((c1, j if c1 == i else i))
    return out


def report(fr, G):
    nrad, _, pi, _ = nt.unpaired_electrons(fr, G)
    over = sum(1 for i in G if G.degree(i) > nt.VALENCE[fr.el[i]])
    perc = nt.percolation(fr, G)          # sorted by mass, largest first
    mass = fr.mass.sum()
    gel = sum(c["mass"] for c in perc if c["wrap_dim"] > 0) / mass
    return {"sh": len(thiols(fr, G)), "vinyls": len(enes(fr, G)), "radicals": int(nrad), "overcoord": over,
            "gel": round(gel, 4), "largest": round(perc[0]["mass"] / mass, 4),
            "wrapdim": int(max(c["wrap_dim"] for c in perc)), "clusters": len(perc),
            "density": round(fr.density, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--ref", required=True)
    ap.add_argument("--max-pairs", type=int, default=30)
    ap.add_argument("--dmax", type=float, default=6.0, help="max S...CH2 distance (A)")
    ap.add_argument("--min-sep", type=int, default=6)
    ap.add_argument("--k-start", type=float, default=0.1); ap.add_argument("--k-stop", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    fr = nt.read_data(a.data); G = nt.build_bonds(fr)
    if a.report_only:
        r = report(fr, G)
        print("RESULT " + " ".join(f"{k}={v}" for k, v in r.items()))
        return
    ref = nt.read_data(a.ref)
    mol, _ = nt.molecule_map(ref, nt.build_bonds(ref))
    S = thiols(fr, G); C = enes(fr, G)
    cand = []
    for s in S:
        for c1, c2 in C:
            d = float(np.linalg.norm(nt.mic(fr.x[c1] - fr.x[s], fr.box)))
            if d > a.dmax:
                continue
            if mol[s] == mol[c1]:
                continue
            try:
                if nx.shortest_path_length(G, s, c1) < a.min_sep:
                    continue
            except nx.NetworkXNoPath:
                pass
            cand.append((d, s, c1, c2))
    rng = np.random.default_rng(a.seed)
    cand.sort(key=lambda t: (round(t[0], 2), rng.random()))
    used, pairs = set(), []
    for d, s, c1, c2 in cand:
        if s in used or c1 in used or c2 in used:
            continue
        used |= {s, c1, c2}; pairs.append((d, s, c1, c2))
        if len(pairs) >= a.max_pairs:
            break
    ids = fr.ids
    with open("restraints_pull.lammps", "w") as f1, open("restraints_hold.lammps", "w") as f2, \
            open("unfix_restraints_pull.lammps", "w") as u1, open("unfix_restraints_hold.lammps", "w") as u2:
        k = 0
        for d, s, c1, c2 in pairs:
            h = S[s]
            dh = float(np.linalg.norm(nt.mic(fr.x[c2] - fr.x[h], fr.box)))
            for (i, j, d0, r0, tag) in ((s, c1, d, R_SC, "S-C1"), (h, c2, dh, R_CH, "H-C2")):
                k += 1
                f1.write(f"fix rp_{k} all restrain bond {ids[i]} {ids[j]} {a.k_start} {a.k_stop} {d0:.3f} {r0}  # {tag}\n")
                f1.write(f"fix_modify rp_{k} energy yes\n"); u1.write(f"unfix rp_{k}\n")
                f2.write(f"fix rh_{k} all restrain bond {ids[i]} {ids[j]} {a.k_stop} {a.k_stop} {r0}  # {tag}\n")
                f2.write(f"fix_modify rh_{k} energy yes\n"); u2.write(f"unfix rh_{k}\n")
        if not pairs:
            for fh in (f1, f2, u1, u2):
                fh.write("# no pairs\n")
    dd = [p[0] for p in pairs]
    print(f"Wrote {len(pairs)} thiol-ene pairs ({2 * len(pairs)} restraints) from {len(S)} SH, {len(C)} C=C, "
          f"{len(cand)} candidates within {a.dmax} A; S...C1 {min(dd, default=0):.2f}-{max(dd, default=0):.2f} A")


if __name__ == "__main__":
    main()
