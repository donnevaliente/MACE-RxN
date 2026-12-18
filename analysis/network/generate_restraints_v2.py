#!/usr/bin/env python3
"""
generate_restraints_v2.py - restraint-steered radical cure, version 2.

What changed vs generate_iterative_restraints.py / generate_dvbpc_restraints.py
  1. Gentle pull-in. Old: `fix restrain bond a b 1.5 2.5 1.54` -> r0 = 1.54 A from step 0, so a pair
     at 5 A stores ~30 eV and dumps it into a few atoms (cycle 3 of PBD-TAIC hit 687 K and broke
     10 C=C/conjugated C-C bonds). New: r0 ramps from the current distance to 1.54 A and K from
     0.1 to 2.0 eV/A^2 over ONE run (restraints_pull.lammps), then a short constant hold
     (restraints_hold.lammps).
  2. Loops are allowed. Old pass 1 only accepted pairs that joined two different clusters
     (union-find), which builds a tree: the DVB-PC 40/60 'gel = 99.99%' is one finite molecule
     that never wraps through the periodic box. New: pairs inside the same cluster are accepted
     when they belong to different original molecules and are >= 6 bonds apart, so the network
     closes loops and percolates.
  3. Chemistry from a Kekule matching (network_tools.unpaired_electrons), not from C-C lengths:
     radicals = unpaired electrons; acceptors = carbons of non-aromatic C=C; each C=C is attacked
     at most once per cycle; terminal =CH2 preferred (anti-Markovnikov addition).
  4. Stop criterion on the PERCOLATING mass fraction and wrap dimension, printed in RESULT.

Usage
  python generate_restraints_v2.py current.data --system pbd_taic --ref pbd_taic_init.data
  python generate_restraints_v2.py current.data --system dvbpc --ref dvbpc_box.data --report-only
"""
from __future__ import annotations

import argparse
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import network_tools as nt  # noqa: E402

LABEL = {"pbd_taic": lambda f: "TAIC" if f.get("N") else "PBD",
         "dvbpc": lambda f: "BIG" if f.get("N") else "DVB",
         "bpagma": lambda f: "BPAGMA",
         # more radical systems for the Tg validation
         "vinylester": lambda f: "BISGMA" if f.get("O") else "STY",
         "bisgma_tegdma": lambda f: "BISGMA" if f.get("C", 0) >= 29 else "TEGDMA"}
TERMINAL_ONLY = ("bpagma", "vinylester", "bisgma_tegdma")   # (meth)acrylates and styrene add at the =CH2 end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--system", choices=LABEL, required=True)
    ap.add_argument("--ref", required=True, help="uncured reference data file (molecule ids)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=30)
    ap.add_argument("--dmax", type=float, default=4.5, help="max C...C distance to restrain (A)")
    ap.add_argument("--min-sep", type=int, default=6, help="min bond separation for loop closures")
    ap.add_argument("--k-start", type=float, default=0.1)
    ap.add_argument("--k-stop", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-rr", action="store_true",
                    help="propagation only: no radical-radical pairs (BPAGMA, conversion-controlled "
                         "cure; with few radicals, coupling would use them up before the target C=C conversion)")
    ap.add_argument("--terminal-only", action="store_true",
                    help="C=C acceptors only at a terminal =CH2 (methacrylates; default for --system bpagma)")
    a = ap.parse_args()
    if a.system in TERMINAL_ONLY:
        a.terminal_only = True

    fr = nt.read_data(a.data)
    G = nt.build_bonds(fr)
    ref = nt.read_data(a.ref)
    mol, labels = nt.molecule_map(ref, nt.build_bonds(ref), LABEL[a.system])
    mol_of_id = dict(zip(ref.ids.tolist(), mol.tolist()))
    molv = np.array([mol_of_id[int(i)] for i in fr.ids])
    species = np.array([labels[m] for m in molv])

    clusters = nt.percolation(fr, G)
    total = fr.mass.sum()
    cl_of = np.empty(fr.n, int)
    for k, c in enumerate(clusters):
        cl_of[c["nodes"]] = k
    gel_largest = clusters[0]["mass"] / total
    perc = sum(c["mass"] for c in clusters if c["wrap_dim"] > 0) / total
    wdim = max(c["wrap_dim"] for c in clusters)
    n_unp, rad, pi, over = nt.unpaired_electrons(fr, G)
    aro = nt.aromatic_atoms(fr, G)
    vinyl_pairs = [(i, j) for i, j in pi if fr.el[i] == "C" and fr.el[j] == "C" and not (i in aro and j in aro)]
    print(f"RESULT gel={perc:.4f} largest={gel_largest:.4f} wrapdim={wdim} clusters={len(clusters)} "
          f"radicals={n_unp} vinyls={len(vinyl_pairs)} overcoord={len(over)} density={fr.density:.4f}")
    if a.report_only:
        return

    rad = set(int(i) for i in rad if fr.el[i] == "C")
    acc = {}  # acceptor carbon -> its C=C partner
    for i, j in vinyl_pairs:
        acc[i] = j; acc[j] = i
    nH = lambda i: sum(1 for n in G.neighbors(i) if fr.el[n] == "H")

    from scipy.spatial import cKDTree
    tree = cKDTree(fr.x, boxsize=fr.box)
    cand = []
    for r in rad:
        for b in tree.query_ball_point(fr.x[r], a.dmax):
            if b == r or G.has_edge(r, b) or fr.el[b] != "C":
                continue
            is_rad = b in rad
            if is_rad and a.no_rr:
                continue
            if a.terminal_only and not is_rad and nH(b) < 2:
                continue   # methacrylates add at the =CH2 end (head-to-tail); never at the substituted carbon
            if not (is_rad or b in acc):
                continue
            if is_rad and b < r:
                continue  # count radical-radical pairs once
            same_mol = molv[r] == molv[b]
            if same_mol:
                continue
            d = float(np.linalg.norm(nt.mic(fr.x[b] - fr.x[r], fr.box)))
            if d < 1.9:
                continue
            same_cl = cl_of[r] == cl_of[b]
            if same_cl:
                try:
                    if nx.shortest_path_length(G, r, b) < a.min_sep:
                        continue
                except nx.NetworkXNoPath:
                    pass
            score = d
            score -= 0.30 if species[r] != species[b] else 0.0     # hetero crosslink
            score -= 0.25 if not same_cl else 0.0                    # grow the gel
            score -= 0.15 if (not is_rad and nH(b) >= 2) else 0.0    # terminal =CH2
            score -= 0.20 if is_rad else 0.0                         # coupling
            cand.append((score, d, r, b, "RR" if is_rad else "RV", bool(same_cl)))
    cand.sort()
    used, used_pi, pairs = set(), set(), []
    for score, d, r, b, kind, loop in cand:
        if len(pairs) >= a.max_pairs:
            break
        if r in used or b in used:
            continue
        if kind == "RV":
            key = tuple(sorted((b, acc[b])))
            if key in used_pi:
                continue
            used_pi.add(key)
        used.update((r, b))
        pairs.append((int(fr.ids[r]), int(fr.ids[b]), d, kind, loop, species[r], species[b]))

    with open("restraints_pull.lammps", "w") as f1, open("restraints_hold.lammps", "w") as f2, \
            open("unfix_restraints_pull.lammps", "w") as u1, open("unfix_restraints_hold.lammps", "w") as u2:
        for k, (i, j, d, kind, loop, si, sj) in enumerate(pairs, 1):
            tag = f"{kind} {si}-{sj} d0={d:.2f} {'loop' if loop else 'bridge'}"
            f1.write(f"fix rp_{k} all restrain bond {i} {j} {a.k_start} {a.k_stop} {d:.3f} 1.54  # {tag}\n")
            f1.write(f"fix_modify rp_{k} energy yes\n")
            u1.write(f"unfix rp_{k}\n")
            f2.write(f"fix rh_{k} all restrain bond {i} {j} {a.k_stop} {a.k_stop} 1.54  # {tag}\n")
            f2.write(f"fix_modify rh_{k} energy yes\n")
            u2.write(f"unfix rh_{k}\n")
        if not pairs:   # keep LAMMPS include files valid
            for fh in (f1, f2, u1, u2):
                fh.write("# no pairs\n")
    n_loop = sum(p[4] for p in pairs)
    print(f"Wrote {len(pairs)} restraints ({n_loop} loop-closing, {len(pairs)-n_loop} bridging; "
          f"{sum(p[3]=='RR' for p in pairs)} radical-radical)")


if __name__ == "__main__":
    main()
