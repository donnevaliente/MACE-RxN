#!/usr/bin/env python3
"""opls_monomer_check.py - which atoms of each monomer does foyer OPLS-AA fail to type? (diagnostic only)
Usage: ffenv/python.exe opls_monomer_check.py mol1.xyz [mol2.xyz ...]"""
import collections
import os
import sys

import networkx as nx
import numpy as np
import parmed as pmd
from foyer import Forcefield

CUT = {("C", "C"): 1.75, ("C", "H"): 1.25, ("C", "N"): 1.6, ("C", "O"): 1.6, ("H", "N"): 1.15, ("H", "O"): 1.1,
       ("N", "N"): 1.55, ("N", "O"): 1.5, ("O", "O"): 1.55, ("H", "H"): 0.0}
Z = {"H": 1, "C": 6, "N": 7, "O": 8}
ff = Forcefield(name="oplsaa")

import foyer.atomtyper as _at  # noqa: E402


def _tolerant_resolve(topology_graph, typemap):
    """Like foyer's resolver, but records failures instead of raising (diagnostic)."""
    for _, atom in typemap.items():
        t = list(atom["whitelist"] - atom["blacklist"])
        atom["atomtype"] = t[0] if len(t) == 1 else None
        atom["candidates"] = t


_at._resolve_atomtypes = _tolerant_resolve


def read_xyz(p):
    L = [l.split() for l in open(p) if l.strip()]
    n = int(L[0][0]); el = [r[0].capitalize() for r in L[2:2 + n]]
    return el, np.array([[float(v) for v in r[1:4]] for r in L[2:2 + n]])


for path in sys.argv[1:]:
    el, x = read_xyz(path)
    G = nx.Graph(); G.add_nodes_from(range(len(el)))
    for i in range(len(el)):
        for j in range(i + 1, len(el)):
            if np.linalg.norm(x[i] - x[j]) <= CUT[tuple(sorted((el[i], el[j])))]:
                G.add_edge(i, j)
    s = pmd.Structure()
    for i, e in enumerate(el):
        a = pmd.Atom(name=e, atomic_number=Z[e]); a.xx, a.xy, a.xz = x[i]
        s.add_atom(a, resname="MOL", resnum=0)
    for i, j in G.edges():
        s.bonds.append(pmd.Bond(s.atoms[i], s.atoms[j]))
    tm = ff.run_atomtyping(s, use_residue_map=False)
    bad = collections.Counter(); good = collections.Counter()
    for i in range(len(el)):
        t = tm.get(i, {}).get("atomtype")
        env = el[i] + str(G.degree(i)) + "(" + "".join(sorted(el[j] for j in G.neighbors(i))) + ")"
        if t:
            good[f"{t}:{env}"] += 1
        else:
            bad[env + " candidates=" + ",".join(sorted(tm.get(i, {}).get("candidates", [])))] += 1
    print(f"== {os.path.basename(path)}  atoms {len(el)}  untyped {sum(bad.values())}")
    for k, v in bad.most_common():
        print(f"   UNTYPED {v:3d} x {k}")
    for k, v in sorted(good.items()):
        print(f"   ok {v:3d} x {k}")
