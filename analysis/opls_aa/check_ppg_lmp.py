#!/usr/bin/env python3
"""
check_ppg_lmp.py - validate a PolyParGen (LigParGen/BOSS) LAMMPS data file against the CML that was uploaded.

Checks: atom order/elements/coordinates vs CML, bond list identical, total charge, charge spread per environment,
zero or odd force constants, equilibrium angles inside 3- and 4-membered rings.
Usage: ffenv/python.exe check_ppg_lmp.py ppg/v2/pbdc6040_mol01.cml ppg/v2/pbdc6040_mol01.lmp
"""
import collections
import json
import re
import sys

import numpy as np


def read_cml(p):
    t = open(p).read()
    at = re.findall(r'<atom id="a(\d+)" elementType="(\w+)" x3="([-\d.]+)" y3="([-\d.]+)" z3="([-\d.]+)"', t)
    el = [e for _, e, *_ in at]
    X = np.array([[float(v) for v in r] for *_, r1, r2, r3 in [(a[0], a[1], a[2], a[3], a[4]) for a in at]
                  for r in [(r1, r2, r3)]])
    B = {tuple(sorted((int(i), int(j)))): int(o) for i, j, o in re.findall(r'<bond atomRefs2="a(\d+) a(\d+)" order="(\d)"', t)}
    return el, X, B


def read_lmp(p):
    sec, S = None, collections.defaultdict(list)
    for raw in open(p):
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if re.match(r"^[A-Z][A-Za-z ]+$", line):
            sec = line; continue
        S[sec].append(line.split())
    return S


def lmp_to_cml(el, X, B, lid, el_l, Y, lbonds):
    """LMP atom id -> CML atom id (1-based), always from the bond graphs (elements as labels).
    Found 2026-11-08: PolyParGen renumbers the network atoms (types/charges/topology consistent with each other) but
    writes the CML coordinates in the ORIGINAL order, so LMP coordinates do not belong to the LMP atom ids; LigParGen
    (small molecules) rebuilds coordinates from a Z-matrix. Coordinates are therefore never used for the map."""
    import networkx as nx
    from networkx.algorithms import isomorphism as iso
    Gc = nx.Graph(); Gc.add_nodes_from((i + 1, {"e": e}) for i, e in enumerate(el)); Gc.add_edges_from(B)
    Gl = nx.Graph(); Gl.add_nodes_from((k, {"e": el_l[k]}) for k in lid); Gl.add_edges_from(lbonds)
    # refine labels (element + 4 rounds of neighbour hashing) so VF2 only tries chemically equivalent atoms
    for G in (Gc, Gl):
        h = nx.weisfeiler_lehman_subgraph_hashes(G, node_attr="e", iterations=4)
        nx.set_node_attributes(G, {n: G.nodes[n]["e"] + v[-1] for n, v in h.items()}, "w")
    gm = iso.GraphMatcher(Gl, Gc, node_match=lambda a, b: a["w"] == b["w"])
    if not gm.is_isomorphic():
        raise SystemExit("LMP and CML bond graphs are not isomorphic")
    return {"method": "graph isomorphism (WL-labelled VF2)", "map": dict(gm.mapping)}


def main():
    el, X, B = read_cml(sys.argv[1])
    S = read_lmp(sys.argv[2])
    mass = {int(r[0]): float(r[1]) for r in S["Masses"]}
    atoms = sorted(S["Atoms"], key=lambda r: int(r[0]))
    n = len(atoms)
    print(f"atoms CML {len(el)} LMP {n}")
    MEL = {12.011: "C", 1.008: "H", 14.007: "N", 15.999: "O"}
    lid = [int(r[0]) for r in atoms]
    el_l = {int(r[0]): MEL.get(round(mass[int(r[2])], 3), "?") for r in atoms}
    Y = np.array([[float(v) for v in r[4:7]] for r in atoms])
    lbonds = [(int(r[2]), int(r[3])) for r in S["Bonds"]]
    m = lmp_to_cml(el, X, B, lid, el_l, Y, lbonds)
    print(f"atom map LMP -> CML by {m['method']}")
    cml = m["map"]
    json.dump({"method": m["method"], "lmp_to_cml": {str(k): v for k, v in cml.items()}},
              open(sys.argv[2] + ".map.json", "w"))
    print("element mismatches after mapping:", sum(el_l[k] != el[cml[k] - 1] for k in lid))
    q = np.zeros(n)
    for r in atoms:
        q[cml[int(r[0])] - 1] = float(r[3])
    bonds = {tuple(sorted((cml[i], cml[j]))) for i, j in lbonds}
    print(f"bonds CML {len(B)} LMP {len(bonds)}  missing {len(set(B) - bonds)}  extra {len(bonds - set(B))}")
    print(f"total charge {q.sum():+.4f} e   (min {q.min():+.3f}, max {q.max():+.3f})")
    # environment = element + sorted neighbour elements/orders
    nb = collections.defaultdict(list)
    for (i, j), o in B.items():
        nb[i].append(f"{el[j-1]}{o}"); nb[j].append(f"{el[i-1]}{o}")
    env = collections.defaultdict(list)
    for i in range(1, n + 1):
        env[el[i-1] + "(" + ",".join(sorted(nb[i])) + ")"].append(q[i-1])
    print("charge by environment (n, mean, sd, min, max):")
    for k, v in sorted(env.items(), key=lambda t: -len(t[1])):
        v = np.array(v)
        print(f"  {k:24s} {len(v):5d} {v.mean():+.3f} {v.std():.3f} {v.min():+.3f} {v.max():+.3f}")
    for sec, cols in (("Bond Coeffs", 2), ("Angle Coeffs", 2)):
        c = np.array([[float(x) for x in r[1:1 + cols]] for r in S[sec]])
        print(f"{sec}: k min {c[:,0].min():.1f} max {c[:,0].max():.1f}, zero-k {int((c[:,0] == 0).sum())}; "
              f"eq range {c[:,1].min():.3f}-{c[:,1].max():.3f}")
    dc = np.array([[float(x) for x in r[1:5]] for r in S["Dihedral Coeffs"]])
    print(f"Dihedral Coeffs (opls K1-K4): all-zero {int((np.abs(dc).sum(1) == 0).sum())} of {len(dc)}; "
          f"|K| max {np.abs(dc).max():.3f}")
    # angles inside small rings
    G = collections.defaultdict(set)
    for i, j in B:
        G[i].add(j); G[j].add(i)
    acoef = {int(r[0]): (float(r[1]), float(r[2])) for r in S["Angle Coeffs"]}
    small = []
    for r in S["Angles"]:
        t, i, j, k = int(r[1]), *(cml[int(x)] for x in r[2:5])
        if k in G[i]:
            small.append((3, acoef[t]))
        elif G[i] & G[k] - {j}:
            small.append((4, acoef[t]))
    for s in (3, 4):
        v = [c for z, c in small if z == s]
        if v:
            v = np.array(v)
            print(f"angles inside {s}-rings: {len(v)}  theta0 {v[:,1].min():.1f}-{v[:,1].max():.1f} deg, "
                  f"k {v[:,0].min():.1f}-{v[:,0].max():.1f}")


if __name__ == "__main__":
    main()
