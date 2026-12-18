#!/usr/bin/env python3
"""
opls_type_check.py - can foyer's OPLS-AA type an MLIP-cured network? (Phase 5, argument E)

Reads a LAMMPS data file (atom_style atomic, 1=H 2=C 3=N 4=O), perceives bonds and radicals with
analysis_v2/network_tools.py, caps every unpaired electron with H (OPLS-AA has no radical types), types all atoms
with foyer OPLS-AA, and reports: type counts, atoms that could not be typed, missing bonded parameters, net charge.
Nothing is written except a JSON report.

Usage: ffenv/python.exe opls_type_check.py cured_v2.data [--out report.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_v2"))
import network_tools as nt  # noqa: E402

Z = {"H": 1, "C": 6, "N": 7, "O": 8}


def cap_radicals(fr, G):
    """Add one H per unpaired electron, 1.09 A from the radical atom, pointing away from its neighbours."""
    n_unp, rad, pi, over = nt.unpaired_electrons(fr, G)
    if len(over):
        raise SystemExit(f"{len(over)} over-coordinated atoms - fix the structure first")
    deficit = nt.valence_deficit(fr, G)
    matched = collections.Counter()
    for a, b in pi:
        matched[a] += 1; matched[b] += 1
    new_x, new_parent = [], []
    for i in range(fr.n):
        k = deficit[i] - matched[i]
        if k <= 0:
            continue
        nb = list(G.neighbors(i))
        d = np.array([nt.mic(fr.x[j] - fr.x[i], fr.box) for j in nb]) if nb else np.zeros((0, 3))
        v = -d.sum(0) if len(d) else np.array([1.0, 0, 0])
        if np.linalg.norm(v) < 0.3 and len(d) >= 2:          # planar: use the plane normal
            v = np.cross(d[0], d[1])
        v = v / np.linalg.norm(v)
        for s in range(k):
            w = v if s == 0 else -v
            new_x.append((fr.x[i] + 1.09 * w) % fr.box); new_parent.append(i)
    return n_unp, np.array(new_x).reshape(-1, 3), new_parent, pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import parmed as pmd
    from foyer import Forcefield

    fr = nt.read_data(a.data)
    G = nt.build_bonds(fr)
    n_unp, hx, hpar, pi = cap_radicals(fr, G)
    n0 = fr.n
    el = list(fr.el) + ["H"] * len(hx)
    s = pmd.Structure()
    comp = {}
    import networkx as nx
    Gc = G.copy()
    for k, p in enumerate(hpar):
        Gc.add_edge(n0 + k, p)
    for m, cc in enumerate(nx.connected_components(Gc)):
        for i in cc:
            comp[i] = m
    order = sorted(range(len(el)), key=lambda i: (comp[i], i))
    idx = {}
    for i in order:
        at = pmd.Atom(name=el[i], atomic_number=Z[el[i]])
        s.add_atom(at, resname=f"M{comp[i]}", resnum=comp[i])
        idx[i] = at
    for i, j in Gc.edges():
        s.bonds.append(pmd.Bond(idx[i], idx[j]))
    ff = Forcefield(name="oplsaa")
    rep = {"file": a.data, "atoms_in": n0, "radicals_capped": int(len(hx)), "unpaired_electrons": int(n_unp),
           "molecules": int(max(comp.values()) + 1)}
    # 1) tolerant typing pass: list every environment foyer cannot type
    import foyer.atomtyper as _at
    orig = _at._resolve_atomtypes

    def tolerant(topology_graph, typemap):
        for _, atom in typemap.items():
            t = list(atom["whitelist"] - atom["blacklist"])
            atom["atomtype"] = t[0] if len(t) == 1 else None
            atom["candidates"] = sorted(t)
    _at._resolve_atomtypes = tolerant
    tm = ff.run_atomtyping(s, use_residue_map=False)
    _at._resolve_atomtypes = orig
    pos = {at.idx: i for i, at in idx.items()}   # structure index -> graph node
    gaps = collections.Counter()
    for k, info in tm.items():
        if info.get("atomtype"):
            continue
        i = pos[k]
        nb = sorted(Gc.neighbors(i), key=lambda j: el[j])
        env = el[i] + str(Gc.degree(i)) + "(" + ",".join(el[j] + str(Gc.degree(j)) for j in nb) + ")"
        gaps[env + " cand=" + "|".join(info.get("candidates", []))] += 1
    if gaps:
        rep["untyped_environments"] = dict(gaps.most_common())
        rep["untyped_atoms"] = int(sum(gaps.values()))
        print(json.dumps(rep, indent=1))
        if a.out:
            json.dump(rep, open(a.out, "w"), indent=1)
        return
    try:
        typed = ff.apply(s, assert_bond_params=False, assert_angle_params=False, assert_dihedral_params=False,
                         assert_improper_params=False)
    except Exception as exc:  # noqa: BLE001
        rep["typing_error"] = str(exc)[:3000]
        print(json.dumps(rep, indent=1)); return
    types = collections.Counter(at.type for at in typed.atoms)
    q = np.array([at.charge for at in typed.atoms])
    rep["types"] = dict(sorted(types.items(), key=lambda kv: -kv[1]))
    rep["net_charge_e"] = round(float(q.sum()), 4)
    rep["n_bonds"] = len(typed.bonds); rep["n_angles"] = len(typed.angles)
    rep["n_dihedrals"] = len(typed.rb_torsions) + len(typed.dihedrals)
    rep["missing_bond_params"] = sum(1 for b in typed.bonds if b.type is None)
    rep["missing_angle_params"] = sum(1 for b in typed.angles if b.type is None)
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
