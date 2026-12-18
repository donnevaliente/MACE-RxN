#!/usr/bin/env python3
"""
make_polypargen_cml.py - CML input for PolyParGen v2 (OPLS-AA via LigParGen/BOSS) from an MLIP-cured periodic box.

PolyParGen needs ONE closed-shell, finite molecule per file, explicit single/double bonds (no aromatic notation).
  1. closed shell: unpaired electrons and C=C=C sites capped with H (opls_build.Net.close_shell, same as the
     foyer route, so both OPLS-AA models describe the same atoms)
  2. bonds that cross the periodic boundary are cut; each cut end gets an H at 1.09 A along the old bond
     (these caps are removed again when the LAMMPS model is assembled; the cut bonds are listed in the map)
  3. bond orders from the Kekule matching (C=C, C=O, aromatic rings written as alternating single/double)
  4. one CML file per connected molecule (largest first) + map JSON: CML atom -> box atom (or cap)
Usage: ffenv/python.exe make_polypargen_cml.py cured_v2.data --out ppg/pbdr6040
"""
from __future__ import annotations

import argparse
import json
import os

import networkx as nx
import numpy as np

import opls_build as ob
import network_tools as nt


def uff_relax(el, xyz, G, double, steps, free):
    """UFF-minimise only the atoms in `free` (the H atoms this script added: closed-shell + periodic caps), all MLIP
    atoms fixed, so LigParGen/BOSS gets no H-H clashes. Cost ~0.5 s/step for the 3300-atom network."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D
    out = [p.copy() for p in xyz]
    for comp in nx.connected_components(G):
        nodes = sorted(comp)
        loc = {n: k for k, n in enumerate(nodes)}
        rw = Chem.RWMol()
        for n in nodes:
            at = Chem.Atom(el[n]); at.SetNoImplicit(True); rw.AddAtom(at)
        for i, j in G.subgraph(nodes).edges():
            bt = Chem.BondType.DOUBLE if tuple(sorted((i, j))) in double else Chem.BondType.SINGLE
            rw.AddBond(loc[i], loc[j], bt)
        m = rw.GetMol()
        Chem.SanitizeMol(m)                     # raises on any valence error
        conf = Chem.Conformer(len(nodes))
        for n in nodes:
            conf.SetAtomPosition(loc[n], Point3D(*map(float, xyz[n])))
        m.AddConformer(conf, assignId=True)
        if not free & set(nodes):
            continue
        ff = AllChem.UFFGetMoleculeForceField(m, vdwThresh=2.0)
        for n in nodes:
            if n not in free:
                ff.AddFixedPoint(loc[n])
        ff.Initialize(); e0 = ff.CalcEnergy()
        ff.Minimize(maxIts=steps); e1 = ff.CalcEnergy()
        P = m.GetConformer().GetPositions()
        heavy = [loc[n] for n in nodes if el[n] != "H"]
        rmsd = float(np.sqrt(((P[heavy] - np.array([xyz[n] for n in nodes])[heavy]) ** 2).sum(1).mean()))
        for n in nodes:
            out[n] = P[loc[n]]
        if len(nodes) > 50:
            print(f"  UFF {len(nodes)} atoms: E {e0:.0f} -> {e1:.0f} kcal/mol, heavy-atom RMSD {rmsd:.2f} A")
    return out


def place_added_h(el, xyz, G, added, r=1.09):
    """Re-place the closed-shell H atoms geometrically (fix 2026-11-08: Net.away() could put the new H in the plane
    of a flat radical, between the existing H atoms -> H-C-H 35-70 deg). Pyramidal parent: the open tetrahedral
    site (-sum of unit bond vectors). Flat parent: the plane normal, on the side with more room."""
    from scipy.spatial import cKDTree
    out = [p.copy() for p in xyz]
    for h in added:
        p = next(iter(G[h]))
        nb = [q for q in G[p] if q != h]
        u = np.array([(out[q] - out[p]) / np.linalg.norm(out[q] - out[p]) for q in nb])
        s = -u.sum(0)
        cands = []
        if len(nb) >= 2:
            n = np.cross(u[0], u[1]) if len(nb) == 2 else np.cross(u[1] - u[0], u[2] - u[0])
            if np.linalg.norm(n) > 1e-3:
                n /= np.linalg.norm(n)
                if len(nb) == 2:                 # sp2-like with 2 neighbours: in-plane bisector is the open site
                    cands = [s / np.linalg.norm(s)] if np.linalg.norm(s) > 0.3 else [n, -n]
                elif np.linalg.norm(s) >= 0.5:   # clearly pyramidal: the open tetrahedral site
                    cands = [s / np.linalg.norm(s)]
                else:                            # (near) planar radical: either face
                    cands = [n, -n]
        if not cands:
            cands = [s / np.linalg.norm(s)] if np.linalg.norm(s) > 1e-3 else [np.array([1.0, 0, 0])]
        tree = cKDTree(np.array(out))
        best, best_clear = None, -1
        for c in cands:
            pos = out[p] + r * c
            d, idx = tree.query(pos, k=8)
            clear = min(dd for dd, ii in zip(d, idx) if ii not in (h, p) and ii < len(out))
            if clear > best_clear:
                best, best_clear = pos, clear
        out[h] = best
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", required=True, help="output prefix (folder/name)")
    ap.add_argument("--relax", type=int, default=0,
                    help="UFF steps for the added H atoms only (0 = off); the LAMMPS model keeps MLIP coordinates")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    net = ob.Net(nt.read_data(a.data))
    n_mlip = len(net.el)
    net.close_shell()
    n_closed = len(net.el)
    # Unwrap every molecule along a WEIGHTED spanning tree. A bond that is not in the tree stays long (and is cut)
    # only if its loop runs through the periodic boundary. A spanning tree built from the cheapest bonds leaves out
    # the most expensive bond of each loop, so we make saturated backbone C-C bonds the most expensive: cuts then
    # land there, never on C=C, C=O, C-N or ring bonds (fix 2026-11-08: random cuts hit 4 C=C -> 8 radicals and
    # TAIC rings -> LigParGen failed).
    rng = np.random.default_rng(0)
    nH = {i: sum(net.el[j] == "H" for j in net.G[i]) for i in net.G}

    def cut_weight(i, j):
        if net.el[i] == "C" and net.el[j] == "C" and net.G.degree(i) == 4 and net.G.degree(j) == 4:
            return 10.0 + (2.0 if nH[i] >= 2 and nH[j] >= 2 else 0.0) + 0.01 * rng.random()   # CH2-CH2 best
        return 0.01 * rng.random()

    W = nx.Graph()
    W.add_weighted_edges_from((i, j, cut_weight(i, j)) for i, j in net.G.edges())
    W.add_nodes_from(net.G)
    T = nx.minimum_spanning_tree(W)
    X = np.array(net.x)
    for comp in nx.connected_components(T):
        root = min(comp)
        for a_, b_ in nx.bfs_edges(T, root):
            X[b_] = X[a_] + nt.mic(X[b_] - X[a_], net.box)
    cut = [(i, j) for i, j in net.G.edges() if np.linalg.norm(X[j] - X[i]) > 2.0]
    bad_cut = [(i, j) for i, j in cut if W[i][j]["weight"] < 10]
    if bad_cut:
        raise SystemExit(f"{len(bad_cut)} periodic cuts are not saturated C-C bonds: {bad_cut[:5]}")
    el = [str(e) for e in net.el]; xyz = [p.copy() for p in X]; G = net.G.copy(); origin = list(range(n_closed))
    for i, j in cut:
        G.remove_edge(i, j)
        for p, q in ((i, j), (j, i)):
            v = nt.mic(X[q] - X[p], net.box); v /= np.linalg.norm(v)
            k = len(el)
            el.append("H"); xyz.append(X[p] + 1.09 * v); G.add_edge(p, k); origin.append(-1 - p)
    # bond orders AFTER cutting (Kekule matching on the final graph); every atom must have its full valence
    fr2 = nt.Frame(np.arange(1, len(el) + 1), np.array(el), np.array(xyz), net.box)
    n_unp, rad, pi, over = nt.unpaired_electrons(fr2, G)
    if n_unp or len(over):
        raise SystemExit(f"not closed-shell after cutting: {n_unp} unpaired at {list(rad)[:10]}, over {list(over)[:10]}")
    double = {tuple(sorted(p)) for p in pi}
    xyz = place_added_h(el, xyz, G, range(n_mlip, n_closed))
    if a.relax:
        xyz = uff_relax(el, xyz, G, double, a.relax, set(range(n_mlip, len(el))))
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    files = []
    mapping = {"source": a.data, "atoms_mlip": n_mlip, "atoms_closed_shell": n_closed,
               "H_added_closed_shell": n_closed - n_mlip, "cut_periodic_bonds": [[int(i), int(j)] for i, j in cut],
               "molecules": []}
    for m, comp in enumerate(comps, 1):
        nodes = sorted(comp)
        loc = {n: k + 1 for k, n in enumerate(nodes)}
        f = f"{a.out}_mol{m:02d}.cml"
        with open(f, "w", newline="\n") as fh:
            fh.write('<?xml version="1.0"?>\n<molecule id="m%d" xmlns="http://www.xml-cml.org/schema">\n' % m)
            fh.write(" <atomArray>\n")
            for n in nodes:
                p = xyz[n]
                fh.write(f'  <atom id="a{loc[n]}" elementType="{el[n]}" x3="{p[0]:.5f}" y3="{p[1]:.5f}" '
                         f'z3="{p[2]:.5f}"/>\n')
            fh.write(" </atomArray>\n <bondArray>\n")
            for i, j in G.subgraph(nodes).edges():
                order = 2 if tuple(sorted((i, j))) in double else 1
                fh.write(f'  <bond atomRefs2="a{loc[i]} a{loc[j]}" order="{order}"/>\n')
            fh.write(" </bondArray>\n</molecule>\n")
        files.append(f)
        formula = {}
        for n in nodes:
            formula[el[n]] = formula.get(el[n], 0) + 1
        mapping["molecules"].append({"file": os.path.basename(f), "atoms": len(nodes), "formula": formula,
                                     "box_atom_of_cml_atom": [origin[n] for n in nodes]})
        print(f"{os.path.basename(f)}: {len(nodes)} atoms {formula}")
    json.dump(mapping, open(a.out + "_map.json", "w"))
    print(f"closed-shell H added: {n_closed - n_mlip}; periodic bonds cut: {len(cut)} (2 H caps each); "
          f"molecules: {len(comps)}")


if __name__ == "__main__":
    main()
