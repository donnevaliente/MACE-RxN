#!/usr/bin/env python3
"""
analyze_network.py - bond stability, crosslinking, gel fraction and chain dimensions
for a series of LAMMPS data files (or dump frames) of one system.

Replaces the per-folder generate_iterative_restraints.py --report-only / analyze_traj_bonds.py
numbers with one consistent definition:

  * bonds from element-pair cutoffs (network_tools.CUTOFF)
  * molecules from the *uncured* reference (--ref, e.g. the packed init.data)
  * gel fraction  = mass fraction of the largest cluster   (what the old scripts report)
  * perc fraction = mass fraction in clusters that wrap through the periodic box
                    (an infinite network; this is the true gel in a periodic cell)
  * crosslinks    = new bonds between atoms of different original molecules, by species pair
  * cycle rank    = E - V + C of the molecule graph (molecules = nodes, crosslinks = edges);
                    elastically relevant closed loops
  * radicals      = unpaired electrons from a Kekule matching (not a C-C length guess)
  * conversion    = 1 - (non-aromatic C=C now / C=C in reference)
  * bond health   = over-coordinated atoms, broken reference bonds, fragments

Usage
-----
python analyze_network.py --system pbd_taic --ref pbd_taic_init.data \
       pbd_taic_equil.data pbd_taic_step1.data ... --out network_summary.csv [--voids]
python analyze_network.py --system dvbpc --ref dvbpc_box.data --dump traj.lammpstrj --every 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import network_tools as nt  # noqa: E402

LABELERS = {
    "pbd_taic": lambda f: "TAIC" if f.get("N") else "PBD",
    "dvbpc": lambda f: "BIG" if f.get("N") else "DVB",
}


def bondset(G: nx.Graph, ids: np.ndarray) -> set:
    return {tuple(sorted((int(ids[a]), int(ids[b])))) for a, b in G.edges}


def analyze(fr: nt.Frame, name: str, ref_ids, ref_bonds, mol_of_id, labels, n_vinyl_ref,
            do_voids=False, probe=1.2) -> dict:
    G = nt.build_bonds(fr)
    ids = fr.ids
    if not np.array_equal(ids, ref_ids):
        raise ValueError(f"{name}: atom ids differ from reference")
    bonds = bondset(G, ids)
    el_of = dict(zip(ids.tolist(), fr.el.tolist()))
    formed = bonds - ref_bonds
    broken = ref_bonds - bonds

    xl = Counter(); intra_new = 0; new_types = Counter(); broken_types = Counter()
    mol_edges = []
    for a, b in formed:
        ta = "-".join(sorted((el_of[a], el_of[b])))
        new_types[ta] += 1
        ma, mb = mol_of_id[a], mol_of_id[b]
        if ma != mb:
            xl["-".join(sorted((labels[ma], labels[mb])))] += 1
            mol_edges.append((ma, mb))
        else:
            intra_new += 1
    for a, b in broken:
        broken_types["-".join(sorted((el_of[a], el_of[b])))] += 1

    # molecule graph -> cycle rank
    MG = nx.MultiGraph(); MG.add_nodes_from(range(len(labels))); MG.add_edges_from(mol_edges)
    cyc_rank = MG.number_of_edges() - MG.number_of_nodes() + nx.number_connected_components(MG)

    clusters = nt.percolation(fr, G)
    total = fr.mass.sum()
    gel = clusters[0]["mass"] / total
    perc = sum(c["mass"] for c in clusters if c["wrap_dim"] > 0) / total
    small_frag = sum(1 for c in clusters if c["atoms"] <= 4)

    n_unp, rad_atoms, pi, over = nt.unpaired_electrons(fr, G)
    n_vinyl = nt.count_vinyl(fr, G, pi)

    # chain dimensions: Rg of each original molecule (unwrapped through its own bonds)
    rg = {lab: [] for lab in set(labels)}
    rg_axes = {lab: [] for lab in set(labels)}
    mol_arr = np.array([mol_of_id[int(i)] for i in ids])
    masses = fr.mass
    Gintra = G.edge_subgraph([(a, b) for a, b in G.edges if mol_arr[a] == mol_arr[b]])
    Gi = nx.Graph(); Gi.add_nodes_from(range(fr.n)); Gi.add_edges_from(Gintra.edges)
    for m, lab in enumerate(labels):
        nodes = np.where(mol_arr == m)[0]
        pos = nt.unwrap_cluster(fr, Gi, nodes)
        P = np.array([pos[i] for i in nodes])
        r, d2 = nt.gyration(P, masses[nodes])
        rg[lab].append(r); rg_axes[lab].append(d2)

    # bond-length health (stretched C-C bonds are precursors of scission)
    cc = np.array([G.edges[e]["r"] for e in G.edges if fr.el[e[0]] == "C" and fr.el[e[1]] == "C"])
    vol_cm3 = np.prod(fr.box) * 1e-24
    n_xl = sum(xl.values())
    row = {
        "file": name, "step": fr.step,
        "Lx": fr.box[0], "Ly": fr.box[1], "Lz": fr.box[2],
        "density": round(fr.density, 4),
        "bonds": len(bonds), "formed": len(formed), "broken": len(broken),
        "crosslinks": n_xl, **{f"xl_{k}": v for k, v in sorted(xl.items())},
        "intra_new": intra_new,
        "new_CH": new_types.get("C-H", 0),
        "broken_CC": broken_types.get("C-C", 0), "broken_CH": broken_types.get("C-H", 0),
        "broken_other": sum(v for k, v in broken_types.items() if k not in ("C-C", "C-H")),
        "overcoord": int(len(over)),
        "CC_max_A": round(float(cc.max()), 3) if len(cc) else 0.0,
        "CC_n_gt_1p65": int((cc > 1.65).sum()),
        "fragments_le4": small_frag,
        "clusters": len(clusters),
        "gel_largest": round(gel, 4),
        "gel_percolating": round(perc, 4),
        "wrap_dim_largest": clusters[0]["wrap_dim"],
        "cycle_rank": int(cyc_rank),
        "xl_density_mmol_cm3": round(n_xl / nt.AVOGADRO / vol_cm3 * 1e3, 4),
        "unpaired_e": n_unp,
        "vinyl_CC": n_vinyl,
        "conversion": round(1 - n_vinyl / n_vinyl_ref, 4) if n_vinyl_ref else np.nan,
    }
    for lab in sorted(rg):
        a = np.array(rg[lab]); ax = np.array(rg_axes[lab])
        row[f"Rg_{lab}_A"] = round(float(a.mean()), 3)
        # orientation: <Rg_x^2> / mean(<Rg_y^2>,<Rg_z^2>) ; 1 = isotropic
        row[f"Rg_aniso_{lab}"] = round(float(ax[:, 0].mean() / ax[:, 1:].mean()), 3)
    if clusters[0]["wrap_dim"] == 0:
        pos = nt.unwrap_cluster(fr, G, clusters[0]["nodes"])
        P = np.array(list(pos.values()))
        row["Rg_largest_A"] = round(nt.gyration(P)[0], 2)
    if do_voids:
        v = nt.void_analysis(fr, spacing=0.5, probe=probe)
        row.update({f"void_{k}": round(val, 4) for k, val in v.items()})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=LABELERS, required=True)
    ap.add_argument("--ref", required=True, help="uncured reference data file (defines molecules)")
    ap.add_argument("files", nargs="*", help="data files to analyse, in order")
    ap.add_argument("--dump", help="LAMMPS dump to analyse frame by frame")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--voids", action="store_true", help="also run grid void analysis")
    ap.add_argument("--probe", type=float, default=1.2)
    ap.add_argument("--out", default="network_summary.csv")
    args = ap.parse_args()

    ref = nt.read_data(args.ref)
    Gref = nt.build_bonds(ref)
    mol, labels = nt.molecule_map(ref, Gref, LABELERS[args.system])
    mol_of_id = dict(zip(ref.ids.tolist(), mol.tolist()))
    ref_bonds = bondset(Gref, ref.ids)
    _, _, pi_ref, _ = nt.unpaired_electrons(ref, Gref)
    n_vinyl_ref = nt.count_vinyl(ref, Gref, pi_ref)
    comp = Counter(labels)
    print(f"Reference {args.ref}: {ref.n} atoms, {len(labels)} molecules {dict(comp)}, "
          f"{len(ref_bonds)} bonds, {n_vinyl_ref} C=C")

    rows = [analyze(ref, os.path.basename(args.ref), ref.ids, ref_bonds, mol_of_id, labels,
                    n_vinyl_ref, args.voids, args.probe)]
    for f in args.files:
        if not os.path.exists(f):
            print(f"  skip missing {f}"); continue
        rows.append(analyze(nt.read_data(f), os.path.basename(f), ref.ids, ref_bonds,
                            mol_of_id, labels, n_vinyl_ref, args.voids, args.probe))
        print(f"  done {f}")
    if args.dump:
        for fr in nt.iter_dump(args.dump, every=args.every):
            rows.append(analyze(fr, os.path.basename(args.dump), ref.ids, ref_bonds,
                                mol_of_id, labels, n_vinyl_ref, args.voids, args.probe))
        print(f"  done {args.dump}")
    df = pd.DataFrame(rows).fillna(0)
    df.to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(df.drop(columns=[c for c in df.columns if c.startswith("L")]).T.to_string())
    meta = {"reference": args.ref, "n_atoms": int(ref.n), "molecules": dict(comp),
            "vinyl_ref": int(n_vinyl_ref), "unpaired_ref": int(rows[0]["unpaired_e"])}
    with open(os.path.splitext(args.out)[0] + "_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)


if __name__ == "__main__":
    main()
