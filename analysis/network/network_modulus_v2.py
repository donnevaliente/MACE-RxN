#!/usr/bin/env python3
"""
network_modulus_v2.py - quasi-static (rubbery) Young's modulus of a cured network from its topology.

Why: the lab test runs at ~1 mm/min (strain rate ~1e-3 /s), about 12 decades slower than the MD
tension (1e9 /s). Far above Tg, a slow test measures the rubbery (entropic) modulus, which MD at 1e9 /s cannot
reach. Rubber elasticity gives it from the crosslink structure:
    phantom network  G = xi  kT / V        xi = cycle rank of the elastic network
    affine network   G = nu  kT / V        nu = elastically effective strands
    E = 3 G (incompressible rubber), M_c = rho / (nu / N_A)
Graph used: node = original molecule (connected components of the uncured reference), edge = every heavy-atom bond
formed in the cure BETWEEN two molecules. Intramolecular new bonds (primary loops) and the chemical rings of the
monomers are thereby excluded. Repeated bonds between the same pair of molecules (e.g. the intermolecular
cyclopropanes) are short secondary loops: "simple" values count each pair once (lower estimate), "multi" count all.
Dangling trees are pruned, degree-2 nodes suppressed -> strands nu and junction functionality f; xi = E - N per box
(periodic infinite network). Entanglements are NOT included (the model chains are short oligomers).
Usage: python network_modulus_v2.py <system_dir> [--T 298] [--out netmod_v2]  (light CPU: -p single)
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import network_tools as nt  # noqa: E402
from ring_check_v2 import REF_CANDIDATES  # noqa: E402

KB = 1.380649e-23
NA = 6.02214076e23


def heavy_id_bonds(fr, G):
    return {tuple(sorted((int(fr.ids[i]), int(fr.ids[j])))) for i, j in G.edges()
            if fr.el[i] != "H" and fr.el[j] != "H"}


def elastic(M):
    """Prune dangling trees, suppress degree-2 nodes of a multigraph. Returns (N, E, strands, junctions, f_mean)."""
    M = M.copy()
    M.remove_edges_from(list(nx.selfloop_edges(M)))
    while True:
        leaves = [n for n, d in M.degree() if d <= 1]
        if not leaves:
            break
        M.remove_nodes_from(leaves)
    N, E = M.number_of_nodes(), M.number_of_edges()
    deg = dict(M.degree())
    n2 = sum(1 for d in deg.values() if d == 2)
    junc = [d for d in deg.values() if d >= 3]
    strands = E - n2
    return N, E, strands, len(junc), (float(np.mean(junc)) if junc else 0.0)


def analyse(path, ref_ids_bonds, mol_of_id, T):
    fr = nt.read_data(path)
    G = nt.build_bonds(fr)
    cur = heavy_id_bonds(fr, G)
    new = cur - ref_ids_bonds
    broken = ref_ids_bonds - cur
    inter = [(mol_of_id[a], mol_of_id[b]) for a, b in new if mol_of_id[a] != mol_of_id[b]]
    intra = len(new) - len(inter)
    nmol = len(set(mol_of_id.values()))
    Mm = nx.MultiGraph(); Mm.add_nodes_from(set(mol_of_id.values())); Mm.add_edges_from(inter)
    gel = max(nx.connected_components(Mm), key=len)
    Mm = Mm.subgraph(gel).copy()
    Ms = nx.MultiGraph(); Ms.add_nodes_from(gel); Ms.add_edges_from({tuple(sorted(e)) for e in Mm.edges()})
    V = float(np.prod(fr.box)) * 1e-30                          # m^3
    rho = fr.mass.sum() / NA / (V * 1e6)                         # g/cm^3, real masses
    kTV = KB * T / V / 1e6                                       # MPa per cycle / strand
    out = {"file": path, "atoms": int(fr.n), "box_A": [round(float(b), 2) for b in fr.box], "V_nm3": round(V * 1e27, 2),
           "rho_real_g_cm3": round(float(rho), 4), "T_K": T, "kT_over_V_MPa": round(kTV, 4),
           "new_heavy_bonds": len(new), "intermolecular": len(inter), "intramolecular": intra,
           "broken_heavy_bonds": len(broken), "molecules": nmol, "gel_molecules": len(gel),
           "repeated_pairs": sum(c - 1 for c in Counter(tuple(sorted(e)) for e in inter).values())}
    for tag, M in (("multi", Mm), ("simple", Ms)):
        N, E, nu, nj, f = elastic(M)
        xi = E - N
        nu_m3 = nu / NA / V                                      # mol/m^3
        out[tag] = {"elastic_nodes": N, "elastic_edges": E, "cycle_rank_xi": xi, "strands_nu": nu, "junctions": nj,
                    "f_mean": round(f, 2), "nu_mol_m3": round(nu_m3, 1),
                    "Mc_g_mol": round(rho * 1e6 / nu_m3, 0) if nu else None,
                    "E_phantom_MPa": round(3 * xi * kTV, 2), "E_affine_MPa": round(3 * nu * kTV, 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--T", type=float, default=298.0, help="test temperature for kT (E scales with T)")
    ap.add_argument("--out", default="netmod_v2")
    a = ap.parse_args()
    os.chdir(a.dir)
    ref_file = next((f for f in REF_CANDIDATES if os.path.exists(f)), None)
    if ref_file is None:
        sys.exit("no uncured reference structure found")
    ref = nt.read_data(ref_file); Gr = nt.build_bonds(ref)
    mol, _ = nt.molecule_map(ref, Gr)
    mol_of_id = dict(zip(ref.ids.tolist(), mol.tolist()))
    ref_b = heavy_id_bonds(ref, Gr)
    files = [f for f in ["cured_v2.data"] if os.path.exists(f)] + sorted(glob.glob("tg_v2_glass_seed*.data"))
    res = {"dir": os.getcwd(), "ref": ref_file, "structures": {}}
    for f in files:
        r = analyse(f, ref_b, mol_of_id, a.T)
        res["structures"][f] = r
        s, m = r["simple"], r["multi"]
        print(f"{f:28s} rho {r['rho_real_g_cm3']:.3f}  new bonds {r['new_heavy_bonds']} (inter {r['intermolecular']}, "
              f"intra {r['intramolecular']}, repeated pairs {r['repeated_pairs']}, broken {r['broken_heavy_bonds']}); "
              f"gel {r['gel_molecules']}/{r['molecules']} mol | xi {s['cycle_rank_xi']}-{m['cycle_rank_xi']}, "
              f"nu {s['strands_nu']}-{m['strands_nu']}, f {s['f_mean']}-{m['f_mean']}, Mc {s['Mc_g_mol']}-{m['Mc_g_mol']} g/mol | "
              f"E({a.T:.0f} K) phantom {s['E_phantom_MPa']}-{m['E_phantom_MPa']}, affine {s['E_affine_MPa']}-{m['E_affine_MPa']} MPa",
              flush=True)
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    print("wrote", os.path.join(os.getcwd(), a.out + ".json"))


if __name__ == "__main__":
    main()
