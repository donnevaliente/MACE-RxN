#!/usr/bin/env python3
"""
build_liquids.py - pure-liquid boxes for the density check (PUBLICATION_PLAN.md, Phase 1d).

Makes molecules/<name>.xyz and boxes/<name>.data (LAMMPS atomic, types 1=H 2=C 3=N 4=O) for each liquid,
packed at a low starting density with a rigid-body packer (no packmol on the cluster).
  benzene  : ASE built-in geometry
  styrene  : m-DVB with one vinyl group replaced by H
  mDVB     : ../dvbpc/small_compound.xyz (meta-divinylbenzene)
  TAIC     : ../taic_monomer.xyz
Run on the cluster: python build_liquids.py
"""
import json
import math
import os
import random

import numpy as np
from ase import Atoms
from ase.build import molecule
from ase.io import read, write
from ase.neighborlist import NeighborList, natural_cutoffs
from scipy.spatial import cKDTree

TYPE = {"H": 1, "C": 2, "N": 3, "O": 4, "F": 5, "Cl": 5}   # one halogen per box -> type 5
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "Cl": 35.453}
# name: (source, molecules in the box). ~1600 atoms each.
LIQUIDS = {"benzene": ("ase", 135), "styrene": ("from_dvb", 100),
           "mDVB": ("../dvbpc/small_compound.xyz", 80),
           "TAIC": ("../taic_monomer.xyz", 48),
           "fluorobenzene": ("fluoro1", 135), "C6F6": ("fluoro6", 135),
           "chlorobenzene": ("chloro1", 135)}   # SI: Cl is not in our training data (MACE-OFF only)
RHO_START = 0.5      # g/cm3, low on purpose so random packing succeeds; NPT compresses it


def bonds(a):
    nl = NeighborList(natural_cutoffs(a), self_interaction=False, bothways=True); nl.update(a)
    return {i: set(nl.get_neighbors(i)[0]) for i in range(len(a))}


def styrene_from_dvb(dvb):
    """Remove one vinyl group (2 C + 3 H) from m-DVB and cap the ring carbon with H."""
    import networkx as nx
    nb = bonds(dvb); sym = dvb.get_chemical_symbols()
    G = nx.Graph([(i, j) for i in nb for j in nb[i]])
    ring = [c for c in nx.cycle_basis(G) if len(c) == 6][0]
    ca = next(j for i in ring for j in nb[i] if sym[j] == "C" and j not in ring)
    ipso = next(i for i in nb[ca] if i in ring)
    cb = next(j for j in nb[ca] if sym[j] == "C" and j != ipso)
    remove = {ca, cb} | {h for h in nb[ca] | nb[cb] if sym[h] == "H"}
    keep = [i for i in range(len(dvb)) if i not in remove]
    pos = dvb.positions; u = pos[ca] - pos[ipso]; u /= np.linalg.norm(u)
    new = Atoms([sym[i] for i in keep] + ["H"], positions=np.vstack([pos[keep], pos[ipso] + 1.084 * u]))
    assert new.get_chemical_formula(mode="hill") == "C8H8", new.get_chemical_formula()
    return new


def fluorinate(n_f):
    """Benzene with n_f ring H replaced by F (C-F 1.34 A along the C-H direction); 1 -> fluorobenzene, 6 -> C6F6."""
    b = molecule("C6H6"); sym = b.get_chemical_symbols(); X = b.positions.copy()
    Hs = [i for i, s in enumerate(sym) if s == "H"][:n_f]
    for h in Hs:
        c = int(np.argmin([np.linalg.norm(X[h] - X[k]) if sym[k] == "C" else 9 for k in range(len(sym))]))
        u = X[h] - X[c]; X[h] = X[c] + 1.34 * u / np.linalg.norm(u); sym[h] = "F"
    return Atoms(sym, positions=X)


def chlorinate():
    """Chlorobenzene: one ring H replaced by Cl (C-Cl 1.74 A along the C-H direction)."""
    b = molecule("C6H6"); sym = b.get_chemical_symbols(); X = b.positions.copy()
    h = [i for i, s in enumerate(sym) if s == "H"][0]
    c = int(np.argmin([np.linalg.norm(X[h] - X[k]) if sym[k] == "C" else 9 for k in range(len(sym))]))
    u = X[h] - X[c]; X[h] = X[c] + 1.74 * u / np.linalg.norm(u); sym[h] = "Cl"
    return Atoms(sym, positions=X)


def rot(rng):
    u1, u2, u3 = rng.random(), rng.random(), rng.random()
    q0, q1, q2, q3 = (math.sqrt(1 - u1) * math.sin(2 * math.pi * u2), math.sqrt(1 - u1) * math.cos(2 * math.pi * u2),
                      math.sqrt(u1) * math.sin(2 * math.pi * u3), math.sqrt(u1) * math.cos(2 * math.pi * u3))
    return np.array([[1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
                     [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1)],
                     [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 * q1 + q2 * q2)]])


def pack(mol, n, box, seed=7, clear=2.0):
    rng = random.Random(seed); X0 = mol.positions - mol.positions.mean(0); placed = []
    for k in range(n):
        tree = cKDTree(np.vstack(placed), boxsize=box) if placed else None
        for _ in range(5000):
            X = np.mod(X0 @ rot(rng).T + [rng.uniform(0, box) for _ in range(3)], box); X[X >= box] = 0.0
            if tree is None or tree.query(X, k=1)[0].min() >= clear:
                break
        else:
            raise RuntimeError(f"could not place molecule {k}")
        placed.append(X)
    return np.vstack(placed)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="+"); only = ap.parse_args().only
    os.makedirs("molecules", exist_ok=True); os.makedirs("boxes", exist_ok=True)
    info = json.load(open("boxes/build_info.json")) if os.path.exists("boxes/build_info.json") else {}
    dvb = read(LIQUIDS["mDVB"][0])
    for name, (src, n) in LIQUIDS.items():
        if only and name not in only:
            continue
        mol = (molecule("C6H6") if src == "ase" else styrene_from_dvb(dvb) if src == "from_dvb"
               else fluorinate(int(src[6:])) if src.startswith("fluoro") else chlorinate() if src == "chloro1"
               else read(src))
        write(f"molecules/{name}.xyz", mol)
        sym = mol.get_chemical_symbols() * n
        m_amu = n * sum(MASS[s] for s in mol.get_chemical_symbols())
        box = (m_amu * 1.66054 / RHO_START) ** (1 / 3)
        X = pack(mol, n, box)
        hal = "F" if "F" in sym else "Cl" if "Cl" in sym else None
        nt = 5 if hal else 4                 # halogen liquids get type 5; submit_liquids.sh sets ELEM from its mass
        with open(f"boxes/{name}.data", "w") as fh:
            fh.write(f"{name} liquid, {n} molecules, H=1 C=2 N=3 O=4{f' {hal}=5' if hal else ''}\n\n"
                     f"{len(sym)} atoms\n{nt} atom types\n\n")
            for d in "xyz":
                fh.write(f"0.0000 {box:.4f} {d}lo {d}hi\n")
            fh.write("\nMasses\n\n1 1.0080\n2 12.0110\n3 14.0070\n4 15.9990\n" + (f"5 {MASS[hal]:.4f}\n" if hal else "")
                     + "\nAtoms # atomic\n\n")
            fh.writelines(f"{i} {TYPE[s]} {x:.5f} {y:.5f} {z:.5f}\n" for i, (s, (x, y, z)) in enumerate(zip(sym, X), 1))
        info[name] = {"formula": mol.get_chemical_formula(mode="hill"), "molecules": n, "atoms": len(sym),
                      "mass_amu": round(m_amu, 3), "box_start_A": round(box, 3)}
        print(f"{name:8s} {info[name]['formula']:10s} x{n:4d} = {len(sym)} atoms, start box {box:.2f} A")
    json.dump(info, open("boxes/build_info.json", "w"), indent=2)


if __name__ == "__main__":
    main()
