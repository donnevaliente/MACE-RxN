#!/usr/bin/env python3
"""
build_bpagma.py - BPAGMA (bisphenol A glycerolate dimethacrylate, Bis-GMA, C29H36O8) box for the gen 5.3 Tg runs
(new validation system, literature DSC Tg ~145-160 C; cure to 40 % and 60 % C=C conversion).

Initiation: TPO-L radicals ADD to the methacrylate CH2 (no H-abstraction). As in the reference
initiator model, the initiator fragment is replaced by H, so an initiated end is the tertiary alpha-ester radical
.C(CH3)2-C(=O)O-. Species (RDKit, run locally):
  M   monomer                C29H36O8  73 atoms  0 radicals  2 C=C
  R1  monoradical (1 end)    C29H37O8  74 atoms  1 radical   1 C=C
  R2  diradical (both ends)  C29H38O8  75 atoms  2 radicals  0 C=C
Every initiated end counts as converted (the initiator consumed that C=C), so the start conversion is
(n_R1 + 2 n_R2) / (2 N). The two CH(OH) stereocentres are random per molecule (commercial Bis-GMA is a stereoisomer
mixture); several ETKDG conformers per species (MMFF for M, UFF for the radicals).
Packing as build_pbd_taic_bp.py (random orientation, low-density cubic box, min atom distance 2.0 A); then
submit_init_v2.sh compresses to L_FINAL (1.16 g/cm3, liquid Bis-GMA at 25 C) and equilibrates with the MLIP.

Usage: python build_bpagma.py [--n 46] [--n-r1 8] [--n-r2 4] [--box 62] [--seed 11] [--out bpagma_init.data]
"""
import argparse
import json

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from scipy.spatial import cKDTree

MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999}
TYPE = {"H": 1, "C": 2, "N": 3, "O": 4}
CORE = "OCC(O)COc1ccc(cc1)C(C)(C)c1ccc(cc1)OCC(O)CO"
END_CC = "C(=O)C(C)=C"          # intact methacrylate end
END_RAD = "C(=O)[C](C)C"        # initiated end: H on the CH2 -> tertiary alpha-ester radical
SMILES = {"M": f"C=C(C)C(=O){CORE}{END_CC}",
          "R1": f"C=C(C)C(=O){CORE}{END_RAD}",
          "R2": f"C[C](C)C(=O){CORE}{END_RAD}"}
RADICALS = {"M": 0, "R1": 1, "R2": 2}
VINYLS = {"M": 2, "R1": 1, "R2": 0}
FORMULA = {"M": "C29H36O8", "R1": "C29H37O8", "R2": "C29H38O8"}


def conformers(smi, n, rng, radical):
    base = Chem.MolFromSmiles(smi)
    isomers = list(EnumerateStereoisomers(base))
    out = []
    for k in range(n):
        m = Chem.AddHs(Chem.Mol(isomers[int(rng.integers(len(isomers)))]))
        p = AllChem.ETKDGv3(); p.randomSeed = int(rng.integers(1, 2**31 - 1))
        assert AllChem.EmbedMolecule(m, p) == 0, f"embed failed for {smi}"
        if radical:
            AllChem.UFFOptimizeMolecule(m, maxIters=2000)
        else:
            AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
        el = [a.GetSymbol() for a in m.GetAtoms()]
        x = m.GetConformer().GetPositions()
        out.append((el, x - x.mean(0), Chem.MolToSmiles(Chem.RemoveHs(m))))
    return out, CalcMolFormula(Chem.AddHs(base)), sum(a.GetNumRadicalElectrons() for a in base.GetAtoms())


def rand_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=46, help="molecules in the box")
    ap.add_argument("--n-r1", type=int, default=8); ap.add_argument("--n-r2", type=int, default=4)
    ap.add_argument("--conf", type=int, default=6, help="conformers per species")
    ap.add_argument("--box", type=float, default=62.0)
    ap.add_argument("--rho", type=float, default=1.16, help="target density for L_FINAL (g/cm3)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="bpagma_init.data")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    counts = {"M": a.n - a.n_r1 - a.n_r2, "R1": a.n_r1, "R2": a.n_r2}
    lib, checks = {}, {}
    for s in counts:
        lib[s], formula, nrad = conformers(SMILES[s], a.conf, rng, RADICALS[s] > 0)
        assert formula == FORMULA[s] and nrad == RADICALS[s], f"{s}: {formula}, {nrad} radicals"
        checks[s] = {"smiles": SMILES[s], "formula": formula, "radicals": nrad, "atoms": len(lib[s][0][0])}
    order = [s for s in counts for _ in range(counts[s])]
    rng.shuffle(order)
    E, X, mol_species = [], [], []
    for s in order:
        el, x0, _ = lib[s][int(rng.integers(len(lib[s])))]
        for _ in range(50000):
            x = (x0 @ rand_rot(rng).T + rng.uniform(0, a.box, 3)) % a.box
            if X and cKDTree(np.array(X), boxsize=a.box).query(x, k=1)[0].min() < 2.0:
                continue
            E += el; X += list(x); mol_species.append(s); break
        else:
            raise RuntimeError("could not place molecule; increase --box")
    X = np.array(X)
    mass = sum(MASS[e] for e in E)
    with open(a.out, "w", newline="\n") as fh:
        fh.write(f"BPAGMA {a.n} molecules: {counts} (H=1 C=2 N=3 O=4)\n\n{len(E)} atoms\n4 atom types\n\n")
        for d in "xyz":
            fh.write(f"0.0 {a.box} {d}lo {d}hi\n")
        fh.write("\nMasses\n\n1 1.008\n2 12.011\n3 14.007\n4 15.999\n\nAtoms # atomic\n\n")
        for i, (e, p) in enumerate(zip(E, X), 1):
            fh.write(f"{i} {TYPE[e]} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
    groups = 2 * a.n
    vinyls = sum(VINYLS[s] * c for s, c in counts.items())
    info = {"counts": counts, "species": checks, "atoms": len(E), "mass_amu": round(mass, 2),
            "methacrylate_groups": groups, "vinyls_start": vinyls,
            "radicals_seeded": sum(RADICALS[s] * c for s, c in counts.items()),
            "conversion_start": round(1 - vinyls / groups, 4),
            "L_FINAL_A": round((mass / 6.02214076e23 / a.rho * 1e24) ** (1 / 3), 2), "rho_target": a.rho,
            "seed": a.seed, "box_pack_A": a.box}
    json.dump(info, open("build_info.json", "w"), indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
