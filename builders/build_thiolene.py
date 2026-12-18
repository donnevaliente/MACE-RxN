#!/usr/bin/env python3
"""
build_thiolene.py - thiol-ene network box (SI) for the MACE-RxN Tg runs: balanced 1:1 molar (57:43 wt thiol:ene, SH = C=C), cured
by TOPOLOGY (thiol-ene step growth, S-H + C=C -> S-CH2-CH2-) because the radical thiyl steps failed the DFT
check; the MLIP only sees the closed-shell network.
  T  thiol monomer   C29H51N3O8S4  95 atoms  3 SH + 1 vinyl-ether C=C (1,1-disubstituted, CH2=C(OR)CH2CH2SH)
  E  ene monomer     C30H38O8      76 atoms  2 allyl-aryl C=C (CH2=CH-CH2-Ar)
Stereocentres (2 quaternary ring C in T, 2 CH(OH) in E) random per molecule; several ETKDG/MMFF conformers.
Packed like build_bpagma.py (random orientation, low-density cubic box, min atom distance 2.0 A); then
submit_init_v2.sh (ELEM="H C N O S") compresses to L_FINAL and equilibrates with the MLIP.
Types H=1 C=2 N=3 O=4 S=5. Runs LOCALLY (RDKit).
Usage: ../../.venv/Scripts/python.exe build_thiolene.py [--n-t 20] [--n-e 20] [--box 62] [--rho 1.18]
"""
import argparse
import json

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from scipy.spatial import cKDTree

MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06}
TYPE = {"H": 1, "C": 2, "N": 3, "O": 4, "S": 5}
SMILES = {"T": "C=C(CCS)OCC(COC(=O)CCS)(COC(=O)CCS)COC(=O)CCSC(=O)NCC1(C)CCNCC1(C)CCN",
          "E": "C=CCc1ccccc1OCC(O)COC(=O)CCCCC(=O)OCC(O)COc1ccccc1CC=C"}
FORMULA = {"T": "C29H51N3O8S4", "E": "C30H38O8"}
SH = {"T": 3, "E": 0}
ENE = {"T": 1, "E": 2}


def conformers(smi, n, rng):
    isomers = list(EnumerateStereoisomers(Chem.MolFromSmiles(smi)))
    out = []
    for _ in range(n):
        m = Chem.AddHs(Chem.Mol(isomers[int(rng.integers(len(isomers)))]))
        p = AllChem.ETKDGv3(); p.randomSeed = int(rng.integers(1, 2**31 - 1))
        assert AllChem.EmbedMolecule(m, p) == 0, f"embed failed for {smi}"
        AllChem.MMFFOptimizeMolecule(m, maxIters=5000)
        el = [a.GetSymbol() for a in m.GetAtoms()]
        x = m.GetConformer().GetPositions()
        out.append((el, x - x.mean(0)))
    return out, CalcMolFormula(Chem.AddHs(Chem.MolFromSmiles(smi))), len(isomers)


def rand_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q); a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-t", type=int, default=20); ap.add_argument("--n-e", type=int, default=20)
    ap.add_argument("--conf", type=int, default=6)
    ap.add_argument("--box", type=float, default=62.0)
    ap.add_argument("--rho", type=float, default=1.18, help="density for L_FINAL (g/cm3); NPT relaxes it")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="thiolene_init.data")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    counts = {"T": a.n_t, "E": a.n_e}
    lib, checks = {}, {}
    for s in counts:
        lib[s], formula, niso = conformers(SMILES[s], a.conf, rng)
        assert formula == FORMULA[s], f"{s}: {formula}"
        checks[s] = {"smiles": SMILES[s], "formula": formula, "atoms": len(lib[s][0][0]), "stereoisomers": niso,
                     "SH": SH[s], "C=C": ENE[s], "mass": round(sum(MASS[e] for e in lib[s][0][0]), 2)}
    order = [s for s in counts for _ in range(counts[s])]
    rng.shuffle(order)
    E, X = [], []
    for s in order:
        el, x0 = lib[s][int(rng.integers(len(lib[s])))]
        for _ in range(50000):
            x = (x0 @ rand_rot(rng).T + rng.uniform(0, a.box, 3)) % a.box
            if X and cKDTree(np.array(X), boxsize=a.box).query(x, k=1)[0].min() < 2.0:
                continue
            E += el; X += list(x); break
        else:
            raise RuntimeError("could not place molecule; increase --box")
    X = np.array(X)
    mass = sum(MASS[e] for e in E)
    with open(a.out, "w", newline="\n") as fh:
        fh.write(f"thiol-ene {sum(counts.values())} molecules: {counts} (H=1 C=2 N=3 O=4 S=5)\n\n"
                 f"{len(E)} atoms\n5 atom types\n\n")
        for d in "xyz":
            fh.write(f"0.0 {a.box} {d}lo {d}hi\n")
        fh.write("\nMasses\n\n1 1.008\n2 12.011\n3 14.007\n4 15.999\n5 32.06\n\nAtoms # atomic\n\n")
        for i, (e, p) in enumerate(zip(E, X), 1):
            fh.write(f"{i} {TYPE[e]} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
    sh = sum(SH[s] * c for s, c in counts.items()); ene = sum(ENE[s] * c for s, c in counts.items())
    wt_t = checks["T"]["mass"] * counts["T"] / mass
    info = {"counts": counts, "species": checks, "atoms": len(E), "mass_amu": round(mass, 2), "SH": sh, "C=C": ene,
            "SH_to_ene": round(sh / ene, 3), "wt_thiol_ene": [round(100 * wt_t, 1), round(100 * (1 - wt_t), 1)],
            "L_FINAL_A": round((mass / 6.02214076e23 / a.rho * 1e24) ** (1 / 3), 2), "rho_target": a.rho,
            "seed": a.seed, "box_pack_A": a.box}
    json.dump(info, open("build_info.json", "w"), indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
