#!/usr/bin/env python3
"""
build_s_liquids.py - sulfur liquids for the thiol-ene network check (thiol-ene system cured by
topology, MLIP used only on the closed-shell network -> check S chemistry in the condensed phase first).
  MMP    methyl 3-(methylthio)propionate  CSCCC(=O)OC                      exp 1.077 g/mL 25 C (Sigma 103373)
         = the thioether-ester link formed by thiol-ene addition to a mercaptopropionate
  TMPMP  trimethylolpropane tris(3-mercaptopropionate)                   exp 1.21 g/mL 25 C (Sigma 381489)
         = the mercaptopropionate thiol core of the thiol monomer
Runs LOCALLY (RDKit in umlip/.venv). Writes boxes/<name>.data (types H=1 C=2 N=3 O=4 S=5, S mass 32.06 so that
submit_liquids.sh detects "^5 32.0") and boxes/build_info_s.json (merge into boxes/build_info.json on the cluster).
Usage: ../../.venv/Scripts/python.exe build_s_liquids.py
"""
import json
import os

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06}
TYPE = {"H": 1, "C": 2, "N": 3, "O": 4, "S": 5}
LIQ = {"MMP": ("CSCCC(=O)OC", 90), "TMPMP": ("CCC(COC(=O)CCS)(COC(=O)CCS)COC(=O)CCS", 32)}
RHO_START = 0.5


def rand_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q); a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def main():
    rng = np.random.default_rng(5)
    info = {}
    for name, (smi, n) in LIQ.items():
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        cids = AllChem.EmbedMultipleConfs(m, numConfs=6, randomSeed=17)
        AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=2000)
        el = [a.GetSymbol() for a in m.GetAtoms()]
        confs = [m.GetConformer(c).GetPositions() for c in cids]
        confs = [x - x.mean(0) for x in confs]
        mass = n * sum(MASS[e] for e in el)
        L = (mass / 6.02214076e23 / RHO_START * 1e24) ** (1 / 3)
        E, X = [], []
        for _ in range(n):
            x0 = confs[int(rng.integers(len(confs)))]
            for _ in range(50000):
                x = (x0 @ rand_rot(rng).T + rng.uniform(0, L, 3)) % L
                if X and cKDTree(np.array(X), boxsize=L).query(x, k=1)[0].min() < 2.0:
                    continue
                E += el; X += list(x); break
            else:
                raise RuntimeError(f"{name}: could not place a molecule")
        out = os.path.join(HERE, "boxes", f"{name}.data")
        with open(out, "w", newline="\n") as fh:
            fh.write(f"{name} liquid, {n} molecules, H=1 C=2 N=3 O=4 S=5\n\n{len(E)} atoms\n5 atom types\n\n")
            for d in "xyz":
                fh.write(f"0.0000 {L:.4f} {d}lo {d}hi\n")
            fh.write("\nMasses\n\n1 1.0080\n2 12.0110\n3 14.0070\n4 15.9990\n5 32.0600\n\nAtoms # atomic\n\n")
            for i, (e, p) in enumerate(zip(E, X), 1):
                fh.write(f"{i} {TYPE[e]} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
        info[name] = {"formula": CalcMolFormula(m), "molecules": n, "atoms": len(E), "mass_amu": round(mass, 2),
                      "box_start_A": round(L, 3), "smiles": smi}
        print(name, info[name])
    json.dump(info, open(os.path.join(HERE, "boxes", "build_info_s.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
