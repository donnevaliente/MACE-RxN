#!/usr/bin/env python3
"""
build_radical_mix_v2.py - packed start box for a radical-cured mixture, generalising bpagma_gen53/build_bpagma.py
(more known radical systems for the Tg validation - vinyl ester resin, Bis-GMA/TEGDMA).
Initiation as for BPAGMA: an initiated end is the monomer with H added to its =CH2 (the initiator fragment replaced
by H), i.e. a carbon radical; it counts as converted. Conversion = 1 - vinyls / (C=C groups in the box).
Spec (JSON): {"name": ..., "rho": <liquid density for L_FINAL>, "box": <pack edge A>, "seed": n,
              "species": {"M": {"smiles": ..., "count": n, "groups": 2}, ...}}
  groups = C=C groups of the parent monomer (reacted or not); radicals and vinyls are read from the SMILES.
Stereocentres random per molecule; ETKDG + MMFF (closed shell) or UFF (radicals), several conformers.
Packing: random orientation in a low-density cubic box, min atom distance 2.0 A; submit_init_v2.sh then compresses
to L_FINAL and equilibrates with the MLIP. Types H=1 C=2 N=3 O=4 (S=5 if present). Runs LOCALLY (RDKit).
Usage: ../../.venv/Scripts/python.exe ../analysis_v2/build_radical_mix_v2.py spec.json [--out <name>_init.data]
"""
import argparse
import json
import os

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from scipy.spatial import cKDTree

MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06}
TYPE = {"H": 1, "C": 2, "N": 3, "O": 4, "S": 5}


def vinyls(m):
    """non-aromatic C=C double bonds."""
    return sum(1 for b in m.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic()
               and b.GetBeginAtom().GetSymbol() == "C" and b.GetEndAtom().GetSymbol() == "C")


def conformers(smi, n, rng):
    base = Chem.MolFromSmiles(smi)
    nrad = sum(a.GetNumRadicalElectrons() for a in base.GetAtoms())
    isomers = list(EnumerateStereoisomers(base))
    out = []
    for _ in range(n):
        m = Chem.AddHs(Chem.Mol(isomers[int(rng.integers(len(isomers)))]))
        p = AllChem.ETKDGv3(); p.randomSeed = int(rng.integers(1, 2**31 - 1))
        assert AllChem.EmbedMolecule(m, p) == 0, f"embed failed for {smi}"
        (AllChem.UFFOptimizeMolecule if nrad else AllChem.MMFFOptimizeMolecule)(m, maxIters=5000)
        el = [a.GetSymbol() for a in m.GetAtoms()]
        x = m.GetConformer().GetPositions()
        out.append((el, x - x.mean(0)))
    return out, CalcMolFormula(Chem.AddHs(base)), nrad, vinyls(base), len(isomers)


def rand_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q); a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec"); ap.add_argument("--out"); ap.add_argument("--conf", type=int, default=6)
    a = ap.parse_args()
    S = json.load(open(a.spec))
    rng = np.random.default_rng(S.get("seed", 11))
    box = float(S.get("box", 62.0))
    lib, info_sp = {}, {}
    for s, d in S["species"].items():
        lib[s], formula, nrad, nvin, niso = conformers(d["smiles"], a.conf, rng)
        assert nvin + nrad <= d["groups"] + nrad, s
        info_sp[s] = {"smiles": d["smiles"], "formula": formula, "count": d["count"], "atoms": len(lib[s][0][0]),
                      "radicals": nrad, "vinyls": nvin, "groups": d["groups"],
                      "mass": round(sum(MASS[e] for e in lib[s][0][0]), 3), "stereoisomers": niso}
    order = [s for s, d in S["species"].items() for _ in range(d["count"])]
    rng.shuffle(order)
    E, X = [], []
    for s in order:
        el, x0 = lib[s][int(rng.integers(len(lib[s])))]
        for _ in range(50000):
            x = (x0 @ rand_rot(rng).T + rng.uniform(0, box, 3)) % box
            if X and cKDTree(np.array(X), boxsize=box).query(x, k=1)[0].min() < 2.0:
                continue
            E += el; X += list(x); break
        else:
            raise RuntimeError("could not place molecule; increase box")
    X = np.array(X)
    ntypes = 5 if "S" in E else 4
    mass = sum(MASS[e] for e in E)
    out = a.out or f"{S['name']}_init.data"
    with open(out, "w", newline="\n") as fh:
        fh.write(f"{S['name']} {len(order)} molecules: " + ", ".join(f"{s} {d['count']}" for s, d in S["species"].items())
                 + f" (H=1 C=2 N=3 O=4{' S=5' if ntypes == 5 else ''})\n\n{len(E)} atoms\n{ntypes} atom types\n\n")
        for ax in "xyz":
            fh.write(f"0.0 {box} {ax}lo {ax}hi\n")
        fh.write("\nMasses\n\n1 1.008\n2 12.011\n3 14.007\n4 15.999\n" + ("5 32.06\n" if ntypes == 5 else "")
                 + "\nAtoms # atomic\n\n")
        for i, (e, p) in enumerate(zip(E, X), 1):
            fh.write(f"{i} {TYPE[e]} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
    groups = sum(v["groups"] * v["count"] for v in info_sp.values())
    vin = sum(v["vinyls"] * v["count"] for v in info_sp.values())
    rad = sum(v["radicals"] * v["count"] for v in info_sp.values())
    wt = {}
    for s, v in info_sp.items():
        k = S["species"][s].get("parent", s); wt[k] = wt.get(k, 0) + v["mass"] * v["count"]
    info = {"name": S["name"], "species": info_sp, "molecules": len(order), "atoms": len(E), "mass_amu": round(mass, 2),
            "wt_percent": {k: round(100 * w / mass, 1) for k, w in wt.items()},
            "cc_groups": groups, "vinyls_start": vin, "radicals_seeded": rad,
            "conversion_start": round(1 - vin / groups, 4), "rho_target": S["rho"],
            "L_FINAL_A": round((mass / 6.02214076e23 / S["rho"] * 1e24) ** (1 / 3), 2), "box_pack_A": box,
            "seed": S.get("seed", 11), "note": S.get("note", "")}
    json.dump(info, open(os.path.splitext(out)[0].replace("_init", "") + "_build_info.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in info.items() if k != "species"}, indent=1))
    for s, v in info_sp.items():
        print(f"  {s:5s} x{v['count']:3d}  {v['formula']:12s} {v['atoms']} at  rad {v['radicals']} vinyl {v['vinyls']}")


if __name__ == "__main__":
    main()
