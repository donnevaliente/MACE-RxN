#!/usr/bin/env python3
"""
make_pbd_oligomers.py - real polybutadiene model molecules for the PBD-TAIC boxes.

History: the original pbd_1 / pbd_m1 / pbd_2 (Avogadro, C16H16-17) were conjugated polyene radicals, not PBD
(found 2026-11-07). PBD grade used in the experiments: ~93 % cis-1,4, the rest trans-1,4 and 1,2-vinyl.

All molecules are 4-mers (16 C, H-terminated: C16H26 closed shell), like the old ones. The microstructure is set
by mixing backbones; radicals are ALLYLIC (one H removed next to a C=C, what triplet benzophenone abstracts):
  species   backbone (units)        radicals (atom map)          box fraction
  pbd_2     cis cis cis cis          2  (CH2 maps 4 and 13)        0.56
  pbd_1     cis cis cis cis          1  (inner CH2 map 8)          0.16
  pbd_t1    cis cis TRANS cis        1  (CH2 map 12, next to trans) 0.14
  pbd_m1    cis VINYL cis cis        1  (tertiary CH map 6)        0.14
  -> units: 93.0 % cis-1,4, 3.5 % trans-1,4, 3.5 % 1,2-vinyl; 1-radical : 2-radical = 44 : 56 as before.
Geometry: RDKit ETKDG + MMFF94 on the closed-shell chain, then the chosen H atoms are deleted (MLIP relaxes them).
Usage (ffenv python with RDKit): python make_pbd_oligomers.py OUTDIR  -> pbd_*.xyz + pbd_species.json
"""
import json
import sys

from rdkit import Chem
from rdkit.Chem import AllChem

CISx4 = ("[CH3:1]/[CH:2]=[CH:3]\\[CH2:4][CH2:5]/[CH:6]=[CH:7]\\[CH2:8][CH2:9]/[CH:10]=[CH:11]\\[CH2:12]"
         "[CH2:13]/[CH:14]=[CH:15]\\[CH3:16]")
CCTC = ("[CH3:1]/[CH:2]=[CH:3]\\[CH2:4][CH2:5]/[CH:6]=[CH:7]\\[CH2:8][CH2:9]/[CH:10]=[CH:11]/[CH2:12]"
        "[CH2:13]/[CH:14]=[CH:15]\\[CH3:16]")
CVCC = ("[CH3:1]/[CH:2]=[CH:3]\\[CH2:4][CH2:5][CH:6]([CH:7]=[CH2:8])[CH2:9]/[CH:10]=[CH:11]\\[CH2:12]"
        "[CH2:13]/[CH:14]=[CH:15]\\[CH3:16]")
SPECIES = {   # file: (smiles, radical atom maps, box fraction, n_cis, n_trans, n_vinyl)
    "pbd_2.xyz": (CISx4, [4, 13], 0.56, 4, 0, 0),
    "pbd_1.xyz": (CISx4, [8], 0.16, 4, 0, 0),
    "pbd_t1.xyz": (CCTC, [12], 0.14, 3, 1, 0),
    "pbd_m1.xyz": (CVCC, [6], 0.14, 3, 0, 1),
}


def build(smi, sites, seed=7):
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    AllChem.MMFFOptimizeMolecule(mol, maxIters=5000)
    Chem.AssignStereochemistryFrom3D(mol)
    stereo = [str(b.GetStereo()) for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE]
    amap = {a.GetAtomMapNum(): a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum()}
    drop = set()
    for m in sites:
        hs = [n.GetIdx() for n in mol.GetAtomWithIdx(amap[m]).GetNeighbors() if n.GetSymbol() == "H"]
        drop.add(hs[0])
    return mol, [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in drop], stereo


def main(out):
    info = {}
    for name, (smi, sites, frac, nc, nt, nv) in SPECIES.items():
        mol, keep, stereo = build(smi, sites)
        conf = mol.GetConformer()
        with open(f"{out}/{name}", "w", newline="\n") as fh:
            fh.write(f"{len(keep)}\nPBD 4-mer cis/trans/vinyl = {nc}/{nt}/{nv}, allylic radicals at maps {sites}\n")
            for i in keep:
                p = conf.GetAtomPosition(i)
                fh.write(f"{mol.GetAtomWithIdx(i).GetSymbol()} {p.x:.5f} {p.y:.5f} {p.z:.5f}\n")
        info[name] = {"fraction": frac, "radicals": len(sites), "cis": nc, "trans": nt, "vinyl": nv,
                      "double_bond_stereo": stereo}
        print(name, info[name])
    u = {k: sum(v["fraction"] * v[k] for v in info.values()) / 4 for k in ("cis", "trans", "vinyl")}
    print("unit fractions:", {k: round(100 * v, 1) for k, v in u.items()})
    json.dump(info, open(f"{out}/pbd_species.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
