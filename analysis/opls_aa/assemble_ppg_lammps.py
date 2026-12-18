#!/usr/bin/env python3
"""
assemble_ppg_lammps.py - periodic OPLS-AA LAMMPS model of an MLIP-cured network from PolyParGen/LigParGen output.

Inputs: the CML map of make_polypargen_cml.py (which box atom each CML atom is; caps; cut periodic bonds) and one
(CML, LMP) pair per molecule. Steps:
  1. LMP atom -> CML atom by bond-graph matching (check_ppg_lmp.lmp_to_cml; PolyParGen renumbers atoms and its
     coordinates do not follow its own numbering)
  2. every closed-shell atom (MLIP atoms + the H that closed the radicals) gets its LigParGen type (mass, LJ) and
     charge; coordinates = MLIP positions (CML coordinates wrapped into the MLIP box)
  3. the H caps on the cut periodic bonds are dropped; each cap's charge goes to its parent atom (net charge kept)
  4. bonded terms that contain a cap are dropped; the cut bonds are re-made with generic OPLS-AA alkane terms
     (CT-CT bond, CT-CT-X angles, X-CT-CT-Y torsions; Jorgensen 1996) - all cuts are saturated C-C by construction
  5. LAMMPS data file (units real, atom_style full) with all coefficient sections; styles as LigParGen:
     lj/cut/coul/long + geometric mixing, harmonic bonds/angles, opls dihedrals, cvff impropers, special 0 0 0.5
Usage: ffenv/python.exe assemble_ppg_lammps.py --data pbdc6040bp/cure_v2_c3.data --map ppg/v2/pbdc6040_map.json
         --mol ppg/v2/pbdc6040_mol01.cml:ppg/v2/pbdc6040_mol01.lmp ... --out opls_pbdc6040
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis_v2"))
import check_ppg_lmp as cp  # noqa: E402
import network_tools as nt  # noqa: E402

MEL = {12.011: "C", 1.008: "H", 14.007: "N", 15.999: "O"}
# generic OPLS-AA terms for the re-made cut bonds (kcal/mol, A, deg; opls K1..K4)
CUT_BOND = (268.0, 1.529)                                   # CT-CT
CUT_ANGLE = {"CCC": (58.35, 112.7), "HCC": (37.5, 110.7), "NCC": (80.0, 111.2), "MCC": (63.0, 111.1)}
CUT_DIH = {"CCCC": (1.740, -0.157, 0.279, 0.0), "HCCC": (0.0, 0.0, 0.300, 0.0), "HCCH": (0.0, 0.0, 0.300, 0.0),
           "MCCC": (1.711, -0.500, 0.663, 0.0), "MCCH": (0.0, 0.0, 0.366, 0.0), "NCCC": (1.964, 0.0, 0.0, 0.0),
           "NCCH": (0.0, 0.0, 0.300, 0.0), "MCCM": (1.711, -0.500, 0.663, 0.0), "NCCM": (1.964, 0.0, 0.0, 0.0),
           "NCCN": (1.964, 0.0, 0.0, 0.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--map", required=True)
    ap.add_argument("--mol", nargs="+", required=True, help="cml:lmp per molecule, in map order")
    ap.add_argument("--out", required=True); ap.add_argument("--label", default="")
    a = ap.parse_args()
    fr = nt.read_data(a.data)
    M = json.load(open(a.map))
    n_cs = M["atoms_closed_shell"]
    box = fr.box
    mass = np.zeros(n_cs); eps = np.zeros(n_cs); sig = np.zeros(n_cs); q = np.zeros(n_cs)
    X = np.zeros((n_cs, 3)); el = [""] * n_cs; molid = np.zeros(n_cs, int); seen = np.zeros(n_cs, bool)
    terms = {"Bonds": [], "Angles": [], "Dihedrals": [], "Impropers": []}
    ncol = {"Bonds": 2, "Angles": 2, "Dihedrals": 4, "Impropers": 3}
    nat = {"Bonds": 2, "Angles": 3, "Dihedrals": 4, "Impropers": 4}
    dropped = collections.Counter(); cap_q = 0.0
    assert len(a.mol) == len(M["molecules"]), "one cml:lmp pair per molecule in the map"
    for m, (spec, mm) in enumerate(zip(a.mol, M["molecules"]), 1):
        cml_f, lmp_f = spec.split(":")
        assert os.path.basename(cml_f) == mm["file"], f"{cml_f} is not {mm['file']}"
        cel, CX, CB = cp.read_cml(cml_f)
        S = cp.read_lmp(lmp_f)
        lm = {int(r[0]): float(r[1]) for r in S["Masses"]}
        pc = {int(r[0]): (float(r[1]), float(r[2])) for r in S["Pair Coeffs"]}
        atoms = {int(r[0]): r for r in S["Atoms"]}
        lid = sorted(atoms)
        el_l = {k: MEL[round(lm[int(atoms[k][2])], 3)] for k in lid}
        lb = [(int(r[2]), int(r[3])) for r in S["Bonds"]]
        mp = cp.lmp_to_cml(cel, CX, CB, lid, el_l, None, lb)["map"]
        src = mm["box_atom_of_cml_atom"]                          # CML (1-based) -> closed-shell index or -1-parent
        glob_of = {}
        for k in lid:
            g = src[mp[k] - 1]
            t = int(atoms[k][2])
            if g < 0:
                q[-1 - g] += float(atoms[k][3]); cap_q += float(atoms[k][3]); glob_of[k] = None
                continue
            glob_of[k] = g
            assert not seen[g], f"atom {g} assigned twice"
            seen[g] = True
            mass[g] = lm[t]; eps[g], sig[g] = pc[t]; q[g] += float(atoms[k][3])
            X[g] = CX[mp[k] - 1] % box; el[g] = el_l[k]; molid[g] = m
        for sec in terms:
            coef = {int(r[0]): tuple(float(v) for v in r[1:1 + ncol[sec]]) for r in S.get(sec.rstrip("s") + " Coeffs", [])}
            if sec == "Dihedrals":
                coef = {int(r[0]): tuple(float(v) for v in r[1:5]) for r in S["Dihedral Coeffs"]}
            if sec == "Impropers":
                coef = {int(r[0]): (float(r[1]), int(float(r[2])), int(float(r[3]))) for r in S["Improper Coeffs"]}
            for r in S.get(sec, []):
                g = [glob_of[int(x)] for x in r[2:2 + nat[sec]]]
                if any(x is None for x in g):
                    dropped[sec] += 1; continue
                terms[sec].append((tuple(g), coef[int(r[1])]))
    assert seen.all(), f"{(~seen).sum()} closed-shell atoms got no parameters"

    # re-make the cut periodic bonds
    adj = collections.defaultdict(set)
    for (i, j), _ in terms["Bonds"]:
        adj[i].add(j); adj[j].add(i)
    cuts = [tuple(c) for c in M["cut_periodic_bonds"]]
    for i, j in cuts:
        assert el[i] == "C" and el[j] == "C"
        adj[i].add(j); adj[j].add(i)
        terms["Bonds"].append(((i, j), CUT_BOND))
    sp2 = {i for i in range(n_cs) if el[i] == "C" and len(adj[i]) == 3}

    def lab(x):
        return "M" if x in sp2 else el[x]

    added = collections.Counter()
    have_a = {(min(t[0], t[2]), t[1], max(t[0], t[2])) for t, _ in terms["Angles"]}
    have_d = {t if t[1] < t[2] else t[::-1] for t, _ in terms["Dihedrals"]}
    for i, j in cuts:
        for p, r in ((i, j), (j, i)):
            for x in adj[p] - {r}:
                key = (min(x, r), p, max(x, r))
                if key in have_a:
                    continue
                have_a.add(key)
                k = "".join(sorted([lab(x), "C"]))
                code = {"CC": "CCC", "CH": "HCC", "CN": "NCC", "CM": "MCC"}[k]
                terms["Angles"].append(((x, p, r), CUT_ANGLE[code])); added["angle " + code] += 1
        # torsions with the cut bond as central bond, or as a terminal bond
        cands = [(x, i, j, y) for x in adj[i] - {j} for y in adj[j] - {i}]
        for p, r in ((i, j), (j, i)):
            for x in adj[p] - {r}:
                cands += [(r, p, x, y) for y in adj[x] - {p}]
        for t in cands:
            if len(set(t)) < 4:
                continue
            key = t if t[1] < t[2] else t[::-1]
            if key in have_d:
                continue
            have_d.add(key)
            ends = sorted([lab(t[0]), lab(t[3])], key="HCMN".index)
            mid = sorted([lab(t[1]), lab(t[2])])
            if mid != ["C", "C"]:                 # central bond touches an sp2 / N atom: use the allylic analogue
                ends = sorted(["M", lab(t[0]) if lab(t[1]) == "C" else lab(t[3])], key="HCMN".index)
            code = {("H", "H"): "HCCH", ("H", "C"): "HCCC", ("C", "C"): "CCCC", ("C", "M"): "MCCC",
                    ("H", "M"): "MCCH", ("M", "M"): "MCCM", ("C", "N"): "NCCC", ("H", "N"): "NCCH",
                    ("M", "N"): "NCCM", ("N", "N"): "NCCN"}[tuple(ends)]
            terms["Dihedrals"].append((t, CUT_DIH[code])); added["dihedral " + code] += 1

    # types
    def uniq(items):
        keys, ids = {}, []
        for _, c in items:
            ids.append(keys.setdefault(c, len(keys) + 1))
        return keys, ids
    at_key = [(round(mass[g], 3), round(eps[g], 6), round(sig[g], 6)) for g in range(n_cs)]
    akeys = {}
    atype = [akeys.setdefault(k, len(akeys) + 1) for k in at_key]
    types = {s: uniq(terms[s]) for s in terms}
    with open(a.out + ".data", "w", newline="\n") as fh:
        fh.write(f"{a.label} OPLS-AA (PolyParGen/LigParGen) on the MLIP-cured network; units real\n\n")
        fh.write(f"{n_cs} atoms\n" + "".join(f"{len(terms[s])} {s.lower()}\n" for s in terms) + "\n")
        fh.write(f"{len(akeys)} atom types\n" + "".join(f"{len(types[s][0])} {s.lower()[:-1]} types\n" for s in terms))
        fh.write("\n" + "".join(f"0.0 {box[k]:.6f} {d}lo {d}hi\n" for k, d in enumerate("xyz")))
        fh.write("\nMasses\n\n" + "".join(f"{v} {k[0]:.3f}\n" for k, v in akeys.items()))
        fh.write("\nPair Coeffs # lj/cut/coul/long\n\n" + "".join(f"{v} {k[1]:.6f} {k[2]:.6f}\n" for k, v in akeys.items()))
        for s in terms:
            nm = {"Bonds": "Bond", "Angles": "Angle", "Dihedrals": "Dihedral", "Impropers": "Improper"}[s]
            fh.write(f"\n{nm} Coeffs\n\n" + "".join(
                f"{v} " + " ".join(str(int(x)) if isinstance(x, int) else f"{x:.5f}" for x in k) + "\n"
                for k, v in types[s][0].items()))
        fh.write("\nAtoms # full\n\n")
        for g in range(n_cs):
            fh.write(f"{g + 1} {molid[g]} {atype[g]} {q[g]:.6f} {X[g][0]:.5f} {X[g][1]:.5f} {X[g][2]:.5f}\n")
        for s in terms:
            fh.write(f"\n{s}\n\n")
            for k, ((t, _), ty) in enumerate(zip(terms[s], types[s][1]), 1):
                fh.write(f"{k} {ty} " + " ".join(str(x + 1) for x in t) + "\n")
    rep = {"label": a.label, "atoms": n_cs, "mlip_atoms": M["atoms_mlip"], "closed_shell_H": n_cs - M["atoms_mlip"],
           "net_charge_e": round(float(q.sum()), 6), "cap_charge_moved_e": round(cap_q, 4),
           "terms": {s: len(terms[s]) for s in terms}, "types": {s: len(types[s][0]) for s in terms},
           "atom_types": len(akeys), "dropped_cap_terms": dict(dropped), "cut_bonds_remade": len(cuts),
           "cut_terms_added": dict(added), "density_g_cm3_real_masses": round(float(mass.sum() / 6.02214076e23 /
                                                                            (np.prod(box) * 1e-24)), 4)}
    json.dump(rep, open(a.out + "_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
