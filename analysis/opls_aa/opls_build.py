#!/usr/bin/env python3
"""
opls_build.py - OPLS-AA LAMMPS model of an MLIP-cured network (PUBLICATION_PLAN Phase 5, argument E).

Same atoms, same bonds, same conversion as the MLIP network; only the force field changes. Steps:
  1. read the MLIP data file (atom_style atomic, 1=H 2=C 3=N 4=O), perceive bonds (analysis_v2/network_tools.py)
  2. make it closed-shell, because OPLS-AA has no radical or cumulene types:
       * every unpaired electron (Kekule matching) gets an H, 1.09 A from the atom
       * every 2-coordinate C (C=C=C left by the reactive cure) gets one H, and one of its C=C partners gets one H
         (C=C=C -> C=CH-CH)
     repeated until no radical / 2-coordinate C is left; the added H are listed in the report
  3. type all atoms with foyer OPLS-AA (Jorgensen 1996 + later), all bonded parameters required
  4. write a LAMMPS data file (units real, atom_style full; harmonic bonds/angles, multi/harmonic dihedrals = OPLS
     Ryckaert-Bellemans, cvff impropers) + the pair coefficients, and a JSON report (types, net charge, added H)

Usage: ffenv/python.exe opls_build.py cured_v2.data --out opls_network [--label "PBD-TAIC 60:40"]
  -> opls_network.data, opls_network.coeffs (include file), opls_network_report.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_v2"))
import network_tools as nt  # noqa: E402

Z = {"H": 1, "C": 6, "N": 7, "O": 8}
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999}


class Net:
    """Mutable closed-shell builder: element list, coordinates, explicit graph."""

    def __init__(self, fr):
        self.box = fr.box.copy()
        self.el = list(fr.el)
        self.x = [p.copy() for p in fr.x]
        self.G = nt.build_bonds(fr)
        self.added = []          # (parent index, reason)

    def frame(self):
        return nt.Frame(np.arange(1, len(self.el) + 1), np.array(self.el), np.array(self.x), self.box)

    def d(self, i, j):
        return nt.mic(self.x[j] - self.x[i], self.box)

    def add_h(self, i, direction, reason):
        v = direction / np.linalg.norm(direction)
        k = len(self.el)
        self.el.append("H"); self.x.append((self.x[i] + 1.09 * v) % self.box)
        self.G.add_node(k, el="H", id=k + 1); self.G.add_edge(i, k)
        self.added.append((i, reason))

    def away(self, i, extra=()):
        """Direction pointing away from the neighbours of i (plane normal if they cancel)."""
        nb = [j for j in self.G.neighbors(i)] + list(extra)
        d = np.array([self.d(i, j) for j in nb])
        v = -d.sum(0)
        if np.linalg.norm(v) < 0.3 * len(nb) and len(d) >= 2:
            v = np.cross(d[0], d[1])
            if np.linalg.norm(v) < 1e-3:                      # linear: any perpendicular
                v = np.cross(d[0], [1.0, 0.3, 0.1])
        return v

    def close_shell(self, max_iter=200):
        for _ in range(max_iter):
            fr = self.frame()
            deficit = nt.valence_deficit(fr, self.G)
            if (deficit < 0).any():
                raise SystemExit(f"over-coordinated atoms: {np.where(deficit < 0)[0][:10]}")
            n_unp, rad, pi, _ = nt.unpaired_electrons(fr, self.G)
            sp = [i for i in range(len(self.el)) if self.el[i] == "C" and self.G.degree(i) == 2]
            if not n_unp and not sp:
                return
            if sp:      # C=C=C: H on the central C and on one C=C partner (prefer a partner that is not sp itself)
                i = sp[0]
                partners = [b if a == i else a for a, b in pi if i in (a, b)]
                partners.sort(key=lambda j: self.G.degree(j) == 2)
                self.add_h(i, self.away(i), "sp C (C=C=C)")
                if partners:
                    self.add_h(partners[0], self.away(partners[0]), "C=C partner of sp C")
                continue
            matched = collections.Counter()
            for a_, b_ in pi:
                matched[a_] += 1; matched[b_] += 1
            for i in rad:
                for _k in range(deficit[i] - matched[i]):
                    self.add_h(int(i), self.away(int(i)), "radical")
        raise SystemExit("could not make the network closed-shell")


def typed_structure(net):
    import parmed as pmd
    from foyer import Forcefield
    s = pmd.Structure()
    comp = {}
    for m, cc in enumerate(sorted(nx.connected_components(net.G), key=min)):
        for i in cc:
            comp[i] = m
    for i, e in enumerate(net.el):
        at = pmd.Atom(name=e, atomic_number=Z[e], mass=MASS[e])
        at.xx, at.xy, at.xz = net.x[i]
        s.add_atom(at, resname=f"M{comp[i]}", resnum=comp[i])
    for i, j in net.G.edges():
        s.bonds.append(pmd.Bond(s.atoms[i], s.atoms[j]))
    ff = Forcefield(name="oplsaa")
    t = ff.apply(s, assert_bond_params=True, assert_angle_params=True, assert_dihedral_params=True,
                 assert_improper_params=False)
    return t, comp


def write_lammps(t, net, comp, out, label):
    """atom_style full, units real. Types are numbered in first-appearance order of the OPLS names."""
    tnames = []
    for a in t.atoms:
        if a.type not in tnames:
            tnames.append(a.type)
    tid = {n: k + 1 for k, n in enumerate(tnames)}
    first = {a.type: a for a in reversed(t.atoms)}

    def uniq(items, key):
        keys, ids = [], []
        for it in items:
            k = key(it)
            if k not in keys:
                keys.append(k)
            ids.append(keys.index(k) + 1)
        return keys, ids

    bk, bid = uniq(t.bonds, lambda b: (round(b.type.k, 4), round(b.type.req, 4)))
    ak, aid = uniq(t.angles, lambda a: (round(a.type.k, 4), round(a.type.theteq, 3)))
    for d in t.rb_torsions:
        if abs(d.type.c5) > 1e-8:
            raise SystemExit("RB c5 != 0: not representable as multi/harmonic")
    # RB: E = sum_n C_n cos^n(psi), psi = phi - 180  ->  multi/harmonic A_{n+1} = C_n (-1)^n
    dk, did = uniq(t.rb_torsions, lambda d: tuple(round(c * (-1) ** n, 5) for n, c in
                                                  enumerate((d.type.c0, d.type.c1, d.type.c2, d.type.c3, d.type.c4))))
    imps = list(t.dihedrals) + list(t.impropers)
    ik, iid = uniq(imps, lambda d: (round(d.type.phi_k, 5), 1 if abs(d.type.phase) < 1 else -1, int(d.type.per)))
    box = net.box
    q = np.array([a.charge for a in t.atoms])
    with open(out + ".data", "w", newline="\n") as fh:
        fh.write(f"{label} OPLS-AA (foyer), from MLIP-cured network; units real\n\n")
        fh.write(f"{len(t.atoms)} atoms\n{len(t.bonds)} bonds\n{len(t.angles)} angles\n"
                 f"{len(t.rb_torsions)} dihedrals\n{len(imps)} impropers\n\n")
        fh.write(f"{len(tnames)} atom types\n{len(bk)} bond types\n{len(ak)} angle types\n"
                 f"{len(dk)} dihedral types\n{max(1, len(ik))} improper types\n\n")
        for k, d in enumerate("xyz"):
            fh.write(f"0.0 {box[k]:.6f} {d}lo {d}hi\n")
        fh.write("\nMasses\n\n")
        for n in tnames:
            fh.write(f"{tid[n]} {first[n].mass:.4f}  # {n}\n")
        fh.write("\nAtoms  # full\n\n")
        for k, a in enumerate(t.atoms, 1):
            fh.write(f"{k} {comp[a.idx] + 1} {tid[a.type]} {a.charge:.6f} {a.xx:.5f} {a.xy:.5f} {a.xz:.5f}\n")
        fh.write("\nBonds\n\n")
        for k, (b, ty) in enumerate(zip(t.bonds, bid), 1):
            fh.write(f"{k} {ty} {b.atom1.idx + 1} {b.atom2.idx + 1}\n")
        fh.write("\nAngles\n\n")
        for k, (a, ty) in enumerate(zip(t.angles, aid), 1):
            fh.write(f"{k} {ty} {a.atom1.idx + 1} {a.atom2.idx + 1} {a.atom3.idx + 1}\n")
        fh.write("\nDihedrals\n\n")
        for k, (d, ty) in enumerate(zip(t.rb_torsions, did), 1):
            fh.write(f"{k} {ty} {d.atom1.idx + 1} {d.atom2.idx + 1} {d.atom3.idx + 1} {d.atom4.idx + 1}\n")
        if imps:
            fh.write("\nImpropers\n\n")
            for k, (d, ty) in enumerate(zip(imps, iid), 1):
                fh.write(f"{k} {ty} {d.atom1.idx + 1} {d.atom2.idx + 1} {d.atom3.idx + 1} {d.atom4.idx + 1}\n")
    with open(out + ".coeffs", "w", newline="\n") as fh:
        fh.write("# OPLS-AA coefficients (units real) written by opls_build.py\n")
        for n in tnames:
            a = first[n]
            fh.write(f"pair_coeff {tid[n]} {tid[n]} {a.atom_type.epsilon:.6f} {a.atom_type.sigma:.6f}  # {n}\n")
        for k, (kk, r0) in enumerate(bk, 1):
            fh.write(f"bond_coeff {k} {kk:.4f} {r0:.4f}\n")
        for k, (kk, th) in enumerate(ak, 1):
            fh.write(f"angle_coeff {k} {kk:.4f} {th:.3f}\n")
        for k, A in enumerate(dk, 1):
            fh.write("dihedral_coeff {} {}\n".format(k, " ".join(f"{v:.5f}" for v in A)))
        if ik:
            for k, (kk, sgn, per) in enumerate(ik, 1):
                fh.write(f"improper_coeff {k} {kk:.5f} {sgn} {per}\n")
        else:
            fh.write("improper_coeff 1 0.0 1 2\n")
    return {"atom_types": len(tnames), "bond_types": len(bk), "angle_types": len(ak), "dihedral_types": len(dk),
            "improper_types": len(ik), "net_charge_e": round(float(q.sum()), 5),
            "max_abs_charge": round(float(np.abs(q).max()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", default="opls_network")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    fr = nt.read_data(a.data)
    net = Net(fr)
    n0 = len(net.el)
    net.close_shell()
    t, comp = typed_structure(net)
    rep = {"source": a.data, "label": a.label, "atoms_mlip": n0, "atoms_opls": len(net.el),
           "H_added": collections.Counter(r for _, r in net.added),
           "molecules": len(set(comp.values())),
           "types": dict(collections.Counter(at.type for at in t.atoms).most_common())}
    rep.update(write_lammps(t, net, comp, a.out, a.label))
    m = sum(MASS[e] for e in net.el)
    rep["density_start_g_cm3"] = round(m / 6.02214076e23 / (np.prod(net.box) * 1e-24), 4)
    json.dump(rep, open(a.out + "_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
