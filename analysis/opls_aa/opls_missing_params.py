#!/usr/bin/env python3
"""opls_missing_params.py - which bonded OPLS-AA parameters are missing for a network (diagnostic).
Usage: ffenv/python.exe opls_missing_params.py cured_v2.data"""
import collections
import sys

import opls_build as ob
import network_tools as nt
from foyer import Forcefield
import parmed as pmd
import networkx as nx

fr = nt.read_data(sys.argv[1])
net = ob.Net(fr); net.close_shell()
s = pmd.Structure()
for i, e in enumerate(net.el):
    at = pmd.Atom(name=e, atomic_number=ob.Z[e], mass=ob.MASS[e]); at.xx, at.xy, at.xz = net.x[i]
    s.add_atom(at, resname="M", resnum=0)
for i, j in net.G.edges():
    s.bonds.append(pmd.Bond(s.atoms[i], s.atoms[j]))
ff = Forcefield(name="oplsaa")
t = ff.apply(s, assert_bond_params=False, assert_angle_params=False, assert_dihedral_params=False,
             assert_improper_params=False)
cls = {name: ff._atomTypes[name].atomClass for name in ff._atomTypes}
desc = {}
for name in set(a.type for a in t.atoms):
    desc[name] = ff.atomTypeDesc.get(name, "") if hasattr(ff, "atomTypeDesc") else ""
print("types used:", {n: (cls[n], desc[n]) for n in sorted(set(a.type for a in t.atoms))})
mb = collections.Counter()
for b in t.bonds:
    if b.type is None:
        mb["-".join(sorted([cls[b.atom1.type], cls[b.atom2.type]]))] += 1
ma = collections.Counter()
pa = set((a.atom1.idx, a.atom2.idx, a.atom3.idx) for a in t.angles)
G = net.G
n_ang = 0
for j in G.nodes:
    nb = list(G.neighbors(j))
    for x in range(len(nb)):
        for y in range(x + 1, len(nb)):
            n_ang += 1
            i, k = nb[x], nb[y]
            if (i, j, k) not in pa and (k, j, i) not in pa:
                c = [cls[t.atoms[i].type], cls[t.atoms[j].type], cls[t.atoms[k].type]]
                if c[0] > c[2]:
                    c = c[::-1]
                ma[f"{c[0]}-{c[1]}-{c[2]}  ({t.atoms[i].type},{t.atoms[j].type},{t.atoms[k].type})"] += 1
print("bonds missing:", dict(mb))
print(f"angles: graph {n_ang}, parameterized {len(t.angles)}; missing by class:")
agg = collections.Counter()
for k, v in ma.items():
    agg[k.split("  ")[0]] += v
for k, v in agg.most_common():
    print(f"  {v:4d}  {k}")
print("examples:", list(ma.most_common(12)))
pd = set()
for d in t.rb_torsions:
    pd.add((d.atom1.idx, d.atom2.idx, d.atom3.idx, d.atom4.idx))
md = collections.Counter()
nd = 0
for j, k in G.edges():
    for i in G.neighbors(j):
        if i == k:
            continue
        for l in G.neighbors(k):
            if l in (j, i):
                continue
            nd += 1
            if (i, j, k, l) not in pd and (l, k, j, i) not in pd:
                c = [cls[t.atoms[q].type] for q in (i, j, k, l)]
                if (c[1], c[0]) > (c[2], c[3]):
                    c = c[::-1]
                md["-".join(c)] += 1
print(f"dihedrals: graph {nd}, parameterized {len(t.rb_torsions)}; missing by class:")
for k, v in md.most_common(30):
    print(f"  {v:4d}  {k}")
