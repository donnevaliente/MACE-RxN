#!/usr/bin/env python3
"""
ring_check_v2.py - small rings (3-, 4-, 5-membered, heavy atoms) in a cured network and their history.

Why (2026-11-08): the cured PBD-TAIC 60:40 network (gen 5.3) holds 4 cyclopropane + 3 cyclobutane rings. Radical
cure should not normally make them (cyclopropylcarbinyl radicals reopen in ns), and the cure restraints only pull
atoms of DIFFERENT molecules that are >= 6 bonds apart, so these rings form in unbiased MLIP dynamics.

For one system folder it reports
  1. ring counts in every saved structure (uncured reference -> start -> each cure cycle -> cured -> tension end)
  2. for every ring: size, elements, original molecules (intra/inter), species formulas, bond lengths
  3. ring history over the cure trajectories: when each ring formed, whether it opened again (absent >= GAP frames
     in a row, so bond-cutoff flicker of a strained bond is not counted as opening)
  4. rings in the cured structure vs the end of each tension run (opened / new under 30 % strain at 300 K)

Usage: python ring_check_v2.py <system_dir> [--ref FILE] [--out rings_v2]
Light CPU job: submit with slurm/submit_ring_check_v2.sh (-p single), never on the login node.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import network_tools as nt  # noqa: E402

REF_CANDIDATES = ["dvbpc_box.data", "dvbpc_init.data", "pbd_taic_bp_init.data", "pbd_taic_init.data"]
START_CANDIDATES = ["dvbpc_hypercured.data", "dvbpc_equil_v2.data", "pbd_taic_bp_equil.data",
                    "init_v2_minimized.data"]
GAP = 3


def small_rings(fr, G, maxsize=5):
    """Simple cycles of 3..maxsize heavy atoms. Returns {frozenset(atom ids): tuple(row indices in ring order)}."""
    heavy = [i for i in G if fr.el[i] != "H"]
    H = G.subgraph(heavy)
    rings = {}
    for a in H:
        stack = [(a, (a,))]
        while stack:
            v, path = stack.pop()
            for w in H[v]:
                if w == a and len(path) >= 3:
                    key = frozenset(int(fr.ids[i]) for i in path)
                    rings.setdefault(key, path)
                elif w > a and w not in path and len(path) < maxsize:
                    stack.append((w, path + (w,)))
    return rings


def formula(el):
    f = {}
    for e in el:
        f[e] = f.get(e, 0) + 1
    return "".join(f"{e}{f[e] if f[e] > 1 else ''}" for e in ("C", "H", "N", "O") if e in f)


def describe(fr, G, path, mol_of_id, mol_formula):
    ids = [int(fr.ids[i]) for i in path]
    L = [float(np.linalg.norm(nt.mic(fr.x[path[(k + 1) % len(path)]] - fr.x[path[k]], fr.box)))
         for k in range(len(path))]
    mols = sorted({mol_of_id.get(i, -1) for i in ids})
    chords = sum(1 for a in path for b in path if a < b and G.has_edge(a, b)) - len(path)
    return {"size": len(path), "atoms": ids, "elements": "".join(fr.el[i] for i in path),
            "nH": [sum(fr.el[j] == "H" for j in G[i]) for i in path],
            "degree": [G.degree(i) for i in path],
            "bond_A": [round(x, 3) for x in L], "chords": chords,
            "molecules": mols, "intramolecular": len(mols) == 1,
            "species": [mol_formula.get(m, "?") for m in mols]}


def count(rings):
    c = {3: 0, 4: 0, 5: 0}
    for k in rings:
        c[len(k)] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--out", default="rings_v2")
    ap.add_argument("--every", type=int, default=1, help="use every n-th trajectory frame")
    ap.add_argument("--traj-glob", default="traj_cure_v2_c*.lammpstrj", help="trajectories for the ring history")
    ap.add_argument("--skip-structures", action="store_true", help="only the trajectory history")
    a = ap.parse_args()
    os.chdir(a.dir)
    res = {"dir": os.getcwd(), "gap_frames": GAP}

    ref_file = a.ref or next((f for f in REF_CANDIDATES if os.path.exists(f)), None)
    mol_of_id, mol_formula = {}, {}
    if ref_file:
        ref = nt.read_data(ref_file)
        mol, _ = nt.molecule_map(ref, nt.build_bonds(ref))
        mol_of_id = dict(zip(ref.ids.tolist(), mol.tolist()))
        for m in set(mol.tolist()):
            mol_formula[m] = formula(ref.el[mol == m])
    res["ref"] = ref_file

    # 1. saved structures, in pipeline order
    cyc = sorted(glob.glob("cure_v2_c*.data"), key=lambda f: int(re.findall(r"c(\d+)\.data", f)[0]))
    seq = ([ref_file] if ref_file else []) + [f for f in START_CANDIDATES if os.path.exists(f)] + cyc + \
          [f for f in ["cured_v2.data"] + [f"tensile_v2_{d}_deformed.data" for d in "xyz"] if os.path.exists(f)]
    if a.skip_structures:
        seq = []
    res["structures"] = {}
    rings_of = {}
    for f in seq:
        fr = nt.read_data(f)
        G = nt.build_bonds(fr)
        r = small_rings(fr, G)
        rings_of[f] = (fr, G, r)
        res["structures"][f] = count(r)
        print(f"{f:34s} rings 3/4/5: {count(r)[3]:3d} {count(r)[4]:3d} {count(r)[5]:3d}", flush=True)

    # 2. ring details in the cured structure
    final = "cured_v2.data" if "cured_v2.data" in rings_of else (cyc[-1] if cyc and cyc[-1] in rings_of else None)
    if final:
        fr, G, r = rings_of[final]
        res["cured_rings"] = [describe(fr, G, p, mol_of_id, mol_formula) for p in r.values()]
        for d in sorted(res["cured_rings"], key=lambda d: (d["size"], d["atoms"])):
            print(f"  {d['size']}-ring {d['elements']} nH {d['nH']} bonds {d['bond_A']} "
                  f"{'intra' if d['intramolecular'] else 'inter'} {d['species']}"
                  f"{' CHORD' if d['chords'] else ''}")

    # 3. history over the cure trajectories
    trajs = sorted(glob.glob(a.traj_glob), key=lambda f: [int(x) for x in re.findall(r"\d+", f)])
    present = {}            # ring key -> list of global frame indices
    frames = []             # (traj, step)
    per_frame = []
    for t in trajs:
        n0 = None
        try:                                    # a running job may leave a half-written last frame
            for fr in nt.iter_dump(t, every=a.every):
                if n0 is None:
                    n0 = fr.n
                if fr.n != n0:
                    break
                G = nt.build_bonds(fr)
                r = small_rings(fr, G)
                k = len(frames)
                frames.append((t, int(fr.step)))
                per_frame.append(count(r))
                for key in r:
                    present.setdefault(key, []).append(k)
        except (ValueError, IndexError, KeyError) as e:
            print(f"{t}: stopped at an incomplete frame ({type(e).__name__})", flush=True)
        print(f"{t}: {len(frames)} frames so far, last 3/4/5 {per_frame[-1] if per_frame else None}", flush=True)
    nF = len(frames)
    hist = []
    for key, ks in present.items():
        ks = np.array(ks)
        gaps = np.diff(ks) - 1
        reopen = int((gaps >= GAP).sum())                     # opened and formed again
        open_at_end = bool(nF - 1 - ks[-1] >= GAP)
        hist.append({"size": len(key), "atoms": sorted(key), "first": frames[ks[0]], "last": frames[ks[-1]],
                     "frames_present": int(len(ks)), "frames_since_first": int(nF - ks[0]),
                     "open_events": reopen + int(open_at_end), "present_at_end": not open_at_end})
    summ = {}
    for s in (3, 4, 5):
        h = [x for x in hist if x["size"] == s]
        # flicker-only rings (never present GAP frames in a row) are not counted as formed
        real = [x for x in h if x["frames_present"] >= GAP]
        summ[s] = {"formed": len(real), "present_at_end": sum(x["present_at_end"] for x in real),
                   "opened_at_least_once": sum(x["open_events"] > 0 for x in real),
                   "flicker_only": len(h) - len(real),
                   "median_frames_present": float(np.median([x["frames_present"] for x in real])) if real else 0}
    res["trajectory"] = {"files": trajs, "frames": nF, "per_frame_counts": per_frame, "summary": summ,
                         "rings": hist}
    for s in (3, 4, 5):
        print(f"  traj {s}-rings: {summ[s]}")

    # 4. cured vs end of each tension run
    if "cured_v2.data" in rings_of:
        base = set(rings_of["cured_v2.data"][2])
        res["tension"] = {}
        for d in "xyz":
            f = f"tensile_v2_{d}_deformed.data"
            if f in rings_of:
                now = set(rings_of[f][2])
                res["tension"][d] = {"opened": count(base - now), "new": count(now - base)}
                print(f"  tension {d}: opened {count(base - now)} new {count(now - base)}")
    json.dump(res, open(a.out + ".json", "w"), indent=1, default=str)
    print("wrote", os.path.join(os.getcwd(), a.out + ".json"))


if __name__ == "__main__":
    main()
