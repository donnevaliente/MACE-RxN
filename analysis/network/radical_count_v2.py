#!/usr/bin/env python3
"""
radical_count_v2.py - how many radicals are left after the cure, and how much chemistry still happens in the Tg runs.

Why: the small rings come from radical-radical 1,3-closure, i.e. from the dense pre-seeded
radicals. Report for one system folder:
  1. unpaired electrons (Kekule matching, network_tools.unpaired_electrons) in the uncured reference (= seeded),
     the cure start, every cure cycle and the cured structure; remaining C=C (pi pairs)
  2. per Tg seed trajectory (traj_tg_v2_seed*.lammpstrj, from the T_hi hold to the end of cooling):
     radical count per frame; heavy-atom bonds formed / broken between the start and the end of the trajectory,
     counted only if the change persists (bond absent in ALL of the first 3 frames and present in ALL of the last
     3 frames, or the reverse), so bond-cutoff flicker at 550-600 K is not counted
Usage: python radical_count_v2.py <system_dir> [--out radicals_v2]     (light CPU job: -p single)
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import network_tools as nt  # noqa: E402
from ring_check_v2 import REF_CANDIDATES, START_CANDIDATES  # noqa: E402

N_END = 3


def state(fr, G):
    n_unp, rad, pi, over = nt.unpaired_electrons(fr, G)
    return {"unpaired": int(n_unp), "radical_atoms": int(len(rad)), "pi_pairs": len(pi), "overcoordinated": int(len(over))}


def heavy_bonds(fr, G):
    return {tuple(sorted((int(fr.ids[i]), int(fr.ids[j])))) for i, j in G.edges()
            if fr.el[i] != "H" and fr.el[j] != "H"}


def h_bonds(fr, G):
    return {tuple(sorted((int(fr.ids[i]), int(fr.ids[j])))) for i, j in G.edges()
            if (fr.el[i] == "H") != (fr.el[j] == "H")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--out", default="radicals_v2")
    a = ap.parse_args()
    os.chdir(a.dir)
    res = {"dir": os.getcwd(), "structures": {}, "tg": {}}
    ref = next((f for f in REF_CANDIDATES if os.path.exists(f)), None)
    cyc = sorted(glob.glob("cure_v2_c*.data"), key=lambda f: int(re.findall(r"c(\d+)\.data", f)[0]))
    seq = ([ref] if ref else []) + [f for f in START_CANDIDATES if os.path.exists(f)] + cyc + \
          (["cured_v2.data"] if os.path.exists("cured_v2.data") else [])
    for f in seq:
        fr = nt.read_data(f); G = nt.build_bonds(fr)
        s = state(fr, G); s["atoms"] = int(fr.n); s["heavy_atoms"] = int((fr.el != "H").sum())
        res["structures"][f] = s
        print(f"{f:30s} unpaired {s['unpaired']:4d}  C=C/C=O pi pairs {s['pi_pairs']:4d}  over {s['overcoordinated']}", flush=True)
    for t in sorted(glob.glob("traj_tg_v2_seed*.lammpstrj")):
        frames, n0 = [], None
        try:
            for fr in nt.iter_dump(t):
                if n0 is None:
                    n0 = fr.n
                if fr.n != n0:
                    break
                G = nt.build_bonds(fr)
                frames.append((int(fr.step), state(fr, G)["unpaired"], heavy_bonds(fr, G), h_bonds(fr, G)))
        except (ValueError, IndexError, KeyError):
            pass
        if len(frames) < 2 * N_END:
            print(f"{t}: only {len(frames)} frames - skipped"); continue
        first = [f[2] for f in frames[:N_END]]; last = [f[2] for f in frames[-N_END:]]
        formed = set.intersection(*last) - set.union(*first)
        broken = set.intersection(*first) - set.union(*last)
        firstH = [f[3] for f in frames[:N_END]]; lastH = [f[3] for f in frames[-N_END:]]
        h_moved = len(set.intersection(*lastH) - set.union(*firstH))
        rads = [f[1] for f in frames]
        r = {"frames": len(frames), "step_first": frames[0][0], "step_last": frames[-1][0],
             "unpaired_first": rads[0], "unpaired_last": rads[-1], "unpaired_min": min(rads), "unpaired_max": max(rads),
             "heavy_bonds_formed": len(formed), "heavy_bonds_broken": len(broken), "H_transfers": h_moved,
             "unpaired_trace": rads[::max(1, len(rads) // 40)]}
        res["tg"][t] = r
        print(f"{t}: {r['frames']} frames, unpaired {r['unpaired_first']} -> {r['unpaired_last']} "
              f"(min {r['unpaired_min']}, max {r['unpaired_max']}); heavy bonds +{len(formed)} / -{len(broken)}; "
              f"new X-H bonds {h_moved}", flush=True)
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    print("wrote", os.path.join(os.getcwd(), a.out + ".json"))


if __name__ == "__main__":
    main()
