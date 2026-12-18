#!/usr/bin/env python3
"""cond_binding.py - dimer binding curves, models vs DFT (wB97X-D3/def2-TZVP).

For each contact dimer with a rigid separation scan (tags <X>_dimNN and <X>_scanNN_<s>), compute
dE(s) = E(s) - E(ref) for DFT and each model and compare, ref = 2.50 (dissociated, gen 5.2 scans) or else 1.60
(gen 5.1 scans). E(contact) - E(ref) < 0 means bound; the ratio
model/DFT of that binding energy says whether a model under-binds (< 1) or over-binds (> 1).
Runs on CPU (sbatch -p single). Reads gen51_condensed/condensed_{train,valid}.extxyz by default;
--files ../gen52_condensed/binding_test52.extxyz = the held-out gen 5.2 test (no model trained on it).

  python cond_binding.py --models base=PATH gen5=PATH@Default ...
"""
import argparse
import collections
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
FILES = [os.path.join(ROOT, "../gen51_condensed/condensed_train.extxyz"),
         os.path.join(ROOT, "../gen51_condensed/condensed_valid.extxyz")]
KCAL = 23.0605


def frames(files):
    for p in files:
        with open(p) as fh:
            while True:
                first = fh.readline()
                if not first:
                    break
                if not first.strip():
                    continue
                n = int(first.split()[0]); head = fh.readline()
                rows = [fh.readline().split() for _ in range(n)]
                tag = re.search(r"tag=(\S+)", head).group(1)
                e = float(re.search(r"REF_energy=(\S+)", head).group(1))
                yield tag, e, [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "cond_binding.json"))
    ap.add_argument("--files", nargs="+", default=FILES)
    a = ap.parse_args()
    from ase import Atoms
    from mace.calculators import MACECalculator

    # families: key (species, idx) -> {scale: frame}
    fam = collections.defaultdict(dict)
    for tag, e, sym, X in frames(a.files):
        m = re.match(r"(\w+?)_dim(\d+)$", tag) or re.match(r"(\w+?)_scan(\d+)_([\d.]+)$", tag)
        if not m:
            continue
        s = 1.0 if "_dim" in tag else float(m.group(3))
        fam[(m.group(1), int(m.group(2)))][s] = (e, sym, X)
    REF = {k: (2.5 if 2.5 in v else 1.6) for k, v in fam.items()}
    fam = {k: v for k, v in fam.items() if 1.0 in v and REF[k] in v}
    print(f"{len(fam)} dimer families with contact + reference points "
          f"(2.50: {sum(REF[k] == 2.5 for k in fam)}, 1.60: {sum(REF[k] == 1.6 for k in fam)})")

    res = {"dft": {}, "models": {}}
    for k, v in fam.items():
        ref = v[REF[k]][0]
        res["dft"][f"{k[0]}_{k[1]:02d}"] = {f"{s:.2f}": (v[s][0] - ref) * KCAL for s in sorted(v)}
    for spec in a.models:
        name, rest = spec.split("=", 1); path, _, head = rest.partition("@")
        kw = {"head": head} if head else {}
        calc = MACECalculator(model_paths=path, device="cpu", default_dtype="float64", **kw)
        out = {}
        for k, v in fam.items():
            r0 = REF[k]
            E = {}
            for s, (_, sym, X) in v.items():
                at = Atoms(sym, positions=X); at.calc = calc
                E[s] = at.get_potential_energy()
            out[f"{k[0]}_{k[1]:02d}"] = {f"{s:.2f}": (E[s] - E[r0]) * KCAL for s in sorted(E)}
        res["models"][name] = out
        print(f"done {name}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)

    # summary: binding energy at contact (kcal/mol, negative = bound) and model/DFT ratio
    keys = sorted(res["dft"])
    print("\nE(contact) - E(ref), kcal/mol   (ratio model/DFT in brackets; < 1 = under-binding)")
    print(f"{'dimer':10s} {'DFT':>7s} " + " ".join(f"{n:>14s}" for n in res["models"]))
    ratios = collections.defaultdict(list)
    for kk in keys:
        d = res["dft"][kk]["1.00"]
        row = f"{kk:10s} {d:7.2f} "
        for n, out in res["models"].items():
            m = out[kk]["1.00"]
            r = m / d if abs(d) > 0.5 else float("nan")
            if not np.isnan(r):
                ratios[n].append(r)
            row += f" {m:6.2f} [{r:5.2f}]"
        print(row)
    print(f"{'median ratio':18s}" + " ".join(f"{np.median(ratios[n]):14.2f}" for n in res["models"]))
    # curve RMSE over all scan points
    print("\nscan-curve RMSE vs DFT (all points, kcal/mol):")
    for n, out in res["models"].items():
        err = [out[kk][s] - res["dft"][kk][s] for kk in keys for s in res["dft"][kk]]
        print(f"  {n:14s} {np.sqrt(np.mean(np.square(err))):6.2f}")


if __name__ == "__main__":
    main()
