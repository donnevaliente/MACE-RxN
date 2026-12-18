#!/usr/bin/env python3
"""
eval_models.py - PUBLICATION_PLAN.md Phase 1c / 3a / 3c: score every model generation on the same data.

Sets (read as plain text, so ASE never reinterprets the energy keys):
  ours_valid  gen 5 validation set, our level (UKS wB97X-D3/def2-TZVP), broken down by config_type
  rxn_train   reaction_dft_v5 training reactions, our level (out-of-sample for base ... gen 4b)
  rxn_test    held-out reactions P3, G3, V2, our level (out-of-sample for every model)
  maceoff     MACE-OFF23 test set, wB97M-D3(BJ)/def2-TZVPPD, whole SMILES groups sampled per config_type

Level of theory. Each model has a level: "ours" (gen 1-4b, gen-5 Default head) or "maceoff" (base, gen-5 pt_head).
Absolute energy errors are reported only where model and labels share the level. Everywhere we also report
  - relative energies: energy minus the mean of its group (same SMILES for maceoff; same config_type and
    composition for our sets), which removes the constant offset between the two levels, and
  - forces.
Frames with elements a model does not have (P S Cl Br I for gen 1-4b) are skipped and reported as coverage.

Usage:
  python eval_models.py --models base=PATH gen1=PATH ... gen5_s42=PATH@Default gen5_s42_pt=PATH@pt_head
Output: eval_results.json (all metrics), parity/<model>.npz (per-frame reference and prediction, for plots)
"""
import argparse
import collections
import json
import os
import random
import re
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SETS = {
    "ours_valid": (os.path.join(ROOT, "../finetune_gen5/gen5_valid.extxyz"), "REF_energy", "REF_forces", "ours"),
    "rxn_train": (os.path.join(ROOT, "../../reaction_dft_v5/reactions_v5.extxyz"), "REF_energy", "REF_forces", "ours"),
    "rxn_test": (os.path.join(ROOT, "../../reaction_dft_v5/reactions_v5_test.extxyz"), "REF_energy", "REF_forces", "ours"),
    "maceoff": (os.path.join(ROOT, "../../mace_off_data/test_large_neut_all.xyz"), "energy", "forces", "maceoff"),
    # gen 5.1 condensed-phase frames (dimers, scans, clusters, network spheres). valid: unseen by every model.
    # train: seen by gen 5.1 only, so it is a fair test for base..gen5 but not for gen 5.1.
    "cond_valid": (os.path.join(ROOT, "../gen51_condensed/condensed_valid.extxyz"), "REF_energy", "REF_forces", "ours"),
    "cond_train": (os.path.join(ROOT, "../gen51_condensed/condensed_train.extxyz"), "REF_energy", "REF_forces", "ours"),
    # gen 5.2 condensed-phase validation frames (mDVB/TAIC clusters, scans, dimers): never in any model's train set.
    "cond52_valid": (os.path.join(ROOT, "../gen52_condensed/condensed52_valid.extxyz"), "REF_energy", "REF_forces", "ours"),
}
EV2KCAL = 23.0605
RARE = ["F", "P", "S", "Cl", "Br", "I"]


# ------------------------------------------------------------------ reading
def blocks(path):
    with open(path) as fh:
        while True:
            first = fh.readline()
            if not first:
                return
            if not first.strip():
                continue
            n = int(first.split()[0]); head = fh.readline()
            yield head, [fh.readline().split() for _ in range(n)]


def kv(head, key):
    m = re.search(r'(?<![A-Za-z_])' + key + r'=("([^"]*)"|(\S+))', head)
    return None if m is None else (m.group(2) if m.group(2) is not None else m.group(3))


def read_set(path, ekey, fkey):
    out = []
    for head, rows in blocks(path):
        p = kv(head, "Properties").split(":"); cols, k = {}, 0
        for i in range(0, len(p), 3):
            cols[p[i]] = (k, k + int(p[i + 2])); k += int(p[i + 2])
        a, b = cols["pos"]; c, d = cols[fkey]
        out.append(dict(sym=[r[0] for r in rows], X=np.array([[float(v) for v in r[a:b]] for r in rows]),
                        F=np.array([[float(v) for v in r[c:d]] for r in rows]), E=float(kv(head, ekey)),
                        ct=kv(head, "config_type") or "Default", smiles=kv(head, "smiles"),
                        image=int(kv(head, "image") or 0), rattle=int(kv(head, "rattle") or 0)))
    return out


def sample_maceoff(frames, n_total, seed, per_group=8, min_per_type=300):
    """Whole SMILES groups (up to per_group frames each), quota per config_type proportional to the set."""
    rng = random.Random(seed); by_ct = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, f in enumerate(frames):
        by_ct[f["ct"]][f["smiles"]].append(i)
    total = len(frames); keep = []
    for ct, groups in sorted(by_ct.items()):
        n_ct = sum(len(v) for v in groups.values())
        quota = min(n_ct, max(min_per_type, round(n_total * n_ct / total)))
        keys = sorted(groups); rng.shuffle(keys); got = 0
        for s in keys:
            if got >= quota:
                break
            idx = groups[s][:]; rng.shuffle(idx); idx = idx[:per_group]
            keep += idx; got += len(idx)
    return [frames[i] for i in sorted(keep)]


# ------------------------------------------------------------------ metrics
def group_key(f, set_level):
    return f["smiles"] if set_level == "maceoff" else (f["ct"], tuple(sorted(f["sym"])))


def metrics(recs, set_level, model_level):
    """recs: list of (frame, E_pred, F_pred)."""
    if not recs:
        return {"n": 0}
    n_at = np.array([len(f["sym"]) for f, _, _ in recs])
    Ed = np.array([f["E"] for f, _, _ in recs]); Ep = np.array([e for _, e, _ in recs])
    dF = np.concatenate([(fp - f["F"]).ravel() for f, _, fp in recs])
    g = collections.defaultdict(list)
    for i, (f, _, _) in enumerate(recs):
        g[group_key(f, set_level)].append(i)
    rel = []
    for idx in g.values():
        if len(idx) > 1:
            idx = np.array(idx)
            rel += list((Ep[idx] - Ep[idx].mean()) - (Ed[idx] - Ed[idx].mean()))
    out = {"n": len(recs),
           "F_MAE_meV_A": round(float(np.abs(dF).mean() * 1000), 2),
           "F_RMSE_meV_A": round(float(np.sqrt((dF ** 2).mean()) * 1000), 2),
           "E_rel_RMSE_kcal": round(float(np.sqrt(np.mean(np.square(rel))) * EV2KCAL), 3) if rel else None,
           "E_rel_frames": len(rel)}
    if set_level == model_level:
        out["E_MAE_meV_atom"] = round(float(np.mean(np.abs(Ep - Ed) / n_at) * 1000), 3)
    return out


def reaction_metrics(recs):
    """Per reaction: barrier (verified TS = image -1, else highest image) and reaction energy vs DFT."""
    out = {}
    by = collections.defaultdict(list)
    for r in recs:
        by[r[0]["ct"]].append(r)
    for ct, rr in sorted(by.items()):
        un = {f["image"]: (f["E"], e) for f, e, _ in rr if f["rattle"] == 0}
        ims = sorted(k for k in un if k >= 0)
        if len(ims) < 3:
            continue
        d = np.array([un[k][0] for k in ims]); m = np.array([un[k][1] for k in ims])
        rd, rm = (d - d[0]) * EV2KCAL, (m - m[0]) * EV2KCAL
        if -1 in un:
            ea_d, ea_m = (un[-1][0] - d[0]) * EV2KCAL, (un[-1][1] - m[0]) * EV2KCAL
        else:
            ea_d, ea_m = rd.max(), rm.max()
        dF = np.concatenate([(fp - f["F"]).ravel() for f, _, fp in rr])
        out[ct.replace("rxn_", "")] = {
            "Ea_dft": round(float(ea_d), 2), "Ea_model": round(float(ea_m), 2), "Ea_err": round(float(ea_m - ea_d), 2),
            "dE_dft": round(float(rd[-1]), 2), "dE_model": round(float(rm[-1]), 2), "dE_err": round(float(rm[-1] - rd[-1]), 2),
            "profile_RMSE_kcal": round(float(np.sqrt(np.mean((rm - rd) ** 2))), 2), "TS_used": -1 in un,
            "F_MAE_meV_A": round(float(np.abs(dF).mean() * 1000), 1)}
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=path[@head]")
    ap.add_argument("--n-maceoff", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="eval_results.json")
    a = ap.parse_args()

    from ase import Atoms
    from ase.data import chemical_symbols
    from mace.calculators import MACECalculator

    data = {}
    for s, (p, ek, fk, lev) in SETS.items():
        if not os.path.exists(p):
            print(f"set {s}: {p} missing - skipped"); continue
        fr = read_set(p, ek, fk)
        if s == "maceoff":
            fr = sample_maceoff(fr, a.n_maceoff, a.seed)
        data[s] = (fr, lev); print(f"set {s}: {len(fr)} frames ({lev} level)")

    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    os.makedirs(os.path.join(ROOT, "parity"), exist_ok=True)
    for spec in a.models:
        name, rest = spec.split("=", 1); path, _, head = rest.partition("@")
        if not os.path.exists(path):
            print(f"model {name}: {path} missing - skipped"); continue
        kw = {"head": head} if head else {}
        calc = MACECalculator(model_paths=path, device=a.device, default_dtype="float64", **kw)
        mod = calc.models[0]; heads = getattr(mod, "heads", None)
        level = "maceoff" if (heads is None or head == "pt_head") else "ours"
        elems = {chemical_symbols[int(z)] for z in mod.atomic_numbers}
        print(f"\n== {name}: {path} head={calc.head} level={level} elements={sorted(elems)}"); t0 = time.time()
        R = {"path": path, "head": calc.head, "level": level, "elements": sorted(elems)}; par = collections.defaultdict(list)
        for s, (fr, lev) in data.items():
            recs, skipped = [], 0
            for f in fr:
                if not set(f["sym"]) <= elems:
                    skipped += 1; continue
                at = Atoms(f["sym"], positions=f["X"]); at.calc = calc
                recs.append((f, float(at.get_potential_energy()), at.get_forces().copy()))
            S = {"coverage": round(len(recs) / max(1, len(fr)), 4), "all": metrics(recs, lev, level)}
            by_ct = collections.defaultdict(list)
            for r in recs:
                by_ct[r[0]["ct"]].append(r)
            S["by_config_type"] = {ct: metrics(rr, lev, level) for ct, rr in sorted(by_ct.items())}
            if s == "maceoff":
                S["by_element"] = {"HCNO_only": metrics([r for r in recs if set(r[0]["sym"]) <= set("HCNO")], lev, level)}
                for el in RARE:
                    S["by_element"][el] = metrics([r for r in recs if el in r[0]["sym"]], lev, level)
            if s.startswith("rxn"):
                S["reactions"] = reaction_metrics(recs)
            R[s] = S
            for f, e, fp in recs:
                par["set"].append(s); par["ct"].append(f["ct"]); par["nat"].append(len(f["sym"]))
                par["E_ref"].append(f["E"]); par["E_pred"].append(e)
                par["F_ref"].append(f["F"].ravel()); par["F_pred"].append(fp.ravel())
            print(f"  {s:10s} coverage {S['coverage']:.3f}  {S['all']}")
            if s.startswith("rxn"):
                for k, v in S["reactions"].items():
                    print(f"     {k:32s} Ea {v['Ea_dft']:6.2f} model {v['Ea_model']:6.2f} | dE {v['dE_dft']:7.2f} "
                          f"model {v['dE_model']:7.2f} | profile {v['profile_RMSE_kcal']:5.2f} kcal/mol")
        res[name] = R
        np.savez_compressed(os.path.join(ROOT, "parity", f"{name}.npz"),
                            set=np.array(par["set"]), ct=np.array(par["ct"]), nat=np.array(par["nat"]),
                            E_ref=np.array(par["E_ref"]), E_pred=np.array(par["E_pred"]),
                            F_ref=np.concatenate(par["F_ref"]), F_pred=np.concatenate(par["F_pred"]))
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"  ({time.time() - t0:.0f} s)")

    # summary table
    print(f"\n{'model':14s} {'lvl':7s} | {'ours F':>7s} {'ours Erel':>9s} | {'rxn_test |dEa|':>14s} {'|ddE|':>6s} | "
          f"{'MO cov':>6s} {'MO F':>6s} {'MO Erel':>7s} {'dimer Erel':>10s}")
    for name, R in res.items():
        o, t, m = R.get("ours_valid", {}), R.get("rxn_test", {}), R.get("maceoff", {})
        rx = list(t.get("reactions", {}).values())
        dim = m.get("by_config_type", {}).get("DES370K Dimers", {})
        print(f"{name:14s} {R['level']:7s} | {o.get('all', {}).get('F_MAE_meV_A', float('nan')):7.1f} "
              f"{o.get('all', {}).get('E_rel_RMSE_kcal') or float('nan'):9.2f} | "
              f"{np.mean([abs(v['Ea_err']) for v in rx]) if rx else float('nan'):14.2f} "
              f"{np.mean([abs(v['dE_err']) for v in rx]) if rx else float('nan'):6.2f} | "
              f"{m.get('coverage', float('nan')):6.3f} {m.get('all', {}).get('F_MAE_meV_A', float('nan')):6.1f} "
              f"{m.get('all', {}).get('E_rel_RMSE_kcal') or float('nan'):7.2f} {dim.get('E_rel_RMSE_kcal') or float('nan'):10.2f}")
    print("(F: force MAE meV/A; Erel: relative-energy RMSE kcal/mol within a molecule/config group; "
          "MO = MACE-OFF23 test set; |dEa|, |ddE|: mean barrier / reaction-energy error, kcal/mol)")


if __name__ == "__main__":
    main()
