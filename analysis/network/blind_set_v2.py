#!/usr/bin/env python3
"""blind_set_v2.py - reaction errors of MACE-RxN and the base model, split into the selection set (held-out
reactions that guided the model choice) and blind sets never used for training or selection (PI review B5, 2026-12-02).
Selection set: NEB/TS barriers (validation/eval_results.json). Blind sets: scan barriers on MLIP-relaxed paths
(methacrylate_dft, vinylester_dft, thiolene_dft mac_dft_compare.json).
Local: ../../.venv/Scripts/python.exe blind_set_v2.py </dev/null -> results/blind_set_v2.json"""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..")
ev = json.load(open(os.path.join(R, "validation", "eval_results.json")))
rows = {}
sel = {}
for m, key in (("base", "base"), ("rxn", "gen53r10_s42")):
    for k, v in ev[key]["rxn_test"]["reactions"].items():
        sel.setdefault(k, {})[m] = (v["Ea_err"], v["dE_err"])
rows["Selection set (P3, G3, V2; NEB)"] = sel
for name, f in (("Methacrylate M1-M4 (scan)", "methacrylate_dft"), ("Vinyl ester VE1-VE4 (scan)", "vinylester_dft"),
                ("Thiol-ene T1-T5 (scan)", "thiolene_dft")):
    d = json.load(open(os.path.join(R, f, "mac_dft_compare.json")))
    rows[name] = {k: {"base": (v["barrier_err_base"], v["dE_rxn_err_base"]), "rxn": (v["barrier_err_gen53"], v["dE_rxn_err_gen53"])}
                  for k, v in d.items()}
prop = {}
for name in ("Methacrylate M1-M4 (scan)", "Vinyl ester VE1-VE4 (scan)"):
    for k, v in rows[name].items():
        if k.startswith(("M1", "V1", "V2", "V3")):
            prop[k] = v
rows["Blind propagation steps only (M1, VE1-VE3)"] = prop
out = {}
print("%-44s %3s | %-23s | %-23s" % ("set", "n", "MACE-RxN |dEa| / |dEr|", "base |dEa| / |dEr|"))
for name, r in rows.items():
    a = {m: (np.mean([abs(v[m][0]) for v in r.values()]), np.mean([abs(v[m][1]) for v in r.values()])) for m in ("rxn", "base")}
    out[name] = {"n": len(r), "reactions": sorted(r), "MACE-RxN": [round(x, 2) for x in a["rxn"]], "base": [round(x, 2) for x in a["base"]]}
    print("%-44s %3d | %10.2f / %-10.2f | %10.2f / %-10.2f" % (name, len(r), *a["rxn"], *a["base"]))
os.makedirs(os.path.join(H, "results"), exist_ok=True)
json.dump(out, open(os.path.join(H, "results", "blind_set_v2.json"), "w"), indent=1)
