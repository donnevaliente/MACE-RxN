"""Gen 5.3 training data = gen 5.2 w5 data (condensed_* frames weight 5) + reaction frames weighted up (2026-11-05).

Why: gen 5.2 w5 fixed liquid densities and binding but held-out barriers got worse (|dEa| 3.0 vs 1.9 kcal/mol);
666 condensed frames at x5 outweigh 570 reaction frames at x1. Two variants:
  data/gen53_r5_{train,valid}.extxyz    rxn_* frames weight 5 (energy and forces)
  data/gen53_r10_{train,valid}.extxyz   rxn_* frames weight 10
rxn_R0_bp_Habs_pbd_allylic stays at weight 1: every model gives ~41 vs 8 kcal/mol DFT barrier, the DFT entry is
suspect, so it is not amplified (label untouched). Labels are copied unchanged; only per-frame weight keys are added
(the only weights MACE 0.3.16 multihead mode applies).
Checks (exit 1 on failure): frame / condensed / rxn counts, labels identical to the gen 5.2 w5 source, held-out test
reactions (reactions_v5_test.extxyz config types) absent, MACE's loader returns the intended weights.
Run on CPU via sbatch (run_make_data.sh).
"""
import os
import re
import sys
from collections import Counter

import numpy as np
from ase.io import iread

SRC = "../finetune_gen52/data"
TEST = "../../reaction_dft_v5/reactions_v5_test.extxyz"
OUT = "data"
os.makedirs(OUT, exist_ok=True)
VARIANTS = {"r5": 5.0, "r10": 10.0}
SKIP = "rxn_R0_bp_Habs_pbd_allylic"
# (frames, condensed, rxn upweighted, rxn R0) per split, from gen 5.2 w5 (checked 2026-11-05)
EXPECT = {"train": (4686, 666, 516, 54), "valid": (549, 93, 60, 6)}
FAIL = []


def check(ok, msg):
    print(("OK   " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def frames(path):
    with open(path) as f:
        while True:
            head = f.readline()
            if not head:
                return
            if not head.strip():
                continue
            nat = int(head.split()[0])
            com = f.readline().rstrip("\n")
            yield head, com, [f.readline() for _ in range(nat)]


def ctype(com):
    m = re.search(r"config_type=(\S+)", com)
    return m.group(1) if m else ""


def kind(ct):
    if ct.startswith("condensed_"):
        return "cond"
    if ct == SKIP:
        return "R0"
    if ct.startswith("rxn_"):
        return "rxn"
    return "other"


test_types = {ctype(com) for _, com, _ in frames(TEST)}
print(f"held-out test reactions: {sorted(test_types)}")

from mace.data.atomic_data import AtomicData
from mace.data.utils import KeySpecification, config_from_atoms
from mace.tools import AtomicNumberTable

keyspec = KeySpecification(info_keys={"energy": "REF_energy"}, arrays_keys={"forces": "REF_forces"})
z_table = AtomicNumberTable([1, 6, 7, 8, 9, 15, 16, 17, 35, 53])

for split in ("train", "valid"):
    src = os.path.join(SRC, f"gen52_w5_{split}.extxyz")
    out = {v: os.path.join(OUT, f"gen53_{v}_{split}.extxyz") for v in VARIANTS}
    cnt = Counter(); types = set()
    fh = {v: open(p, "w", newline="\n") for v, p in out.items()}
    for head, com, rows in frames(src):
        ct = ctype(com); k = kind(ct); cnt[k] += 1; types.add(ct)
        has_w = "config_energy_weight" in com
        if k == "cond" and not has_w:
            raise SystemExit(f"condensed frame without weight in {src}")
        if k != "cond" and has_w:
            raise SystemExit(f"unexpected weight key on {ct} in {src}")
        for v, w in VARIANTS.items():
            fh[v].write(head)
            fh[v].write(com + (f" config_energy_weight={w} config_forces_weight={w}" if k == "rxn" else "") + "\n")
            fh[v].writelines(rows)
    for f in fh.values():
        f.close()
    n = sum(cnt.values())
    got = (n, cnt["cond"], cnt["rxn"], cnt["R0"])
    print(f"== {split}: {dict(cnt)}", flush=True)
    check(got == EXPECT[split], f"{split}: (frames, condensed, rxn, R0) {got} == expected {EXPECT[split]}")
    check(not (types & test_types), f"{split}: no held-out test reaction ({sorted(types & test_types)})")

    for v, w in VARIANTS.items():
        bad = 0; nread = 0; wc = Counter(); sample = {}
        for a, b in zip(iread(src, index=":"), iread(out[v], index=":")):
            nread += 1
            bad += not (a.get_chemical_symbols() == b.get_chemical_symbols() and np.array_equal(a.positions, b.positions)
                        and a.info.get("REF_energy") == b.info.get("REF_energy")
                        and np.array_equal(a.arrays["REF_forces"], b.arrays["REF_forces"])
                        and a.info.get("config_type") == b.info.get("config_type"))
            k = kind(str(b.info.get("config_type", "")))
            cfg = config_from_atoms(b, key_specification=keyspec)
            wc[(k, cfg.property_weights.get("energy"), cfg.property_weights.get("forces"))] += 1
            sample.setdefault(k, cfg)
        check(nread == n, f"{split} {v}: ase reads {nread} frames = {n}")
        check(bad == 0, f"{split} {v}: labels/positions identical to gen 5.2 w5 ({bad} differ)")
        print(f"   {v} (kind, energy_w, forces_w): {dict(wc)}")
        exp = {("other", 1.0, 1.0), ("cond", 5.0, 5.0), ("rxn", w, w), ("R0", 1.0, 1.0)}
        check(set(wc) == exp, f"{split} {v}: loader weights other 1, condensed 5, rxn {w:g}, R0 1")
        for k, cfg in sorted(sample.items()):
            d = AtomicData.from_config(cfg, z_table=z_table, cutoff=5.0)
            e = {"other": 1.0, "cond": 5.0, "rxn": w, "R0": 1.0}[k]
            check(float(d.energy_weight) == e and float(d.forces_weight) == e,
                  f"{split} {v}: AtomicData {k} -> {float(d.energy_weight):g}/{float(d.forces_weight):g}")

print("\nRESULT:", "ALL CHECKS PASSED" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
