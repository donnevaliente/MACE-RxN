#!/usr/bin/env python3
"""
build_gen5_dataset.py - training data for gen 5 (multihead replay fine-tuning of base MACE-OFF24).
See PUBLICATION_PLAN.md, Phase 2.

Fine-tuning head ("Default", our wB97X-D3/def2-TZVP labels, keys REF_energy / REF_forces):
  gen 4 train + valid sets
    - minus the two bad NEB sets: taic_pbd_neb_engrad, bp_abstraction_engrad
    - minus unconverged-SCF frames: > 1 eV/atom above the median of their config_type + composition
      (expected: gen-4 train frames #775 and #776 of fluoroethene_cf_scan)
  + reaction_dft_v5/reactions_v5.extxyz (training reactions only; held-out P3, G3, V2 are in
    reactions_v5_test.extxyz and are never read here), 10 % of each reaction's frames to validation
Replay head ("pt_head", MACE-OFF23/SPICE, wB97M-D3(BJ)/def2-TZVPPD labels, renamed to REF_energy / REF_forces):
  stratified random subset of train_large_neut_no_bad_clean.xyz, with a minimum number of structures for each of
  P, S, Cl, Br, I so the model keeps them; 5 % of it to replay validation.

Outputs (this folder): gen5_train.extxyz, gen5_valid.extxyz, replay_train.xyz, replay_valid.xyz,
                       gen5_dataset_report.json
Usage: python build_gen5_dataset.py [--n-replay 50000] [--seed 2026]
"""
import argparse
import collections
import json
import os
import random
import re

import numpy as np

G4 = "../finetune_gen4"
RXN_TRAIN = "../../reaction_dft_v5/reactions_v5.extxyz"
REPLAY_SRC = "../../mace_off_data/train_large_neut_no_bad_clean.xyz"
DROP_TYPES = {"taic_pbd_neb_engrad", "bp_abstraction_engrad"}
HELD_OUT = {"P3_taicrad_add_pbd_vinyl", "G3_dvbrad_Habs_allylether", "V2_vdfrad_add_vdf_CF2"}
# replay quotas as fractions of --n-replay (DES370K dimers weighted up: they teach between-molecule binding)
QUOTA = {"PubChem": 0.50, "DES370K Dimers": 0.40, "DES370K Monomers": 0.03, "Dipeptides": 0.04,
         "water": 0.015, "Solvated Amino Acids": 0.01, "QMugs": 0.005}
RARE = ["P", "S", "Cl", "Br", "I"]
MIN_RARE = 1000                      # structures containing each rare element


# ---------------------------------------------------------------- extxyz as text blocks (fast, lossless)
def blocks(path):
    """Yield (header_line, atom_lines) for every frame."""
    with open(path) as fh:
        while True:
            first = fh.readline()
            if not first:
                return
            if not first.strip():
                continue
            n = int(first.split()[0]); head = fh.readline()
            yield head, [fh.readline() for _ in range(n)]


def kv(head, key):
    m = re.search(r'(?<![A-Za-z_])' + key + r'=("([^"]*)"|(\S+))', head)
    return None if m is None else (m.group(2) if m.group(2) is not None else m.group(3))


def write_block(fh, head, atoms):
    fh.write(f"{len(atoms)}\n{head.rstrip()}\n"); fh.writelines(atoms)


# ---------------------------------------------------------------- fine-tuning head
def load_ft(path):
    out = []
    for head, atoms in blocks(path):
        sym = [a.split()[0] for a in atoms]
        X = np.array([[float(v) for v in a.split()[1:4]] for a in atoms])
        out.append(dict(head=head, atoms=atoms, ct=kv(head, "config_type") or "Default",
                        E=float(kv(head, "REF_energy")), sym=sym, X=X))
    return out


def scf_outliers(frames, tol_e_atom=1.0):
    """Indices of frames more than tol_e_atom eV/atom above the median of their group (same config_type and
    composition): unconverged SCF labels. In the gen 4 data only train #775/#776 (fluoroethene_cf_scan,
    ~1.5 eV/atom) exceed 1 eV/atom; the next largest is 0.39 eV/atom (methyl_ethanol), a real high-energy frame."""
    drop, groups = [], collections.defaultdict(list)
    for i, f in enumerate(frames):
        groups[(f["ct"], tuple(sorted(f["sym"])))].append(i)
    for idx in groups.values():
        med = np.median([frames[i]["E"] for i in idx])
        drop += [i for i in idx if (frames[i]["E"] - med) / len(frames[i]["sym"]) > tol_e_atom]
    return sorted(drop)


# ---------------------------------------------------------------- replay head
def scan_replay(path):
    """One pass: (config_type, element set) per frame."""
    meta = []
    for head, atoms in blocks(path):
        meta.append((kv(head, "config_type"), {a.split(None, 1)[0] for a in atoms}))
    return meta


def pick_replay(meta, n_total, rng):
    by_ct = collections.defaultdict(list)
    for i, (ct, _) in enumerate(meta):
        by_ct[ct].append(i)
    chosen = set()
    for el in RARE:                                   # guarantee every element MACE-OFF24 knows
        have = [i for i in chosen if el in meta[i][1]]
        pool = [i for i, (_, els) in enumerate(meta) if el in els and i not in chosen]
        chosen.update(rng.sample(pool, max(0, min(len(pool), MIN_RARE - len(have)))))
    for ct, frac in QUOTA.items():                    # fill each group up to its quota
        pool = [i for i in by_ct.get(ct, []) if i not in chosen]
        need = int(round(frac * n_total)) - sum(1 for i in chosen if meta[i][0] == ct)
        chosen.update(rng.sample(pool, max(0, min(len(pool), need))))
    return chosen


def replay_block(head, atoms):
    """MACE-OFF frame -> our key names; drop the MACE_* prediction columns."""
    head = re.sub(r"Properties=\S+", "Properties=species:S:1:pos:R:3:REF_forces:R:3", head)
    head = re.sub(r'\s(?<![A-Za-z_])MACE_energy=\S+', "", head)
    head = re.sub(r'(?<![A-Za-z_])energy=', "REF_energy=", head)
    atoms = [" ".join(a.split()[:7]) + "\n" for a in atoms]       # species x y z fx fy fz
    return head, atoms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-replay", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = random.Random(a.seed); report = {}

    # ---- fine-tuning head
    train, valid = load_ft(f"{G4}/train_stagefour.extxyz"), load_ft(f"{G4}/valid_stagefour.extxyz")
    report["gen4_train_in"], report["gen4_valid_in"] = len(train), len(valid)
    dup, dup_v = scf_outliers(train), scf_outliers(valid)
    report["dropped_scf_outliers_train_idx"], report["dropped_scf_outliers_valid_idx"] = dup, dup_v
    report["dropped_scf_outliers_detail"] = [(i, train[i]["ct"], round(train[i]["E"], 3)) for i in dup]
    keep_t = [f for i, f in enumerate(train) if i not in set(dup) and f["ct"] not in DROP_TYPES]
    keep_v = [f for i, f in enumerate(valid) if i not in set(dup_v) and f["ct"] not in DROP_TYPES]
    report["dropped_neb_sets"] = {t: sum(f["ct"] == t for f in train + valid) for t in DROP_TYPES}
    rx = load_ft(RXN_TRAIN) if os.path.exists(RXN_TRAIN) else []
    bad = sorted({f["ct"] for f in rx if f["ct"].replace("rxn_", "") in HELD_OUT})
    assert not bad, f"held-out reactions found in the training file: {bad}"
    by_rx = collections.defaultdict(list)
    for f in rx:
        by_rx[f["ct"]].append(f)
    rx_t, rx_v = [], []
    for ct, fr in sorted(by_rx.items()):
        idx = list(range(len(fr))); rng.shuffle(idx); nv = max(1, round(0.1 * len(fr)))
        rx_v += [fr[i] for i in idx[:nv]]; rx_t += [fr[i] for i in idx[nv:]]
    report["reactions_v5"] = {ct: len(fr) for ct, fr in sorted(by_rx.items())}
    with open("gen5_train.extxyz", "w") as fh:
        for f in keep_t + rx_t:
            write_block(fh, f["head"], f["atoms"])
    with open("gen5_valid.extxyz", "w") as fh:
        for f in keep_v + rx_v:
            write_block(fh, f["head"], f["atoms"])
    report["ft_train"], report["ft_valid"] = len(keep_t) + len(rx_t), len(keep_v) + len(rx_v)
    report["ft_config_types"] = dict(collections.Counter(f["ct"] for f in keep_t + rx_t))

    # ---- replay head
    meta = scan_replay(REPLAY_SRC)
    chosen = pick_replay(meta, a.n_replay, rng)
    order = sorted(chosen); rng.shuffle(order); nv = int(0.05 * len(order)); vset = set(order[:nv])
    n_t = n_v = 0
    with open("replay_train.xyz", "w") as ft, open("replay_valid.xyz", "w") as fv:
        for i, (head, atoms) in enumerate(blocks(REPLAY_SRC)):
            if i in chosen:
                h, at = replay_block(head, atoms)
                write_block(fv if i in vset else ft, h, at)
                n_v += i in vset; n_t += i not in vset
    report["replay_source_frames"] = len(meta)
    report["replay_train"], report["replay_valid"] = n_t, n_v
    report["replay_config_types"] = dict(collections.Counter(meta[i][0] for i in chosen))
    report["replay_frames_with_element"] = {el: sum(el in meta[i][1] for i in chosen)
                                            for el in ["H", "C", "N", "O", "F"] + RARE}
    json.dump(report, open("gen5_dataset_report.json", "w"), indent=1)
    for k, v in report.items():
        if k not in ("ft_config_types",):
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
