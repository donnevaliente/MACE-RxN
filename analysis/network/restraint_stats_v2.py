#!/usr/bin/env python3
"""
restraint_stats_v2.py - how much of each cured network did the restraint protocol decide? (PI review B1, 2026-12-02)

For every cure cycle of a run folder: the restrained pairs (parsed from the 'fix rp_* all restrain bond i j' lines
echoed in log.cure_v2_c<k>) are compared with the covalent bonds that changed between the structure before the cycle
and the structure after it (network_tools.build_bonds, distance criteria). Each NEW heavy-atom bond is classed as
  restrained  - between the two atoms of a restrained pair
  switched    - one atom belongs to a restrained pair, the partner is a different atom (radical moved / other site)
  free        - neither atom was restrained (spontaneous addition, coupling, side reaction)
and each restrained pair as formed / not formed. X-H bonds that appear or vanish (H transfer) and broken heavy-atom
bonds are counted separately.

Local (mirrored data only):
    ../../.venv/Scripts/python.exe restraint_stats_v2.py </dev/null
writes results/restraint_stats_v2.json and prints one table.
"""
import json, os, re, sys, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import network_tools as nt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
# (label, run dir, fallback structure before cycle 1 if the logged one is not mirrored)
RUNS = [
    ("PBD-TAIC 60:40", "pbd_taic_gen53/pbdc6040bp", "init_v2_minimized.data"),
    ("PBD-TAIC 70:30", "pbd_taic_gen53/pbdc7030bp", "init_v2_minimized.data"),
    ("DVB-PC 60:40", "dvbpc/gen53/dvbpc6040", None),
    ("DVB-PC 70:30", "dvbpc/gen53/dvbpc7030", None),
    ("DVB-PC 80:20", "dvbpc/gen53/dvbpc8020", None),
    ("Bis-GMA (to 61 %)", "bpagma_gen53", None),
    ("Bis-GMA (61 -> 65 %)", "bpagma_gen53/ext65", None),
    ("Bis-GMA/TEGDMA 60:40", "bgtg_gen53/w6040", None),
    ("Vinyl ester (to 78 %)", "vinylester_gen53", None),
    ("Vinyl ester (-> 85 %)", "vinylester_gen53/ext", None),
]
FIX = re.compile(r"^fix\s+rp_\d+\s+all\s+restrain\s+bond\s+(\d+)\s+(\d+).*?(?:#\s*(\S+))?\s*$")


def cycles(run):
    rows = []
    with open(os.path.join(run, "cure_progress_v2.csv")) as fh:
        hdr = fh.readline().strip().split(",")
        for line in fh:
            p = dict(zip(hdr, line.strip().split(",")))
            rows.append((int(p["cycle"]), p["data"]))
    return rows


def find(run, name, fallback):
    for c in (os.path.join(run, name), os.path.join(run, os.path.basename(name)),
              os.path.join(os.path.dirname(run), os.path.basename(name))):
        if os.path.exists(c):
            return c, False
    if fallback and os.path.exists(os.path.join(run, fallback)):
        return os.path.join(run, fallback), True
    return None, False


def edges(fr):
    G = nt.build_bonds(fr)
    ids = fr.ids
    heavy, xh = set(), set()
    for i, j in G.edges():
        a, b = sorted((int(ids[i]), int(ids[j])))
        if fr.el[i] == "H" or fr.el[j] == "H":
            xh.add((a, b))
        else:
            heavy.add((a, b))
    return heavy, xh


def restraints(log):
    pairs = {}
    with open(log, errors="replace") as fh:
        for line in fh:
            m = FIX.match(line.strip())
            if m:
                a, b = sorted((int(m.group(1)), int(m.group(2))))
                pairs[(a, b)] = m.group(3) or ""
    return pairs


def analyse(label, rel, fallback):
    run = os.path.join(ROOT, rel)
    rows = cycles(run)
    out = {"label": label, "dir": rel, "cycles": []}
    for (k0, d0), (k1, d1) in zip(rows[:-1], rows[1:]):
        log = os.path.join(run, "log.cure_v2_c%d" % k1)
        pre, approx = find(run, d0, fallback if k0 == 0 else None)
        post, _ = find(run, d1, None)
        if not (os.path.exists(log) and pre and post):
            out["cycles"].append({"cycle": k1, "skipped": "missing " + ", ".join(
                n for n, f in (("log", os.path.exists(log)), ("pre", pre), ("post", post)) if not f)})
            continue
        R = restraints(log)
        h0, x0 = edges(nt.read_data(pre))
        h1, x1 = edges(nt.read_data(post))
        new, broken = h1 - h0, h0 - h1
        ratoms = {a for p in R for a in p}
        cls = {"restrained": 0, "switched": 0, "free": 0}
        for e in new:
            cls["restrained" if e in R else ("switched" if (e[0] in ratoms or e[1] in ratoms) else "free")] += 1
        formed = sum(1 for p in R if p in h1)
        out["cycles"].append({"cycle": k1, "pre": os.path.relpath(pre, ROOT), "pre_approx": approx,
                              "restraints": len(R), "formed": formed, "not_formed": len(R) - formed,
                              "already_bonded": sum(1 for p in R if p in h0),
                              "new_heavy": len(new), **cls, "broken_heavy": len(broken),
                              "new_XH": len(x1 - x0), "lost_XH": len(x0 - x1)})
    tot = {}
    for c in out["cycles"]:
        if "skipped" in c:
            continue
        for k, v in c.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "cycle":
                tot[k] = tot.get(k, 0) + v
    out["total"] = tot
    return out


def main():
    res = [analyse(*r) for r in RUNS if os.path.isdir(os.path.join(ROOT, r[1]))]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "restraint_stats_v2.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    hdr = "%-24s %5s %6s %6s %6s | %6s %6s %6s %6s | %6s %6s %6s" % (
        "network", "cyc", "restr", "formed", "notf", "new", "restr", "switch", "free", "broken", "+XH", "-XH")
    print(hdr)
    for r in res:
        t = r["total"]
        n = sum(1 for c in r["cycles"] if "skipped" not in c)
        print("%-24s %5d %6d %6d %6d | %6d %6d %6d %6d | %6d %6d %6d" % (
            r["label"], n, t.get("restraints", 0), t.get("formed", 0), t.get("not_formed", 0), t.get("new_heavy", 0),
            t.get("restrained", 0), t.get("switched", 0), t.get("free", 0), t.get("broken_heavy", 0),
            t.get("new_XH", 0), t.get("lost_XH", 0)))
        for c in r["cycles"]:
            if "skipped" in c or c.get("pre_approx"):
                print("    cycle %d: %s" % (c["cycle"], c.get("skipped") or "pre-cycle structure approximated by " + c["pre"]))


if __name__ == "__main__":
    main()
