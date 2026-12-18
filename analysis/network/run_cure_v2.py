#!/usr/bin/env python3
"""
run_cure_v2.py - iterate generate_restraints_v2.py + in.cure_step_v2 until the network PERCOLATES.

Stops when  percolating mass fraction >= --target  AND  wrap dimension >= --min-dim,
or after --max-cycles. Writes cure_progress_v2.csv and copies the final state to --final.
Conversion mode (Bis-GMA): with --conv-total N (methacrylate groups in the box, reacted or not)
and --conv-targets 0.40 0.60, conversion = 1 - (remaining non-aromatic C=C) / N; the gel criterion is ignored, each
cycle restrains at most the C=C still needed for the next target, the structure is copied to
<prefix>_conv40.data etc. when a target is reached, and the run stops after the last target.

Usage (inside a run folder, from a Slurm job):
  python ../analysis_v2/run_cure_v2.py --system dvbpc --ref dvbpc_box.data \
      --start dvbpc_hypercured.data --prefix dvbpc_v2 --final dvbpc_cured_v2.data
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def report(data, system, ref):
    out = subprocess.run([sys.executable, os.path.join(HERE, "generate_restraints_v2.py"), data,
                          "--system", system, "--ref", ref, "--report-only"],
                         capture_output=True, text=True, check=True).stdout
    line = [l for l in out.splitlines() if l.startswith("RESULT")][0]
    return {k: float(v) for k, v in (t.split("=") for t in line.split()[1:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--prefix", default="cure_v2")
    ap.add_argument("--final", required=True)
    ap.add_argument("--target", type=float, default=0.85)
    ap.add_argument("--min-dim", type=int, default=3)
    ap.add_argument("--max-cycles", type=int, default=8)
    ap.add_argument("--max-pairs", type=int, default=30)
    ap.add_argument("--lmp", default=os.environ.get("LMP_BIN", "lmp"))
    ap.add_argument("--pot", default=os.environ.get("MACE_POT", ""))
    ap.add_argument("--t-hot", default="450")
    ap.add_argument("--p-cure", default="500")
    ap.add_argument("--conv-total", type=int, default=0, help="methacrylate groups in the box (conversion mode)")
    ap.add_argument("--conv-targets", type=float, nargs="*", default=[])
    ap.add_argument("--no-rr", action="store_true", help="pass --no-rr to generate_restraints_v2.py")
    ap.add_argument("--dmax", type=float, default=None, help="pass --dmax (A) to generate_restraints_v2.py (default 4.5)")
    a = ap.parse_args()
    pending = sorted(a.conv_targets) if a.conv_total else []
    clog = open("cure_conversion_v2.csv", "a") if a.conv_total else None
    if clog is not None and clog.tell() == 0:
        clog.write("cycle,data,vinyls,conversion,radicals,gel_percolating,saved_as\n")

    cur = a.start
    log = open("cure_progress_v2.csv", "a")
    if log.tell() == 0:
        log.write("cycle,data,gel_percolating,gel_largest,wrapdim,clusters,radicals,vinyls,overcoord,density\n")
    for cyc in range(0, a.max_cycles + 1):
        s = report(cur, a.system, a.ref)
        log.write(f"{cyc},{cur},{s['gel']},{s['largest']},{int(s['wrapdim'])},{int(s['clusters'])},"
                  f"{int(s['radicals'])},{int(s['vinyls'])},{int(s['overcoord'])},{s['density']}\n"); log.flush()
        print(f"[cycle {cyc}] {cur}: perc={s['gel']:.3f} largest={s['largest']:.3f} dim={int(s['wrapdim'])}", flush=True)
        max_pairs = a.max_pairs
        if a.conv_total:
            conv = 1.0 - s["vinyls"] / a.conv_total
            saved = []
            while pending and conv >= pending[0] - 1e-9:
                t = pending.pop(0)
                name = f"{a.prefix}_conv{int(round(100 * t))}.data"
                shutil.copyfile(cur, name); saved.append(name)
                print(f"  conversion {conv:.3f} >= {t:.2f} -> {name}", flush=True)
            clog.write(f"{cyc},{cur},{int(s['vinyls'])},{conv:.4f},{int(s['radicals'])},{s['gel']},{' '.join(saved)}\n")
            clog.flush()
            print(f"  conversion {conv:.3f} (vinyls {int(s['vinyls'])} of {a.conv_total}), radicals {int(s['radicals'])}",
                  flush=True)
            if not pending:
                break
            need = int(round((pending[0] - conv) * a.conv_total + 0.4999))
            max_pairs = max(1, min(a.max_pairs, need))
            if int(s["radicals"]) == 0:
                print("no radicals left before the conversion target"); break
        elif s["gel"] >= a.target and s["wrapdim"] >= a.min_dim:
            break
        if cyc == a.max_cycles:
            print("max cycles reached"); break
        subprocess.run([sys.executable, os.path.join(HERE, "generate_restraints_v2.py"), cur, "--system", a.system,
                        "--ref", a.ref, "--max-pairs", str(max_pairs), "--seed", str(cyc)]
                       + (["--no-rr"] if a.no_rr else []) + (["--dmax", str(a.dmax)] if a.dmax else []), check=True)
        nxt = f"{a.prefix}_c{cyc + 1}.data"
        cmd = [a.lmp, "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half",
               "-in", os.path.join(HERE, "lammps", "in.cure_step_v2"), "-var", "DATA_IN", cur, "-var", "DATA_OUT", nxt,
               "-var", "CYCLE", str(cyc + 1), "-var", "MACE_POT", a.pot, "-var", "T_hot", a.t_hot,
               "-var", "P_cure", a.p_cure, "-log", f"log.{a.prefix}_c{cyc + 1}"]
        if "SLURM_JOB_ID" in os.environ:
            cmd = ["srun", "--mpi=pmi2", "--ntasks=1"] + cmd
        subprocess.run(cmd, check=True)
        cur = nxt
    shutil.copyfile(cur, a.final)
    print(f"final structure -> {a.final}")


if __name__ == "__main__":
    main()
