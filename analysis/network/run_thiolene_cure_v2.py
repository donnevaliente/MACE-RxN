#!/usr/bin/env python3
"""
run_thiolene_cure_v2.py - topological thiol-ene cure loop (option 1): thiolene_restraints_v2.py
+ lammps/in.cure_step_v2 (ELEM="H C N O S") per cycle, until the conversion targets are reached.
Conversion = 1 - (thiol S-H left) / (S-H in --ref). When a target is crossed the structure is copied to
<prefix>_conv80.data etc.; each cycle restrains at most the pairs still needed for the next target. If fewer pairs
than needed are found within --dmax, the search radius grows in steps of 1 A up to --dmax-max.
Writes cure_progress_v2.csv and cure_conversion_v2.csv.
Usage (from a Slurm job, submit_thiolene_cure_v2.sh):
  python run_thiolene_cure_v2.py --ref thiolene_init.data --start thiolene_equil_v2.data --final cure_v2_final.data \
      --conv-targets 0.80 0.90
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "thiolene_restraints_v2.py")


def report(data, ref):
    out = subprocess.run([sys.executable, GEN, data, "--ref", ref, "--report-only"],
                         capture_output=True, text=True, check=True).stdout
    line = [l for l in out.splitlines() if l.startswith("RESULT")][0]
    return {k: float(v) for k, v in (t.split("=") for t in line.split()[1:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True); ap.add_argument("--start", required=True)
    ap.add_argument("--final", required=True); ap.add_argument("--prefix", default="cure_v2")
    ap.add_argument("--conv-targets", type=float, nargs="+", default=[0.80, 0.90])
    ap.add_argument("--max-cycles", type=int, default=10); ap.add_argument("--max-pairs", type=int, default=30)
    ap.add_argument("--dmax", type=float, default=6.0); ap.add_argument("--dmax-max", type=float, default=9.0)
    ap.add_argument("--lmp", default=os.environ.get("LMP_BIN", "lmp"))
    ap.add_argument("--pot", default=os.environ.get("MACE_POT", ""))
    ap.add_argument("--elem", default="H C N O S")
    ap.add_argument("--t-hot", default="298"); ap.add_argument("--p-cure", default="1.01325")
    # 2026-11-10: job 934804 expanded to a gas in cycle 1 under NPT restraints -> stages A-C now at constant volume
    # (in.cure_step_te_v2, NVT_AC=1) and the loop stops if the density falls below (1 - rho_drop) x cycle 0.
    ap.add_argument("--nvt-ac", type=int, default=1, help="1: stages A-C NVT (default); 0: old NPT behaviour")
    ap.add_argument("--rho-drop", type=float, default=0.10)
    a = ap.parse_args()
    sh0 = report(a.ref, a.ref)["sh"]
    pending = sorted(a.conv_targets)
    clog = open("cure_conversion_v2.csv", "a")
    if clog.tell() == 0:
        clog.write("cycle,data,sh_left,conversion,vinyls,radicals,overcoord,gel,wrapdim,density,dmax_used,pairs,saved_as\n")
    log = open("cure_progress_v2.csv", "a")
    if log.tell() == 0:
        log.write("cycle,data,gel_percolating,gel_largest,wrapdim,clusters,radicals,vinyls,overcoord,density\n")
    cur, dmax_used, npairs = a.start, 0.0, 0
    rho0 = None
    for cyc in range(0, a.max_cycles + 1):
        s = report(cur, a.ref)
        conv = 1.0 - s["sh"] / sh0
        if rho0 is None:
            rho0 = s["density"]
        elif s["density"] < (1.0 - a.rho_drop) * rho0:
            print(f"STOP: density {s['density']:.3f} < {(1.0 - a.rho_drop):.2f} x {rho0:.3f} (cycle 0) after cycle {cyc}; "
                  f"box is expanding, structure not used", flush=True)
            sys.exit(4)
        log.write(f"{cyc},{cur},{s['gel']},{s['largest']},{int(s['wrapdim'])},{int(s['clusters'])},{int(s['radicals'])},"
                  f"{int(s['vinyls'])},{int(s['overcoord'])},{s['density']}\n"); log.flush()
        saved = []
        while pending and conv >= pending[0] - 1e-9:
            t = pending.pop(0); name = f"{a.prefix}_conv{int(round(100 * t))}.data"
            shutil.copyfile(cur, name); saved.append(name)
        clog.write(f"{cyc},{cur},{int(s['sh'])},{conv:.4f},{int(s['vinyls'])},{int(s['radicals'])},{int(s['overcoord'])},"
                   f"{s['gel']},{int(s['wrapdim'])},{s['density']},{dmax_used},{npairs},{' '.join(saved)}\n"); clog.flush()
        print(f"[cycle {cyc}] {cur}: conversion {conv:.3f} (SH {int(s['sh'])}/{int(sh0)}, C=C {int(s['vinyls'])}), "
              f"gel {s['gel']:.3f} dim {int(s['wrapdim'])}, radicals {int(s['radicals'])}, overcoord "
              f"{int(s['overcoord'])}, rho {s['density']:.3f} {' -> ' + ' '.join(saved) if saved else ''}", flush=True)
        if not pending:
            break
        if cyc == a.max_cycles:
            print("max cycles reached"); break
        need = int(round((pending[0] - conv) * sh0 + 0.4999))
        max_pairs = max(1, min(a.max_pairs, need))
        d = a.dmax
        while True:
            out = subprocess.run([sys.executable, GEN, cur, "--ref", a.ref, "--max-pairs", str(max_pairs),
                                  "--dmax", str(d), "--seed", str(cyc)], capture_output=True, text=True, check=True).stdout
            print("  " + out.strip(), flush=True)
            npairs = int(out.split()[1])
            if npairs >= max(1, max_pairs // 2) or d >= a.dmax_max:
                break
            d += 1.0
        dmax_used = d
        if npairs == 0:
            print("no thiol-ene pairs within reach; stopping"); break
        nxt = f"{a.prefix}_c{cyc + 1}.data"
        cmd = [a.lmp, "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half",
               "-in", os.path.join(HERE, "lammps", "in.cure_step_te_v2"), "-var", "DATA_IN", cur, "-var", "DATA_OUT", nxt,
               "-var", "CYCLE", str(cyc + 1), "-var", "MACE_POT", a.pot, "-var", "T_hot", a.t_hot,
               "-var", "P_cure", a.p_cure, "-var", "ELEM", a.elem, "-var", "NVT_AC", str(a.nvt_ac),
               "-log", f"log.{a.prefix}_c{cyc + 1}"]
        if "SLURM_JOB_ID" in os.environ:
            cmd = ["srun", "--mpi=pmi2", "--ntasks=1"] + cmd
        subprocess.run(cmd, check=True)
        cur = nxt
    shutil.copyfile(cur, a.final)
    print(f"final structure -> {a.final}")


if __name__ == "__main__":
    main()
