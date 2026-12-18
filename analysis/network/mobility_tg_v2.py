#!/usr/bin/env python3
"""
mobility_tg_v2.py - segmental mobility of each component across the stepwise Tg cooling (PBD-TAIC:
the lab Tg is sub-ambient, the dilatometry shows a weak bend near 200 K and a stronger kink near 300-335 K;
which component freezes where?).

Analysis (cluster, reads the trajectories that are not mirrored):
    python mobility_tg_v2.py <run_dir> [--seeds 1 2 3] [--out mobility_tg_v2]
  reads  traj_tg_v2_seed<k>.lammpstrj (dumped every 5 ps from the T_hi hold down to T_lo of the first Tg run),
         tg_stepwise_seed<k>.dat (plateau production windows: column 7 = set temperature, column 1 = step),
         build_info.json + the species .xyz files (atom ids are species blocks in build order: PBD, TAIC, BP).
  writes <out>.json: per seed and plateau
         msd_A2[group][lag_ps]  mean-square displacement (drift removed) at lags 5/10/20 ps, averaged over origins
         p2[bondclass][lag_ps]  <P2(u(0).u(lag))> of heavy-atom bond vectors (bonds from the window's first frame)
  groups: PBD_C (carbons of the PBD block), TAIC_heavy (C/N/O of the TAIC block), heavy (all non-H)
  bond classes: PBD (both atoms PBD), TAIC (both TAIC), cross (PBD-TAIC crosslink bonds)
Plot (local, from the JSON):
    python mobility_tg_v2.py <run_dir> --plot --label "PBD-TAIC 70:30 (MACE-RxN)"
  A harmonic glass has MSD proportional to T (through zero), so MSD/T is flat while frozen and rises where that
  component starts to move; 1 - P2 rises where bonds start to reorient.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LAGS_PS = (5, 10, 20)
DT_PS = 0.001                     # ps per step in the Tg plateaus (timestep 1 fs, metal units)
GROUPS = ("PBD_C", "TAIC_heavy", "heavy")
BONDS = ("PBD", "TAIC", "cross")


def xyz_natoms(path):
    with open(path) as fh:
        return int(fh.readline().split()[0])


def species_of_atoms(run_dir):
    """Component label (PBD / TAIC / BP / other) per atom index (= id - 1), from build_info.json."""
    info = json.load(open(os.path.join(run_dir, "build_info.json")))
    lab = []
    for f, n in info["counts"].items():
        kind = "PBD" if f.startswith("pbd") else "TAIC" if f.startswith("taic") else "BP" if f.startswith("bp") \
            else "other"
        lab += [kind] * (n * xyz_natoms(os.path.join(run_dir, f)))
    if len(lab) != info["atoms"]:
        raise SystemExit(f"atom count from species files {len(lab)} != build_info atoms {info['atoms']}")
    return np.array(lab)


def plateau_windows(dat):
    a = np.loadtxt(dat, comments="#")
    win = {}
    for t in np.unique(a[:, 6]):
        s = a[a[:, 6] == t, 0]
        win[float(t)] = (int(s.min()) - 100, int(s.max()) + 100)
    return win


def analyse_window(frames, comp, el):
    """frames: list of network_tools.Frame (same atom order) inside one production window."""
    from network_tools import build_bonds, mic
    steps = np.array([f.step for f in frames])
    # unwrap in fractional coordinates (frames 5 ps apart: displacements << box/2), then remove the mean drift
    disp = [np.zeros_like(frames[0].x)]
    for f0, f1 in zip(frames[:-1], frames[1:]):
        df = f1.x / f1.box - f0.x / f0.box
        df -= np.round(df)
        disp.append(disp[-1] + df * 0.5 * (f0.box + f1.box))
    disp = np.array(disp)
    disp -= disp.mean(axis=1, keepdims=True)
    heavy = el != "H"
    masks = {"PBD_C": (comp == "PBD") & (el == "C"), "TAIC_heavy": (comp == "TAIC") & heavy, "heavy": heavy}
    G = build_bonds(frames[0])
    pairs = np.array([(i, j) for i, j in G.edges if heavy[i] and heavy[j]], int)
    ci, cj = comp[pairs[:, 0]], comp[pairs[:, 1]]
    bmask = {"PBD": (ci == "PBD") & (cj == "PBD"), "TAIC": (ci == "TAIC") & (cj == "TAIC"),
             "cross": ((ci == "PBD") & (cj == "TAIC")) | ((ci == "TAIC") & (cj == "PBD"))}
    u = []
    for f in frames:
        v = mic(f.x[pairs[:, 1]] - f.x[pairs[:, 0]], f.box)
        u.append(v / np.linalg.norm(v, axis=1, keepdims=True))
    u = np.array(u)
    out = {"n_frames": len(frames), "steps": [int(s) for s in steps], "msd_A2": {}, "p2": {},
           "n_atoms": {g: int(m.sum()) for g, m in masks.items()}, "n_bonds": {b: int(m.sum()) for b, m in bmask.items()}}
    for g in GROUPS:
        out["msd_A2"][g] = {}
    for b in BONDS:
        out["p2"][b] = {}
    for lag in LAGS_PS:
        k = int(round(lag / DT_PS))
        orig = [(a, b) for a in range(len(steps)) for b in range(a + 1, len(steps)) if steps[b] - steps[a] == k]
        if not orig:
            continue
        for g, m in masks.items():
            if m.any():
                out["msd_A2"][g][str(lag)] = float(np.mean([((disp[b][m] - disp[a][m]) ** 2).sum(1).mean()
                                                            for a, b in orig]))
        for bname, m in bmask.items():
            if m.any():
                c = [np.einsum("ij,ij->i", u[a][m], u[b][m]) for a, b in orig]
                out["p2"][bname][str(lag)] = float(np.mean([(1.5 * x ** 2 - 0.5).mean() for x in c]))
    return out


def analyse(run_dir, seeds, out_name):
    from network_tools import iter_dump
    comp = species_of_atoms(run_dir)
    res = {"run_dir": os.path.abspath(run_dir), "lags_ps": list(LAGS_PS), "seeds": {}}
    for s in seeds:
        traj = os.path.join(run_dir, f"traj_tg_v2_seed{s}.lammpstrj")
        dat = os.path.join(run_dir, f"tg_stepwise_seed{s}.dat")
        if not (os.path.exists(traj) and os.path.exists(dat)):
            print(f"seed {s}: missing {traj} or {dat}, skipped", flush=True); continue
        win = plateau_windows(dat)
        bucket = {t: [] for t in win}
        el = None
        nfr = 0
        for fr in iter_dump(traj):
            nfr += 1
            if el is None:
                if fr.n != len(comp):
                    raise SystemExit(f"{traj}: {fr.n} atoms but build_info has {len(comp)}")
                el = fr.el
            for t, (a, b) in win.items():
                if a <= fr.step <= b:
                    bucket[t].append(fr); break
        per = {}
        for t in sorted(bucket, reverse=True):
            frs = bucket[t]
            if len(frs) < 2:
                continue
            per[f"{t:.0f}"] = analyse_window(frs, comp, el)
            r = per[f"{t:.0f}"]
            print(f"seed {s} T {t:5.0f} K frames {len(frs)}  MSD20 PBD_C {r['msd_A2']['PBD_C'].get('20', float('nan')):.3f}"
                  f"  TAIC {r['msd_A2']['TAIC_heavy'].get('20', float('nan')):.3f} A2   1-P2(20) PBD "
                  f"{1 - r['p2']['PBD'].get('20', float('nan')):.4f} TAIC {1 - r['p2']['TAIC'].get('20', float('nan')):.4f}",
                  flush=True)
            bucket[t] = None
        res["seeds"][str(s)] = per
        print(f"seed {s}: {nfr} frames read, {len(per)} plateaus analysed", flush=True)
    path = os.path.join(run_dir, out_name + ".json")
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"-> {path}")


# ------------------------------------------------------------------------------------------------ plot (local)
def table(res, kind, key, lag):
    """T array and seeds x T matrix (nan where missing) of msd_A2[key][lag] or p2[key][lag]."""
    Ts = sorted({float(t) for s in res["seeds"].values() for t in s})
    M = np.full((len(res["seeds"]), len(Ts)), np.nan)
    for i, s in enumerate(res["seeds"].values()):
        for j, t in enumerate(Ts):
            v = s.get(f"{t:.0f}", {}).get(kind, {}).get(key, {}).get(str(lag))
            if v is not None:
                M[i, j] = v
    return np.array(Ts), M


def mean_se(M):
    n = np.sum(~np.isnan(M), axis=0)
    m = np.nanmean(M, axis=0)
    sd = np.nanstd(M, axis=0, ddof=1) if M.shape[0] > 1 else np.zeros(M.shape[1])
    return m, np.where(n > 1, sd / np.sqrt(np.maximum(n, 1)), np.nan)


def onset(T, y, base_n=3, rise=0.20):
    """Lowest T above which y stays > (1 + rise) x the mean of the base_n lowest-T points (y = MSD/T)."""
    o = np.argsort(T); T, y = T[o], y[o]
    base = np.nanmean(y[:base_n])
    above = y > (1 + rise) * base
    for i in range(len(T)):
        if above[i:].all():
            return float(T[i]), float(base)
    return None, float(base)


def plot(run_dir, out_name, label, lag=20):
    import plots_v2 as P
    res = json.load(open(os.path.join(run_dir, out_name + ".json")))
    P.style()
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(19.5, 6.2), gridspec_kw={"wspace": 0.34})
    summary = draw(axs, res, label, lag)
    fig.suptitle(P.model_label(label), x=0.01, y=1.08, ha="left", fontsize=P.FS(11))
    fig.text(0.01, -0.05, f"Means of {len(res['seeds'])} seeds ± s.e.; drift removed; averaged over all time origins in "
             "each 25 ps production window. Yellow band: 0-25 °C. Dashed lines in (a): onset where MSD/T exceeds its "
             "cold-glass level by 20 % for good.", fontsize=P.FS(7.5), color=P.INK2, ha="left", va="top")
    out = os.path.join(run_dir, out_name)
    P.save(fig, out + ".png")
    with open(out + "_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


def draw(axs, res, label, lag=20, prefix="", title_pad=40,
         harm_label="harmonic (∝ T) from the 3 coldest points"):
    """MSD/T, MSD and bond reorientation vs T -> the three axes in axs; returns the onset summary."""
    import plots_v2 as P
    names = {"PBD_C": "PBD carbons", "TAIC_heavy": "TAIC heavy atoms", "heavy": "all heavy atoms"}
    cols = {"PBD_C": P.BLUE, "TAIC_heavy": P.ORANGE, "heavy": P.MUTED}
    summary = {"label": label, "lag_ps": lag, "onset_rule": "MSD/T > 1.2 x mean of the 3 lowest-T plateaus, "
               "and stays above at all higher T", "onset_K": {}}
    ax = axs[0]
    for g in GROUPS:
        T, M = table(res, "msd_A2", g, lag)
        m, se = mean_se(M / T)
        ax.errorbar(T, m * 1e3, yerr=se * 1e3, fmt="-o", color=cols[g], mfc="white", mew=1.8, ms=6,
                    lw=2.0 if g != "heavy" else 1.2, label=names[g], zorder=3 if g != "heavy" else 2)
        if g != "heavy":
            t_on, base = onset(T, m)
            summary["onset_K"][g] = t_on
            ax.axhline(base * 1.2e3, color=cols[g], ls=":", lw=1.2)
            if t_on:
                ax.axvline(t_on, color=cols[g], ls="--", lw=1.4)
                ax.annotate(f"{t_on:.0f} K", (t_on, 0), xycoords=("data", "axes fraction"),
                            xytext=(4, 6 + 18 * (g == "TAIC_heavy")), textcoords="offset points", color=cols[g],
                            fontsize=P.FS(8.5), bbox=P.BOX, zorder=6)
    ax.set_xlabel("temperature (K)"); ax.set_ylabel(f"MSD({lag} ps) / T  (10$^{{-3}}$ Å$^2$/K)")
    ax.set_title(f"{prefix}Mobility per kelvin", loc="left", pad=title_pad)
    P.legend_in(ax, loc="upper left")
    top = ax.secondary_xaxis("top", functions=(lambda k: k - 273.15, lambda c: c + 273.15))
    top.set_xlabel("temperature (°C)")

    ax = axs[1]
    for g in ("PBD_C", "TAIC_heavy"):
        T, M = table(res, "msd_A2", g, lag)
        m, se = mean_se(M)
        ax.errorbar(T, m, yerr=se, fmt="-o", color=cols[g], mfc="white", mew=1.8, ms=6, label=names[g])
        lo = np.argsort(T)[:3]
        a = np.nansum(m[lo] * T[lo]) / np.nansum(T[lo] ** 2)          # harmonic line through zero
        Tf = np.linspace(0.8 * T.min(), T.max(), 50)
        ax.plot(Tf, a * Tf, ":", color=cols[g], lw=1.5)
    ax.plot([], [], ":", color=P.INK2, label=harm_label)
    ax.set_yscale("log")
    ax.set_xlabel("temperature (K)"); ax.set_ylabel(f"MSD({lag} ps) (Å$^2$)")
    ax.set_title(f"{prefix}Mean-square displacement", loc="left", pad=title_pad)
    P.legend_in(ax, loc="upper left")

    ax = axs[2]
    bcol = {"PBD": P.BLUE, "TAIC": P.ORANGE, "cross": P.AQUA}
    bname = {"PBD": "PBD-PBD bonds", "TAIC": "TAIC-TAIC bonds", "cross": "PBD-TAIC crosslinks"}
    for b in BONDS:
        T, M = table(res, "p2", b, lag)
        m, se = mean_se(1.0 - M)
        ax.errorbar(T, m, yerr=se, fmt="-o", color=bcol[b], mfc="white", mew=1.8, ms=6, label=bname[b])
    ax.set_yscale("log")
    ax.set_xlabel("temperature (K)"); ax.set_ylabel(f"1 − P$_2$({lag} ps)  (bond reorientation)")
    ax.set_title(f"{prefix}Bond reorientation", loc="left", pad=title_pad)
    P.legend_in(ax, loc="upper left")
    for a_ in axs:
        a_.axvspan(273.15, 298.15, color=P.YELLOW, alpha=0.12, lw=0, zorder=0)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", default="mobility_tg_v2"); ap.add_argument("--plot", action="store_true")
    ap.add_argument("--label", default=""); ap.add_argument("--lag", type=int, default=20)
    a = ap.parse_args()
    if a.plot:
        plot(a.run_dir, a.out, a.label, a.lag)
    else:
        analyse(a.run_dir, a.seeds, a.out)


if __name__ == "__main__":
    main()
