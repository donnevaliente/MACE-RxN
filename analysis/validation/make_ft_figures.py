#!/usr/bin/env python3
"""
make_ft_figures.py - manuscript/SI figures for fine-tuning and liquid densities, in the
publication style of analysis_v2/plots_v2.py (bold, 600 dpi PNG + PDF, every panel also saved alone).

Inputs (cluster paths relative to MD_test/validation): eval_results.json, parity/<model>.npz,
../liquid_density/runs/<liquid>_<model>/liquid_series.txt, ../liquid_density/boxes/build_info.json.
Outputs: figs/fig1_final_model, figs/figS_generations, figs/figS_reaction_errors, figs/figS_reaction_energy_parity,
         figs/figS_maceoff_parity, figs/fig3_liquid_density, figs/figS_liquid_series  (+ figs/panels/)
Usage (light CPU job): python make_ft_figures.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis_v2"))
import plots_v2 as pv  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

# DATA = the MD_test tree holding validation/ and liquid_density/: the cluster copy by default, or the local mirror
# MD_test/plot_data (tools/fetch_plot_data.sh) via  UMLIP_DATA=../plot_data python make_ft_figures.py
DATA = os.path.abspath(os.environ.get("UMLIP_DATA", os.path.join(HERE, "..")))
OUT = os.path.abspath(os.environ.get("UMLIP_FIGS", os.path.join(HERE, "figs")))
os.makedirs(OUT, exist_ok=True)
R = json.load(open(os.path.join(DATA, "validation", "eval_results.json")))
FINAL, FINAL_PT = "gen53r10_s42", "gen53r10_s42_pt"
GREY = "#7d7c78"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#dbe8f8", pv.BLUE, "#0b3a75"])
GEN = [("base", "Base"), ("gen1", "Gen 1"), ("gen3", "Gen 2"), ("gen4", "Gen 3"), ("gen4b", "Gen 3b"),
       ("gen5_s42", "Gen 4"), ("gen51_s42", "Gen 4.1"), ("gen52w5_s42", "Gen 4.2"), (FINAL, "MACE-RxN")]
PT = {"gen5_s42": "gen5_s42_pt", "gen51_s42": "gen51_s42_pt", "gen52w5_s42": "gen52w5_s42_pt", FINAL: FINAL_PT}
HELD_OUT = ("P3", "G3", "V2")


def g(m, *keys):
    d = R.get(m, {})
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return np.nan
        d = d[k]
    return d if d is not None else np.nan


def parity(m):
    p = os.path.join(DATA, "validation", "parity", f"{m}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    fset = np.repeat(z["set"], 3 * z["nat"])
    return {"set": z["set"], "E_ref": z["E_ref"], "E_pred": z["E_pred"], "nat": z["nat"],
            "F_ref": z["F_ref"], "F_pred": z["F_pred"], "fset": fset}


def hexpar(ax, x, y, label_mae, lim=None):
    lim = lim or float(np.percentile(np.abs(np.r_[x, y]), 99.8))
    hb = ax.hexbin(x, y, gridsize=70, cmap=SEQ, norm=LogNorm(), mincnt=1, extent=(-lim, lim, -lim, lim),
                   linewidths=0)
    ax.plot([-lim, lim], [-lim, lim], color=pv.INK2, lw=1.2, ls=(0, (3, 3)))
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.text(0.04, 0.96, label_mae, transform=ax.transAxes, va="top", fontsize=pv.FS(8), bbox=pv.BOX, zorder=6)
    return hb


def reactions(m, s):
    return R.get(m, {}).get(s, {}).get("reactions", {})


# ------------------------------------------------------------------ Figure 1: final model
def fig1():
    pv.style()
    fig, ax = plt.subplots(2, 2, figsize=(13.0, 12.0), layout="constrained")
    P = parity(FINAL)
    # (a) force parity, own validation set
    if P is not None:
        msk = P["fset"] == "ours_valid"
        hb = hexpar(ax[0, 0], P["F_ref"][msk], P["F_pred"][msk],
                    f"MACE-RxN (Default head)\nforce MAE {g(FINAL, 'ours_valid', 'all', 'F_MAE_meV_A'):.1f} meV/Å\n"
                    f"base model: {g('base', 'ours_valid', 'all', 'F_MAE_meV_A'):.0f} meV/Å")
        fig.colorbar(hb, ax=ax[0, 0], shrink=0.8, label="force components per bin")
    ax[0, 0].set_xlabel("DFT force component (eV/Å)"); ax[0, 0].set_ylabel("MLIP force component (eV/Å)")
    ax[0, 0].set_title("Forces, own validation set", loc="left")
    # (b) barriers, base vs final; held-out marked
    a = ax[0, 1]
    allv = []
    for m, col, lab, mk in (("base", GREY, "base model", "o"), (FINAL, pv.BLUE, "MACE-RxN", "o")):
        for s in ("rxn_train", "rxn_test"):
            for name, v in reactions(m, s).items():
                held = s == "rxn_test"
                a.plot(v["Ea_dft"], v["Ea_model"], "D" if held else mk, ms=10 if held else 8, color=col,
                       mfc=col if held else "white", mew=2.0, zorder=4 if m == FINAL else 3)
                allv += [v["Ea_dft"], v["Ea_model"]]
                if held and m == FINAL:
                    off = {"P3": (-40, 18), "V2": (16, -22), "G3": (12, -4)}.get(name.split("_")[0], (8, -4))
                    a.annotate(name.split("_")[0], (v["Ea_dft"], v["Ea_model"]), xytext=off,
                               textcoords="offset points", fontsize=pv.FS(7.5), color=pv.INK, bbox=pv.BOX,
                               arrowprops=dict(arrowstyle="-", color=pv.INK2, lw=1.0, shrinkB=5))
                if m == FINAL and name.startswith("R0"):
                    a.annotate("R0 (BP H-abstraction,\nlarge error in every model)", (v["Ea_dft"], v["Ea_model"]),
                               xytext=(14, 0), textcoords="offset points", va="center", fontsize=pv.FS(6.5),
                               color=pv.INK2, bbox=pv.BOX)
    lo, hi = min(allv) - 2, max(allv) + 2
    a.plot([lo, hi], [lo, hi], color=pv.INK2, lw=1.2, ls=(0, (3, 3)))
    a.fill_between([lo, hi], [lo - 1, hi - 1], [lo + 1, hi + 1], color=pv.GRID, zorder=0, lw=0)
    for lab, col, mk, fill in (("base model", GREY, "o", False), ("MACE-RxN", pv.BLUE, "o", False),
                               ("held-out (filled)", pv.INK2, "D", True)):
        a.plot([], [], mk, color=col, mfc=col if fill else "white", mew=2.0, ms=8, label=lab)
    def mae(m, s):
        r = reactions(m, s)
        return np.mean([abs(v["Ea_err"]) for v in r.values()]) if r else np.nan
    a.text(0.97, 0.04, f"held-out barrier MAE\nbase {mae('base', 'rxn_test'):.1f}, MACE-RxN {mae(FINAL, 'rxn_test'):.1f} kcal/mol",
           transform=a.transAxes, ha="right", va="bottom", fontsize=pv.FS(7.5), bbox=pv.BOX, zorder=6)
    a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
    a.set_xlabel("DFT barrier (kcal/mol)"); a.set_ylabel("model barrier (kcal/mol)")
    a.set_title("Reaction barriers (shaded: ±1 kcal/mol)", loc="left")
    pv.legend_in(a, loc="upper left")
    # (c) forgetting map
    a = ax[1, 0]
    xs, ys = [], []
    for m, lab in GEN:
        x, y = g(m, "ours_valid", "all", "F_MAE_meV_A"), g(m, "maceoff", "all", "F_MAE_meV_A")
        cov = g(m, "maceoff", "coverage")
        if not np.isfinite(x):
            continue
        xs.append(x); ys.append(y)
        col = pv.INK if m == "base" else pv.BLUE
        a.plot(x, y, "o", ms=10, color=col, mfc=col if cov > 0.99 else "white", mew=2.0, zorder=4)
        if m in PT and np.isfinite(g(PT[m], "ours_valid", "all", "F_MAE_meV_A")):
            xp, yp = g(PT[m], "ours_valid", "all", "F_MAE_meV_A"), g(PT[m], "maceoff", "all", "F_MAE_meV_A")
            a.plot(xp, yp, "s", ms=9, color=pv.ORANGE, mew=2.0, zorder=4)
            a.annotate("", xy=(xp, yp), xytext=(x, y), arrowprops=dict(arrowstyle="-", color=pv.ORANGE, lw=1, ls=":"))
            pass
    a.plot(xs, ys, color=pv.BLUE, lw=1.0, alpha=0.5, zorder=2)
    def lab_at(models, text, off, ha="left"):
        pts = [(g(m, "ours_valid", "all", "F_MAE_meV_A"), g(m, "maceoff", "all", "F_MAE_meV_A")) for m in models]
        pts = [p for p in pts if np.all(np.isfinite(p))]
        if pts:
            a.annotate(text, tuple(np.mean(pts, axis=0)), xytext=off, textcoords="offset points", ha=ha,
                       fontsize=pv.FS(7.5), bbox=pv.BOX, zorder=6)
    lab_at(["base"], "Base (MACE-OFF24)", (6, -24), "right")
    lab_at(["gen1"], "Gen 1", (12, -6))
    lab_at(["gen3"], "Gen 2", (4, 16), "center")
    lab_at(["gen4", "gen4b"], "Gen 3, 3b", (-12, 18), "right")
    lab_at(["gen5_s42", "gen51_s42"], "Gen 4, 4.1", (-12, 0), "right")
    lab_at(["gen52w5_s42", FINAL], "Gen 4.2, MACE-RxN", (14, -10))
    lab_at([PT[m] for m in PT], "replay heads, Gen 4 to MACE-RxN", (0, 18), "center")
    for lab, col, mk, fill in (("Default head (used for MD)", pv.BLUE, "o", True), ("replay head (pt_head)", pv.ORANGE, "s", True),
                               ("open: only 51 % of MACE-OFF23 frames covered", pv.BLUE, "o", False)):
        a.plot([], [], mk, color=col, mfc=col if fill else "white", mew=2.0, ms=8, label=lab)
    a.set_xlabel("force MAE, own validation set (meV/Å)"); a.set_ylabel("force MAE, MACE-OFF23 test set (meV/Å)")
    a.set_title("Learning vs forgetting", loc="left")
    a.set_xlim(0, 125); a.set_ylim(0, max(ys) * 1.45)
    pv.legend_in(a, loc="upper right")
    # (d) MACE-OFF23 force MAE by element group
    a = ax[1, 1]
    groups = ["HCNO_only", "F", "P", "S", "Cl", "Br", "I"]
    labs = ["HCNO", "F", "P", "S", "Cl", "Br", "I"]
    series = [("base", "base model", GREY), (FINAL, "MACE-RxN Default", pv.BLUE), (FINAL_PT, "MACE-RxN replay", pv.ORANGE)]
    w = 0.26
    for i, (m, lab, col) in enumerate(series):
        vals = [g(m, "maceoff", "by_element", e, "F_MAE_meV_A") for e in groups]
        a.bar(np.arange(len(groups)) + (i - 1) * w, vals, w * 0.92, color=col, label=lab, zorder=3)
    a.set_xticks(np.arange(len(groups))); a.set_xticklabels(labs)
    a.set_ylabel("force MAE (meV/Å)"); a.set_xlabel("MACE-OFF23 molecules containing")
    a.set_title("Elements outside our data", loc="left"); a.grid(axis="x", visible=False)
    a.set_ylim(0, 128); a.set_yticks(range(0, 101, 20))
    pv.legend_in(a, loc="upper center", ncol=3)
    pv.save(fig, os.path.join(OUT, "fig1_final_model.png"))


# ------------------------------------------------------------------ SI: errors by generation
def figS_generations():
    pv.style()
    fig, ax = plt.subplots(2, 2, figsize=(13.0, 9.6), layout="constrained")
    names = [l for _, l in GEN]
    x = np.arange(len(GEN))
    panels = [(("ours_valid", "all", "F_MAE_meV_A"), "force MAE (meV/Å)", "Own validation set"),
              (("rxn_test", "all", "F_MAE_meV_A"), "force MAE (meV/Å)", "Held-out reaction paths"),
              (("cond_valid", "all", "F_MAE_meV_A"), "force MAE (meV/Å)", "Condensed-phase frames"),
              (("maceoff", "all", "F_MAE_meV_A"), "force MAE (meV/Å)", "MACE-OFF23 test set")]
    for a, (keys, yl, title) in zip(ax.ravel(), panels):
        y = [g(m, *keys) for m, _ in GEN]
        a.plot(x, y, "o-", color=pv.BLUE, ms=8, label="Default head")
        yp = [g(PT[m], *keys) if m in PT else np.nan for m, _ in GEN]
        a.plot(x, yp, "s", color=pv.ORANGE, ms=8, label="replay head")
        a.set_xticks(x); a.set_xticklabels(names, rotation=40, ha="right")
        a.set_ylabel(yl); a.set_title(title, loc="left"); a.set_ylim(bottom=0)
        pv.legend_in(a, loc="best")
    pv.save(fig, os.path.join(OUT, "figS_generations.png"))


# ------------------------------------------------------------------ SI: per-reaction errors
def figS_reaction_errors():
    pv.style()
    models = [("base", "base", GREY), ("gen4b", "Gen 3b", pv.YELLOW), ("gen5_s42", "Gen 4", pv.AQUA), (FINAL, "MACE-RxN", pv.BLUE)]
    rx = sorted(set(reactions(FINAL, "rxn_train")) | set(reactions(FINAL, "rxn_test")))
    fig, ax = plt.subplots(1, 2, figsize=(14.0, 0.55 * len(rx) + 2.4), layout="constrained", sharey=True)
    y = np.arange(len(rx))[::-1]
    for a, key, title in ((ax[0], "Ea_err", "Barrier error"), (ax[1], "dE_err", "Reaction-energy error")):
        for i, (m, lab, col) in enumerate(models):
            vals = []
            for r in rx:
                v = reactions(m, "rxn_test").get(r) or reactions(m, "rxn_train").get(r)
                vals.append(v[key] if v else np.nan)
            a.plot(vals, y + (i - 1.5) * 0.17, "o", color=col, ms=8, label=lab, zorder=3)
        a.axvline(0, color=pv.INK2, lw=1.2)
        a.axvspan(-1, 1, color=pv.GRID, zorder=0, lw=0)
        a.set_xlabel(f"{title.lower()}, model − DFT (kcal/mol)"); a.set_title(title, loc="left")
        a.grid(axis="y", visible=False)
    labs = [r.split("_")[0] + (" (held-out)" if r.split("_")[0] in HELD_OUT else "") for r in rx]
    ax[0].set_yticks(y); ax[0].set_yticklabels(labs)
    pv.legend_in(ax[1], loc="lower right")
    pv.save(fig, os.path.join(OUT, "figS_reaction_errors.png"))


def figS_reaction_energy_parity():
    pv.style()
    fig, a = plt.subplots(figsize=(7.0, 6.6), layout="constrained")
    allv = []
    for m, col, lab in (("base", GREY, "base model"), (FINAL, pv.BLUE, "MACE-RxN")):
        for s in ("rxn_train", "rxn_test"):
            for name, v in reactions(m, s).items():
                held = s == "rxn_test"
                a.plot(v["dE_dft"], v["dE_model"], "D" if held else "o", ms=10 if held else 8, color=col,
                       mfc=col if held else "white", mew=2.0)
                allv += [v["dE_dft"], v["dE_model"]]
    lo, hi = min(allv) - 3, max(allv) + 3
    a.plot([lo, hi], [lo, hi], color=pv.INK2, lw=1.2, ls=(0, (3, 3)))
    for lab, col, mk, fill in (("base model", GREY, "o", False), ("MACE-RxN", pv.BLUE, "o", False), ("held-out (filled)", pv.INK2, "D", True)):
        a.plot([], [], mk, color=col, mfc=col if fill else "white", mew=2.0, ms=8, label=lab)
    a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
    a.set_xlabel("DFT reaction energy (kcal/mol)"); a.set_ylabel("model reaction energy (kcal/mol)")
    pv.legend_in(a, loc="upper left")
    pv.save(fig, os.path.join(OUT, "figS_reaction_energy_parity.png"))


def figS_maceoff_parity():
    pv.style()
    fig, ax = plt.subplots(1, 3, figsize=(17.0, 5.9), layout="constrained")
    lim = None
    for a, (m, title) in zip(ax, (("base", "Base model"), (FINAL, "MACE-RxN Default head"), (FINAL_PT, "MACE-RxN replay head"))):
        P = parity(m)
        if P is None:
            a.set_title(f"{title}: no parity file", loc="left"); continue
        msk = P["fset"] == "maceoff"
        if lim is None:
            lim = float(np.percentile(np.abs(P["F_ref"][msk]), 99.8))
        hexpar(a, P["F_ref"][msk], P["F_pred"][msk], f"force MAE {g(m, 'maceoff', 'all', 'F_MAE_meV_A'):.1f} meV/Å", lim)
        a.set_title(title, loc="left"); a.set_xlabel("DFT force component (eV/Å)")
        a.set_ylabel("model force component (eV/Å)")
    pv.save(fig, os.path.join(OUT, "figS_maceoff_parity.png"))


# ------------------------------------------------------------------ liquids
LIQ = os.path.join(DATA, "liquid_density")
EXP = {"TAIC": 1.159, "mDVB": 0.925, "styrene": 0.901, "benzene": 0.8737, "fluorobenzene": 1.024, "chlorobenzene": 1.101,
       "C6F6": 1.612}
LNAME = {"TAIC": "TAIC", "mDVB": "m-DVB", "styrene": "styrene", "benzene": "benzene", "fluorobenzene": "fluorobenzene",
         "chlorobenzene": "chlorobenzene (Cl untrained)", "C6F6": "hexafluorobenzene"}
LIQS = ["TAIC", "mDVB", "styrene", "benzene", "fluorobenzene", "chlorobenzene", "C6F6"]
LGEN = [("base", "Base"), ("gen1", "Gen 1"), ("gen3", "Gen 2"), ("gen4b", "Gen 3b"), ("gen5", "Gen 4"),
        ("gen51", "Gen 4.1"), ("gen52w5", "Gen 4.2"), ("gen53r10", "MACE-RxN")]


def liquid_series(liq, tag):
    f = os.path.join(LIQ, "runs", f"{liq}_{tag}", "liquid_series.txt")
    if not os.path.exists(f):
        return None
    info = json.load(open(os.path.join(LIQ, "boxes", "build_info.json")))
    d = np.loadtxt(f)
    t = d[:, 0] / 1000.0
    return t, info[liq]["mass_amu"] * 1.66054 / d[:, 1]


def liquid_value(liq, m):
    """Dense start preferred (gas-like starts of weak models evaporate); returns (rho, se, dense?)."""
    for tag, dense in ((f"{m}-dense", True), (m, False)):
        s = liquid_series(liq, tag)
        if s is None:
            continue
        t, rho = s
        r = rho[t >= 30.0]
        if len(r) < 50:
            continue
        b = np.array_split(r, 5)
        return r.mean(), np.std([x.mean() for x in b], ddof=1) / np.sqrt(5), dense
    return None


def _ext_values():
    """500-1000 ps means of the 1 ns MACE-RxN runs (liquid_density/liquid_extend_analysis.py), if present."""
    f = os.path.join(LIQ, "liquid_extend_results.json")
    if not os.path.exists(f):
        return {}
    d = json.load(open(f))
    return {k: v["rho_500_1000"][0] for k, v in d.items() if isinstance(v, dict) and "rho_500_1000" in v}


EXT = _ext_values()


def fig3_liquids():
    pv.style()
    liqs = LIQS
    fig, ax = plt.subplots(2, 4, figsize=(20.0, 9.6), layout="constrained", sharey=True)
    x = np.arange(len(LGEN))
    ylo, yhi = -45, 20
    for a, liq in zip(ax.ravel(), liqs):
        a.axhspan(-5, 5, color=pv.GRID, zorder=0, lw=0)
        a.axhline(0, color=pv.INK2, lw=1.2)
        pts = []
        for i, (m, lab) in enumerate(LGEN):
            v = liquid_value(liq, m)
            if v is None:
                continue
            err = 100 * (v[0] - EXP[liq]) / EXP[liq]
            col = pv.BLUE if m == "gen53r10" else pv.INK2
            ms = 11 if m == "gen53r10" else 8
            if err < ylo:
                a.plot(i, ylo + 2, "v", color=col, ms=ms, zorder=4)
                if m != "gen53r10":   # MACE-RxN gets its own blue label below
                    a.annotate(f"{err:.0f}%", (i, ylo + 2), xytext=(0, 9), textcoords="offset points", ha="center",
                               fontsize=pv.FS(6.5), color=pv.INK2)
            else:
                a.plot(i, err, "o", color=col, ms=ms, mfc=col if v[2] else "white", mew=2.0, zorder=4)
                pts.append((i, err))
            if m == "gen53r10":
                a.annotate(f"{err:+.1f}%", (i, max(err, ylo + 2)), xytext=(-10, 12), textcoords="offset points",
                           ha="right", fontsize=pv.FS(8), color=pv.BLUE, bbox=pv.BOX)
        if pts:
            a.plot(*zip(*pts), color=pv.INK2, lw=1.0, alpha=0.4, zorder=2)
        if liq in EXT:   # 1 ns extension (500-1000 ps mean), drawn beside the 130 ps MACE-RxN point
            e1 = 100 * (EXT[liq] - EXP[liq]) / EXP[liq]
            i1 = len(LGEN) - 1 + 0.45
            a.plot(i1, e1, "*", color=pv.BLUE, ms=17, mec="white", mew=0.8, zorder=5)
            a.annotate(f"1 ns: {e1:+.1f}%", (i1, e1), xytext=(-12, 10), textcoords="offset points",
                       ha="right", va="bottom", fontsize=pv.FS(8), color=pv.BLUE, bbox=pv.BOX)
            a.set_xlim(-0.5, len(LGEN) - 0.3)
        a.set_title(LNAME[liq], loc="left")
        a.set_xticks(x); a.set_xticklabels([l for _, l in LGEN], rotation=45, ha="right")
        a.set_ylim(ylo, yhi)
    for a in ax[:, 0]:
        a.set_ylabel("density error vs experiment (%)")
    lg = ax[1, 3]   # 8th slot: legend only
    lg.plot([], [], "o", color=pv.BLUE, ms=11, label="MACE-RxN (30–130 ps)")
    if EXT:
        lg.plot([], [], "*", color=pv.BLUE, ms=17, label="MACE-RxN, 1 ns run (500–1000 ps)")
    lg.plot([], [], "o", color=pv.INK2, ms=8, label="dense start"); lg.plot([], [], "o", color=pv.INK2, mfc="white", mew=2, ms=8, label="gas-like start")
    lg.plot([], [], "v", color=pv.INK2, ms=8, label="off scale (value given)")
    lg.fill_between([], [], color=pv.GRID, label="±5 % of experiment")
    lg.axis("off")
    lg.legend(loc="center", frameon=False, fontsize=pv.FS(10), handlelength=1.8)
    pv.save(fig, os.path.join(OUT, "fig3_liquid_density.png"))


def figS_liquid_series():
    pv.style()
    liqs = LIQS
    fig, ax = plt.subplots(2, 4, figsize=(24.0, 9.6), layout="constrained")
    ax[1, 3].axis("off")
    for a, liq in zip(ax.ravel(), liqs):
        s = liquid_series(liq, "gen53r10-dense")
        if s is None:
            a.set_title(f"{LNAME[liq]}: no run", loc="left"); continue
        t, rho = s
        a.plot(t, rho, color=pv.RAW, lw=0.8)
        a.plot(t, pv.smooth(rho, 51), color=pv.BLUE, lw=2.2, label="running mean (5 ps)")
        a.axvspan(30, t.max(), color=pv.BLUE, alpha=0.07, lw=0)
        m = rho[t >= 30].mean()
        a.axhline(EXP[liq], color=pv.ORANGE, lw=2.0, ls="--", label=f"experiment {EXP[liq]:.3f}")
        a.axhline(m, color=pv.BLUE, lw=1.2, ls=":", label=f"MD mean {m:.3f} ({100 * (m - EXP[liq]) / EXP[liq]:+.1f}%)")
        w = t >= 30
        k, b0 = np.polyfit(t[w], rho[w], 1)
        tail = rho[t >= t.max() - 20].mean()
        a.text(0.03, 0.96, f"drift in window: {100 * k:+.3f} g/cm³ per 100 ps\nlast 20 ps: {tail:.3f} "
               f"({100 * (tail - EXP[liq]) / EXP[liq]:+.1f}%)", transform=a.transAxes, va="top",
               fontsize=pv.FS(7.5), bbox=pv.BOX, zorder=6)
        print(f"LIQ {liq}: mean {m:.4f}, drift {100 * k:+.4f} per 100 ps, last20 {tail:.4f}")
        a.set_title(LNAME[liq], loc="left"); a.set_xlabel("time at 298 K, 1 atm (ps)"); a.set_ylabel("density (g/cm³)")
        if liq == "C6F6":   # evaporates: keep the experiment line clear of the text box, legend off the curve
            a.set_ylim(-0.05, 2.1)
            pv.legend_in(a, loc="center right")
        else:
            pv.legend_in(a, loc="lower right")
    pv.save(fig, os.path.join(OUT, "figS_liquid_series.png"))


if __name__ == "__main__":
    for f in (fig1, figS_generations, figS_reaction_errors, figS_reaction_energy_parity, figS_maceoff_parity,
              fig3_liquids, figS_liquid_series):
        try:
            f()
        except Exception as exc:  # one failed figure must not stop the others
            import traceback
            print(f"FAILED {f.__name__}: {exc}"); traceback.print_exc()
