#!/usr/bin/env python3
"""
plots_v2.py - publication figures for the v2 pipeline (cure, Tg, tension, shape-memory cycle, system overview).

The analysis scripts call these functions inside try/except, so a plotting problem never stops a job.
Standalone use (in a system folder):
  python plots_v2.py cure     [--csv cure_progress_v2.csv] --label "DVB-PC 60:40"
  python plots_v2.py overview --label "DVB-PC 60:40"      (needs the outputs of the Tg / tension / SMC analyses)

Conventions
  * Densities and specific volumes are shown with REAL masses. The Tg, tension and SMC runs use H = 2.014 u (HMASS,
    for a 1 fs step), so LAMMPS' density column is too high by M_run/M_real; mass_factor() undoes that from the data
    file. Ratios (Tg, CTE, strains, fixity) do not depend on it.
  * Tg is shown in K and C, with the rate conversion used in the paper (relaxation-time matching, 3 K per decade,
    range 2-5 K per decade) to a DSC basis (10 K/min, tau 100 s) and a DMA basis (1 Hz), and their average.
  * Colours: one fixed categorical order (validated, colour-blind safe); text stays in neutral ink.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#a9a8a3", "#e6e5e1"
RAW = "#c9c8c3"

# Reference Tg values drawn on the Tg comparison panel (matched case-insensitively against the label).
TG_REFS = {}  # optional reference Tg values
RATE_S = (2.0, 3.0, 5.0)          # K per decade: low, central, high

# Model name in figures: the production model gen 5.3 r10 is MACE-RxN. Labels stored in the data
# files still say "gen 5.3"; model_label() renames them at plotting time, so old and new data plot the same way.
MODEL_NAME = "MACE-RxN"
_MODEL_RE = re.compile(r"\b[Gg]en ?5\.3( r10)?\b")


# System name in figures: the "DVB-PC" networks are published as DVB-PC (divinylbenzene +
# penta-arm carbamate). Stored labels keep the old name; it is renamed here at plotting time.
SYSTEM_NAMES = {"DVB-PC": "DVB-PC"}


def model_label(text):
    if not isinstance(text, str):
        return text
    for old, new in SYSTEM_NAMES.items():
        text = text.replace(old, new)
    return _MODEL_RE.sub(MODEL_NAME, text)


# Publication style: labels, legends and annotations legible and bold, ready for the manuscript
# with only small edits. Every hard-coded annotation size below goes through FS() so one factor scales them all.
FONT_SCALE = 1.4


def FS(x):
    return round(float(x) * FONT_SCALE, 1)


def style():
    plt.rcParams.update({
        "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 13, "legend.fontsize": 11,
        "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "legend.title_fontsize": 11,
        "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold", "figure.titleweight": "bold",
        "mathtext.default": "bf",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.3,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 1.3, "ytick.major.width": 1.3, "xtick.major.size": 5, "ytick.major.size": 5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2.4, "lines.markersize": 7, "lines.solid_capstyle": "round",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def _panel_groups(fig):
    """Main panels of a figure; a twinx/twiny axis (same box as its parent) is grouped with its parent."""
    groups, cbars = [], []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        if ax.get_label() == "<colorbar>":      # a colorbar belongs to its panel, it is not a panel itself
            cbars.append(ax); continue
        pos = tuple(np.round(ax.get_position().bounds, 3))
        for g in groups:
            if g[0] == pos:
                g[1].append(ax); break
        else:
            groups.append((pos, [ax]))
    groups = [g for g in groups if g[1][0].axison or g[1][0].name == "3d"]   # Axes3D reports axison False
    for cb in cbars:                             # attach to the panel just left of it with the most vertical overlap
        x0, y0, w0, h0 = cb.get_position().bounds
        best, score = None, -1.0
        for g in groups:
            x, y, w, h = g[0]
            ov = min(y + h, y0 + h0) - max(y, y0)
            if x < x0 and ov > score:
                best, score = g, ov
        if best is not None:
            best[1].append(cb)
    return [g[1] for g in groups]


def save(fig, path, panels=True, letters=True):
    """Grouped figure as PNG (600 dpi) + vector PDF. For a multi-panel figure also label the panels (a), (b), ...
    and write each panel on its own (panels/<name>_a.png/.pdf: full tick labels and axis titles, no letter),
    because journals ask for the individual raw plots too."""
    stem = os.path.splitext(path)[0]
    groups = _panel_groups(fig)
    tags, titles = [], []
    if letters and len(groups) > 1:
        for i, g in enumerate(groups):
            ax, lab = g[0], f"({chr(97 + i)})"
            t = ax.get_title(loc="left")
            if t:                                   # letter goes in front of the panel title
                titles.append((ax, t)); ax.set_title(f"{lab}  {t}", loc="left")
            else:
                tags.append(ax.annotate(lab, xy=(0, 1), xycoords="axes fraction", xytext=(0, 8),
                                        textcoords="offset points", ha="left", va="bottom",
                                        fontsize=FS(10), fontweight="bold", color=INK, annotation_clip=False))
    fig.savefig(stem + ".png")
    fig.savefig(stem + ".pdf")
    print(f"figure -> {stem}.png / .pdf")
    if panels and len(groups) > 1:
        try:
            from matplotlib.transforms import Bbox
            pdir = os.path.join(os.path.dirname(stem) or ".", "panels")
            os.makedirs(pdir, exist_ok=True)
            for t in tags:
                t.set_visible(False)
            for ax, t in titles:
                ax.set_title(t, loc="left")
            mains = [g[0] for g in groups]
            for ax in mains:       # undo label_outer / sharex hiding so every panel stands alone
                ax.tick_params(labelbottom=True, labelleft=True)
                for other in mains:
                    if not ax.get_xlabel() and other.get_xlabel() and ax.get_shared_x_axes().joined(ax, other):
                        ax.set_xlabel(other.get_xlabel())
                    if not ax.get_ylabel() and other.get_ylabel() and ax.get_shared_y_axes().joined(ax, other):
                        ax.set_ylabel(other.get_ylabel())
            fig.canvas.draw()
            r = fig.canvas.get_renderer()
            for i, g in enumerate(groups):
                bb = Bbox.union([a.get_tightbbox(r) for a in g]).transformed(fig.dpi_scale_trans.inverted())
                bb = bb.padded(0.08)
                base = os.path.join(pdir, f"{os.path.basename(stem)}_{chr(97 + i)}")
                fig.savefig(base + ".png", bbox_inches=bb)
                fig.savefig(base + ".pdf", bbox_inches=bb)
            print(f"panels -> {pdir}/{os.path.basename(stem)}_a..{chr(96 + len(groups))}.png / .pdf")
        except Exception as exc:  # a panel-export problem must never stop a job
            print(f"WARNING: panel export skipped: {exc}")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ helpers
def mass_factor(data_file, hmass=2.014):
    """M_real / M_run for a LAMMPS data file (type 1 = H). Returns None if the file cannot be read."""
    if not data_file or not os.path.exists(data_file):
        return None
    masses, counts, sec = {}, {}, None
    with open(data_file) as fh:
        for line in fh:
            s = line.split("#")[0].strip()
            if not s:
                continue
            w = s.split()
            if w[0] in ("Masses", "Atoms", "Velocities", "Bonds", "Pair", "PairIJ"):
                sec = w[0]; continue
            if sec == "Masses" and len(w) >= 2:
                masses[int(w[0])] = float(w[1])
            elif sec == "Atoms" and len(w) >= 5:
                t = int(w[1]); counts[t] = counts.get(t, 0) + 1
    if not counts or 1 not in masses:
        return None
    real = {1: 1.008, **{t: m for t, m in masses.items() if t != 1}}
    run = {**real, 1: hmass}
    m_real = sum(n * real.get(t, 0.0) for t, n in counts.items())
    m_run = sum(n * run.get(t, 0.0) for t, n in counts.items())
    return m_real / m_run if m_run else None


def tg_rate_conversion(tg_k, q_md, q_dsc=10.0 / 60.0, tau_dsc=100.0, f_dma=1.0):
    """MD Tg (K) at cooling rate q_md (K/s) -> DSC / DMA bases and their average, for S = 2, 3, 5 K/decade."""
    tau_md = tau_dsc * q_dsc / q_md
    d_dsc = math.log10(tau_dsc / tau_md)
    d_dma = math.log10(1.0 / (2 * math.pi * f_dma) / tau_md)
    out = {"q_MD_K_per_s": q_md, "decades_DSC": round(d_dsc, 2), "decades_DMA": round(d_dma, 2),
           "S_K_per_decade": list(RATE_S)}
    for name, d in (("DSC", d_dsc), ("DMA", d_dma)):
        out[f"{name}_K"] = [round(tg_k - S * d, 1) for S in RATE_S]
    out["average_K"] = [round(0.5 * (a + b), 1) for a, b in zip(out["DSC_K"], out["DMA_K"])]
    return out


def tg_ref_for(label):
    for key, ref in TG_REFS.items():
        if key in (label or "").lower():
            return ref
    return None


def smooth(y, w):
    w = max(3, int(w) | 1)
    yp = np.pad(y, (w // 2, w // 2), mode="edge")
    return np.convolve(yp, np.ones(w) / w, mode="valid")


def sci(x, digits=2):
    """1.23e-04 -> '1.23 x 10^-4' in mathtext."""
    if x == 0 or not np.isfinite(x):
        return f"{x}"
    e = int(math.floor(math.log10(abs(x))))
    return rf"{x / 10 ** e:.{digits}f}$\times10^{{{e}}}$"


BOX = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)   # backing for text drawn over data


def legend_in(ax, loc="best", ncol=1, **kw):
    """Legend inside the axes (legends belong in the plot, not under the x label), on a white
    backing so it stays readable over grid lines or sparse raw points."""
    return ax.legend(loc=loc, ncol=ncol, frameon=True, framealpha=0.92, facecolor="white", edgecolor="none",
                     handlelength=1.8, columnspacing=1.2, borderpad=0.4, **kw)


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=FS(8), color=INK2, va="bottom", ha="left")


# ------------------------------------------------------------------------------------------------ cure
def read_cure_csv(path):
    """Rows in order, duplicates of the same structure (from restarts) collapsed to their last values."""
    import csv
    rows, order = {}, []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            k = r["data"]
            if k not in rows:
                order.append(k)
            rows[k] = r
    out = [rows[k] for k in order]
    for r in out:
        for c in ("gel_percolating", "gel_largest", "density"):
            r[c] = float(r[c])
        for c in ("wrapdim", "clusters", "radicals", "vinyls", "overcoord"):
            r[c] = int(float(r[c]))
    return out


def draw_cure_gel(ax, rows, target=0.85, compact=False):
    x = np.arange(len(rows))
    perc = np.array([r["gel_percolating"] for r in rows]); big = np.array([r["gel_largest"] for r in rows])
    dim3 = np.array([r["wrapdim"] >= 3 for r in rows])
    ax.axhline(target, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(x[0], target + 0.02, f"target {target:.2f}", fontsize=FS(7.5), color=INK2, va="bottom")
    ax.plot(x, big, color=ORANGE, lw=1.5, ls="--", marker="o", ms=4, mfc="white", label="largest cluster")
    ax.plot(x, perc, color=BLUE, lw=2, marker="o", ms=6, mfc="white", label="percolating network")
    ax.plot(x[dim3], perc[dim3], "o", color=BLUE, ms=6, ls="none", label="spans box in 3D")
    ax.set_ylim(-0.03, 1.08); ax.set_xticks(x)
    ax.set_xlabel("cure cycle"); ax.set_ylabel("mass fraction in network")
    ax.legend(loc="lower right", fontsize=FS(7.5) if compact else FS(8))


def draw_cure_reactive(ax, rows):
    x = np.arange(len(rows))
    for key, col, lab in (("radicals", BLUE, "radicals"), ("vinyls", ORANGE, "C=C (vinyl) groups")):
        y = np.array([r[key] for r in rows], float)
        y0 = y[0] if y[0] else 1.0
        ax.plot(x, 100 * y / y0, color=col, marker="o", ms=5, mfc="white", label=f"{lab} (start {int(y[0])})")
    ax.set_xticks(x); ax.set_ylim(bottom=0)
    ax.set_xlabel("cure cycle"); ax.set_ylabel("remaining (% of start)")
    ax.legend(loc="lower left")


def cure_figure(csv_path, label, out_png, target=0.85):
    style()
    label = model_label(label)
    rows = read_cure_csv(csv_path)
    perc = [r["gel_percolating"] for r in rows]
    done = next((i for i, r in enumerate(rows) if r["gel_percolating"] >= target and r["wrapdim"] >= 3), None)
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2), layout="constrained")
    draw_cure_gel(ax[0], rows, target)
    draw_cure_reactive(ax[1], rows)
    ax[0].set_title("Network growth", loc="left"); ax[1].set_title("Reactive groups consumed", loc="left")
    status = (f"target reached after {done} cycle{'s' if done != 1 else ''}" if done is not None
              else f"target not reached yet (gel {perc[-1]:.2f})")
    fig.suptitle(f"{label}\nRestraint-steered radical cure: {status}", x=0.01, ha="left", fontsize=FS(10))
    save(fig, out_png)


# ------------------------------------------------------------------------------------------------ Tg
def draw_tg(ax, T, v, Tb, vb, eb, fit, factor_note, compact=False):
    """Dilatometry panel. fit: dict(Tg, v0, a_g, a_r, ci, hp (or None), resolvable, cte_g, cte_r)."""
    ax.plot(T, v, ".", ms=1.2, color=RAW, alpha=0.5, zorder=1)
    ax.plot([], [], "s", ms=5, color=RAW, label="instantaneous values (all seeds)")
    ax.errorbar(Tb, vb, eb, fmt="o", ms=6.5, color=INK, mfc="white", mew=1.8, elinewidth=1.4, capsize=0, zorder=4,
                label="plateau mean $\\pm$ s.e.")
    Tg, v0, a_g, a_r = fit["Tg"], fit["v0"], fit["a_g"], fit["a_r"]
    lo, hi = Tb.min(), Tb.max()
    if fit["resolvable"]:
        span = 0.15 * (hi - lo)
        Tgl = np.linspace(lo, Tg, 50); Tgx = np.linspace(Tg, min(hi, Tg + span), 20)
        Trr = np.linspace(Tg, hi, 50); Trx = np.linspace(max(lo, Tg - span), Tg, 20)
        ax.plot(Tgl, v0 + a_g * (Tgl - Tg), color=BLUE, zorder=3)
        ax.plot(Tgx, v0 + a_g * (Tgx - Tg), color=BLUE, lw=1.2, ls="--", zorder=3)
        ax.plot(Trr, v0 + a_r * (Trr - Tg), color=ORANGE, zorder=3)
        ax.plot(Trx, v0 + a_r * (Trx - Tg), color=ORANGE, lw=1.2, ls="--", zorder=3)
        c0, c1 = fit["ci"]
        if np.isfinite(c0) and np.isfinite(c1):
            ax.axvspan(c0, c1, color=GRID, alpha=0.8, zorder=0, lw=0)
        ax.axvline(Tg, color=INK2, lw=1, ls=(0, (2, 2)), zorder=2)
        right = Tg < lo + 0.6 * (hi - lo)          # put the Tg label on the side with more room
        ax.text(Tg + (0.015 if right else -0.015) * (hi - lo), 0.97,
                f"$T_g$ = {Tg:.0f} K ({Tg - 273.15:.0f} °C)\n95% CI {c0:.0f}–{c1:.0f} K"
                + ("\n(broad transition)" if fit.get("broad") else ""),
                transform=ax.get_xaxis_transform(), fontsize=FS(7.5) if compact else FS(8.5), color=INK,
                ha="left" if right else "right", va="top", bbox=BOX, zorder=6)
        ax.text(0.97, 0.30, f"glass: $\\alpha_V$ = {sci(fit['cte_g'] * 1e-4)} K$^{{-1}}$", transform=ax.transAxes,
                fontsize=FS(7.5), color=BLUE, ha="right", va="bottom", bbox=BOX, zorder=6)
        ax.text(0.97, 0.22, f"rubber: $\\alpha_V$ = {sci(fit['cte_r'] * 1e-4)} K$^{{-1}}$", transform=ax.transAxes,
                fontsize=FS(7.5), color=ORANGE, ha="right", va="bottom", bbox=BOX, zorder=6)
    else:
        ax.text(0.03, 0.95, "No statistically clear kink:\n$T_g$ not resolvable from this run",
                transform=ax.transAxes, fontsize=FS(8.5), color=INK, va="top", bbox=BOX, zorder=6)
    ax.set_xlabel("temperature (K)")
    ax.set_ylabel("specific volume (cm$^3$/g)" + ("" if factor_note is None else f"\n{factor_note}"))
    sec = ax.secondary_xaxis("top", functions=(lambda k: k - 273.15, lambda c: c + 273.15))
    sec.set_xlabel("temperature (°C)", fontsize=FS(8.5), color=INK); sec.tick_params(labelsize=FS(8), colors=INK)
    legend_in(ax, loc="lower right", markerscale=1.0)


def draw_tg_compare(ax, tg_k, ci, rate, ref):
    """Dot plot: MD Tg as simulated, DSC / DMA basis, average (bars = 2-5 K/decade), reference value."""
    i3 = RATE_S.index(3.0)
    rows = [("MD, as simulated", tg_k - 273.15, (ci[0] - 273.15, ci[1] - 273.15), INK, "o")]
    for key, lab in (("DSC_K", f"DSC basis\n10 K/min, {rate['decades_DSC']:.1f} decades"),
                     ("DMA_K", f"DMA basis\n1 Hz, {rate['decades_DMA']:.1f} decades"),
                     ("average_K", "average of\nDSC and DMA")):
        vals = [t - 273.15 for t in rate[key]]
        rows.append((lab, vals[i3], (min(vals), max(vals)), BLUE, "o"))
    if ref is not None:
        rows.append((ref[1], ref[0], None, ORANGE, "D"))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, val, rng, col, mk) in zip(y, rows):
        if rng is not None:
            ax.plot(rng, [yi, yi], color=col, lw=3, alpha=0.3, solid_capstyle="round")
        ax.plot(val, yi, mk, color=col, ms=7, mfc=col if mk == "D" else "white", mew=1.6, zorder=3)
        xr = rng[1] if rng is not None else val
        ax.annotate(f"{val:.0f} °C", xy=(xr, yi), xytext=(9, 0), textcoords="offset points", fontsize=FS(8),
                    color=INK, ha="left", va="center")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=FS(7.5))
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("$T_g$ (°C)\ndot 3 K/decade, bar 2–5 K/decade (MD: 95% CI)", fontsize=FS(7.5))
    allx = [r[1] for r in rows] + [v for r in rows if r[2] for v in r[2]]
    ax.set_xlim(min(allx) - 8, max(allx) + 0.3 * (max(allx) - min(allx)) + 10)
    ax.set_title("Rate-converted $T_g$", loc="left", fontsize=FS(9))


def tg_figure(out_png, T, v, Tb, vb, eb, fit, label, rate=None, q_note="", factor_note=None, nseeds=None):
    style()
    label = model_label(label)
    ref = tg_ref_for(label)
    if rate is not None and fit["resolvable"]:
        fig, (a0, a1) = plt.subplots(1, 2, figsize=(13.0, 5.6), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.6, 1]})
        draw_tg(a0, T, v, Tb, vb, eb, fit, factor_note)
        draw_tg_compare(a1, fit["Tg"], fit["ci"], rate, ref)
    else:
        fig, a0 = plt.subplots(figsize=(8.0, 5.6), layout="constrained")
        draw_tg(a0, T, v, Tb, vb, eb, fit, factor_note)
    seeds = f", {nseeds} seeds" if nseeds else ""
    a0.set_title(f"Dilatometry (NPT, 1 atm{seeds})" + (f"\n{q_note.lstrip(', ')}" if q_note else ""),
                 loc="left", fontsize=FS(9))
    fig.suptitle(label, x=0.01, ha="left", fontsize=FS(10.5), fontweight="bold")
    save(fig, out_png)


# ------------------------------------------------------------------------------------------------ tension
def draw_stress_strain(ax, ex, s, ss, fits, eps_fit, yb=None, compact=False):
    """fits: [{eps, E, ci, b}] modulus fits (0-3 %, 0-5 %); yb: two-segment yield fit dict or None."""
    ax.plot(ex * 100, s, ".", ms=1, color=RAW, alpha=0.6)
    ax.plot([], [], "o", ms=6, color=RAW, label="instantaneous")
    ax.plot(ex * 100, ss, color=INK, lw=1.6, label="running mean")
    ax.axvspan(0, eps_fit * 100, color=BLUE, alpha=0.08, lw=0)
    for f, col in zip(fits, (BLUE, AQUA, YELLOW)):
        xx = np.linspace(0, min(ex.max(), 2.0 * f["eps"]), 10)
        ax.plot(xx * 100, f["E"] * xx + f["b"], color=col, lw=2.0, ls="--",
                label=f"modulus fit 0–{f['eps'] * 100:.0f}%")
    if yb is not None and yb.get("k1") is not None:
        xe = np.linspace(0, yb["strain"] + 0.04, 20); xf = np.linspace(max(0, yb["strain"] - 0.04), ex.max(), 20)
        ax.plot(xe * 100, yb["a"] + yb["k1"] * xe, color=ORANGE, lw=1.3, ls=":")
        ax.plot(xf * 100, yb["a"] + yb["k1"] * xf + yb["k2"] * (xf - yb["strain"]), color=ORANGE, lw=1.3, ls=":",
                label="elastic / flow lines")
    if yb is not None:
        ax.plot(yb["strain"] * 100, yb["stress"], "o", ms=9, color=ORANGE, mfc="white", mew=2.2, zorder=5,
                label="yield (tangent)" if yb.get("k1") is not None else "yield = peak stress")
        c0, c1 = yb["stress_ci"]
        ci_txt = f" (CI {c0:.0f}–{c1:.0f})" if np.isfinite(c0) and np.isfinite(c1) else ""
        ax.annotate(f"yield {yb['stress']:.0f} MPa{ci_txt}\nat {yb['strain'] * 100:.1f}% strain",
                    xy=(yb["strain"] * 100, yb["stress"]), xytext=(0.97, 0.05), textcoords="axes fraction",
                    ha="right", va="bottom", fontsize=FS(7.5), color=INK, bbox=BOX, zorder=6,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=1.0, shrinkB=6))
    if yb is None or yb.get("k1") is not None:          # separate peak marker unless the yield IS the peak
        ip = int(np.argmax(ss))
        ax.plot(ex[ip] * 100, ss[ip], "^", ms=9, color=INK, mfc="white", mew=2.0, zorder=5, label="peak stress")
    ax.set_xlabel("engineering strain (%)"); ax.set_ylabel("axial stress (MPa)")
    ax.set_xlim(left=0)
    lo_, hi_ = np.percentile(s, [0.5, 99.5])            # keep rare raw spikes from squashing the curve
    ax.set_ylim(min(lo_, ss.min()) - 10, max(hi_, ss.max()) + 0.30 * (max(hi_, ss.max()) - min(lo_, ss.min())))
    if not compact:
        legend_in(ax, loc="upper right", ncol=2)


def tensile_figure(out_png, ex, s, ss, E, E_ci, fits, eps_fit, yb, dV, nu, label, T_mean, hydro=None):
    style()
    label = model_label(label)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.6), layout="constrained", gridspec_kw={"width_ratios": [1.4, 1]})
    draw_stress_strain(ax[0], ex, s, ss, fits, eps_fit, yb)
    parts = "\n".join(f"0–{f['eps'] * 100:.0f}%: {f['E'] / 1000:.2f} GPa" for f in fits)
    ax[0].text(0.03, 0.96, f"E = {E / 1000:.2f} GPa (mean)\n{parts}",
               transform=ax[0].transAxes, fontsize=FS(8), color=INK, va="top", bbox=BOX, zorder=6)
    ax[0].set_title(f"Stress–strain at {T_mean:.0f} K", loc="left", fontsize=FS(9))
    ax[1].axhline(0, color=INK2, lw=1.2, ls=(0, (2, 2)))
    ax[1].annotate("no volume change ($\\nu$ = 0.5)", xy=(ex.max() * 100, 0), xytext=(0, 5),
                   textcoords="offset points", fontsize=FS(7), color=INK2, ha="right", va="bottom", bbox=BOX)
    if nu is not None and np.isfinite(nu):
        e = np.linspace(0, ex.max(), 50)
        ax[1].plot(e * 100, ((1 + e) ** (1 - 2 * nu) - 1) * 100, color=BLUE, lw=2.0, ls="--",
                   label=f"elastic, $\\nu$ = {nu:.2f} (fit 0–5%)")
    ax[1].plot(ex * 100, dV * 100, color=INK, lw=2.0, label="simulation")
    ax[1].set_xlabel("engineering strain (%)"); ax[1].set_ylabel("volume change $\\Delta V/V_0$ (%)")
    ax[1].set_xlim(left=0)
    legend_in(ax[1], loc="upper left")
    ax[1].set_title("Volume during stretching", loc="left", fontsize=FS(9))
    fig.suptitle(label, x=0.01, ha="left", fontsize=FS(10.5), fontweight="bold")
    # caption facts (stress definition, residual pressure) stay in the JSON, not on the figure
    save(fig, out_png)


def draw_tension_xyz(ax, curves, compact=False):
    """curves: {dir: (strain, stress_smoothed, E_MPa)}"""
    for (d, (e, s, E)), col in zip(sorted(curves.items()), SERIES):
        ax.plot(e * 100, s, color=col, lw=1.8, label=f"{d}: E = {E / 1000:.2f} GPa")
        if not compact:
            ax.annotate(d, xy=(e[-1] * 100, s[-1]), xytext=(4, 0), textcoords="offset points", color=INK,
                    fontsize=FS(8), va="center")
    Es = [v[2] for v in curves.values()]
    if len(Es) > 1:
        ax.text(0.03, 0.95, f"E = {np.mean(Es) / 1000:.2f} $\\pm$ {np.std(Es, ddof=1) / 1000:.2f} GPa (mean $\\pm$ sd)",
                transform=ax.transAxes, fontsize=FS(8), va="top")
    ax.set_xlabel("engineering strain (%)"); ax.set_ylabel("axial stress (MPa)"); ax.set_xlim(left=0)
    ax.legend(loc="lower right", fontsize=FS(7))


# ------------------------------------------------------------------------------------------------ SMC
STAGE_NAMES = {1: "1  stretch\nat $T_{prog}$", 2: "2  cool\nunder load", 3: "3  unload\nat $T_{fix}$",
               4: "4  reheat,\nrecover"}
STAGE_SHORT = {1: "1 stretch at $T_{prog}$", 2: "2 cool under load", 3: "3 unload at $T_{fix}$",
               4: "4 reheat, free recovery"}


def smc_figure(out_png, t_ps, stage, T, eps, sxx, rho, res, label, factor_note=None):
    style()
    label = model_label(label)
    have = sorted(int(x) for x in np.unique(stage))
    fig, ax = plt.subplots(4, 1, figsize=(7.0, 7.6), sharex=True, layout="constrained",
                           gridspec_kw={"height_ratios": [1.4, 1, 1, 1]})
    w = max(5, len(t_ps) // 150)
    dens_lab = "density (g/cm$^3$)" + ("" if factor_note is None else f"\n{factor_note}")
    series = [(eps * 100, "strain (%)", None), (T, "temperature (K)", None),
              (sxx, "axial stress (MPa)", smooth(sxx, w)), (rho, dens_lab, smooth(rho, w))]
    bounds = {s_: (t_ps[stage == s_][0], t_ps[stage == s_][-1]) for s_ in have}
    for k, (y, lab, ys) in enumerate(series):
        a = ax[k]
        for s_ in have:
            if s_ % 2 == 0:
                a.axvspan(*bounds[s_], color=GRID, alpha=0.6, lw=0, zorder=0)
        if ys is None:
            a.plot(t_ps, y, color=INK, lw=1.3)
        else:
            a.plot(t_ps, y, color=RAW, lw=0.6)
            a.plot(t_ps, ys, color=INK, lw=1.5)
        a.set_ylabel(lab)
    for s_ in have:
        x0, x1 = bounds[s_]
        ax[0].text(0.5 * (x0 + x1), 1.02, str(s_), transform=ax[0].get_xaxis_transform(), ha="center",
                   va="bottom", fontsize=FS(9), fontweight="bold", color=INK2)
    marks = [("eps_m", "programmed $\\varepsilon_m$", BLUE), ("eps_u", "fixed $\\varepsilon_u$", ORANGE),
             ("eps_p_end", "residual $\\varepsilon_p$", AQUA)]
    for key, lab, col in marks:
        if res.get(key) is not None:
            ax[0].axhline(100 * res[key], color=col, lw=1.2, ls="--", zorder=1,
                          label=f"{lab} = {100 * res[key]:.1f}%")
    if any(res.get(k) is not None for k, _, _ in marks):
        ax[0].legend(loc="center right", fontsize=FS(7), framealpha=0.9, frameon=True, edgecolor="none")
    for key, lab, x, ha in (("T_prog_K", "T_{prog}", t_ps[0], "left"), ("T_fix_K", "T_{fix}", t_ps[-1], "right")):
        if res.get(key):
            ax[1].axhline(res[key], color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
            ax[1].annotate(f"${lab}$ = {res[key]:.0f} K", xy=(x, res[key]), xytext=(2 if ha == "left" else -2, 3),
                           textcoords="offset points", fontsize=FS(7.5), color=INK2, ha=ha, va="bottom",
                           bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax[2].axhline(0, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax[-1].set_xlabel("time (ps)")
    head = []
    rf = res.get("Rf_thermal_corrected_pct", res.get("Rf_pct"))
    if rf is not None:
        head.append(f"shape fixity $R_f$ = {rf:.0f}%")
    if res.get("Rr_pct") is not None:
        head.append(f"recovery $R_r$ = {res['Rr_pct']:.0f}%")
    if res.get("recovery_converged") is False:
        head.append("recovery still running at the end of the hold")
    missing = [x for x in (1, 2, 3, 4) if x not in have]
    if missing:
        head.append(f"incomplete run: stage{'s' if len(missing) > 1 else ''} {', '.join(map(str, missing))} missing")
    key_line = "Stages: " + " · ".join(STAGE_SHORT[x] for x in (1, 2, 3, 4)) + " (shaded: 2 and 4)"
    fig.suptitle(label + "\n" + "Shape-memory cycle: " + ("; ".join(head) if head else "metrics unavailable")
                 + "\n" + key_line, x=0.01, ha="left", fontsize=FS(9.5))
    save(fig, out_png)


def draw_smc_loop(ax, stage, T, eps, res, compact=False):
    for s, col in zip((1, 2, 3, 4), SERIES):
        m = stage == s
        if m.sum() < 2:
            continue
        w = max(5, m.sum() // 25)
        ts, es = smooth(T[m], w), smooth(eps[m], w) * 100
        ax.plot(ts, es, color=col, lw=2, label=STAGE_SHORT[s])
        ax.plot(ts[-1], es[-1], "o", color=col, ms=5, mfc="white", mew=1.4, zorder=4)
    ax.set_xlabel("temperature (K)"); ax.set_ylabel("strain (%)")
    ax.legend(loc="lower left", fontsize=FS(7), title="open circle = end of stage", title_fontsize=FS(7))


def smc_loop_figure(out_png, stage, T, eps, sxx, res, label):
    style()
    label = model_label(label)
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.5), layout="constrained")
    draw_smc_loop(ax[0], stage, T, eps, res)
    ax[0].set_title("Strain–temperature path", loc="left", fontsize=FS(9))
    for s_, col in zip((1, 2, 3, 4), SERIES):
        m = stage == s_
        if m.sum() < 2:
            continue
        w = max(5, m.sum() // 25)
        ax[1].plot(smooth(eps[m], w) * 100, smooth(sxx[m], w), color=col, lw=2, label=STAGE_SHORT[s_])
    ax[1].axhline(0, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax[1].set_xlabel("strain (%)"); ax[1].set_ylabel("axial stress (MPa)")
    ax[1].set_title("Stress–strain path", loc="left", fontsize=FS(9))
    ax[1].legend(loc="upper left", fontsize=FS(7))
    rf = res.get("Rf_thermal_corrected_pct", res.get("Rf_pct")); rr = res.get("Rr_pct")
    txt = "; ".join(x for x in [f"$R_f$ = {rf:.0f}%" if rf is not None else "",
                                f"$R_r$ = {rr:.0f}%" if rr is not None else ""] if x)
    fig.suptitle(label + "\nShape-memory cycle" + (f": {txt}" if txt else ""), x=0.01, ha="left", fontsize=FS(10))
    save(fig, out_png)


# ------------------------------------------------------------------------------------------------ overview
def overview_figure(label, out_png="overview_v2.png", folder="."):
    """One page per system: cure, Tg, tension (x/y/z), SMC path. Panels whose data are missing say so."""
    style()
    label = model_label(label)
    j = lambda p: json.load(open(os.path.join(folder, p))) if os.path.exists(os.path.join(folder, p)) else None
    fig, ax = plt.subplots(2, 2, figsize=(9.0, 7.0), layout="constrained")
    titles = ["a  Cure", "b  Glass transition", "c  Tension (300 K)", "d  Shape-memory cycle"]
    for a, t in zip(ax.flat, titles):
        a.set_title(t, loc="left", fontweight="bold")

    def empty(a, msg):
        a.text(0.5, 0.5, msg, ha="center", va="center", color=INK2, transform=a.transAxes)
        a.set_xticks([]); a.set_yticks([]); a.grid(False)

    cp = os.path.join(folder, "cure_progress_v2.csv")
    if os.path.exists(cp):
        draw_cure_gel(ax[0, 0], read_cure_csv(cp), compact=True)
    else:
        empty(ax[0, 0], "no cure_progress_v2.csv")

    tg = j("tg_v2.json"); bpath = os.path.join(folder, "tg_v2_binned.csv")
    if tg and os.path.exists(bpath):
        b = np.loadtxt(bpath, delimiter=",", skiprows=1, ndmin=2)
        vcol = 3 if b.shape[1] > 3 else 1
        Tb, vb, eb = b[:, 0], b[:, vcol], b[:, 2] * (b[:, 3] / b[:, 1] if b.shape[1] > 3 else 1)
        a = ax[0, 1]
        a.errorbar(Tb, vb, eb, fmt="o", ms=3.5, color=INK, mfc="white", mew=1.1, elinewidth=1)
        if tg.get("resolvable"):
            Tg = tg["Tg_bilinear_K"]; c0, c1 = tg["Tg_bilinear_CI95_K"]
            a.axvspan(c0, c1, color=GRID, lw=0, zorder=0); a.axvline(Tg, color=INK2, lw=1, ls=(0, (2, 2)))
            conv = tg.get("Tg_rate_converted")
            txt = f"$T_g$ = {Tg:.0f} K ({Tg - 273.15:.0f} °C), CI {c0:.0f}–{c1:.0f} K"
            if conv:
                i3 = RATE_S.index(3.0)
                txt += (f"\nrate-converted (3 K/dec): DSC {conv['DSC_K'][i3] - 273.15:.0f}, "
                        f"DMA {conv['DMA_K'][i3] - 273.15:.0f}, avg {conv['average_K'][i3] - 273.15:.0f} °C")
            ref = tg_ref_for(label)
            if ref:
                txt += f"\n{ref[1]}: {ref[0]:.0f} °C"
            a.text(0.03, 0.97, txt, transform=a.transAxes, fontsize=FS(7.2), va="top",
                   bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="none", alpha=0.9))
        else:
            a.text(0.03, 0.97, "$T_g$ not resolvable", transform=a.transAxes, fontsize=FS(8), va="top")
        a.set_xlabel("temperature (K)")
        a.set_ylabel("specific volume (cm$^3$/g)" if vcol == 3 else "specific volume (cm$^3$/g, H = 2.014 u)")
    else:
        empty(ax[0, 1], "Tg analysis not available yet")

    curves = {}
    for d in "xyz":
        m, c = j(f"mech_v2_{d}.json"), os.path.join(folder, f"mech_v2_{d}_curve.csv")
        if m and os.path.exists(c):
            cc = np.loadtxt(c, delimiter=",", skiprows=1, ndmin=2)
            curves[d] = (cc[:, 0], cc[:, 1], m["E_MPa"])
    if curves:
        draw_tension_xyz(ax[1, 0], curves, compact=True)
    else:
        empty(ax[1, 0], "tension not available yet")

    sm, sp = j("smc_v2_metrics.json"), os.path.join(folder, "smc_v2_metrics_series.csv")
    if sm and os.path.exists(sp):
        s = np.loadtxt(sp, delimiter=",", skiprows=1, ndmin=2)
        draw_smc_loop(ax[1, 1], s[:, 1].astype(int), s[:, 2], s[:, 3], sm, compact=True)
        rf = sm.get("Rf_thermal_corrected_pct", sm.get("Rf_pct")); rr = sm.get("Rr_pct")
        txt = ", ".join(x for x in [f"$R_f$ = {rf:.0f}%" if rf is not None else "",
                                    f"$R_r$ = {rr:.0f}%" if rr is not None else ""] if x)
        if txt:
            ax[1, 1].set_title(f"d  Shape-memory cycle ({txt})", loc="left", fontweight="bold")
    else:
        empty(ax[1, 1], "SMC not available yet")
    fig.suptitle(label, x=0.01, ha="left", fontsize=FS(11), fontweight="bold")
    save(fig, os.path.join(folder, out_png))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cure", "overview"])
    ap.add_argument("--csv", default="cure_progress_v2.csv")
    ap.add_argument("--label", default="")
    ap.add_argument("--target", type=float, default=0.85)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.what == "cure":
        cure_figure(a.csv, a.label, a.out or "cure_progress_v2.png", a.target)
    else:
        overview_figure(a.label, a.out or "overview_v2.png")


if __name__ == "__main__":
    main()
