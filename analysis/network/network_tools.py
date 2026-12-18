#!/usr/bin/env python3
"""
network_tools.py - shared helpers for MACE/LAMMPS reactive-network analysis.

Works on LAMMPS `atom_style atomic` data files and `dump custom` trajectories
(type map 1=H, 2=C, 3=N, 4=O). Pure numpy/scipy/networkx; no ASE/MDAnalysis.

What it gives you
-----------------
* read_data / iter_dump          : coordinates + orthogonal box
* build_bonds                    : periodic covalent graph (element-pair cutoffs, cKDTree)
* molecule_map                   : atom -> original molecule id + species label (from the
                                   uncured reference structure)
* percolation                    : which clusters are infinite (wrap through the PBC)
* unpaired_electrons             : radical count from a Kekule-style maximum matching of
                                   valence deficits (handles C=C, aromatic rings, C=O)
* count_vinyl                    : non-aromatic C=C double bonds left (for conversion)
* unwrap_cluster / gyration      : chain dimensions
* void_analysis                  : grid-based cavity detection (largest void, void fraction)
"""
from __future__ import annotations

import gzip
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

TYPE2EL = {1: "H", 2: "C", 3: "N", 4: "O", 5: "S"}   # type 5 = S (thiol-ene boxes)
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06}
VALENCE = {"H": 1, "C": 4, "N": 3, "O": 2, "S": 2}
VDW = {"H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}

# Element-pair bond cutoffs (A). Tighter than 1.25x covalent radii so that hot,
# compressed non-bonded contacts (450 K, 800 bar) are not counted as bonds.
CUTOFF = {
    ("C", "C"): 1.80, ("C", "H"): 1.30, ("C", "N"): 1.75, ("C", "O"): 1.70,
    ("H", "N"): 1.25, ("H", "O"): 1.25, ("N", "N"): 1.65, ("N", "O"): 1.65,
    ("O", "O"): 1.60, ("H", "H"): 0.0,
    ("C", "S"): 2.05, ("H", "S"): 1.55, ("S", "S"): 2.30, ("N", "S"): 2.00, ("O", "S"): 2.00,   # S: bonds 1.82/1.34/2.05
}
AVOGADRO = 6.02214076e23


@dataclass
class Frame:
    ids: np.ndarray            # (N,) atom ids, sorted
    el: np.ndarray             # (N,) element symbols
    x: np.ndarray              # (N,3) wrapped coordinates, shifted so box starts at 0
    box: np.ndarray            # (3,) box lengths
    step: int = 0
    meta: Dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def mass(self) -> np.ndarray:
        return np.array([MASS[e] for e in self.el])

    @property
    def density(self) -> float:
        return self.mass.sum() / AVOGADRO / (np.prod(self.box) * 1e-24)


def _finish(ids, types, xyz, lo, hi, step=0) -> Frame:
    ids = np.asarray(ids, int)
    order = np.argsort(ids)
    box = np.asarray(hi, float) - np.asarray(lo, float)
    x = (np.asarray(xyz, float)[order] - np.asarray(lo, float)) % box
    el = np.array([TYPE2EL[int(t)] for t in np.asarray(types)[order]])
    return Frame(ids[order], el, x, box, step)


def read_data(path: str) -> Frame:
    """Read a LAMMPS data file (atom_style atomic, optional image flags/Velocities)."""
    lo, hi = np.zeros(3), np.zeros(3)
    ids, types, xyz = [], [], []
    section = None
    tilt = False
    with open(path) as fh:
        for raw in fh:
            line = raw.split("#")[0].strip()
            if not line:
                continue
            p = line.split()
            if len(p) >= 4 and p[2:4] in (["xlo", "xhi"], ["ylo", "yhi"], ["zlo", "zhi"]):
                k = "xyz".index(p[2][0])
                lo[k], hi[k] = float(p[0]), float(p[1])
                continue
            if len(p) >= 6 and p[3:6] == ["xy", "xz", "yz"]:
                tilt = any(abs(float(v)) > 1e-8 for v in p[:3])
                continue
            if p[0][0].isalpha():
                section = p[0]
                continue
            if section == "Atoms" and len(p) >= 5:
                ids.append(int(p[0])); types.append(int(p[1]))
                xyz.append([float(p[2]), float(p[3]), float(p[4])])
    if tilt:
        raise ValueError(f"{path}: triclinic box not supported")
    return _finish(ids, types, xyz, lo, hi)


def iter_dump(path: str, every: int = 1, start: int = 0) -> Iterator[Frame]:
    """Yield frames from a LAMMPS custom dump (needs id, type, x y z or xu yu zu)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        k = -1
        while True:
            line = fh.readline()
            if not line:
                return
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            step = int(fh.readline())
            fh.readline(); n = int(fh.readline())
            fh.readline()
            b = [list(map(float, fh.readline().split()[:2])) for _ in range(3)]
            cols = fh.readline().split()[2:]
            k += 1
            if k < start or (k - start) % every:
                for _ in range(n):
                    fh.readline()
                continue
            rows = [fh.readline().split() for _ in range(n)]
            ci = {c: i for i, c in enumerate(cols)}
            xs = ("x", "y", "z") if "x" in ci else ("xu", "yu", "zu")
            arr = np.array([[r[ci[c]] for c in xs] for r in rows], float)
            lo = np.array([bb[0] for bb in b]); hi = np.array([bb[1] for bb in b])
            yield _finish([r[ci["id"]] for r in rows], [r[ci["type"]] for r in rows], arr, lo, hi, step)


def mic(d: np.ndarray, box: np.ndarray) -> np.ndarray:
    return d - box * np.round(d / box)


def build_bonds(fr: Frame) -> nx.Graph:
    """Periodic covalent graph. Node = row index; attrs el, id. Edge attr r."""
    tree = cKDTree(fr.x, boxsize=fr.box)
    pairs = tree.query_pairs(max(CUTOFF.values()), output_type="ndarray")
    G = nx.Graph()
    G.add_nodes_from((i, {"el": fr.el[i], "id": int(fr.ids[i])}) for i in range(fr.n))
    if len(pairs):
        d = np.linalg.norm(mic(fr.x[pairs[:, 1]] - fr.x[pairs[:, 0]], fr.box), axis=1)
        for (i, j), r in zip(pairs, d):
            key = tuple(sorted((fr.el[i], fr.el[j])))
            if r <= CUTOFF.get(key, 0.0):
                G.add_edge(int(i), int(j), r=float(r))
    return G


# --------------------------------------------------------------------- molecules
def molecule_map(ref: Frame, Gref: nx.Graph, labeler=None) -> Tuple[np.ndarray, List[str]]:
    """Original molecules = connected components of the uncured reference graph.
    labeler(formula_dict) -> species label. Default: 'N-containing' vs 'hydrocarbon'."""
    mol = np.full(ref.n, -1, int)
    labels: List[str] = []
    comps = sorted(nx.connected_components(Gref), key=lambda c: min(c))
    for m, comp in enumerate(comps):
        idx = np.fromiter(comp, int)
        mol[idx] = m
        f: Dict[str, int] = {}
        for e in ref.el[idx]:
            f[e] = f.get(e, 0) + 1
        labels.append(labeler(f) if labeler else ("N" if f.get("N") else "HC"))
    return mol, labels


# --------------------------------------------------------------------- percolation
def percolation(fr: Frame, G: nx.Graph) -> List[Dict]:
    """For every cluster: atoms, mass, and wrap dimensionality (0 = finite,
    1-3 = infinite along that many independent lattice directions)."""
    out = []
    masses = fr.mass
    for comp in nx.connected_components(G):
        comp = list(comp)
        root = comp[0]
        pos = {root: fr.x[root].copy()}
        wraps = []
        dq = deque([root])
        while dq:
            a = dq.popleft()
            for b in G.neighbors(a):
                d = mic(fr.x[b] - fr.x[a], fr.box)
                target = pos[a] + d
                if b not in pos:
                    pos[b] = target
                    dq.append(b)
                else:
                    shift = np.round((target - pos[b]) / fr.box)
                    if np.any(shift != 0):
                        wraps.append(shift)
        dim = int(np.linalg.matrix_rank(np.array(wraps))) if wraps else 0
        out.append({"atoms": len(comp), "mass": float(masses[comp].sum()),
                    "wrap_dim": dim, "nodes": comp})
    out.sort(key=lambda c: -c["mass"])
    return out


def unwrap_cluster(fr: Frame, G: nx.Graph, nodes: Sequence[int]) -> Dict[int, np.ndarray]:
    nodes = list(nodes)
    sub = set(nodes)
    pos = {}
    for root in nodes:
        if root in pos:
            continue
        pos[root] = fr.x[root].copy()
        dq = deque([root])
        while dq:
            a = dq.popleft()
            for b in G.neighbors(a):
                if b in sub and b not in pos:
                    pos[b] = pos[a] + mic(fr.x[b] - fr.x[a], fr.box)
                    dq.append(b)
    return pos


def gyration(points: np.ndarray, w: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray]:
    """Mass-weighted Rg and the diagonal (Rg_x^2, Rg_y^2, Rg_z^2)."""
    w = np.ones(len(points)) if w is None else w
    c = (points * w[:, None]).sum(0) / w.sum()
    d2 = ((points - c) ** 2 * w[:, None]).sum(0) / w.sum()
    return float(np.sqrt(d2.sum())), d2


# --------------------------------------------------------------------- chemistry
def valence_deficit(fr: Frame, G: nx.Graph) -> np.ndarray:
    deg = np.array([G.degree(i) for i in range(fr.n)])
    val = np.array([VALENCE[e] for e in fr.el])
    return val - deg


def unpaired_electrons(fr: Frame, G: nx.Graph) -> Tuple[int, np.ndarray, List[Tuple[int, int]], np.ndarray]:
    """Kekule-style radical count.
    Every atom with valence deficit k>0 gets k 'electron slots'. Slots on bonded atoms
    are paired by maximum-cardinality matching (pairs = pi bonds). Unmatched slots are
    unpaired electrons (radicals). Over-coordinated atoms (deficit < 0) are returned too.
    Returns (n_unpaired, radical_atom_indices, pi_pairs, overcoordinated_indices)."""
    deficit = valence_deficit(fr, G)
    over = np.where(deficit < 0)[0]
    H = nx.Graph()
    for i in np.where(deficit > 0)[0]:
        for s in range(deficit[i]):
            H.add_node((int(i), s))
    # Among matchings of equal size, prefer pi bonds to O/N (weight 2) over C=C (weight 1). Without this, an
    # alpha-ester radical .C-C(=O)O (BPAGMA, 2026-11-09) is often matched as C=C-O. (radical on O, a false C=C).
    for i in np.where(deficit > 0)[0]:
        for j in G.neighbors(int(i)):
            if j > i and deficit[j] > 0:
                w = 2 if (fr.el[i] in ("O", "N") or fr.el[j] in ("O", "N")) else 1
                for s in range(deficit[i]):
                    for t in range(deficit[j]):
                        H.add_edge((int(i), s), (int(j), t), weight=w)
    M = nx.max_weight_matching(H, maxcardinality=True)
    matched = set()
    pi = []
    for a, b in M:
        matched.add(a); matched.add(b)
        pi.append((a[0], b[0]))
    unp = [n for n in H.nodes if n not in matched]
    rad_atoms = np.array(sorted({n[0] for n in unp}), int)
    return len(unp), rad_atoms, pi, over


def aromatic_atoms(fr: Frame, G: nx.Graph) -> set:
    """Carbons in 6-rings whose members are all 3-coordinate (benzene-like)."""
    sp2 = [i for i in range(fr.n) if fr.el[i] == "C" and G.degree(i) == 3]
    S = G.subgraph(sp2)
    aro = set()
    for cyc in nx.cycle_basis(S):
        if len(cyc) == 6:
            aro.update(cyc)
    return aro


def count_vinyl(fr: Frame, G: nx.Graph, pi_pairs: List[Tuple[int, int]]) -> int:
    aro = aromatic_atoms(fr, G)
    n = 0
    for a, b in pi_pairs:
        if fr.el[a] == "C" and fr.el[b] == "C" and not (a in aro and b in aro):
            n += 1
    return n


# --------------------------------------------------------------------- voids
def void_analysis(fr: Frame, spacing: float = 0.5, probe: float = 0.0,
                  min_void_A3: float = 0.0) -> Dict:
    """Grid points whose distance to the nearest vdW surface exceeds `probe` are empty.
    probe=0 -> geometric free volume; probe=1.2-1.5 -> cavities big enough for a small
    molecule (the 'voids' that corrupt SMC/Tg). Clusters are merged across the PBC."""
    from scipy import ndimage
    ng = np.maximum(np.round(fr.box / spacing).astype(int), 1)
    axes = [(np.arange(n) + 0.5) * L / n for n, L in zip(ng, fr.box)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    tree = cKDTree(fr.x, boxsize=fr.box)
    rmax = max(VDW.values()) + probe + spacing
    # distance to nearest surface: min over neighbours of (d - r_vdw)
    d, idx = tree.query(pts, k=8, distance_upper_bound=rmax + 2.0)
    rv = np.array([VDW[e] for e in fr.el] + [0.0])
    idx = np.where(idx >= fr.n, fr.n, idx)
    surf = np.where(np.isfinite(d), d - rv[idx], np.inf).min(axis=1)
    empty = (surf > probe).reshape(ng)
    lab, nlab = ndimage.label(empty)
    # periodic merge
    parent = list(range(nlab + 1))

    def f(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for ax in range(3):
        a = np.take(lab, 0, axis=ax); b = np.take(lab, -1, axis=ax)
        m = (a > 0) & (b > 0)
        for u, v in zip(a[m], b[m]):
            ru, rv_ = f(u), f(v)
            if ru != rv_:
                parent[rv_] = ru
    roots = np.array([f(i) for i in range(nlab + 1)])
    lab = roots[lab]
    cell = np.prod(fr.box / ng)
    sizes = np.bincount(lab.ravel())[1:] * cell if nlab else np.array([0.0])
    sizes = sizes[sizes > 0]
    big = sizes[sizes >= min_void_A3] if len(sizes) else sizes
    vmax = float(sizes.max()) if len(sizes) else 0.0
    return {
        "void_fraction": float(empty.mean()),
        "largest_void_A3": vmax,
        "largest_void_radius_A": float((3 * vmax / (4 * np.pi)) ** (1 / 3)) if vmax else 0.0,
        "n_voids": int(len(big)),
    }
