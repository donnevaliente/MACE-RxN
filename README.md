# MACE-RxN

Models, training data and analysis code for

> **MACE-RxN: Transfer Learning for Modeling Free-Radical Crosslinking in Polymer Networks** (manuscript in preparation).

MACE-RxN is the MACE-OFF24 (medium) foundation model, adapted by multihead transfer learning to
open- and closed-shell species of free-radical crosslinking (radical addition, hydrogen abstraction, radical coupling)
and to condensed monomer phases. A replay head (`pt_head`) trained on a MACE-OFF23/SPICE subset limits catastrophic
forgetting; the production head is `Default`.

## Contents

| Folder | What |
|---|---|
| `models/` | `MACE-RxN_s42.model` (both heads), `MACE-RxN_s42_Default.model` (production head), `MACE-RxN_s42_Default-mliap_lammps.pt` (LAMMPS ML-IAP), and the `Default` heads of seeds 43 and 44 used for the committee analysis |
| `data/` | Our reference data, UKS wB97X-D3/def2-TZVP (ORCA 6.0.1): `mace_rxn_train.extxyz` (4,686 frames), `mace_rxn_valid.extxyz` (549), `reactions_heldout_test.extxyz` (57 frames of three held-out reactions, never used in training) |
| `training/` | `train_mace_rxn.sh` (exact training command), `make_training_data.py` (per-frame weights), `build_replay_subset.py` (replay-subset selection) |
| `builders/` | Packing scripts for the PBD-TAIC, Bis-GMA and thiol-ene boxes |
| `analysis/network/` | Restraint-steered cure, network topology, Tg (dilatometry, two-break test), tension, shape-memory cycle, rate conversion and figure scripts |
| `analysis/validation/` | Energy/force evaluation, dimer binding, seed-committee analysis |
| `analysis/liquids/` | Liquid-density boxes and analysis |
| `analysis/opls_aa/` | OPLS-AA baseline set-up |

## Data format

Extended XYZ. Energies `REF_energy` (eV), forces `REF_forces` (eV/Å), `config_type` gives the source (`rxn_*` reaction
paths, `condensed_*` clusters and dimer scans, `aimd_*` short ab initio MD, `*_scan` torsion/bond scans).
`config_energy_weight` / `config_forces_weight` are the per-frame loss weights used in training. All frames are neutral
or radical gas-phase clusters (`pbc="F F F"`).

The replay data are not redistributed: they are a subset of the MACE-OFF23 training set
("Research data supporting MACE-OFF23", doi:10.17863/CAM.107498, MIT licence), selected with `training/build_replay_subset.py`
(50,000 structures, seed 2026, 5 % validation).

## Usage

```python
from mace.calculators import MACECalculator
calc = MACECalculator(model_paths="models/MACE-RxN_s42_Default.model", device="cuda", default_dtype="float64")
```

LAMMPS (ML-IAP, Kokkos build with MACE support):

```
pair_style mliap unified models/MACE-RxN_s42_Default-mliap_lammps.pt 0
pair_coeff * * C H N O   # element order of your LAMMPS data file
```

Software: MACE 0.3.16, ASE, LAMMPS (ML-IAP), RDKit (builders), numpy/scipy/matplotlib.
Analysis scripts expect the directory layout of the original runs; paths are set at the top of each script.

## Citation

Please cite the paper above (citation to be added on publication) and MACE-OFF
(Kovács et al., J. Am. Chem. Soc. 2025).

## License

MIT (see `LICENSE`).
