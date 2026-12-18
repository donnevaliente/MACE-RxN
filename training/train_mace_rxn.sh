#!/bin/bash
# Multihead transfer learning of MACE-OFF24 (medium) -> MACE-RxN (MACE 0.3.16, one A100 40 GB GPU).
# Heads: Default = our wB97X-D3/def2-TZVP data (data/mace_rxn_*.extxyz);
#        pt_head = MACE-OFF23 SPICE replay subset (build with training/build_replay_subset.py from
#                  doi:10.17863/CAM.107498; not redistributed here).
# Usage: bash train_mace_rxn.sh <MACE-OFF24_medium.model> <replay_train.xyz> <replay_valid.xyz> [seed]
set -euo pipefail
BASE=$1; PT_T=$2; PT_V=$3; SEED=${4:-42}
NAME=MACE-RxN_s${SEED}
E0S="{1: -13.663181, 6: -1029.813804, 7: -1485.457704, 8: -2042.859787, 9: -2714.183707, 15: -9285.991379, 16: -10833.080727, 17: -12521.251342, 35: -70046.806564, 53: -8102.420677}"
python -m mace.cli.run_train \
  --name="$NAME" --foundation_model="$BASE" \
  --multiheads_finetuning=True --foundation_model_elements=True \
  --pt_train_file="$PT_T" --pt_valid_file="$PT_V" \
  --train_file=../data/mace_rxn_train.extxyz --valid_file=../data/mace_rxn_valid.extxyz \
  --E0s="$E0S" --energy_key="REF_energy" --forces_key="REF_forces" \
  --loss="weighted" --energy_weight=10.0 --forces_weight=50.0 \
  --swa --start_swa=50 --swa_energy_weight=1000.0 --swa_forces_weight=100.0 --swa_lr=0.00002 \
  --batch_size=8 --valid_batch_size=16 \
  --max_num_epochs=80 --patience=30 --scheduler_patience=10 --lr_factor=0.8 \
  --ema --ema_decay=0.99 --amsgrad \
  --device=cuda --default_dtype="float64" --seed=$SEED --save_cpu
mace_select_head "${NAME}.model" --head_name Default --output_file "${NAME}_Default.model"
mace_create_lammps_model "${NAME}_Default.model" --format=mliap   # LAMMPS ML-IAP export
