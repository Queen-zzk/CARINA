#!/usr/bin/env bash
set -e

# Simple launcher for CIFAR-10 experiments.
# Usage:
#   bash scripts/run_cifar10.sh METHOD [RTT_MS] [H_LOCAL]
# Methods: baseline | prox | easgd | fedprox | scaffold

METHOD=${1:-prox}
RTT_MS=${2:-100}
H_LOCAL=${3:-8}

NPROC=${NPROC:-8}
EPOCHS=${EPOCHS:-60}
BATCH=${BATCH:-256}
LR=${LR:-0.2}

MU_BASE=${MU_BASE:-0.002}
MU_MAX=${MU_MAX:-0.1}
TAU_REF=${TAU_REF:-16}
DRIFT_REF=${DRIFT_REF:-0.02}
MU_EA=${MU_EA:-0.005}
MU_FP=${MU_FP:-0.005}

DATA_DIR=${DATA_DIR:-./data}

echo "Launching: METHOD=${METHOD} RTT_MS=${RTT_MS} H_LOCAL=${H_LOCAL} NPROC=${NPROC}"

if [ "${METHOD}" = "prox" ]; then
  torchrun --nproc_per_node=${NPROC} scripts/train_distributed.py \
    --dataset cifar10 --data_dir ${DATA_DIR} --epochs ${EPOCHS} --batch_size ${BATCH} \
    --lr ${LR} --method prox --H_local ${H_LOCAL} --rtt_ms ${RTT_MS} \
    --mu_base ${MU_BASE} --mu_max ${MU_MAX} --tau_ref ${TAU_REF} --drift_ref ${DRIFT_REF} \
    --mu_decay_start_ratio 0.6 --mu_decay_end_ratio 0.95
elif [ "${METHOD}" = "baseline" ]; then
  torchrun --nproc_per_node=${NPROC} scripts/train_distributed.py \
    --dataset cifar10 --data_dir ${DATA_DIR} --epochs ${EPOCHS} --batch_size ${BATCH} \
    --lr ${LR} --method baseline --H_local ${H_LOCAL} --rtt_ms ${RTT_MS}
elif [ "${METHOD}" = "easgd" ]; then
  torchrun --nproc_per_node=${NPROC} scripts/train_distributed.py \
    --dataset cifar10 --data_dir ${DATA_DIR} --epochs ${EPOCHS} --batch_size ${BATCH} \
    --lr ${LR} --method easgd --H_local ${H_LOCAL} --rtt_ms ${RTT_MS} --mu_ea ${MU_EA}
elif [ "${METHOD}" = "fedprox" ]; then
  torchrun --nproc_per_node=${NPROC} scripts/train_distributed.py \
    --dataset cifar10 --data_dir ${DATA_DIR} --epochs ${EPOCHS} --batch_size ${BATCH} \
    --lr ${LR} --method fedprox --H_local ${H_LOCAL} --rtt_ms ${RTT_MS} --mu_fp ${MU_FP}
elif [ "${METHOD}" = "scaffold" ]; then
  torchrun --nproc_per_node=${NPROC} scripts/train_distributed.py \
    --dataset cifar10 --data_dir ${DATA_DIR} --epochs ${EPOCHS} --batch_size ${BATCH} \
    --lr ${LR} --method scaffold --H_local ${H_LOCAL} --rtt_ms ${RTT_MS}
else
  echo "Unknown METHOD=${METHOD}"
  exit 1
fi
