# Reproducible Experiments and Comparison Plan

Goal
- Evaluate staleness-robust, communication-efficient training under high-RTT (cross-DC) conditions.
- Compare: Baseline Local-SGD, Proximal with adaptive μ (this repo), EASGD, FedProx, SCAFFOLD.
- Report: accuracy, wall-clock time to target accuracy (TTA), update-dependence metrics (optional: S/d/cos), and communication/wait breakdown (approx).

Datasets and Models
- Vision (recommended, quick to run)
  - CIFAR-10 with ResNet-18 (torchvision)
  - Optional: CIFAR-100 with ResNet-18
- Language (optional)
  - WikiText-2 with a small Transformer/GRU (for extended experiments)

Cross-DC RTT Simulation
- We simulate cross-DC RTT as an additional sleep at the time of “global synchronization” (parameter averaging or round barrier).
- Local steps within a DC are done without gradient sync (Local-SGD style via DDP.no_sync), and every H_local steps we do a global parameter average plus an injected delay rtt_ms (one-way) per sync:
  - Effective round-trip delay per sync ≈ 2 × rtt_ms (configurable, we simulate by a single sleep call equal to 2 × rtt_ms for simplicity).
- This captures the main waiting cost when communication dominates training time.

Methods
- baseline: Local-SGD with H_local steps between global averages, no extra regularization.
- prox: Proximal/elastic regularization with adaptive μ (code in elastic_prox.py), reference w_ref = most recent global averaged weights.
- easgd: Elastic averaging style; implemented as a proximal pull to the global center with its own μ (can reuse adaptive μ or a fixed μ_ea).
- fedprox: Proximal term with fixed μ (FedProx style); useful to compare against adaptive μ.
- scaffold: Control variates to reduce client (worker) drift; periodic global sync updates local/global control variates, gradients corrected via g ← g − c_local + c_global.

Metrics
- Primary
  - Val top-1 accuracy vs. wall-clock
  - Time-To-Accuracy (TTA) for thresholds (e.g., 90%, 92%, 93% on CIFAR-10)
  - Per-step time decomposition (compute, wait/comm approx), logged by timers
- Optional (if you enable metrics code)
  - S(i,j): commutator sensitivity (update non-commutativity)
  - Drift d = ||w − w_ref|| / ||w_ref||
  - Cosine similarity between current grad and EMA grad

Recommended Grids
- RTT (ms): {50, 100, 200}
- H_local: {4, 8, 16}
- Batch size per GPU: {128, 256}
- Methods/hyper-parameters:
  - baseline: H_local ∈ {4, 8, 16}
  - prox (adaptive μ):
    - μ_base ∈ {1e-3, 2e-3, 5e-3}, μ_max ∈ {5e-2, 1e-1, 3e-1}, tau_ref ∈ {8, 16, 32}
    - with μ decay in the last 40% steps
  - easgd:
    - μ_ea ∈ {1e-3, 5e-3, 1e-2} (or reuse adaptive μ)
  - fedprox:
    - μ_fp ∈ {1e-3, 5e-3, 1e-2}
  - scaffold:
    - H_local matched to others; η same LR, use default control-variates update

Command Examples (CIFAR-10, ResNet-18)
- Single node, 8 GPUs (adjust nproc_per_node accordingly)

Baseline (Local-SGD)
- python -m torch.distributed.run --nproc_per_node=8 scripts/train_distributed.py --dataset cifar10 --data_dir ./data --epochs 60 --batch_size 256 --lr 0.2 --method baseline --H_local 8 --rtt_ms 100

Prox with adaptive μ (this repo’s method)
- python -m torch.distributed.run --nproc_per_node=8 scripts/train_distributed.py --dataset cifar10 --data_dir ./data --epochs 60 --batch_size 256 --lr 0.2 --method prox --H_local 8 --rtt_ms 100 --mu_base 0.002 --mu_max 0.1 --tau_ref 16 --drift_ref 0.02 --mu_decay_start_ratio 0.6 --mu_decay_end_ratio 0.95

EASGD-like
- python -m torch.distributed.run --nproc_per_node=8 scripts/train_distributed.py --dataset cifar10 --data_dir ./data --epochs 60 --batch_size 256 --lr 0.2 --method easgd --H_local 8 --rtt_ms 100 --mu_ea 0.005

FedProx (fixed μ)
- python -m torch.distributed.run --nproc_per_node=8 scripts/train_distributed.py --dataset cifar10 --data_dir ./data --epochs 60 --batch_size 256 --lr 0.2 --method fedprox --H_local 8 --rtt_ms 100 --mu_fp 0.005

SCAFFOLD
- python -m torch.distributed.run --nproc_per_node=8 scripts/train_distributed.py --dataset cifar10 --data_dir ./data --epochs 60 --batch_size 256 --lr 0.2 --method scaffold --H_local 8 --rtt_ms 100

Logging and Outputs
- Rank 0 prints loss/acc, μ (if applicable), drift (prox/easgd/fedprox), and rough time.
- A CSV log is saved under logs/{run_id}.csv with step, epoch, train_loss, val_acc, wall_time, method, H_local, rtt_ms, and method-specific fields.
- To enable S/d/cos measurement, integrate metrics from example_ddp_local_sgd.py (optional due to overhead).

Comparison With Adaptive μ Code
- Prox (method=prox) directly uses the adaptive μ controller from elastic_prox.py and thus is the canonical run to compare against EASGD/FedProx/SCAFFOLD.
- For fairness:
  - Keep the same H_local across methods.
  - Use identical LR schedule and total epochs.
  - Use the same RTT ms and alignment of global sync points (sleep only when doing parameter averaging).
- Report TTA deltas and final accuracy deltas between methods.

Notes
- The EASGD implementation here is an in-DDP approximation via proximal pull to the group-averaged center. True PS-based EASGD has slightly different dynamics; results are typically close in practice for these settings.
- SCAFFOLD control-variates are implemented with round-based updates and approximate per-paper rules for simplicity and stability under DDP periodic averaging.