from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple, Dict

import torch
from torch import nn

def _params_vector_norm(params: Iterable[torch.Tensor]) -> float:
    total = 0.0
    for p in params:
        if p is None:
            continue
        total += float(p.detach().pow(2).sum().item())
    return math.sqrt(total + 1e-12)

def clone_param_data(params: Iterable[torch.Tensor]) -> List[torch.Tensor]:
    """Deep copy param.data as detached tensors on same device/dtype."""
    return [p.detach().clone() for p in params]

def compute_model_drift(
    params: Iterable[torch.Tensor],
    ref_params: Iterable[torch.Tensor],
    normalize_by_ref: bool = True,
) -> float:
    """Compute L2 drift ||w - w_ref||, optionally normalized by ||w_ref||."""
    diffs = []
    ref_norm_acc = 0.0
    for p, r in zip(params, ref_params):
        if p is None or r is None:
            continue
        d = (p.detach() - r).pow(2).sum().item()
        diffs.append(d)
        if normalize_by_ref:
            ref_norm_acc += r.detach().pow(2).sum().item()
    drift = math.sqrt(sum(diffs) + 1e-12)
    if not normalize_by_ref:
        return drift
    ref_norm = math.sqrt(ref_norm_acc + 1e-12)
    return drift / (ref_norm + 1e-12)


class ProximalRegularizer:
    """
    Efficiently apply proximal/elastic gradient term: grad += μ * (w - w_ref)
    - Reference weights are stored as detached clones (no grad).
    - Call `apply(model.parameters(), mu)` after loss.backward(), before optimizer.step().
    """

    def __init__(self, model: nn.Module):
        self._model = model
        self._ref_params: Optional[List[torch.Tensor]] = None

    @torch.no_grad()
    def set_reference_from_model(self, ref_model: nn.Module):
        self._ref_params = clone_param_data(ref_model.parameters())

    @torch.no_grad()
    def set_reference_from_params(self, ref_params: List[torch.Tensor]):
        # Expect same structure/order as model.parameters()
        self._ref_params = [rp.detach().clone() for rp in ref_params]

    @torch.no_grad()
    def snapshot_current_as_reference(self):
        self._ref_params = clone_param_data(self._model.parameters())

    def has_reference(self) -> bool:
        return self._ref_params is not None

    @torch.no_grad()
    def apply(self, mu: float):
        if self._ref_params is None or mu <= 0.0:
            return
        for p, r in zip(self._model.parameters(), self._ref_params):
            if p.grad is None:
                continue
            # grad <- grad + μ * (w - w_ref)
            p.grad.add_(p.detach() - r, alpha=mu)

    def compute_drift(self, normalize_by_ref: bool = True) -> float:
        if self._ref_params is None:
            return 0.0
        return compute_model_drift(self._model.parameters(), self._ref_params, normalize_by_ref)


@dataclass
class AdaptiveMuConfig:
    mu_min: float = 0.0
    mu_max: float = 1e-1
    mu_base: float = 1e-3
    alpha_staleness: float = 0.6      # weight for ŝ
    beta_drift: float = 0.4           # weight for d̂
    tau_ref: float = 16.0             # reference staleness for normalization
    drift_ref: float = 0.02           # reference drift for normalization
    ema: float = 0.1                  # EMA smoothing factor
    lr_invariant: bool = False        # if True, divide μ by current LR to keep pullback step less LR-dependent
    clamp_per_lr: bool = False        # if True, clamp after lr scaling; otherwise clamp before


class AdaptiveMuController:
    """
    Adaptive μ controller based on observed staleness τ and drift d.
    μ_cand = μ_base * (1 + α*ŝ + β*d̂)
    μ_t = EMA(μ_cand), finally clamped to [μ_min, μ_max]
    """

    def __init__(self, cfg: AdaptiveMuConfig):
        self.cfg = cfg
        self._mu: float = cfg.mu_min

    def reset(self, value: Optional[float] = None):
        self._mu = self.cfg.mu_min if value is None else float(value)

    def value(self) -> float:
        return float(self._mu)

    def update(self, tau: float, drift: float, lr: Optional[float] = None) -> float:
        c = self.cfg
        s_hat = max(0.0, min(1.0, tau / max(c.tau_ref, 1e-6)))
        d_hat = max(0.0, min(1.0, drift / max(c.drift_ref, 1e-12)))
        mu_cand = c.mu_base * (1.0 + c.alpha_staleness * s_hat + c.beta_drift * d_hat)

        if c.lr_invariant and lr is not None and lr > 0:
            mu_cand = mu_cand / lr

        if not c.clamp_per_lr:
            mu_cand = max(c.mu_min, min(c.mu_max, mu_cand))

        # EMA smoothing
        self._mu = (1.0 - c.ema) * self._mu + c.ema * mu_cand

        if c.clamp_per_lr:
            self._mu = max(c.mu_min, min(c.mu_max, self._mu))
        return float(self._mu)


@torch.no_grad()
def allreduce_average_parameters(model: nn.Module):
    """
    Average model parameters across DDP workers in-place.
    Requires torch.distributed to be initialized.
    """
    import torch.distributed as dist
    for p in model.parameters():
        dist.all_reduce(p, op=dist.ReduceOp.SUM)
        p.div_(dist.get_world_size())


@torch.no_grad()
def allgather_average_parameters_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Average model parameters across DDP workers and return the averaged state_dict
    without modifying local model. Useful for taking a clean w_ref snapshot.
    """
    import torch.distributed as dist
    world = dist.get_world_size()
    avg_state = {}
    for name, p in model.named_parameters():
        buf = p.detach().clone()
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        buf.div_(world)
        avg_state[name] = buf
    return avg_state


@torch.no_grad()
def load_state_dict_into_reference(model: nn.Module, state: Dict[str, torch.Tensor]) -> List[torch.Tensor]:
    """
    Build a param list ordered as model.parameters() from a state_dict for reference usage.
    """
    ordered = []
    i = 0
    for name, p in model.named_parameters():
        ref = state[name]
        assert ref.shape == p.shape and ref.dtype == p.dtype and ref.device == p.device, 
            f"Reference mismatch at {name}"
        ordered.append(ref.detach().clone())
        i += 1
    return ordered
