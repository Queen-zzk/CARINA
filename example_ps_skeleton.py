from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import time
import torch
from torch import nn

from elastic_prox import (
    ProximalRegularizer,
    AdaptiveMuConfig,
    AdaptiveMuController,
    clone_param_data,
    compute_model_drift,
)

@dataclass
class ServerConfig:
    buffer_k: int = 8              # 聚合窗口（收到 K 个更新就推进一次）
    staleness_cap: int = 64        # 最大计入的陈旧步数
    mu_global_min: float = 0.0     # 向客户端广播的建议 μ 下界
    mu_global_max: float = 1e-1    # 向客户端广播的建议 μ 上界


class PSServer:
    def __init__(self, model_template: nn.Module, cfg: ServerConfig):
        self.cfg = cfg
        # 以模板构造中心权重
        with torch.no_grad():
            self.w_center: List[torch.Tensor] = clone_param_data(model_template.parameters())
        self.global_step: int = 0
        self.pending_updates: List[Tuple[int, List[torch.Tensor], float]] = []  # (worker_id, delta_params, time_received)
        self.worker_last_step: Dict[int, int] = {}  # 用于 staleness 估计

    def _apply_aggregated_update(self, deltas: List[List[torch.Tensor]], weights: Optional[List[float]] = None):
        # 简单平均或加权平均的权重差应用
        with torch.no_grad():
            num = len(deltas)
            if num == 0:
                return
            if weights is None:
                weights = [1.0] * num
            w_sum = sum(weights) + 1e-12
            for i in range(len(self.w_center)):
                acc = torch.zeros_like(self.w_center[i])
                for d, w in zip(deltas, weights):
                    acc.add_(d[i], alpha=float(w))
                acc.div_(w_sum)
                self.w_center[i].add_(acc)
        self.global_step += 1

    def receive_update(self, worker_id: int, delta_params: List[torch.Tensor]):
        now = time.time()
        self.pending_updates.append((worker_id, [d.detach().clone() for d in delta_params], now))
        self.worker_last_step[worker_id] = self.global_step

        if len(self.pending_updates) >= self.cfg.buffer_k:
            # 这里可以做陈旧加权：较老的更新赋予更低权重
            weights = []
            deltas = []
            for wid, d, t in self.pending_updates:
                staleness = min(self.global_step - self.worker_last_step.get(wid, self.global_step), self.cfg.staleness_cap)
                weight = 1.0 / (1.0 + float(staleness))
                weights.append(weight)
                deltas.append(d)
            self._apply_aggregated_update(deltas, weights)
            self.pending_updates.clear()

    def broadcast_center_and_mu_bounds(self) -> Tuple[List[torch.Tensor], Tuple[float, float]]:
        # 实际系统中应通过 RPC 广播
        return [w.detach().clone() for w in self.w_center], (self.cfg.mu_global_min, self.cfg.mu_global_max)


class PSWorker:
    def __init__(self, worker_id: int, model: nn.Module, mu_cfg: AdaptiveMuConfig):
        self.worker_id = worker_id
        self.model = model
        self.prox = ProximalRegularizer(model)
        self.mu_ctrl = AdaptiveMuController(mu_cfg)
        self._last_center_step = 0

    def on_server_broadcast(self, w_center: List[torch.Tensor], mu_bounds: Tuple[float, float], center_step: int):
        # 设置参考点，并更新 μ 上下限（可选）
        self.prox.set_reference_from_params(w_center)
        self._last_center_step = center_step
        self.mu_ctrl.cfg.mu_min = mu_bounds[0]
        self.mu_ctrl.cfg.mu_max = mu_bounds[1]

    def step_train_once(self, loss: torch.Tensor, optimizer: torch.optim.Optimizer, current_global_step: int):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # 观测信号
        tau = float(current_global_step - self._last_center_step)  # 近似陈旧度（或用“自上次广播的本地步数”代替）
        drift = self.prox.compute_drift(normalize_by_ref=True)
        lr = optimizer.param_groups[0]["lr"]

        # 更新 μ 并应用近端项
        mu = self.mu_ctrl.update(tau=tau, drift=drift, lr=lr)
        self.prox.apply(mu=mu)

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()

    @torch.no_grad()
    def build_delta_from_center(self, w_center: List[torch.Tensor]) -> List[torch.Tensor]:
        # 发送权重差（可换成梯度或压缩更新）
        delta = []
        for p, c in zip(self.model.parameters(), w_center):
            delta.append(p.detach().clone().sub_(c))
        return delta
