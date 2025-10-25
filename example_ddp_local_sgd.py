from __future__ import annotations
import os
import time
from typing import Tuple

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from elastic_prox import (
    ProximalRegularizer,
    AdaptiveMuConfig,
    AdaptiveMuController,
    load_state_dict_into_reference,
    allgather_average_parameters_state_dict,
)


class ToyModel(nn.Module):
    def __init__(self, in_dim=128, hidden=256, out_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def build_toy_dataloader(world_size: int, rank: int, batch_size: int = 256) -> DataLoader:
    N = 65536
    x = torch.randn(N, 128)
    y = torch.randint(0, 10, (N,))
    ds = TensorDataset(x, y)
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=2, pin_memory=True)


def init_ddp() -> Tuple[int, int]:
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    if torch.cuda.is_available():
        torch.cuda.set_device(rank % torch.cuda.device_count())
    return world_size, rank


def main():
    world, rank = init_ddp()
    device = torch.device("cuda", rank % torch.cuda.device_count()) if torch.cuda.is_available() else torch.device("cpu")

    model = ToyModel().to(device)
    ddp_model = DDP(model, device_ids=[device] if device.type == "cuda" else None)
    optimizer = torch.optim.SGD(ddp_model.parameters(), lr=0.2, momentum=0.9, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()

    # Prox + Adaptive μ
    prox = ProximalRegularizer(ddp_model.module)
    mu_ctrl = AdaptiveMuController(
        AdaptiveMuConfig(
            mu_min=0.0,
            mu_max=5e-2,      # 可根据任务/网络适当提高（跨 DC 可到 1e-1 ~ 3e-1）
            mu_base=2e-3,     # 基础强度
            alpha_staleness=0.6,
            beta_drift=0.4,
            tau_ref=16.0,     # 参考陈旧步数（本地多步/跨 DC 同步周期）
            drift_ref=0.02,   # 参考漂移幅度（可通过 warmup 期观测设定）
            ema=0.1,
            lr_invariant=False,
            clamp_per_lr=False,
        )
    )

    # 构造数据
    loader = build_toy_dataloader(world, rank, batch_size=256)

    # 设置跨层级/跨 DC 同步周期（示例：仅做周期性全局平均来更新 w_ref）
    H_global = 16  # 每 16 步进行一次全局平均，获取新的 w_ref

    # 初始参考点：使用一次全局平均的参数作为 w_ref
    with torch.no_grad():
        avg_state = allgather_average_parameters_state_dict(ddp_model.module)
        ref_params = load_state_dict_into_reference(ddp_model.module, avg_state)
        prox.set_reference_from_params(ref_params)

    local_step = 0
    last_ref_step = 0
    for epoch in range(5):
        loader.sampler.set_epoch(epoch)
        for batch in loader:
            ddp_model.train()
            x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = ddp_model(x)
            loss = criterion(logits, y)
            loss.backward()

            # 计算当前漂移（相对参考点 w_ref）
            drift = prox.compute_drift(normalize_by_ref=True)

            # 陈旧度：距上次刷新参考点的步数
            tau = float(local_step - last_ref_step)

            # 更新 μ（可传入当前 lr 以做 lr_invariant 可选逻辑）
            current_lr = optimizer.param_groups[0]["lr"]
            mu = mu_ctrl.update(tau=tau, drift=drift, lr=current_lr)

            # 应用近端/弹性项到梯度
            prox.apply(mu=mu)

            # 可选：梯度裁剪（异步或大 H_local 建议）
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), max_norm=1.0)

            optimizer.step()

            local_step += 1

            # 周期性全局平均，刷新参考点（可替换为“中心服务器广播 w_center”）
            if local_step % H_global == 0:
                with torch.no_grad():
                    avg_state = allgather_average_parameters_state_dict(ddp_model.module)
                    ref_params = load_state_dict_into_reference(ddp_model.module, avg_state)
                    prox.set_reference_from_params(ref_params)
                last_ref_step = local_step

            if rank == 0 and local_step % 50 == 0:
                print(f"[rank {rank}] step={local_step} loss={loss.item():.4f} mu={mu:.5f} tau={tau:.0f} drift={drift:.5f}")

    dist.barrier()
    if rank == 0:
        print("Training done.")


if __name__ == "__main__":
    main()
