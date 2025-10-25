# 使用说明

典型集成路径
1) DDP + Local-SGD / 分层同步
- 在每个 Worker 内部引入 ProximalRegularizer。
- 周期性进行“组内（DC 内）或全局（跨 DC）”模型平均，得到新的参考点 w_ref。
- 每步训练：
  - 反向 `loss.backward()`
  - 计算 `drift = ||w - w_ref|| / ||w_ref||`
  - 以 “τ = 距上次 w_ref 刷新步数（或估计陈旧度）” 调用 `mu_ctrl.update(tau, drift, lr)` 得到 μ
  - `prox.apply(mu)` 然后 `optimizer.step()`
- 参考代码：example_ddp_local_sgd.py

2) PS/异步缓冲聚合
- 服务器维护中心模型 w_center，缓冲 K 个更新进行聚合，周期性广播 w_center 与（可选）μ 上下限。
- Worker 接收 w_center 作为 w_ref，持续本地训练并自适应 μ，无需阻塞等待。
- 参考骨架：example_ps_skeleton.py（需对接具体 RPC/队列系统）

关键超参建议
- μ_max：跨 DC 场景可设为 1e-1 ~ 3e-1 起试；DC 内或早期可更小。
- μ_base：1e-3 ~ 5e-3；若学习率较大可适当增大。
- τ_ref：与跨 DC 同步周期（或缓冲窗口导致的陈旧步数）同量级，例如 16/32。
- drift_ref：可在 warmup 1-2 个 epoch 内统计 ||w - w_ref|| 的均值/分位数来设定，如 1%-5%。
- α/β：默认 0.6/0.4；若陈旧主导，增大 α；若非 IID/漂移大，增大 β。
- EMA（ρ）：0.05~0.2；高 EMA（小 ρ）更平滑，但响应慢。

排障与监控
- 若发散/震荡：增大 μ_base / μ_max，或减小 τ_ref/ H_local；开启梯度裁剪；降低 LR。
- 若收敛慢：减小 μ_max 或增大 τ_ref；随训练后期线性/余弦地衰减 μ 上限。
- 指标：τ 分布、drift 分布、训练/验证损失、GPU 利用率、等待时间占比。

与其他技术叠加
- 可与 SCAFFOLD（控制变差）叠加，进一步降低本地漂移偏差。
- 可与压缩+误差反馈、层级同步、异步缓冲聚合、延迟补偿联合使用.