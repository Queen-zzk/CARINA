# Related Work on Staleness-Robust, Communication-Efficient Distributed Training

This document summarizes papers most relevant to enhancing staleness robustness and reducing end-to-end training time when communication is the primary bottleneck. We group them by technique and note how each relates to "regularization to reduce update order/anchor dependence".

Regularization/Proximal/Elastic methods (directly align with your approach)
- Deep Learning with Elastic Averaging SGD (EASGD) — Zhang et al., 2015
  - Idea: Add an elastic (quadratic) coupling between each worker's weights and a central parameter, enabling infrequent/asynchronous sync.
  - Link: https://arxiv.org/abs/1412.6651
- FedProx: Federated Optimization in Heterogeneous Networks — Li et al., 2020
  - Idea: Add a proximal term μ/2||w − w_global||^2 to reduce client drift; supports longer local steps with fewer communications.
  - Link: https://arxiv.org/abs/1812.06127
- FedDyn: Federated Learning with Dynamic Regularization — Acar et al., 2021
  - Idea: Dynamic regularization/dual correction that better aligns local objectives to a common reference, robust at low communication.
  - Link: https://arxiv.org/abs/2111.04263
- Lookahead Optimizer — Zhang et al., 2019
  - Idea: Fast weights periodically pulled toward slow weights (implicit elastic regularization), stabilizing under sparse/async sync.
  - Link: https://arxiv.org/abs/1907.08610

Drift control / control variates (reduce non-commutativity, enhance update robustness)
- SCAFFOLD: Stochastic Controlled Averaging for On-Device FL — Karimireddy et al., 2020
  - Idea: Maintain control variates to correct local gradients, significantly reducing client drift at large local steps.
  - Link: https://arxiv.org/abs/1910.06378
- Local SGD Converges Fast and Communicates Little — Stich, 2019
  - Idea: Theory for periodic averaging; forms the basis for Local-SGD/DiLoCo designs; combine with proximal/elastic or control variates.
  - Link: https://arxiv.org/abs/1805.09767
- FedBuff: Buffered Asynchronous Aggregation — Nguyen et al., 2022
  - Idea: Server buffers and aggregates updates asynchronously with staleness; pairs well with proximal/elastic and staleness weighting.
  - Link: https://arxiv.org/abs/2106.06639

Staleness-aware async (complementary to regularization)
- Delay Compensated ASGD (DC-ASGD) — Zheng et al., 2017
  - Idea: First-order Taylor compensation for stale gradients; complementary to proximal/elastic regularization.
  - Link: https://arxiv.org/abs/1609.08326
- Stale Synchronous Parallel (SSP) — Ho et al., 2013
  - Idea: Bounded staleness; often combined with proximal/staleness weighting/buffered aggregation for stability vs. throughput.
  - Link: https://arxiv.org/abs/1303.4416

Compression + consistency (implicit regularization effect)
- Error-Feedback SGD (EF-SGD) — Karimireddy et al., 2019
  - Idea: Maintain an error buffer under compression (quantization/Top-k) to preserve convergence; pairs with proximal regularization.
  - Link: https://arxiv.org/abs/1901.09847
- LAG: Lazily Aggregated Gradient — Chen et al., 2018
  - Idea: Trigger communications based on gradient-change thresholds; reduces sync frequency; can combine with proximal/control-variates.
  - Link: https://arxiv.org/abs/1805.09965

Decentralized + compression (topology avoids global barriers)
- Choco-SGD — Koloskova et al., 2019: https://arxiv.org/abs/1907.09356
- Stochastic Gradient Push (SGP) — Assran et al., 2019: https://arxiv.org/abs/1811.10792

How these relate to "regularization for staleness robustness"
- EASGD/FedProx/FedDyn/Lookahead/SCAFFOLD either explicitly or implicitly constrain local trajectories to a common reference, directly reducing order/anchor dependence of updates and enabling longer local windows and/or asynchronous sync, which reduces waiting time when RTT dominates.
- Your adaptive μ proximal regularization is a practical generalization; it can be combined with buffered async (FedBuff), SSP, DC-ASGD, and EF‑SGD for both robustness and communication savings.
