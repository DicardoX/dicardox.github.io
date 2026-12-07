---
title: "Training Techniques: ZeRO / FSDP / HSDP"
tags: ["Training", "CatchUp", "FSDP"]
updated: "2026-12-07 19:23:37 +0800"
---

# 1. ZeRO1

**核心思路**：**每个 rank 保存完整的模型参数和梯度**，**ranks 间切分 FP32 主权重和优化器状态** (e.g., Adam 一阶矩/二阶矩)。**梯度同步时跨 ranks allreduce**，每个 rank 获得完整梯度。Optimizer step 时，**各 rank 用梯度 (对应的部分) 和本地优化器状态更新本地 FP32 主权重**，**cast 到 FP16 再 allgather 完整 FP16/BF16 权重**。

# 2. ZeRO2

**核心思路**：在 ZeRO1 的基础上，**梯度也在 ranks 间切分保存**。**梯度同步时跨 ranks reduce-scatter**，每个 rank 获得本地所需的梯度。如图所示，共 N-1 步 ring 通信：第 0 步，rank i 将 shard i+1 (rank i+1 最终需要的) send 给 rank i-1，从 rank i+1 recv shard i+2 并累加；第 1 步，rank i 将累加后的 shard i+2 send 给 rank i-1，从 rank i+1 recv shard i+3 并累加；以此类推。Optimizer step 和 ZeRO1 一致。![梯度 reduce-scatter 逐 step 示意图](figures/150202-reduce-scatter.png#0.3)

# 3. ZeRO3/FSDP
**核心思路**：在 ZeRO2 的基础上，**将参与前反向计算的模型参数也分片保存**。在 layer i 前向或反向时，**跨 ranks allgather 使各 rank 获得 layer i 的完整参数**，计算各 rank 的 micro-batch，**再释放临时参数或按策略缓存** (e.g., Megatron 的 `reshard_after_forward=M` 表示每个 rank 持有 1/M 份参数)。

## 3.1. FSDP 的实现

# References

 1. https://zhuanlan.zhihu.com/p/2102073145159168133
