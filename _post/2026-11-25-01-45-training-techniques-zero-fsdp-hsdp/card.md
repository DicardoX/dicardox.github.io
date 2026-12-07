---
title: "Training Techniques: ZeRO / FSDP / HSDP"
tags: ["Training", "CatchUp", "FSDP"]
updated: "2026-12-07 16:12:38 +0800"
---

# 1. ZeRO 系列

## 1.1. ZeRO1
 - **核心思路**：**每个 rank 保存完整的模型参数和梯度**，**ranks 间切分 FP32 主权重和优化器状态** (e.g., Adam 一阶矩/二阶矩)。**梯度同步时跨 ranks allreduce**，每个 rank 获得完整梯度。Optimizer step 时，**各 rank 用梯度和本地优化器状态更新本地 FP32 主权重**，**cast 到 FP16 再 allgather 完整 FP16/BF16 权重**。

## 1.2. ZeRO2
 - **核心思路**：在 ZeRO 的基础上，将梯度也在 ranks 间切分保存。梯度同步时跨 ranks reduce-scatter (如图所示，共 N-1 步 ring 通信：第 0 步，rank i 将 shard i+1 (rank i+1 最终需要的) send 给 rank i-1，并从 rank i+1 recv shard i+2 并累加；第 1 步，rank i 将累加后的 shard i+2 send 给 rank i-1，并从 rank i+1 recv shard i+3 并累加……)。![reduce-scatter](figures/150202-reduce-scatter.png#0.5)

## 1.3. ZeRO3
