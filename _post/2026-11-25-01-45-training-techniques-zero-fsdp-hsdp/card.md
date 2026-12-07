---
title: "Training Techniques: ZeRO / FSDP / HSDP"
tags: ["Training", "CatchUp", "FSDP"]
updated: "2026-12-07 10:24:47 +0800"
---

# 1. ZeRO 系列

## 1.1. ZeRO1
 - **核心思路**：每个 rank 保存完整的模型参数和梯度，ranks 间切分 FP32 主权重和优化器状态 (e.g., Adam 一阶矩/二阶矩)。
 -
