---
title: "Training Techniques: ZeRO / FSDP / HSDP"
tags: ["Training", "CatchUp", "FSDP"]
updated: "2026-12-09 23:48:47 +0800"
---

# 1. ZeRO1

**核心思路**：**每个 rank 保存完整的模型参数和梯度**，**ranks 间切分 FP32 主权重和优化器状态** (e.g., Adam 一阶矩/二阶矩)。**梯度同步时跨 ranks allreduce**，每个 rank 获得完整梯度。Optimizer step 时，**各 rank 用梯度 (对应的部分) 和本地优化器状态更新本地 FP32 主权重**，**cast 到 FP16 再 allgather 完整 FP16/BF16 权重**。

# 2. ZeRO2

**核心思路**：在 ZeRO1 的基础上，**梯度也在 ranks 间切分保存**。**梯度同步时跨 ranks reduce-scatter**，每个 rank 获得本地所需的梯度。如图所示，共 N-1 步 ring 通信：第 0 步，rank i 将 shard i+1 (rank i+1 最终需要的) send 给 rank i-1，从 rank i+1 recv shard i+2 并累加；第 1 步，rank i 将累加后的 shard i+2 send 给 rank i-1，从 rank i+1 recv shard i+3 并累加；以此类推。Optimizer step 和 ZeRO1 一致。![梯度 reduce-scatter 逐 step 示意图](figures/150202-reduce-scatter.png#0.3)

# 3. ZeRO3/FSDP

**核心思路**：在 ZeRO2 的基础上，**将参与前反向计算的模型参数也分片保存**。在 layer i 前向或反向时，**跨 ranks allgather 使各 rank 获得 layer i 的完整参数**，计算各 rank 的 micro-batch，**再释放临时参数或按策略缓存** (e.g., Megatron 的 `reshard_after_forward=M` 表示每个 rank 持有 1/M 份参数)。

## 3.1. FSDP 的实现

在上述流程的基础上，**参数以`DTensor`分片的形式跨 ranks 切分**；**以`fully_shard(module)`构造 FSDP unit**，作为参数 allgather 和梯度 reduce-scatter 的最小单元，进行 **unit i 计算 + unit i+1 通信的 overlap**。

### 3.1.1. FSDP Unit 构造

FSDP 通过`fully_shard(module)`来定义一个 unit：

```python
@contract(state_cls=FSDPState)          # 给 module 挂上 1:1 的 FSDPState，可用 fully_shard.state(module) 取
def fully_shard(module, *, mesh=None, reshard_after_forward=None,
                shard_placement_fn=None, mp_policy=MixedPrecisionPolicy(),
                offload_policy=OffloadPolicy(), ignored_params=None, dp_mesh_dims=None):
    _validate_module(module, "fully_shard")                      # 拒绝无 forward 的容器
    mesh = mesh or _init_default_mesh()                          # 默认全局 1D mesh
    _validate_mesh(mesh, dp_mesh_dims)
    mesh_info = _get_mesh_info(mesh, dp_mesh_dims)               # 1D→FSDPMeshInfo；2D→HSDPMeshInfo；纯 replicate→DDPMeshInfo
    device = _get_device_from_mesh(mesh)
    auto_reshard_after_forward = reshard_after_forward is None   # None→先按 True 构造，lazy init 再把 root 改成 False
    post_forward_mesh_info = _get_post_forward_mesh_info(        # int M → 构造 M 卡子组的 HSDPMeshInfo
        reshard_after_forward if not auto_reshard_after_forward else True, mesh_info)
    arg_module, modules, managed_modules, params, buffers = _get_modules_and_states(
        module, device, ignored_params)
    state = fully_shard.state(modules[0])                        # contract 创建的 FSDPState
    state.init(modules, device, mp_policy, auto_reshard_after_forward)
    _init_param_group(state, params, modules, mesh_info, post_forward_mesh_info,
                      device, shard_placement_fn, mp_policy, offload_policy, ...)
    for m in managed_modules:                                    # Dynamo 标记
        m._is_fsdp_managed_module = True; m._fsdp_use_orig_params = True
    _apply_to_module(modules, cls_to_fsdp_cls, FSDPModule, "FSDP", _unimplemented_deepcopy)
    return arg_module                                            # in-place 返回
```

### 3.1.2. Copy-In 准备 All-Gather Inputs

TBD

### 3.1.3. 参数 All-Gather 和计算 Overlap

TBD

### 3.1.4. All-Gather 结果 Copy-Out + 去 Padding

TBD

### 3.1.5. Forward / Backward

TBD

### 3.1.6. 临时参数释放 / 按策略缓存

TBD

# References

 1. https://zhuanlan.zhihu.com/p/2102073145159168133
