---
title: "Training Techniques: ZeRO / FSDP / HSDP"
tags: ["Training", "CatchUp", "FSDP"]
updated: "2026-12-10 17:57:41 +0800"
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
# ``@contract`` 给 module 挂上 FSDPState，可用 fully_shard.state(module) 取
@contract(state_cls=FSDPState)
def fully_shard(module, *, mesh=None, reshard_after_forward=None,
                shard_placement_fn=None, mp_policy=MixedPrecisionPolicy(),
                offload_policy=OffloadPolicy(), ignored_params=None, dp_mesh_dims=None):
    """将一个或一组 nn.Module 及其下所有 submodules 定义为一个 FSDP unit。
    
    Args:
        mesh (Optional[DeviceMesh]): 一个把全局 rank 组织成 N 维数组的类，描述
            设备拓扑。例如，``(8,)`` 表示 8 卡 FSDP，``(2, 4) + 
            mesh_dim_names=("replicate", "shard")`` 表示 2 节点 ✕ 4 卡 HSDP，
            ``(4, 2) + mesh_dim_names=("dp", "tp")`` 表示按行每 2 卡一个 TP 
            group，按列每 4 卡一个 FSDP sub-mesh，``(2, 2, 2) + 
            mesh_dim_names=("pp", "dp", "tp")`` 表示每 4 卡一个 PP stage，每个 
            stage 内按行每 2 卡一个 TP group，按列每 2 卡一个 FSDP sub-mesh。

        reshard_after_forward (Optional[Union[bool, int]]): 描述 forward 后
            临时参数的释放/缓存策略，若为 True 则释放本 rank 所有临时参数，False 则
            保留，M 则本 rank 保留 1/M 份参数。

        dp_mesh_dims (Optional[DataParallelMeshDims]): 切换 mesh 的解释模式。
            不传时 mesh 整体就是 DP 网格 (1D=FSDP、2D=HSDP)；传了后 mesh 被当作
            完整 SPMD 网格 (含 TP、PP 等非 DP 维)，按名字抽取 DP 维。例如，给定 
            mesh=(2, 4)，mesh_dim_names=("dp", "tp")，先 parallelize_module(
            model, mesh["tp"]) 做 TP，此时参数为 DTensor(mesh=(2, 4), 
            placements=(Replicate(), Shard(0)))；再 fully_shard(model, 
            mesh=mesh, dp_mesh_dims=DataParallelMeshDims(shard=("dp",)))，
            沿 "dp" 维进行 FSDP sharding，参数为 DTensor(mesh=(2, 4), 
            placements=(Shard(0), Shard(0)))，即每个 rank 仅 1/8 的本地参数。
    """
    # 拒绝无 forward 的容器
    _validate_module(module, "fully_shard")
    # 用户不传 mesh 时，用默认进程组建一个覆盖全部 rank 的 1D DeviceMesh
    mesh = mesh or _init_default_mesh()
    _validate_mesh(mesh, dp_mesh_dims)
    mesh_info = _get_mesh_info(mesh, dp_mesh_dims)
    device = _get_device_from_mesh(mesh)
    # 若 reshard_after_forward 为 None，仅 non-root modules 设置为 True；
    # root module 即最外层那次 fully_shard 包住的、整个模型前向入口的模块。
    auto_reshard_after_forward = reshard_after_forward is None
    # 计算前向后 reshard 的目标 mesh
    post_forward_mesh_info = _get_post_forward_mesh_info(
        reshard_after_forward if not auto_reshard_after_forward else True, mesh_info)
    # arg_module: in-place 返回的输入 module；modules: root module tuple，
    # 单 module 输入时是 (module,)，list 输入时经 _get_root_modules 提取；
    # managed_modules (管辖 module 列表): 从 modules 出发 DFS 收集，遇嵌套 
    # fully_shard 子 module (已挂 FSDP state) 或 non-composable module 
    # (通过 replicate(module) 在 module registry 包含 replicate，和 
    # fully_shard 的参数管理方式互斥) 停止，再去掉参数全 ignored 的 module，
    # 从而划定本 unit 的参数归属边界；params: managed modules 直接持有、未被
    # ignored 且未被内层 unit 认领的参数列表，即本 unit 要 shard 的全部参数；
    # buffers: 相同方法收集的 buffer (e.g., 如 BatchNorm running_mean)，
    # 不分片，只在构造期随 params 一起搬到 device。
    arg_module, modules, managed_modules, params, buffers = _get_modules_and_states(
        module, device, ignored_params)
    state = fully_shard.state(modules[0])
    # 初始化本 module 的 FSDP state，_insert_module_state 挂到每个根模块；
    # 记录 device 和 mp_policy；注册 forward pre-hook (_pre_forward) 和
    # forward hook (_post_forward)，即运行时 unshard/reshard 的触发点；
    # fully_shard([a, b, ...]) 多 modules 时改走 _register_group_forward_hooks，
    # group 内最后一个 module forward 完成后才执行完整 post hook。
    state.init(modules, device, mp_policy, auto_reshard_after_forward)
    # 创建 FSDPParamGroup 并 append 到 state._fsdp_param_groups。内部 
    # _get_param_module_infos 建立参数 --> 所属子 module 的映射，对每个
    # 参数 new 一个 FSDPParam 进行分片 (e.g., dim-0 flatten --> 均分 + 
    # padding --> 1-D _sharded_param_data --> 去 padding 后包装成 
    # DTensor ---> DTensor 包成 nn.Parameter 换回 module.weight)。
    _init_param_group(state, params, modules, mesh_info, post_forward_mesh_info,
                      device, shard_placement_fn, mp_policy, offload_policy, ...)
    # 打 Dynamo 标记：torch.compile 据此识别 FSDP 管辖模块，走 orig_params 
    # 图处理路径，参数在图中保持 "每参数独立、原始 FQN (Fully Qualified Name，
    # 例如 encoder.layer1.weight)" 的形态，而非被打平。
    for m in managed_modules:
        m._is_fsdp_managed_module = True; m._fsdp_use_orig_params = True
    _apply_to_module(modules, cls_to_fsdp_cls, FSDPModule, "FSDP", _unimplemented_deepcopy)
    return arg_module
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
