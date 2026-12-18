---
title: "Training Techniques: ZeRO / FSDP / HSDP"
tags: ["Training", "CatchUp", "FSDP"]
updated: "2026-12-18 20:06:03 +0800"
---

# 1. ZeRO1

**核心思路**：**每个 rank 保存完整的模型参数和梯度**，**ranks 间切分 FP32 主权重和优化器状态** (e.g., Adam 一阶矩/二阶矩)。**梯度同步时跨 ranks allreduce**，每个 rank 获得完整梯度。Optimizer step 时，**各 rank 用梯度 (对应的部分) 和本地优化器状态更新本地 FP32 主权重**，**cast 到 FP16 再 allgather 完整 FP16/BF16 权重**。

# 2. ZeRO2

**核心思路**：在 ZeRO1 的基础上，**梯度也在 ranks 间切分保存**。**梯度同步时跨 ranks reduce-scatter**，每个 rank 获得本地所需的梯度。如图所示，共 N-1 步 ring 通信：第 0 步，rank i 将 shard i+1 (rank i+1 最终需要的) send 给 rank i-1，从 rank i+1 recv shard i+2 并累加；第 1 步，rank i 将累加后的 shard i+2 send 给 rank i-1，从 rank i+1 recv shard i+3 并累加；以此类推。Optimizer step 和 ZeRO1 一致。![梯度 reduce-scatter 逐 step 示意图](figures/150202-reduce-scatter.png#0.3)

# 3. ZeRO3/FSDP (Fully Sharded Data Parallel)

**核心思路**：在 ZeRO2 的基础上，**将参与前反向计算的模型参数也分片保存**。在 layer i 前向或反向时，**跨 ranks allgather 使各 rank 获得 layer i 的完整参数**，计算各 rank 的 micro-batch，**再释放临时参数或按策略缓存** (e.g., Megatron 的 `reshard_after_forward=M` 表示每个 rank 持有 1/M 份参数)。

## 3.1. FSDP 的实现

在上述流程的基础上，**参数以`DTensor`分片的形式跨 ranks 切分**；**以`fully_shard(module)`构造 FSDP unit**，作为参数 allgather 和梯度 reduce-scatter 的最小单元，进行 **unit i 计算 + unit i+1 通信的 overlap**。

### 3.1.1. FSDP Unit 构造

FSDP 通过`fully_shard(module)`来定义一个 unit：

```python
# torch/distributed/fsdp/_fully_shard/_fully_shard.py

# ``@contract`` 给 module 挂上 FSDPState，可用 fully_shard.state(module) 取
@contract(state_cls=FSDPState)
def fully_shard(module, *, mesh=None, reshard_after_forward=None,
                shard_placement_fn=None, mp_policy=MixedPrecisionPolicy(),
                offload_policy=OffloadPolicy(), ignored_params=None, dp_mesh_dims=None):
    """将一个或一组 nn.Module 及其下所有 submodules 定义为一个 FSDP unit。root 
    module 即最外层那次 fully_shard 包住的、整个模型前向入口的模块。FSDP2 的推荐做
    法是逐层分片，便于通信与计算重叠 (root 从每个 layer 变为 model，因为 model 第
    一个进 _root_pre_forward 的 _lazy_init 并设置 self._is_root = True)：

    Example::
        >>> for layer in model.layers:
        >>>     fully_shard(layer, mp_policy=mp_policy)
        >>> fully_shard(model, mp_policy=mp_policy)
    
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
    # 若 reshard_after_forward 为 None，仅 non-root modules 设置为 True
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

```python
# torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py

@torch.no_grad()
def _get_param_all_gather_inputs(
    fsdp_params: list[FSDPParam],
) -> list[list[torch.Tensor]]:
    # Intentionally try to run a fast-path that bypasses abstractions for the
    # common FSDP case of bf16/fp32 mixed precision in order to use foreach
    # copy for lower CPU overhead and more efficient copying in eager
    def use_foreach_copy(fsdp_param: FSDPParam) -> bool:
        return (
            fsdp_param.param_dtype is not None                    # 混合精度开启
            and not fsdp_param.offload_to_cpu                     # 非 CPU offload
            and not hasattr(fsdp_param._sharded_local_tensor, "fsdp_pre_all_gather")
            and not fsdp_param.needs_nonzero_dim_padding          # 无非零维 padding  
        )

    param_all_gather_inputs: list[list[torch.Tensor]] = [[] for _ in fsdp_params]
    foreach_copy_indices: list[int] = []
    foreach_copy_inputs: list[torch.Tensor] = []
    foreach_copy_input_numels: list[int] = []

    # 1st pass: for foreach-copy parameters, get inputs and metadata for the
    # foreach copy, and for the others, actually get their all-gather inputs
    for i, fsdp_param in enumerate(fsdp_params):
        if use_foreach_copy(fsdp_param):
            foreach_copy_indices.append(i)
            # 按参数当前状态选源分片：(1) SHARDED (常规)：_sharded_param_data，即 FP32 分片
            # 的 1-D flat 视图 (含 padding)；(2) SHARDED_POST_FORWARD (前向后已按更小 mesh 
            # reshard，通过设置 reshard_after_forward 为整数 M 实现，每个 rank 改为持有 
            # 1 / M 份参数)：取 post-forward 分片。
            all_gather_input = (
                fsdp_param._sharded_param_data
                if fsdp_param.sharded_state == ShardedState.SHARDED
                else cast(torch.Tensor, fsdp_param._sharded_post_forward_param_data)
            )
            foreach_copy_inputs.append(all_gather_input)
            foreach_copy_input_numels.append(all_gather_input.numel())
        else:
            # 直接调 FSDPParam.all_gather_inputs property 触发扩展变换 (tensor subclass 
            # (如量化参数) 自带 pre-all-gather 变换)、CPU offload H2D 拷贝、非零维 sharding 
            # 的 padding (顺带 cast 到 param_dtype)、逐参数显式 cast (每个参数一个 kernel)。
            param_all_gather_inputs[i] = fsdp_param.all_gather_inputs

    # 2nd pass: use foreach copy to compute the remaining all-gather inputs
    if foreach_copy_inputs:
        # 从第一个 fast-path param 分片获取 dtype 和 device，分配一个 param_dtype 
        # 的一维大 buffer，大小等于所有 fast-path param 分片元素数之和。
        fsdp_param_0 = fsdp_params[foreach_copy_indices[0]]
        param_dtype, device = fsdp_param_0.param_dtype, fsdp_param_0.device
        flat_foreach_copy_input = torch.empty(
            (sum(foreach_copy_input_numels),), device=device, dtype=param_dtype
        )
        # 把大 buffer 按各 param 分片的元素数切分 (视图操作，无实际拷贝)
        splits = torch.split(flat_foreach_copy_input, foreach_copy_input_numels)
        # 调用 torch foreach copy 进行 FP32 分片 --> param_dtype buffer 的批量拷贝。
        # _foreach_copy_ 沿用 copy_ 的语义 (拷贝 + 隐式 dtype 转换)，但所有参数合并成 
        # 一次 multi-tensor-apply kernel。
        torch._foreach_copy_(splits, foreach_copy_inputs)
        # 更新各 fast-path param 的 allgather inputs
        for i, split in zip(foreach_copy_indices, splits):
            param_all_gather_inputs[i] = [split]

    return param_all_gather_inputs
```

### 3.1.3. 参数 All-Gather 和计算 Overlap

Copy-in 和 allgather 分别使用两个独立的 CUDA stream，从而和计算 stream overlap。

```python
# torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py

@torch.no_grad()
def foreach_all_gather(
    fsdp_params: list[FSDPParam],
    group: dist.ProcessGroup,
    async_op: bool,
    all_gather_copy_in_stream: torch.Stream,
    all_gather_stream: torch.Stream,
    device: torch.device,
    all_gather_comm: AllGather,
) -> AllGatherResult | None:
    ...
    with device_handle.stream(all_gather_copy_in_stream):
        # 进入 copy-in stream，获取该 rank 上 param allgather 的 inputs
        param_all_gather_inputs = _get_param_all_gather_inputs(fsdp_params)
        (
            param_all_gather_input_dtypes,
            param_all_gather_input_numels,
            dtype,
        ) = _get_all_gather_input_metadatas(param_all_gather_inputs)
        # 把"每参数一个列表"拍平成单一列表
        if dtype == torch.uint8:
            all_gather_inputs = [
                t.view(torch.uint8) for ts in param_all_gather_inputs for t in ts
            ]
        else:
            all_gather_inputs = [*chain.from_iterable(param_all_gather_inputs)]
        inp_split_sizes = [t.numel() for t in all_gather_inputs]
        all_gather_input_numel = sum(inp_split_sizes)
        # 分配 allgather output 的 1-D flat buffer，长度等于本 rank 元素数 × world_size。
        # 经 all_gather_comm.allocate (all_gather_comm FSDPParamGroup 初始化时绑定为 
        # DefaultAllGather()，其继承自 DefaultAllocMixin 和 AllGather) 分配而非直接 
        # torch.empty() (本地 cache allocator 分配，需要经：用户 buffer --> NCCL staging 
        # buffer --> NVLink P2P GPU 间通信 / RDMA 跨机传输)。这是为了利用：
        #  (1) NCCL user buffer registration：可原地读写，省掉 staging buffer 拷贝；
        #  (2) 对称显存池 symmetric memory：NVLink P2P 场景，symm_mem 池分配的显存经过
        #      rendezvous（symm_mem.rendezvous(output_tensor, group=...)，交换各 rank 
        #      的内存句柄、建立映射）后，所有 rank 在相同偏移处看到同一块逻辑 buffer，每个 rank 
        #      可以用 P2P store 直接写对端的显存 (省掉本地 staging buffer 写入，支持 NVLink 
        #      SHARP (第三代 NVSwitch 交换芯片开始提供) 一对多组播，发送方向组播地址写一份，
        #      NVSwitch 在转发时将其同时排入组播组内所有目标端口的输出队列)。
        all_gather_output = all_gather_comm.allocate(
            (all_gather_input_numel * world_size,), dtype=dtype, device=device
        )
        # 该函数内部进行 all_gather_input = all_gather_output.narrow(0, 
        # all_gather_input_numel * rank, all_gather_input_numel)，将输入构建为输出 
        # 的一个 narrow 视图，不分配任何新显存。
        all_gather_input, all_gather_output = torch.ops.fsdp.all_gather_copy_in(
            all_gather_inputs,
            all_gather_output,
            inp_split_sizes,
            all_gather_input_numel,
            rank,
        )
        del param_all_gather_inputs
    # allgather stream 等待 copy-in stream 完成 (有数据依赖)，不阻塞 host
    all_gather_stream.wait_stream(all_gather_copy_in_stream)
    with device_handle.stream(all_gather_stream):
        # 在 allgather stream 上进行 sync/async allgather 通信
        all_gather_work = all_gather_comm(
            output_tensor=all_gather_output,
            input_tensor=all_gather_input,
            group=group,
            async_op=async_op,
        )
        all_gather_event = all_gather_stream.record_event()   # 标识完成的 event
        return AllGatherResult(
            all_gather_output,
            all_gather_event,
            all_gather_work,    # work.wait() 标志 join 并 c10d 层收尾，work 同时支持错误上报
            param_all_gather_input_dtypes,
            param_all_gather_input_numels,
            inp_split_sizes,
        )

```

### 3.1.4. All-Gather 结果 Copy-Out + 去 Padding

```python
# torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py

@torch.no_grad()
def foreach_all_gather_copy_out(
    all_gather_result: AllGatherResult,
    fsdp_params: list[FSDPParam],
    group: dist.ProcessGroup,
    *,
    all_gather_output_fn: Callable = _default_all_gather_output_fn,
) -> None:
    # 等待 allgather 通信完成
    _wait_all_gather(all_gather_result)
    all_gather_output = all_gather_result.all_gather_output
    device, world_size = all_gather_output.device, group.size()
    outputs: list[torch.Tensor] = []
    outer_sizes: list[int] = []
    # 逐参数准备输出 buffer
    for fsdp_param, numels, dtypes in zip(
        fsdp_params,
        all_gather_result.param_all_gather_input_numels,
        all_gather_result.param_all_gather_input_dtypes,
    ):
        fsdp_param.init_all_gather_outputs(numels, dtypes, world_size, device)
        fsdp_param.alloc_all_gather_outputs()
        outputs.extend(fsdp_param.all_gather_outputs)
        for layout in fsdp_param.all_gather_output_layouts:
            outer_sizes.append(layout.outer_size)
    if all_gather_output.numel() == 0:
        return  # nothing was gathered
    non_inference_outputs = tuple([t for t in outputs if not t.is_inference()])
    # Views share their base's version counter
    with torch.autograd._unsafe_preserve_version_counter(non_inference_outputs):
        # See Note [All-gather output fn]
        # 在这里进行去 padding，copy-out 在把 rank-major 数据写回各参数 buffer 时一并 
        # 完成 padding 去除：(1) Shard(0)：padding 落在尾部（末几个 rank 的块里），
        # 去 padding 等价于取前缀视图。举例来说，A(5,3) 按 4 卡切 Shard(0)：5 行分成
        # 2/2/1/0，每卡补齐到 2 行，gather 出来是 24 个元素而非 15 个。那这里前缀视图
        # 就是 output[:15].view(5,3)。这个过程是零拷贝的；(2) Shard(i>0)：padding 
        # 嵌在每行块序列内部，如 C(2,5) 的 2/2/1/0 列分片，去 padding 等价于 
        # drops_padding 路径，即逐行只拷有效元素。
        all_gather_output_fn(
            all_gather_output,
            outputs,
            split_sizes=all_gather_result.all_gather_input_split_sizes,
            outer_sizes=outer_sizes,
            world_size=world_size,
        )
```

### 3.1.5. Forward / Backward

1. **Forward + backward hooks 注册**：

   在`fully_shard(module)`通过`state.init(modules, device, mp_policy, auto_reshard_after_forward)`为`modules`注册 forward hooks：

   ```python
   # torch/distributed/fsdp/_fully_shard/_fsdp_state.py

   class FSDPState(_State):
       ...
       # Define a separate init since `__init__` is called in the contract
       def init(
           self,
           modules: tuple[nn.Module, ...],
           device: torch.device,
           mp_policy: MixedPrecisionPolicy,
           auto_reshard_after_forward: bool,
       ) -> None:
           # 把本 state 登记到本次 fully_shard 直接作用的每个 module 上
           for module in modules:
               _insert_module_state(module, self)
           self._modules = modules
           self._device = device
           self._device_handle = _get_device_handle(device.type)
           self._mp_policy = replace(mp_policy, param_dtype_override_fn=None)
           self._auto_reshard_after_forward = auto_reshard_after_forward
           if len(modules) == 1:
               # 注册单 module pre/post forward hook
               self._pre_forward_hook_handle = modules[0].register_forward_pre_hook(
                   self._pre_forward, prepend=True, with_kwargs=True
               )
               self._post_forward_hook_handle = modules[0].register_forward_hook(
                   self._post_forward, prepend=False
               )
           else:
               # 多 modules 给每个 module 分别挂 pre/post forward hook，
               # pre-hook 首次触发时填满 _modules_to_run_forward，post-hook 
               # 每触发一次移除一个 module，清空后执行完整的 _post_forward 
               # (reshard + 挂反向 hook)。
               hook_handle = _register_group_forward_hooks(
                   modules,
                   self._pre_forward,
                   self._post_forward,
                   self._modules_to_run_forward,
                   self._cast_output_dtype,
               )
               self._pre_forward_hook_handle = hook_handle
               self._post_forward_hook_handle = hook_handle
   ```

2. **Pre-forward 操作**：

   ```python
   # torch/distributed/fsdp/_fully_shard/_fsdp_state.py

   class FSDPState(_State):
       ...
       @_dynamo_disable      # 不进编译图，eager 执行
       def _pre_forward(
           self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
       ) -> tuple[tuple[Any, ...], dict[str, Any]]:
           if (
               self._state_ctx.gradient_reduction_pending
               or self._comm_ctx.active_gradient_reduction is not None
           ):
               raise RuntimeError(
                   "The previous gradient reduction must be waited on before forward"
               )
           
           # Backward 时 activation checkpoint replay forward 时进行参数 unshard
           # When composing with module-hook-based activation checkpointing, the
           # pre-backward hook is responsible for the unshard
           if self._training_state == TrainingState.PRE_BACKWARD:
               with _spmd_no_typecheck():
                   # With nested FSDP and multiple forward passes before backward,
                   # the params might have been resharded by a previous post_backward.
                   # We need to ensure params are unsharded for AC recomputation.
                   for fsdp_param_group in self._fsdp_param_groups:
                       if not fsdp_param_group.is_unsharded:
                           fsdp_param_group.unshard()
                           fsdp_param_group.wait_for_unshard()
               return self._cast_forward_inputs(args, kwargs)

           # With grouped ``fully_shard([a, b, ...])`` the pre-hook fires per
           # module (so ``cast_forward_inputs`` and ``fsdp_param_group.pre_forward``
           # run for each). Root setup and forward prefetch are one-shot, gated
           # on the first module's entry.
           with _spmd_no_typecheck():
               state_first_in_pass = self._training_state != TrainingState.FORWARD
               self._training_state = TrainingState.FORWARD
               if state_first_in_pass:
                   # 若本 FSDPState 是所有 states 中首个进 forward 的 state 
                   # (注意，fully_shard([a, b, ...]) 时多个 modules 共享同一个
                   # FSDP state，但每个 module 都单独触发 pre-hook)，自动成为 
                   # root state 并调用 root pre forward 进行 _lazy_init：建 
                   # stream、所有子 states 共享 state_ctx 和 comm_ctx、通信流
                   # 计算 stream 和优化器 event 对齐、输入搬到 device 等操作。
                   args, kwargs = self._root_pre_forward(module, args, kwargs)
           args, kwargs = self._cast_forward_inputs(args, kwargs)
           # 对每个 FSDPParamGroup 执行如下操作：(1) group.unshard() 进行 copy-in 
           # 和参数 allgather；(2) group.wait_for_unshard() 等待 allgather event
           # 完成、copy-out + 去 padding 获得 unsharded 参数；(3) 
           # _register_post_backward_hook(args, kwargs) 给 forward 输入挂 
           # RegisterPostBackwardFunction，backward 时触发 param_group.post_backward()
           # 在 group 内部进行梯度 reduce-scatter。
           for fsdp_param_group in self._fsdp_param_groups:
               args, kwargs = fsdp_param_group.pre_forward(module, args, kwargs)
           # 若本 FSDPState 第一次进 forward，对 _states_to_forward_prefetch 
           # 列表里的后续 states (即 FSDP unit) 按 forward 顺序 launch unshard，
           # 实现当前 FSDP unit 计算和后续 FSDP units allgather 的 overlap。
           with _spmd_no_typecheck():
               if state_first_in_pass:
                   for fsdp_state in self._states_to_forward_prefetch:
                       # Forward order (not reversed) to match forward execution
                       # order; contrast with reversed() in _pre_backward.
                       for target_param_group in fsdp_state._fsdp_param_groups:
                           FSDPParamGroup._prefetch_unshard(target_param_group, "forward")
               return args, kwargs

   ```

   Pre-forward (`_root_pre_forward()/_lazy_init()`) 后**一个 FSDPStateContext 下包括多个 FSDP states** (包括一个 root state)，**一个 FSDP state 管理一或多个 param groups**，**通常情况下一个 FSDP state 对应一个 FSDPParamGroup** (通过`fully_shard(block)`，多个 modules 也可以共享一个 FSDPParamGroup，即`fully_shard([module_a, module_b, module_c])`)；一些情况下**一个 FSDP unit 也可以包含多个 FSDPParamGroups** (e.g., MoE 中通过 shard_placement_fn 为 attention parameters 和 expert parameters 指定不同的 device mesh / 通信组)，因为 **FSDPParamGroup 本质上是通信管理单位**：

   ![多个 FSDP states 共享同一个 context 的示意图](figures/162032-fsdp-shared-context.svg#0.3)

3. **Post-forward 操作**:

   ```python
   @_dynamo_disable
    def _post_forward(self, module: nn.Module, input: Any, output: Any) -> Any:
        with _spmd_no_typecheck():
            # When composing with module-hook-based activation checkpointing, the
            # post-backward hook is responsible for the reshard
            if self._training_state == TrainingState.PRE_BACKWARD:
                # Backward 时 activation checkpoint replay forward 时，直接返回；
                # 参数不在这里 reshard 且不需要重复挂 backward hook，因为 backward 
                # 要用它们计算梯度，再由 post-backward hook 进行 reshard。
                return self._cast_output_dtype(output)
            
            # 每个参数组：(1) 按 reshard_after_forward 处理参数；(2) 把自己 append
            # 进 comm_ctx.post_forward_order 用作 _backward_prefetch 逆序预取。
            for fsdp_param_group in self._fsdp_param_groups:
                output = fsdp_param_group.post_forward(module, input, output)
            
            # 给所有 requires_grad 的 output tensors 挂 pre-backward hook
            output = self._register_pre_backward_hook(output)
            # 当前 FSDP state forward 结束，回到 idle 状态等待 backward
            self._training_state = TrainingState.IDLE
            
            # 仅本轮 forward 的 root 执行
            if self._state_ctx.iter_forward_root is self:
                # 处理组内部分 modules 没 forward 的情况
                output = self._force_complete_incomplete_states(output)
                # 释放为 copy-in overlap 保活的最后一个 all-gather 输出
                # Free the last result retained for forward copy-in overlap; see
                # [Note: Overlapping all-gather copy-in and all-gather].
                self._comm_ctx.release_all_gather_state_for_comm_reuse()
                self._state_ctx.iter_forward_root = None
            return self._cast_output_dtype(output)

   ```

4. **Pre-backward 操作**：

   ```python
   @_dynamo_disable
    def _pre_backward(self, grad: torch.Tensor) -> torch.Tensor:
        with _spmd_no_typecheck():
            self._training_state = TrainingState.PRE_BACKWARD
            # 注册 root 的 post-backward callback，等到当前 FSDP state 内所有
            # modules 都执行完反向后再调用，当前 state 仅注册一次。
            self._register_root_post_backward_final_callback()
            default_prefetch = len(self._states_to_backward_prefetch) == 0
            # 对本 state 管理的每个 param group 调用 pre_backward，进行 unshard
            # 并立即 wait (因为参数马上就要用)。
            for fsdp_param_group in self._fsdp_param_groups:
                fsdp_param_group.pre_backward(default_prefetch)
            # 跨 state 显式预取 (根据预定义好的 _states_to_backward_prefetch)，
            # 对每个目标 state 的 param groups 逆序遍历。
            for fsdp_state in self._states_to_backward_prefetch:
                # Reverse so higher-indexed groups are prefetched first,
                # matching backward execution order (reverse of forward).
                for target_param_group in reversed(fsdp_state._fsdp_param_groups):
                    FSDPParamGroup._prefetch_unshard(target_param_group, "backward")
            return grad
   ```

5. **Post-backward 操作**：

   ```python
   @_dynamo_disable
    def _root_post_backward_final_callback(self) -> None:
        # 该函数由 _register_root_post_backward_final_callback 经 
        # Variable._execution_engine.queue_callback 挂载 (torch.autograd.Variable 
        # 的 Variable._execution_engine 是 autograd 反向执行引擎的 Python 层句柄，底
        # 层是 C++ 的 torch::autograd::Engine)，在本次 backward 的全部 node 执行完后
        # 才调用，所有 AccumulateGrad (requires_grad=True 的 leaf node)、
        # RegisterPostBackwardFunction.backward (pre_forward 里 unshard 完成后调
        # 用 _register_post_backward_hook 挂到 forward 输入上) 已结束。
        
        logger.debug("FSDP::root_post_backward")
        with torch.profiler.record_function("FSDP::root_post_backward_callback"):
            manual_finalization = self._state_ctx.manual_backward_finalization_active
            if manual_finalization is None:
                raise AssertionError(
                    "Expected manual backward finalization mode to be set"
                )
            
            # iter_forward_root 用于记录本轮 forward 中承担 iteration-level root 
            # 职责的 FSDP state。在 chunked loss 场景下，用户可能只单独调用某个内部 
            # module，而不是完整地执行整个模型或整个 FSDP module group。此时，某个 
            # inner FSDP state 可能成为本轮的 iter_forward_root，但由于 grouped 
            # forward 没有完整执行，正常的 forward 收尾路径可能无法完成。因此，在 
            # backward 的最终 callback 中强制设置为 None。
            # Reset per-iteration state. With chunked loss, each standalone
            # per-chunk call repopulates an inner state's
            # ``_modules_to_run_forward`` (and claims ``iter_forward_root``)
            # but the group post-hook never empties it because not all
            # modules run; clear both here so the next iteration starts
            # fresh.
            self._state_ctx.iter_forward_root = None

            # 遍历所有 states (在 root _lazy_init 中共享 context)
            for state in self._state_ctx.all_states:
                # 清空 _modules_to_run_forward 残留 (fully_shard([a, b, ...]) 
                # 时记录本次前向 group 内还有哪些 modules 没跑)。
                state._modules_to_run_forward.clear()

                # 同一个 FSDP state 下的多个 parameter groups 共享部分 
                # reduce-scatter (RS) 通信状态，但只需要最后一个 group 执行 wait 
                # (对之前 state 的 reduce-scatter 进行 stream 依赖等待) 和 clear
                # (清除之前 state 遗留的 reduce-scatter 通信状态及相关 buffer 引用) 
                # 操作。注意，最后一个 group 在 backward 中第一个执行，并不会销毁 
                # reduce-scatter stream 或 process group，后续 groups 正常 RS。
                # Reverse so that the last param group (which gates the
                # reduce-scatter wait/clear) fires first, matching the
                # autograd backward order and preserving RS overlap for
                # per-param-mesh modules whose inputs lack gradients.
                for fsdp_param_group in reversed(state._fsdp_param_groups):
                    if fsdp_param_group._training_state != TrainingState.POST_BACKWARD:
                        # 该 parameter group 尚未执行 FSDP 层面的 post-backward 
                        # 处理 RegisterPostBackwardFunction.backward (但其 
                        # parameter gradients 可能已经由 autograd 计算并累积完成)。
                        # 典型原因是前向输入 requires_grad=False，梯度图没穿过输入端的 
                        # Function (见下面的 case#1 分析)。
                        if manual_finalization and fsdp_param_group.reduce_grads:
                            # 当前 parameter group 还有待处理的 post-backward 工作，
                            # 需要在后续的 manual finalization 流程中完成。
                            fsdp_param_group._post_backward_pending = True
                        else:
                            # 立即补跑 post_backward，涉及以下工作：(1) 设置 
                            # TrainingState.POST_BACKWARD；(2) 根据 reduce_grads 
                            # 决定是否执行 gradient reduce；(3) 收集 unsharded 
                            # parameters 的 gradients 并清理原引用 
                            # (fsdp_param.unsharded_param.grad)；(4) 根据配置进行 
                            # parameter reshard；(5) 发起 gradient reduce-scatter，
                            # 并将通信 buffer 等保存为 ReduceScatterState (见下面的 
                            # case#2 分析) 管理梯度通信相关的 stream、event 和 
                            # tensor 生命周期。
                            # 为什么 reduce_grads=False 时也要调用 post_backward()？
                            # 在梯度累积场景中，可能暂时关闭 gradient synchronization，
                            # 此时虽然不需要立即进行 reduce-scatter，但仍可能需要执行 
                            # parameter reshard、保存或累积梯度，以及相关状态管理。
                            # Run post-backward in case forward inputs did not require
                            # gradient so the autograd backward did not run
                            fsdp_param_group.post_backward()
                    # 该 param group 不再处于本轮 forward/backward 的活动训练状态中
                    fsdp_param_group._training_state = TrainingState.IDLE
                # 共享 context 中的所有 states 和 parameter groups 都完成了本轮 
                # backward 的逻辑状态重置。
                state._training_state = TrainingState.IDLE
            if self._state_ctx.is_last_backward and not manual_finalization:
                # 若最后一次 backward 且由 FSDP 自动执行最终收尾，等待梯度归约并完成收 
                # 尾。这个函数及其内部调用链主要负责等待相关梯度通信、完成 param group
                # 的 finalization，并清理 iteration-level 通信状态。
                self.wait_for_gradient_reduction()
            else:
                # 非最终 backward 的资源清理：partial grouped forward 可能导致最后
                # 一次 all-gather 的结果一直被保留到 backward 阶段，例如  
                # fully_shard([a, b, c])，假设 chunked loss 中只 forward 
                # a 就 loss.backward()，就不会触发 group-level post-forward；与此
                # 同时，如果没有后续 all-gather 触发旧通信状态的回收，comm_ctx 就可能
                # 一直持有最后一次 all-gather output buffer 的引用。此时本次 
                # autograd GraphTask 已经执行结束，可以对这些残留状态进行兜底处理。
                # A partial grouped forward can retain the last all-gather result
                # until backward. Release it at every non-finalized boundary so
                # gradient accumulation does not retain the buffer.
                self._comm_ctx.release_all_gather_state_on_current_stream()
            self._state_ctx.post_backward_final_callback_queued = False
   ```

   **Case#1**：输入 tensor `RegisterPostBackwardFunction`和权重`AccumulateGrad`在 autograd 的执行路径，以及 root callback 兜底处理 post-backward (`weight.requires_grad == True`)：

   ![情况 A：输入 requires_grad=True](figures/164838-post-backward-case1.svg#0.3) ![情况 B：输入 requires_grad=False，但 autograd 仍然会计算 weight gradient](figures/164906-post-backward-case2.svg#0.3)

   如果没有 root callback 的兜底处理，这些已经计算出来的 unsharded gradients 就可能没有经过正常的 FSDP 梯度归约和资源收尾流程。

   **Case#2**：在 param group `post_backward()`调用`foreach_reduce()`进行梯度 gradient reduce-scatter 后，需要将通信 buffer 等保存为`ReduceScatterState`，其中`reduce_buffers`**用于管理异步 reduce-scatter 通信相关 tensor 的生命周期**，而不是作为 FP32 main weights 的持久梯度累积 buffer。

   ```python
   self.comm_ctx.reduce_scatter_states.append(
       ReduceScatterState(
           reduce_buffers,                         # 持有需要延长生命周期的通信 buffer
           reduce_scatter_event,                   # 相关 RS 操作的完成位置
           self.device_handle.current_stream(),    # 提交归约时的当前 stream
           self,                                   # 所属的 FSDPParamGroup
       )
   )
   ```

   **需要保留的原因是，reduce-scatter 是异步提交到 CUDA stream 上执行的**。假设`foreach_reduce()`内部创建了通信 buffer，当`foreach_reduce()`返回时，GPU 上的 reduce-scatter 可能仍在执行，仍然需要访问这些 buffer：

   ![异步 reduce-scatter 通信相关 tensor 的生命周期管理](figures/130743-async-rs.svg#0.3)

   因此，FSDP 显式保存这些 buffer，直到后续建立必要的 stream 同步依赖，再清除相关引用。**后续的 RS wait/clear 逻辑负责协调这些资源的安全释放** (param group `post_backward()`内进行 wait/clear)。

### 3.1.6. 临时参数释放 / 按策略缓存

Reshard **按 FSDP state 粒度触发，按 param group 粒度执行** (grouped forward hooks 判断 state 的`modules_to_run`为空时才调用`FSDPState._post_forward() --> FSDPParamGroup.post_forward() --> FSDPParamGroup.reshard()`)，再到每个 FSDPParam 的实现 (`for fsdp_param in self.fsdp_params: fsdp_param.to_sharded()`)。

```python
# torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py

class FSDPParamGroup:
    """This class represents a parameter group to communicate together."""
    ...
    @_disable_functorch_if_active
    def reshard(self):
        if self._training_state == TrainingState.FORWARD:
            if not self._reshard_after_forward:
                # 保留完整参数，实现缓存
                return
            if self._use_post_forward_mesh:
                # 部分 reshard，缓存新的参数分片：逐 param 调用 
                # FSDPParam.to_sharded_post_forward()，计算新的分片大小，从完整参数
                # 中截取并复制分片 (.clone() 分配独立 storage)，将复制出的数据调整为正
                # 确的 shape 和 stride，封装成 DTensor 和 nn.Parameter，然后替换 
                # module 的临时参数分片 (self._setattr_on_modules() 替换 
                # nn.Module._parameters 字典中原有参数对应的对象引用)，释放完整参数相 
                # 关的 storage (见下面的 case#1 分析)。
                self._to_sharded_post_forward()
                self._reshard_after_forward_event = self.device_handle.Event()
                if self._reshard_after_forward_event is not None:
                    self._reshard_after_forward_event.record()
                return

        # 恢复原始分片状态，释放完整参数：逐 param 调用 FSDPParam.to_sharded()，其中
        # free_unsharded_param() 内对 self.all_gather_outputs (forward 用的
        # _unsharded_param 通常直接共享 all_gather_outputs[0] 的 storage) 和
        # self._unsharded_inner_tensors (自定义 Tensor Subclass 构造 
        # _unsharded_param 时需要管理的内部 tensors，例如 FP8 数据和 scale) 进行逐
        # tensor free_storage(tensor)，底层 tensor.untyped_storage().resize_(0)
        # 释放完整参数占用的 storage，而不是销毁整个 Tensor 对象。后续 unshard 时可以
        # 重新分配 storage。注意，_unsharded_param 的 storage 是独立于各 rank FP32 
        # 主权重分片的 storage 的，其释放不会影响该 rank FP32 主权重的 storage。
        self._to_sharded()
```

   **Case#1**：partial reshard，缓存新的参数分片的一个例子：8 个 ranks，reshard_after_forward=4，假设原始参数被划分为 W0-W7 八个分片。

   ![Partial reshard 为新的参数分片的示意图](figures/152246-reshard.svg#0.3)

   Backward 时只需要在各自的 4-rank group 内执行 all-gather。假设 mesh 按 rank 顺序排列且均匀分片。在`FSDPParamGroup.pre_backward()`中调用`unshard()`时：(1) **根据`SHARDED_POST_FORWARD`状态选择较小的 post-forward mesh** (上述例子中即 4-rank group)；(2) 使用 _sharded_post_forward_param_data 作为 allgather 输入；(3) allgather 恢复完整参数 _unsharded_param；(4) 释放临时 post-forward 分片；(5) backward 计算。

   **本质上是一种以额外显存换取更低 backward 通信开销的参数缓存策略**，一般的使用场景是**在 backward 时避免跨节点 allgather**；代价是**每个 FSDP state 的临时分片会不断累积**，直到执行 backward unshard 后才释放，因此仅在有空余显存时才使用：

   ![Partial reshard 在 backward 时避免跨节点 allgather](figures/153133-partial-reshard-save-com.svg#0.3)

# 4. HSDP (Hybrid Sharded Data Parallel)

**核心思路**：将 Data Parallel 划分为两个维度，参数 all-gather 等大通信量的通信限制在高互联带宽的节点内，节点间仅梯度 allreduce：
 - **Shard dimension**：通常在节点内，走 FSDP 对参数、梯度、优化器状态进行分片，前向参数 all-gather，反向梯度 reduce-scatter。
 - **Replicate dimension**：通常在节点间，走 DDP 对参数、主权重、优化器状态进行复制，反向梯度 all-reduce 后更新。

![HSDP 示意图 (2 nodes，每 node 4 GPUs，每 node 持有完整参数，同列 ranks 参数分片相同)](figures/171228-hsdp.svg#0.3)

## 4.1. HSDP 的使用方法

FSDP 通过二维 DeviceMesh 启用 HSDP：

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

# 默认二维 mesh 的 DTensor placement 为：(Replicate(), Shard(0))
mesh = init_device_mesh(
    "cuda",
    (2, 4),
    mesh_dim_names=("replicate", "shard"),
)

for block in model.layers:
    fully_shard(block, mesh=mesh)

fully_shard(model, mesh=mesh)
```

## 4.2. HSDP 的相关实现

### 4.2.1. Mesh 初始化

`_fsdp_init.py`根据 mesh 的维度选择对应的数据并行配置：

```python
if mesh.ndim == 1:
    return FSDPMeshInfo(mesh, shard_mesh_dim=0)
elif mesh.ndim == 2:
    return HSDPMeshInfo(
        mesh, shard_mesh_dim=1, replicate_mesh_dim=0
    )
```

`_fsdp_common.py`定义 HSDP 的 mesh 配置类`HSDPMeshInfo` (用来扩展`FSDPParamGroup`的通信行为)，同时继承 FSDP 和 DDP 的 mesh 配置类 (`class HSDPMeshInfo(FSDPMeshInfo, DDPMeshInfo):`)，因此同时具有 FSDP 和 DDP 的通信组信息：

| 成员 | 作用 | 
| :--- | :---: |
| `shard_mesh_size` | 分片组大小 |
| `shard_mesh_rank` | 当前 rank 在分片组中的编号 | 
| `shard_process_group` | 参数 AG、梯度 RS 使用的通信组（默认） | 
| `replicate_mesh_size` | 	复制组大小 | 
| `replicate_mesh_rank` | 当前 rank 在复制组中的编号 | 
| `replicate_process_group` | 梯度 AR 使用的通信组 | 

### 4.2.2. 参数生命周期

HSDP 基本**复用 FSDP 的参数生命周期，核心差异在`post_backward()`的梯度规约**：

 - **Pre-forward**：**节点内 allgather** 获得 unsharded 参数；
 - **Forward：使用** unsharded 参数进行前向计算；
 - **Post-forward**：按`reshard_after_forward`策略释放或缓存临时参数；
 - **Pre-backward**：必要时再次执行**节点内 allgather**；
 - **Backward**：autograd 计算 unsharded gradients；
 - (核心差异) **Post-backward**：参数 reshard，**梯度节点内 RS + 节点间 AR**；
 - **Optimizer step**：更新本地 FP32 主权重分片。

### 4.2.3. 两阶段梯度规约

在`FSDPParamGroup.post_backward()`中调用`foreach_reduce()`，同时传入 reduce-scatter group 和 all-reduce group (因为`HSDPMeshInfo`继承自`DDPMeshInfo`而额外获得)：

```python
foreach_reduce(
    ...,
    reduce_scatter_group=...,
    all_reduce_group=all_reduce_pg,
    all_reduce_stream=self.comm_ctx.all_reduce_stream,
    all_reduce_grads=self.all_reduce_grads,
    partial_reduce_output=self._partial_reduce_output,
    ...
)
```

`foreach_reduce()`的核心通信逻辑如下：

```python
# Phase 1: 节点内 reduce-scatter
reduce_scatter(
    reduce_output,
    reduce_scatter_input,
    group=reduce_scatter_group,
)

# Phase 2: 节点间 all-reduce
if all_reduce_group is not None:
    all_reduce_stream.wait_stream(reduce_scatter_stream)

    with device_handle.stream(all_reduce_stream):
        dist.all_reduce(
            reduce_output,
            group=all_reduce_group,
            op=all_reduce_op,
        )
```

注意，all-reduce 的输入就是 reduce-scatter 的输出`reduce_output`，因此**跨节点传输的是已经分片的梯度，而不是完整梯度**。如下例所示，节点内梯度 reduce-scatter 发生在两个 reduce-scatter group 内 (e.g., rank `[0, 1, 2, 3]`)，节点间 all-reduce 发生在四个 all-reduce group 内 (e.g., rank `[0, 4]`)：

![HSDP 两阶段梯度规约示意图](figures/194903-hsdp-reduce.svg#0.3)

### 4.2.4. 通信-计算 Overlap

HSDP 在 FSDP 的通信 streams 基础上，额外使用 all_reduce_stream，核心机制包括：

 - `all_reduce_stream.wait_stream(reduce_scatter_stream)`：保证同一 parameter group 的 AR 在 RS 之后执行；
 - `RS/AR event`：记录通信完成位置；
 - `ReduceScatterState`、`AllReduceState`等相关状态：管理异步通信资源和 buffer 生命周期。
 - `finalize_backward()`、`wait_for_gradient_reduction()`：建立必要的完成依赖并完成通信收尾。

![HSDP 通信-计算 stream overlap 示意图](figures/195533-hsdp-comm.svg#0.3)

### 4.2.5. HSDP 特有的梯度累积优化

HSDP 支持**只执行节点内 RS，暂时关闭跨节点 AR** (`model.set_requires_all_reduce(False)`)：

对应`_fsdp_collectives.py`中的逻辑可概括为：

```python
if not all_reduce_grads:
    # 累积尚未执行 AR 的 RS 输出
    ...
    return ...
```

中间梯度分片累加到`FSDPParamGroup._partial_reduce_output`，**最后一次 microbatch backward 前恢复 AR**`model.set_requires_all_reduce(True)`执行跨节点 all-reduce。注意，autograd 在 backward 时，使用的是 allgather 后的完整参数，因此**计算出的参数梯度也是完整的**；在**只进行 reduce-scatter 时会将完整梯度转换为梯度分片** (对应每个 rank 的那部分)。



# References

 1. https://zhuanlan.zhihu.com/p/2102073145159168133
