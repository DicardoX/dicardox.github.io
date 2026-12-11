---
title: "Training Techniques: Mixed Precision Training"
tags: ["Training", "CatchUp", "MixedPrecision"]
updated: "2026-12-10 18:11:47 +0800"
---

# 1. 基础：浮点数据类型

## 1.1. 基本布局

任何二进制浮点数都由三段组成：`| S | E | M |`：

1. **符号**`S`：一位，0 为正、1 为负;
2. **指数**`E`：决定数的动态范围，即能表示多大、多小的数。实际存储时加了偏置`bias`，真实指数 = `E − bias`。注意，`bias = 2^(k-1) - 1`，其中`k`是指数位宽，这样`k`位无符号数能表示`0 ~ 2ᵏ−1`，减去`2^(k−1) − 1`后把真值平移进非负区间，位模式才能直接当整数排序 (i.e., 当作无符号整数，按照整数“高位优先”的特性 (`S` -> `E` -> `M`) 比较，例如 0.5/2.0 的指数分别为 -1/+1，按`bias`方案而非“负指数取补码”的方案时分别为`01111110 (126)`/`10000000 (128)`，和`0.5 < 2.0`的相对大小关系一致)。
3. **尾数**`M`：决定精度，即相邻两个可表示数之间的间隔多细。注意，下面规格化数里`1.M`里的`1`是隐含的，不占位。以`1.01`为例，第一个`1`等于`1 x 2^0 = 1`，第二个`0`等于`0 × 2^{-1} = 0`，第三个`1`等于`1 × 2^{-2} = 0.25`，最终合计`1 + 0 + 0.25 = 1.25`。例如，FP16 尾数 10 位 (有效 11 位，约 3~4 位十进制精度)，BF16 只有 7 位 (有效 8 位，约 2 位十进制精度)。

最终该数值的计算公式 (**规格化数**) 为：`(−1)^S × 2^{E − bias} × 1.M`

## 1.2. 相邻可表示数间距 (unit in the last place, ulp)

$\text{ulp}(x)$ 表示在$x$处相邻两个可表示浮点数之间的距离，随$x$变化。令 $p$ 为该浮点格式的有效尾数，$x$ 落在区间 $[2^e, \ 2^{e+1})$ 内 (即 $e = \lfloor \log_2 \lvert x \rvert \rfloor$)，则**同一区间内所有数共享相同的 ulp**：$\text{ulp}(x) = 2^{e-p+1}$。一些规律：

  - **$x$ 越大，$\text{ulp}(x)$ 越大**：例如 FP16 在 $[1024, 2048)$ 区间 $\text{ulp} = 2^{10-11+1} = 1$，可表示每个整数；在 $[2048, 4096)$ 区间 $\text{ulp} = 2^{11-11+1} = 2$，仅可表示偶数。

  - **绝对间距随量级指数增长，相对间距近似恒定**：相对间距 $\text{ulp}(x) / \lvert x \rvert \in (2^{-p}, 2^{-p + 1}]$。

  - **舍入误差上界**：最近舍入 $\leq \text{ulp}(x) / 2$，因此相对误差 $\leq 2^{-p}$ (unit roundoff)。


## 1.3. 不同格式的位数对比

| 格式 | 符号位数 | 指数位数 | 尾数位数 | 
| :--- | :---: | ---: | ---: |
| FP64 | 1 | 11 | 52 |
| FP32 | 1 | 8 | 23 |
| TF32 | 1 | 8 | 10 |
| BF16 | 1 | 8 | 7 |
| FP16 | 1 | 5 | 10 |
| FP8 E4M3 | 1 | 4 | 3 |
| FP8 E5M2 | 1 | 5 | 2 |

一些分析：
 - TF32 不是存储格式，而是一种计算模式，其数据仍然存储为 FP32，矩阵乘/卷积运算时，tensor core 输入寄存器把数据截断到 19 位 (8 位指数 + 10 位尾数/11 位有效尾数) 喂进乘法器阵列，再把结果 (22 位有效尾数) 按 FP32 累加并写回 (空余尾数位补 0)。
 - BF16 保留了 FP32 的指数位数，直接把 FP32 的尾数位砍掉 16 位（因此和 FP32 互相转换近乎免费），能够表达和 FP32 相同的动态范围 (因此小梯度不会下溢成 0，大激活不会溢出，不需要 FP16 所需的 loss scaling) ，同时和 FP16 在硬件 FLOPS 上相同；尾数只有 8 位，不适用于高“精度”的推理任务，但在混合精度训练时 BF16 的梯度通过尾数补 0 转为 FP32，乘上学习率，再更新 FP32 的 main weights (能够完整保留超出 FP16/BF16 最低 ulp 的权重更新)，因此是预训练的默认格式。
 - FP8 E4M3 被用于 FP8 训练的前向链路 (权重 + 激活) ，以及推理量化 (e.g., 权重/KV cache)；FP8 E5M2 被用于 FP8 训练的反向链路 (梯度) 和梯度通信压缩 (e.g., DP allreduce)。


# 2. 混合精度训练

## 2.1. 为什么用 FP16/BF16 训练？

相较于 FP32，FP16/BF16 训练的优势有两点：

1. **单数据 4 bytes 降为 2 bytes**：内存占用、通信量减半，能耗降低 40%-60% (主要受访存量影响)；
2. **硬件 FLOPS 高**：FP16/BF16 支持走 tensor core，FP32 未截断为 TF32 前仅支持 cuda core (出于成本考虑)，二者在 A100 上的 FLOPS 分别为 19.5 TFLOPS (走 TF32 为 156 TFLOPS, 8x) 和 312 TFLOPS (16x，由 SM 内 core 配比和数据位宽决定)。 

## 2.2. 直接用 FP16/BF16 训练有何问题？

直接用 FP16/BF16 表示所有训练状态有如下问题：

1. **数值溢出** (**仅 FP16**)：FP16 的有效表示范围为 $\pm65504$，较 FP32 的 $\pm 3.4 \times 10^{38}$ 缩小了约 30 个数量级；带来如下风险：
   - 梯度下溢 (主要风险)：梯度通常比权重低 1~3 个数量级 ($10^{-6} \sim 10^{-8}$)，大量数据下溢为 0，对应参数无法正常更新。解决方法是 loss scaling，将梯度整体缩放至 FP16 的有效表示范围，缺点是动态 scaling 引入超参、有额外开销、对 loss 收敛产生额外风险；

   - 激活上溢：部分算子的激活值可能超过 65504，产生 inf。例如 attention 在 $QK^T$ 点积处可能出现 outlier 值相乘。

2. **表示精度不足**：FP16/BF16 的尾数分别只有 11/8 位，相对舍入误差 (unit roundoff，即四舍五入到最近可表示浮点数的误差除以原数大小) 达到 $0.049\%$ / $0.39\%$ (FP32 仅 $6\times10^{-8}$)。这会导致权重和优化器状态 (e.g., Adam 的一阶矩 m/二阶矩 v) 更新的累积误差。

## 2.3. 混合精度训练的设计

### 2.3.1. FP32 主权重备份 (Weight Backup)

**核心思路**：(1) **模型前反向中的状态用 FP16/BF16 表示**，包括输入 (`Float16Module.forward()`里 cast 到 FP16/BF16)、权重、激活、梯度；(2) **优化器状态用 FP32 表示**：维护一份 FP32 的主权重 (main weights) 以及 FP32 的状态 (例如 Adam 优化器每个 weight 对应一阶矩/二阶矩两个状态)，由梯度隐式 cast 先回 FP32`param.main_grad.add_(grad.data)`再进行更新，更新后的 main weights 再 cast 到 FP16/BF16 weights 进行下一轮的前反向计算。

### 2.3.2. Loss Scaling (仅 FP16)

**核心思路**：为了解决 FP16 的梯度下溢问题，**将前向产生的 FP32 loss $L$ 乘一个缩放因子 $s$ 进行 scale up**，在损失函数 (e.g., cross-entropy) 反向时将 logits 梯度 cast 回 FP16，再通过反向传播作用于每一层梯度 ($\tilde{\mathbf{g}} = \nabla(s \cdot L) = s \cdot \nabla L = s \cdot \mathbf{g}$)。反向后，Megatron 通过 hook `_grad_hook(param)` 将权重的 FP16 梯度累加到 main weights 的 FP32 梯度 `param.main_grad.add_(param.grad.data)`，**再进行 FP32 梯度的 unscale** `param.main_grad.mul_(1.0 / self.loss_scale)`。 

**Dynamic loss scaling**：为了解决梯度分布随训练变化 (早期大、后期小) 的问题，同时避免调参和参数被 NaN 污染，从初始 scale 起步 (偏大值，例如`2**16`)，每步检查梯度是否有 Inf (发生上溢) 或 NaN (发生无定义计算)：
 - 存在一个 param 梯度有 Inf：所有 params 跳过本次 optimizer step，scale 减半；
 - 所有 parms 梯度都没有 Inf：正常 step，若连续`growth_interval`步无溢出，scale 乘 2。

### 2.3.3. 精度累加 (Precision Accumulation)

**核心思路**：矩阵乘中，**用 FP16/BF16 的输入 + 权重喂进乘法器** (符号位 XOR；指数位相加；有效尾数位宽乘 2)，中间结果 (还未落格式) 给到 **FP32 累加器** (指数重新编码，即 bias 变为 127；尾数高位落位，低位补 0)，累加后 cast 回 FP16/BF16 并写回。该设计在 tensor core 中被广泛使用。

### 2.3.4. FP32 算子白名单

混合精度训练中，会为部分算子保留 FP32 计算，例如 **softmax** ($\exp(x)$ 易导致激活上溢，$\sum\exp(x)$ 为累加操作)、**layernorm** (累加求均值/方差，除法 + 开方)、**cross-entropy** ($\log(p)$ 在 $p$ 小时上溢)、**MoE router** (softmax + topk 决策)、**梯度 allreduce** (对象为 main weights 梯度)、rotary embedding (cos/sin 预计算表)、学习率 schedule、梯度裁剪的范数计算等。


## 2.4. 混合精度训练的实现

大规模训练框架的混合精度训练均采用 "FP32 主权重备份" 的方案，但实现略有不同。

### 2.4.1. Megatron/DeepSpeed

在 optimizer 内创建三类 param_groups：`self.float16_groups` (常驻 FP16 权重)、`self.fp32_from_float16_groups` (主权重)、`self.fp32_from_fp32_groups` (其他 FP32 算子的参数)。在`Float16OptimizerWithFloat16Params.__init__()`中：

```python
# megatron/core/optimizer/optimizer.py

for param_group in self.optimizer.param_groups:
    float16_params_this_group = []
    fp32_params_this_group = []
    fp32_from_float16_params_this_group = []
    
    for i, param in enumerate(param_group['params']):
        # 如果 param.requires_grad == False 则跳过
        if param.type() in ['torch.cuda.HalfTensor', 'torch.cuda.BFloat16Tensor']:
            # 如果为 fp16/bf16
            float16_params_this_group.append(param)
            main_param = param.detach().clone().float()   # 构造 FP32 主权重
            param_group['params'][i] = main_param         # 替换 optimizer params 为 主权重
            param.main_param = main_param                 # 在 param 上存一个 handle
            fp32_from_float16_params_this_group.append(main_param)
            if param in self.optimizer.state:
                # 重新设置 state dict key
                self.optimizer.state[main_param] = self.optimizer.state.pop(param)

        elif param.type() == 'torch.cuda.FloatTensor':
            # 如果为 fp32
            fp32_params_this_group.append(param)
            param_group['params'][i] = param

     self.float16_groups.append(float16_params_this_group)
     self.fp32_from_float16_groups.append(fp32_from_float16_params_this_group)
     self.fp32_from_fp32_groups.append(fp32_params_this_group)
```

进行 optimizer step 时：

```python
# megatron/core/optimizer/optimizer.py

def step(self):  # 伪代码
    self._unscale_main_grads_and_check_for_nan()         # unscale + Inf/NaN 检查
    if self.found_inf:
        return                                           # 有梯度溢出，跳过 step
    self._copy_model_grads_to_main_grads()               # 梯度挂到 FP32 master 上
    clip_grad_norm_(...)                                 # FP32 梯度裁剪
    self.optimizer.step()                                # 调用 PyTorch optimizer step 实现
    self._copy_main_params_to_model_params()             # 写回 FP16/BF16 权重
```

一些 cast 操作直接封装在对应的模块内，以 softmax 为例：

```python
# megatron/core/fusions/fused_softmax.py/class FusedScaleMaskSoftmax(...)

def forward_torch_softmax(self, input, mask, softmax_offset=None):
    # 入口 cast：FP16/BF16 → FP32（在 scale 和 mask 之前）    
    if self.input_in_float16 and self.softmax_in_fp32:
        input = input.float()    
    ...
    if self.scale is not None:
        input = input * self.scale          # FP32 中做 scale
    probs = softmax_fn(mask_output)         # FP32 softmax
    
    # 出口 cast：FP32 → FP16/BF16
    if self.input_in_float16 and self.softmax_in_fp32:
        if self.input_in_fp16:
            probs = probs.half()
        else:
            probs = probs.bfloat16()
    return probs
```


### 2.4.2. PyTorch FSDP

与 Megatron 不同，维护一个`MixedPrecisionPolicy`类 (FSDP2) 来手动配置数据类型：

```python
class MixedPrecisionPolicy:
    # unsharded 参数的数据类型，用于前反向计算和参数 allgather
    param_dtype: torch.dtype | None = None
    # 梯度 reduce-scatter/all-reduce 的数据类型
    reduce_dtype: torch.dtype | None = None
    # 前向输出 cast 成的 dtype，可用于不同 modules mixed precision policies 不同时
    output_dtype: torch.dtype | None = None
    # 是否需要把 forward inputs cast 成 param_dtype
    cast_forward_inputs: bool = True
```

**FSDP 直接维护模型定义时指定数据类型 (e.g., FP32) 的参数分片**，不直接采用 “FP16 常驻权重 + FP32 主权重” 的 weight backup 方案。每个参数被包装成`DTensor` (`Shard(0)` placement 按 dim 0 均分)，`_local_tensor`就是本 rank 的 1/N 分片 (不能整除时末尾 zero padding)：

```python
class DTensor(torch.Tensor):
    """DTensor (Distributed Tensor) is a subclass of torch.Tensor that provides
    single-device like abstraction to program with multi-device torch.Tensor."""
    _local_tensor: torch.Tensor      # 本 rank 实际持有的数据
    _spec: DTensorSpec               # 分布布局的完整描述

@dataclass
class DTensorSpec:
    mesh: DeviceMesh                      # 设备网格（哪些 rank、几维）
    placements: tuple[Placement, ...]     # 每个 mesh 维度上的放置方式
    tensor_meta: TensorMeta | None = None # 全局张量元信息
    shard_order: ShardOrder = None        # 一个 tensor 维被多个 mesh 维切时的次序

class TensorMeta(NamedTuple):
    shape: torch.Size
    stride: tuple[int, ...]
    dtype: torch.dtype

# torch/distributed/fsdp/_fully_shard/_fsdp_param.py (padding 来源)

class FSDPParam:
    @torch.no_grad()
    def _init_sharded_param(
        self,
        param: nn.Parameter,
        device: torch.device,
        shard_placement_fn: Callable[[nn.Parameter], ShardPlacementFnResult] | None,
        mesh_info: DataParallelMeshInfo,
    ):
        ...
        # Pre-pad the sharded parameter to avoid padding before all-gather. For
        # Shard(i), i > 0, padding would sit between the rows of the dims before
        # i, so keep the shard itself and pad it in all_gather_inputs if uneven.
        padded_sharded_param = param_data.new_zeros(
            padded_sharded_size if shard_dim == 0 else self.sharded_size
        )
        ...
```

在 allgather 准备阶段，FSDP 分配`param_dtype`类型的 buffer，**再将原数据类型 (e.g., FP32) 的参数分片 copy 进去 (隐式 cast 为`param_dtype`)，再走`param_dtype`类型的 allgather**；输出即`param_dtype`类型的 unsharded 参数，去 padding (由 ranks 均分引入) 后用作前反向计算。前向后，若 `reshard_after_forward=True` (默认为`True`)，则会释放这份`param_dtype`类型的 unsharded 参数 (反向 pre-backward 时重新 allgather 一次)：

1. **copy-in 准备 allgather inputs** (FSDP2 中`FSDPParam`管理单个`nn.Parameter`，即一个 weight 或一个 bias；一个`FSDPParamGroup`包含多个`FSDPParam`，由`fully_shard(module)`创建并定义边界)：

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

2. **param allgather** (`FSDPParamGroup`内所有参数分片，经`_foreach_copy_`拼进一个 flat buffer，只发一次 `all_gather_comm`)：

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

3. **allgather copy-out + 去 padding 获得 unsharded 参数**：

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

### 2.4.3. TransformerEngine

用作 Megatron 的 FP8 路径，和 Megatron 的相同点包括：

 - **共享相同的 workflow**：高精度 master weights → 低精度 GEMM (FP8 前向激活、权重用 E4M3；反向 grad_output/wgrad/dgrad 用 E5M2) → 高精度累加梯度 → 高精度优化器更新；
 - **数值敏感算子保持高精度**：Megatron 是 softmax cast 到 FP32；TE 里 LayerNorm/softmax 等非 GEMM 算子同样在 bf16/fp16 下运行，只有 GEMM 的三个操作数（input、weight、grad_output）被量化到 FP8；

**不同点主要是 TransformerEngine 的 per-tensor scaling 机制**：BF16 的动态范围（8 位指数，≈FP32）不需要 scale；fp16 用单一全局 loss scale 即可。而 FP8 E4M3 最大可表示值只有 448、FP8 E5M2 为 57344，一个全局 scale 无法同时覆盖所有 tensor 的动态范围。因此 TE 维护一个默认的 recipe `DelayedScaling`：

```python
# transformer_engine/common/recipe/__init__.py
class DelayedScaling(Recipe):
    margin: int = 0
    fp8_format: Format = Format.HYBRID      # 前向 E4M3，反向 E5M2，前后不对称
    amax_history_len: int = 1024            # amax 历史窗口
    amax_compute_algo = "max"               # 窗口内取 max
    reduce_amax: bool = True                # 跨 amax_reduction_group 同步 amax
```

 - 默认 scale 更新公式：`new_scaling_factor = (FP8_MAX / amax) / 2^margin`
 - **Per-tensor**：**每个 GEMM 的输入、权重、grad_output 各自维护独立的 scale 和 amax_history buffer**，而非全局一份；
 - **Delayed**：**用上一迭代的 amax 决定本迭代的 scale** (避免量化前先做全量 max reduce 的串行开销)，代价是引入**跨迭代状态** (scale/amax_history 必须进 checkpoint)；
 - **运行时开销**：每次量化要跑 amax kernel 统计 $\max \lvert x \rvert$，reduce_amax=True 时还需跨 DP 组 all-reduce amax 以保证各 rank scale 一致。


# References

1. https://arxiv.org/abs/1710.03740

2. https://zhuanlan.zhihu.com/p/441591808
