---
title: "Loop Transformer"
tags: ["CatchUp", "LoopTransformer"]
updated: "2026-12-27 18:36:32 +0800"
---

# 1. Looped Transformer 基本原理

**核心思路**　让同一组 Transformer 层反复处理上一轮的结果。以 GLM-5.4 为例，模型只存储 78 层解码器权重，每个 token 却要经过 106 次层计算。多出的 28 次来自中间层的第二轮执行。循环发生在深度维，模型可以在输出下一个 token 前多做一轮计算。

## 1.1. 权重共享与前向计算

把两层 Transformer 记为 A、B。如果按 A → B → A → B → A → B 执行，就用两套权重完成了六次层计算。图 1 中的 **Cycle** 把 A、B 作为一组循环三轮。**Sequence** 连续调用三次 A，再连续调用三次 B。两种顺序的参数量相同，但从第二次层调用开始，结果就可能不同。

![图 1. 六次层调用对应的三种权重安排](figures/183148-unroll.png)

设序列长度为 $T$，hidden size 为 $D$，输入状态为 $s_0\in\mathbb{R}^{T\times D}$。用 $F_\theta$ 表示由 $K$ 层组成的共享模块（Core），$R$ 表示总轮数，包含首轮。最简单的循环为

$$
s_r=F_\theta(s_{r-1}),\qquad r=1,\ldots,R.
$$

在图 1 的 Cycle 中，$F_\theta(s)=B(A(s))$。第二轮的 A 读取第一轮 B 的输出。此时 token 的序列位置没变，但它已经吸收了上下文信息，因而可以形成不同的 query，关注新的位置。

实际模型常在 Core 前后各放一组只执行一次的层，分别称为 **Prelude** 和 **Coda**。下面是简化的前向伪代码，省略门控、跨轮输入注入和推理缓存。

```python
def forward(ids, rounds):
    s = prelude(embed(ids))
    for _ in range(rounds):
        s = core(s)                 # 每轮调用同一个模块
    return lm_head(norm(coda(s)))
```

## 1.2. 共享参数的梯度如何累加？

先在计算图里把 $R$ 次调用写成 $R$ 份权重 $\theta_1,\ldots,\theta_R$，令它们的值都等于 $\theta$。反向传播时，共享参数的梯度是各个调用位置贡献之和。

$$
\nabla_\theta\mathcal L
=\left.\sum_{r=1}^{R}\nabla_{\theta_r}\mathcal L
\right|_{\theta_1=\cdots=\theta_R=\theta}.
$$

用标量更新 $s_r=ws_{r-1}+1$ 看一次完整反向。取 $w=2$、$s_0=1$、$\mathcal L=s_3$。前向得到 $1\to3\to7\to15$。反向从 $s_3$ 开始，每往前传一轮，梯度就乘以 $w=2$。

| 调用位置 | 该轮输入 | 该轮输出收到的梯度 | 对 $w$ 的梯度贡献 |
| -------- | -------: | -----------------: | ----------------: |
| 第 3 轮  |        7 |                  1 |      $7\times1=7$ |
| 第 2 轮  |        3 |                  2 |      $3\times2=6$ |
| 第 1 轮  |        1 |                  4 |      $1\times4=4$ |

三次调用共用一个参数对象，autograd 会把贡献累加成 $7+6+4=17$。优化器在训练步结束时更新一次。这里无需再除以轮数，除非损失函数本身包含这种平均。

## 1.3. 权重共享后，为什么还要区分每轮的 KV？

同一层的 K/V 投影权重保持不变，但输入随轮次变化。设第 $r$ 轮的投影输入为 $X_r$，忽略位置编码，有 $K_r=X_rW_K$、$V_r=X_rW_V$。要复现完整展开的因果 attention，第 $r$ 轮应读取**同一层、同一轮**的历史 K/V。

![图 1a. 分别按轮和按 token 计算两个位置，比较每轮读到的 V](figures/183242-kv-rounds.png)

图 1a 只用一个共享层。令所有 attention 分数为零，V 等于本轮输入，保留残差。每个位置的输出就是自身输入加上可见输入的均值。左边按轮处理整段序列，右边先处理位置 0，再解码位置 1。

位置 0 的三轮**输入**依次为 1、2、4，因此要缓存这三个 V。位置 1 在首轮读到 1，得到 $9+(1+9)/2=14$。若首轮就读取末轮的 4，结果会变成 $15.5$。第 5 节将比较哪些模型保留全部轮次，哪些模型有意改变历史 KV 的读取方式。

# 2. Architecture Variants

循环结构有两个独立的选择。**循环范围**决定哪些层共享权重，**循环轮数**决定一次请求使用多少计算量。设前段、中段、后段分别有 $P,K,C$ 层，则

$$
N_{\mathrm{unique}}=P+K+C,\qquad
N_{\mathrm{exec}}=P+RK+C.
$$

| 模型                                                         | 前段 | 共享中段 × 轮数 | 后段 | 独立层数 | 每个 token 的层调用次数 |
| ------------------------------------------------------------ | ---: | --------------: | ---: | -------: | ----------------------: |
| [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/main/config.json) |    0 |     $22\times2$ |    0 |       22 |                      44 |
| [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) |    6 |     $12\times3$ |    6 |       24 |                      48 |
| [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4/blob/main/config.json) |   26 |     $28\times2$ |   24 |       78 |                     106 |
| [Dory 1.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) |    8 |    $20\times R$ |    8 |       36 |                $16+20R$ |

这里按完整的 Transformer block 计数，省略 embedding 和输出头。Dory 1.0 的[原始配置](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/blob/main/config.json)把 attention 和 MLP 分别计数，因此写作 16、40、16。两种口径描述的是同一个模型。

## 2.1. Full-stack Looping（整栈循环）

Nanbeige4.3-3B 将全部 22 层执行两遍。第一轮结束后，对输出做 RMSNorm，再送回第 1 层。直到第二轮完成才执行词表投影。整个解码器都能复用，首层也要同时适应原始 embedding 和上一轮的深层表示。

## 2.2. Middle-layer Looping（中间层循环）

GLM-5.4 先执行第 1～26 层，再将第 27～54 层执行两遍，最后执行第 55～78 层。这样，输入编码和输出解码各做一次，新增计算集中在中间层。

循环位置会影响效果。Thinking Machines 在 Inkling 2 Mini 的对照实验中固定循环层数和轮数，比较中间 12 层与最后 12 层。在 28 项评测中，循环中间层有 27 项获得了更大的准确率提升。这个结果适用于该组实验，其他模型仍需单独验证。

## 2.3. Elastic Depth（可调循环深度）

NVIDIA Dory 1.0 也循环中间层，但同一份权重支持 $R\in\{1,2,3,4\}$。选择 1、2、4 轮时，每个 token 分别经过 36、56、96 个 block。轮数可在推理前指定。要让同一模型在不同预算下都有用，训练时就要覆盖这些深度。

**按请求选轮数与按 token 早退。** 前者让一个请求中的所有 token 使用相同预算。研究模型 [Ouro](https://arxiv.org/html/2510.25741v1) 用累计退出概率为不同 token 选择输出轮次，[MoR](https://arxiv.org/html/2507.10524v1) 的 token-choice 路由则在循环前分配深度。要让早退实际节省计算，后续轮次必须跳过已退出的位置，并处理这些位置缺失的深层 KV。例如 [Ouro 的这个实现版本](https://huggingface.co/ByteDance/Ouro-1.4B/blob/fcfcfbc429c7b10ee73dfc718033351d8936d2a8/modeling_ouro.py)先算完各轮，再用 `torch.gather` 选出对应状态，这条路径仍需执行全部轮次。

# 3. 跨轮状态更新

循环越深，模型越需要解决两个问题。一是如何让每轮都能直接读到输入信息，二是如何控制每轮对当前状态的改动。图 2 用一个简化的更新过程展示这两条路径。

![图 2. 输入注入发生在 Core 之前，门控决定 Core 的候选输出如何写回状态](figures/183322-loop-state-update.png)

## 3.1. Input Injection（输入注入）

记前段输出为 $e$，上一轮状态为 $s_{r-1}$。如果只在开始时设置 $s_0=e$，后续每轮都要靠状态本身保留原始输入。输入注入让 $e$ 绕过前面的循环，直接参与当前轮计算。以加法注入为例，

$$
u_r=s_{r-1}+e,\qquad z_r=F_\theta(u_r).
$$

这里 $u_r$ 是本轮输入，$z_r$ 是候选输出。$e$ 只计算一次。两个同形状的张量逐元素相加，序列长度保持不变。训练时，每轮经过 $e$ 的梯度都会传回 Prelude。

[Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) 让每轮从相同的前段输出开始，第二、三轮额外读取前一轮两个中间块的输出。各层通过 Attention Residuals 学习如何混合这些块的表示。刚引入循环时，门控先屏蔽上一轮的信息，再逐渐提高它的权重。

## 3.2. Gated Updates（门控更新）

[GLM-5.4](https://docs.z.ai/guides/llm/glm-5.4) 由已有基座继续训练而来。重复执行中间层时，直接写回整段输出容易使激活范数增大，导致后段收到偏离原有分布的输入。GLM-5.4 为每轮设置独立的门，根据每个 token 的状态决定本轮写入多少更新。

$$
\beta_r=\sigma\!\left(g_r(\mathrm{RMSNorm}(s_{r-1}))\right),\qquad
s_r=s_{r-1}+\beta_r(z_r-s_{r-1}).
$$

$g_r$ 是第 $r$ 轮的门控投影，$\sigma$ 是 sigmoid。若某个 token 的 $\beta_r=0.2$，它就从原状态向候选输出移动 20%。模型仍然执行了本轮全部计算。下面只展示 GLM-5.4 的中间段，缓存由 Core 按轮处理。

```python
def glm_loop(h, cache):
    for r in range(2):
        beta = sigmoid(gate[r](rms_norm(h)))  # 每个 token 一个标量
        z = core(h, cycle=r, cache=cache)     # 两轮共用 28 层权重
        h = h + beta * (z - h)
    return h
```

## 3.3. Loop Conditioning（轮次与预算编码）

同样是第 2 轮，两轮请求已经要输出答案，四轮请求只完成了一半。[Dory 2.0](https://research.nvidia.com/labs/nemotron/dory2.0/) 同时编码当前进度 $r/R$ 和总预算 $R/R_{\max}$，其中 $R_{\max}=4$。两种请求得到的条件分别为 $(1,0.5)$ 和 $(0.5,1)$。

模型将这两个量做正弦编码后送入 MLP，用得到的条件向量调节各层的归一化输出和残差更新。Dory 2.0 还将输入注入与门控结合起来，允许同一个 token 的不同通道采用不同的更新幅度。

# 4. Training Techniques

固定轮数的模型可以按指定深度展开，用最后一轮的输出计算 next-token loss。弹性深度模型还要让较浅的执行路径学会独立预测。下面以 NVIDIA 发布的研究模型 [Dory 2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) 为例，说明两种互补的训练方法。

## 4.1. Mixed-depth Training（混合深度训练）

每个 micro-batch 选定一个轮数 $R$，执行到这一轮后接上输出端，直接监督该深度的预测。如果本次选中两轮，就只展开两轮，并沿这两轮完整反向传播。

Dory 2.0 采用[延迟引入混合深度的训练方法](https://arxiv.org/abs/2610.12582)，将 7T tokens 的预训练分为两段。

1. **前 3.5T tokens** 只执行一轮。切换到混合深度时，将新增的条件调节初始化为不改变原输出，使额外轮次从近似恒等更新开始。
2. **后 3.5T tokens** 为每个 micro-batch 从 1～4 轮中均匀抽取一个公共轮数。同时轮换选出 10% 的数据并行 ranks 固定执行一轮，持续训练低预算下的预测能力。

```python
# sampled_R 在数据并行组内同步，one_loop_ranks 每步轮换
sampled_R = broadcast_sample([1, 2, 3, 4])
R = 1 if rank in one_loop_ranks else sampled_R
logits = model(ids, rounds=R)
loss = cross_entropy(logits, next_ids)
loss.backward()
```

按等量 token 计算，混合阶段的一轮样本占比为 $0.1+0.9/4=32.5\%$，平均轮数为 $0.1\times1+0.9\times2.5=2.35$。这是平均算术工作量。同步训练时，先完成的 rank 可能需要等待较深的 rank。

## 4.2. Depth Distillation（深度蒸馏）

混合深度训练让每种深度都见到训练目标。深度蒸馏进一步利用多算一轮得到的预测，指导较少轮数的模型。Dory 2.0 在强化学习后采用 on-policy distillation，由学生自己生成答案，教师在**同一段前文**下对学生选出的每个 token 打分。

![图 3. 学生生成答案，教师对同一答案打分，教师与学生的对数概率差指导学生更新](figures/183448-loop-depth-distill.png)

设 $x$ 是问题，$y_t$ 是学生生成的第 $t$ 个 token，$y_{<t}$ 是它此前生成的内容。$p_R$ 表示执行 $R$ 轮时的预测分布。用相邻深度的对数概率差作为该 token 的优势值，

$$
A_t=\log p_{R+1}(y_t\mid x,y_{<t})-\log p_R(y_t\mid x,y_{<t}).
$$

图 3 中，教师给该 token 的概率为 0.50，学生为 0.20，因此 $A_t=\ln(0.50/0.20)\approx0.92$。正值鼓励学生在这段前文下选择该 token，负值则降低这种倾向。

```python
# 简化的单次策略梯度更新。logp 只取答案中已采样 token 的对数概率
with no_grad():
    y = sample(model, x, rounds=R)
    teacher = frozen_4_loop if R == 3 else model
    logp_t = logp(teacher, x, y, rounds=R + 1)
logp_s = logp(model, x, y, rounds=R)
advantage = (logp_t - logp_s).detach()
loss = -(advantage * logp_s).mean()
```

Dory 2.0 使用三组师生配对，分别由 2 轮教 1 轮、3 轮教 2 轮、4 轮教 3 轮。前两组教师用当前共享权重打分，4 轮教师固定为蒸馏开始时的权重。按 [NVIDIA 的 13 项评测](https://research.nvidia.com/labs/nemotron/dory2.0/)，一轮平均分从 38.5 提升到 43.3，一轮与四轮之间的差距从 19.6 分缩小到 15.3 分。

# 5. KV Cache Optimization

以单个请求的一步 decode 为例，序列位置从 0 开始编号，$L$ 表示含当前位置在内的可见长度。以下把**一个位置在某一层、某一轮产生的整份 K/V** 记为一条。**常驻容量**看为后续 token 留下多少条，**单步访问量**看当前 query 读取多少条。

![图 4. 同一层循环两轮，在位置 5 对比逐轮缓存、末轮缓存以及全局与局部混合缓存](figures/183520-loop-kv-compare.png)

图 4 中的数字表示 K/V 来自哪一轮。前两种策略使用全局因果 attention，第三种按 GLM-5.4 的结构缩小为 Top-3 和宽度为 2 的窗口。每行表示一次 query 看到的内容，最右列统计处理完位置 5 后的常驻条数。

## 5.1. Per-Loop KV Caching（逐轮缓存）

每个共享层为每一轮维护独立缓存。第 $r$ 轮只读取第 $r$ 轮的历史 KV，正好对应图 1a 的逐轮计算。假设 Core 有 $K$ 层，代码中轮次和层号都从 0 开始。

```python
for r in range(R):
    for j, layer in enumerate(core_layers):
        slot = r * K + j
        q, k, v = layer.project(h, position=pos)
        cache[slot].append(k, v)
        h = layer.finish(h, attend(q, cache[slot]))  # 包含残差和 FFN
```

例如图 1 中 A、B 两层循环三轮，A 使用槽 0、2、4，B 使用槽 1、3、5。同一个 token 的六次调用都使用相同的序列位置。Prefill 也按这些槽号写入整段 K/V，并用因果掩码限制每个 query 的可见范围。

## 5.2. Last-Loop KV Caching（只保留末轮历史）

[Dory 的可选推理模式](https://huggingface.co/docs/transformers/model_doc/dory)让每个循环层只保存一份历史。对当前 token，各轮仍生成自己的 Q/K/V。每一轮都读取以往 token 的末轮 K/V 和当前 token 的本轮 K/V。循环结束后，只保留当前 token 的末轮 K/V。

图 4 中，位置 5 在首轮读取位置 0～4 的第二轮 KV 和自己的首轮 KV。到了第二轮，它读取的历史不变，自己的 KV 已换成第二轮的结果。

**Prefill 与 decode 的区别。** 以 Transformers 的 Dory 实现为例，空缓存下一次 prefill 整段 prompt 时，各轮在段内使用当轮的因果 K/V，结束后只留下末轮缓存。后续 decode 才跨轮读取这些历史。缓存替换会改变预测，因此分块 prefill 与一次性 prefill 也可能得到不同结果。

[Dory 2.0 四轮实验](https://research.nvidia.com/labs/nemotron/dory2.0/)的 6 个 attention 层中有 3 个参与循环。逐轮缓存需要 $3+3\times4=15$ 份，末轮缓存只需 $3+3=6$ 份。NVIDIA 报告，切换后 10 项评测的平均分下降约 1.4 分。模型中的 Gated DeltaProduct 层仍为每轮保留固定大小的状态。

## 5.3. Hybrid KV Caching（首轮全局缓存与独立滑动窗口）

GLM-5.4 将跨轮 KV 复用和稀疏注意力结合。首轮保存所有可见位置的 KV，索引器为当前 query 选出至多 2,048 个位置。第二轮重新生成 query，同时读取两组内容。

- **全局部分**沿用首轮选中的位置索引，读取对应的首轮 KV，省去再次运行索引器的开销。
- **局部部分**读取第二轮最近 128 个位置的 KV，包含当前位置。窗口滑过后，旧的第二轮 KV 即可释放。

图 4 中，首轮选中位置 0、2、4，第二轮窗口覆盖位置 4、5。位置 4 的两份 KV 来自不同轮次，因此第二轮实际对 $3+2=5$ 项打分。两组分数共用一个 softmax 分母。[vLLM 的实现](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-12-23-glm54-day0.md#model-architecture)分别计算两组 attention，再按各自的 log-sum-exp 合并结果，等价于一次联合归一化。

## 5.4. 缓存容量与读取量

下表统计一个共享层的主 KV。前两行采用全局因果 attention，第三行采用两轮稀疏 attention。设 $W$ 是窗口宽度，$M$ 是稀疏选择上限，记 $W'=\min(L,W)$、$M'=\min(L,M)$。每步访问量为生成一个 token 时各轮 query 访问的条数之和。

| 策略              | 常驻条数 | 每步访问条数 | 主要取舍               |
| ----------------- | -------: | -----------: | ---------------------- |
| Per-Loop          |     $RL$ |         $RL$ | 保留逐轮表示           |
| Last-Loop         |      $L$ |         $RL$ | 只存一份，每轮都读     |
| Hybrid（GLM-5.4） |   $L+W'$ |     $2M'+W'$ | 复用索引，保留局部更新 |

**32K decode。** 取 $L=32768$、$W=128$、$M=2048$。GLM-5.4 的每个循环层保存 $32768+128=32896$ 条，相比两轮各保留完整历史的 $65536$ 条减少约 **49.8%**。首轮主 attention 读 2,048 条，第二轮读 $2048+128=2176$ 条。首轮全局缓存仍要完整保留，因为下一个 query 可能选中不同位置。

这里的 49.8% 仅针对中间层。按各层每条主 KV 等大小估算，计入前后 50 层后，整个解码器的主 KV 节省比例为

$$
1-\frac{78L+28W'}{106L}\approx26.3\%.
$$

上式忽略索引缓存、量化元数据和分页开销。实际显存读写还受索引器扫描、跨 head 复用和缓存命中率影响。

# 6. 性能分析

## 6.1. 参数量、FLOPs 与显存

沿用第 2 节的独立层数 $N_{\mathrm{unique}}$ 和展开深度 $N_{\mathrm{exec}}$。先看各层等宽、采用 GQA 和 SwiGLU 的 dense 模型。设 hidden size 为 $D$，query 和 KV 的头数分别为 $H$、$G$，每头维度为 $d$，FFN 中间维度为 $F$。

一层的 Q、O 投影各有 $DHd$ 个参数，K、V 投影各有 $DGd$ 个参数，SwiGLU 有三个大小为 $DF$ 的矩阵。因此每层主要矩阵的参数量为

$$
p=2D(H+G)d+3DF.
$$

下表按单个序列计算。训练和 prefill 的序列长度为 $T$，decode 的可见长度为 $L$。$b_w,b_{kv}$ 分别是每个权重和 KV 元素的字节数。每次乘加计 2 FLOPs，只统计主要矩阵乘法。对 MoE 模型，权重容量要计入全部专家，计算量则按实际激活的专家计算。

| 项目                      | 估算                               | 随什么增长                   |
| ------------------------- | ---------------------------------- | ---------------------------- |
| 层权重显存                | $b_w N_{\mathrm{unique}}p$         | 独立参数量                   |
| 训练 / prefill 前向 FLOPs | $N_{\mathrm{exec}}[2Tp+2HdT(T+1)]$ | 每次层调用都要处理整段序列   |
| 单步 decode FLOPs         | $N_{\mathrm{exec}}(2p+4LHd)$       | 每次层调用都要投影并访问历史 |
| Per-Loop KV 显存          | $2b_{kv}N_{\mathrm{exec}}LGd$      | 每个展开层各存一份 K 和 V    |

每个 query head 对一个位置做点积和 value 加权，共约 $4d$ FLOPs。训练和 prefill 有 $T(T+1)/2$ 个有效因果位置对，单步 decode 有 $L$ 个。GQA 减少了保存 K/V 的头数，打分和加权仍由全部 $H$ 个 query heads 完成。

**训练显存。** 共享权重只需一份对应的参数梯度和优化器状态，但每轮的输入和中间激活不同。若每次层调用保存 $a$ 字节激活，完整展开约需 $N_{\mathrm{exec}}a$ 字节。可用 [activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html) 在反向时重算部分激活，保留完整梯度路径。若像第 1.2 节的例子那样展开三轮，却在 $s_1$ 上调用 `detach()`，第一轮的贡献 4 就会消失，梯度从 17 变为 13。

## 6.2. 32K decode 的两种对照

取 [Nanbeige4.3-3B 的配置](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/main/config.json)，$D=3072$、$H=48$、$G=8$、$d=128$、$F=10752$，每层 $p=143{,}130{,}624$ 个矩阵参数。设 $L=32768$，权重和 KV 均为 BF16，采用逐轮缓存。第一、三行是对照结构，表中不计 embedding、LM head、归一化与临时工作区。

| 结构             |           层参数量 |       层权重 |      常驻 KV |       单步计算量 |
| ---------------- | -----------------: | -----------: | -----------: | ---------------: |
| 22 层 × 1 轮     | $22p\approx3.15$ B |     5.87 GiB |     2.75 GiB |     24.01 GFLOPs |
| **22 层 × 2 轮** | $22p\approx3.15$ B | **5.87 GiB** | **5.50 GiB** | **48.03 GFLOPs** |
| 44 层 × 1 轮     | $44p\approx6.30$ B |    11.73 GiB |     5.50 GiB |     48.03 GFLOPs |

- **固定参数量**，比较前两行。增加一轮后，层权重显存不变，计算量和逐轮 KV 翻倍。
- **固定展开深度**，比较后两行。共享权重节省了一半层参数，单步计算量和逐轮 KV 基本相同。两种结构的模型质量仍需实测。

**常驻容量与读取量。** 第二行逐轮 KV 占 $2\times2\times44\times32768\times8\times128/2^{30}=5.50$ GiB。该模型只存 5.87 GiB 层权重。如果每次层调用都从显存重新加载矩阵，单步累计读取约 $2\times5.865=11.73$ GiB 权重。增加 batch 可以让更多 token 复用这些权重，但没有共享前缀时，各请求仍各自占用 KV 显存。

## 6.3. 分布式训练中的通信

考虑 [PyTorch FSDP2](https://docs.pytorch.org/docs/main/distributed/fsdp.fully_shard.html)。假设对整个 Core 单独调用 `fully_shard(core)`，内部没有另外分片的子层，前向开始时参数已分片。只统计这组参数在三轮前向中的 all-gather，忽略预取、手动 reshard 和重算。

| 循环位置                                          | 参数何时释放                           | 前向 all-gather |
| ------------------------------------------------- | -------------------------------------- | --------------: |
| 外部调用 Core 三次，`reshard_after_forward=True`  | 每轮结束后释放完整参数                 |            3 次 |
| 外部调用 Core 三次，`reshard_after_forward=False` | 首轮收集后保留完整参数                 |            1 次 |
| 三轮写在同一个分片模块的 `forward` 内             | 三轮共用一次前向入口，退出时按配置处理 |            1 次 |

决定通信次数的是**分片边界和完整参数的驻留时间**。如果每层单独分片，第二轮再次进入该层时可能仍需 all-gather。共享参数在数学上累加梯度，实际 reduce-scatter 次数还取决于反向 hooks 和同步策略。使用张量并行（TP）或 MoE 专家并行时，每轮内部的激活通信也要单独计算。

## 6.4. 多算一轮是否值得？

在 [NVIDIA 的 Dory 1.0-4B 评测](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)中，同一份权重改变循环轮数，三项任务的收益差别很大。

| 任务                     |  1 轮 |  2 轮 |  4 轮 |
| ------------------------ | ----: | ----: | ----: |
| SWE-bench Verified       |  50.3 |  59.5 |  61.8 |
| GPQA Diamond（无工具）   | 69.19 | 72.41 | 72.16 |
| AA-Omniscience（准确率） | 10.03 | 10.08 | 10.03 |

SWE-bench Verified 从一轮到两轮提升 9.2 个百分点，再加两轮提升 2.3 个百分点。GPQA 在两轮时已达到表中最高分。对知识问答，重复调用同一组权重带来的收益很小。

评估推理成本时，先固定输入输出长度，分别测首 token 延迟（TTFT）、每个输出 token 的平均延迟（TPOT）和吞吐。再允许模型自然结束，比较相同任务上的成功率、总耗时和每个成功任务的成本。多轮计算会增加单步工作量，也可能缩短答案，两者共同决定端到端成本。
