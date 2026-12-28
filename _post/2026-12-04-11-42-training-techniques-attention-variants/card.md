---
title: "Training Techniques: Attention Variants"
tags: ["Training", "CatchUp", "Attention"]
updated: "2026-12-28 14:55:24 +0800"
---

# 1. MHA (Multi-Head Attention) · 2017.06

**核心思路**　每个 head 独立计算一次 attention。先用 query 和各位置的 key 打分，再对分数做 softmax，用得到的权重对 value 加权求和。

设输入 $X\in\mathbb R^{T\times D}$ 包含 $T$ 个 token，每个 token 的 hidden size 为 $D$。一层有 $H$ 个 heads。第 $h$ 个 head 用三组投影矩阵得到 $Q_h=XW_h^Q$、$K_h=XW_h^K$ 和 $V_h=XW_h^V$。每个 query 和 key 的维度为 $d_k$，每个 value 的维度为 $d_v$。

第 $h$ 个 head 的注意力权重记为 $P_h$，输出记为 $O_h$。拼接各头输出后，乘输出投影矩阵 $W^O$ 得到整层输出 $Y$。

$$
P_h=\operatorname{softmax}\left(\frac{Q_hK_h^\top}{\sqrt{d_k}}+M\right),\qquad
O_h=P_hV_h,\qquad Y=\operatorname{Concat}(O_0,\ldots,O_{H-1})W^O.
$$

因果掩码 $M$ 的行号 $t$ 是 query 的位置，列号 $s$ 是 key 的位置，均从 0 开始。$M_{t,s}$ 在 $s\le t$ 时为 0，否则为 $-\infty$。为什么除以 $\sqrt{d_k}$？若 Q/K 分量独立、均值为 0、方差为 1，则点积方差约为 $d_k$。缩放可以避免仅因 head 维度变大就使 softmax 过度集中。

![图 1. 以位置 4 为例推导 causal mask 和 softmax 权重](figures/134854-mha.png#0.5)

图 1 中，位置 4 的可见分数取指数后为 $(1,2,4,1,2)$，分母为 10。位置 5 被 mask 掉，权重为 0。下一步计算位置 5 时，前 5 个位置的 K/V 均可复用，前 5 个 Q 则再也用不到，这就是推理时只保存 KV cache 的原因。

## 1.1. 前向与增量推理

先只看**一个 token 的一个 head**。位置 $t$ 能看到从 0 到 $t$ 的 $L=t+1$ 个位置。`keys` 和 `values` 的第 $s$ 行分别存储位置 $s$ 的 key 和 value。下文用 `@` 表示矩阵乘法或点积。

```python
import numpy as np

def softmax(scores):
    # 这里只处理一行分数。减去最大值，避免 exp 溢出。
    scores = np.asarray(scores, dtype=np.float32)
    weights = np.exp(scores - scores.max())
    return weights / weights.sum()

def attend_one_head(query, keys, values):
    # query: [dk]    keys: [L, dk]    values: [L, dv]
    dk = len(query)
    scores = keys @ query / np.sqrt(dk)   # [L]，每个位置一个分数
    weights = softmax(scores)              # [L]，所有权重之和为 1
    output = weights @ values              # [dv]，沿位置维加权求和
    return output
```

对应图 1，传入前 5 行 K/V。`weights` 为 `[0.1, 0.2, 0.4, 0.1, 0.2]`，最后一行乘法等价于 `0.1 * values[0] + ... + 0.2 * values[4]`。

**Decode** 每步先把当前 token 的 K/V 写入缓存，再让第 `h` 个 query 访问第 `h` 份缓存。下面省略 batch 维，按 `[位置, head, 特征]` 存储 K/V。返回各个 head 的结果，后续的拼接和输出投影略去。

```python
def mha_step(q, k, v, key_cache, value_cache, t):
    # q, k: [H, dk]    v: [H, dv]，均来自当前 token
    key_cache[t] = k
    value_cache[t] = v

    outputs = []
    for h in range(len(q)):
        keys = key_cache[:t + 1, h]        # head h 从位置 0 到 t 的 key
        values = value_cache[:t + 1, h]
        outputs.append(attend_one_head(q[h], keys, values))
    return np.stack(outputs)               # [H, dv]
```

**Prefill** 一次获得整段 Q/K/V。下面逐行计算便于看清 causal mask 的含义。第 `t` 行只传入前 `t + 1` 个位置，等价于把未来位置的分数设为 $-\infty$。实际 GPU kernel 会并行处理多行。

```python
def mha_prefill(Q, K, V):
    # Q, K: [T, H, dk]    V: [T, H, dv]
    T, H, dk = Q.shape
    rows = []
    for t in range(T):
        heads = []
        for h in range(H):
            out = attend_one_head(Q[t, h], K[:t + 1, h], V[:t + 1, h])
            heads.append(out)
        rows.append(np.stack(heads))
    return np.stack(rows)                  # [T, H, dv]
```

若使用 RoPE，写入缓存的是按绝对位置旋转后的 key。若已有 $P$ 个 token 的前缀，一次追加多个 query，新块第 $i$ 行允许访问 $s\le P+i$ 的位置。直接从左上角套三角掩码会漏掉前缀。

## 1.2. 性能分析

按一次乘加计 2 FLOPs，每个 head 对一对 (query, key) 需要约 $2d_k$ FLOPs 打分和 $2d_v$ FLOPs 累加 value。长度为 $T$ 的因果序列共有 $N=1+2+\cdots+T=T(T+1)/2$ 个有效位置对。设每个缓存元素占 $b$ bytes。

- **训练 / prefill** 为 $2HN(d_k+d_v)$ FLOPs。显式保存全量分数或概率矩阵 各需 $HT^2$ 个元素。若 $d_k=d_v=d$，四个线性投影另需约 $8TDHd$ FLOPs，短序列时这部分不能忽略。
- **Decode** 每步为 $2HL(d_k+d_v)$ FLOPs，KV cache 为 $bLH(d_k+d_v)$ bytes。BF16 下，decode 的算术强度 (每读取 1 byte 数据，能进行多少次浮点运算) 为 $2HL(d_k+d_v) / bLH(d_k+d_v) = 2/b$ = 1 FLOP/byte。长上下文、小 batch 时，应优先检查显存带宽利用率。

## 1.3. FlashAttention（2022.05）

**核心思路**　把 $QK^\top$、softmax 和对 $V$ 的加权求和放进同一个 GPU kernel。每次只算一小块分数，立即用它更新输出，随后复用这块片上空间。整个过程中，无需把完整的注意力矩阵写回显存。

先看一个 head，省略 batch 和 head 维。设序列长为 $T$，每个 query、key 的维度为 $d_k$，value 的维度为 $d_v$。分别用 $S$、$P$、$O$ 表示带因果掩码 $M$ 的分数、归一化概率和输出。

$$
S=\frac{QK^\top}{\sqrt{d_k}}+M,\qquad
P=\operatorname{softmax}_{\mathrm{row}}(S),\qquad
O=PV.
$$

### 1.3.1. 显存开销来自哪里？

假设用三个独立的 kernel 依次计算上式。第一个把 $S$ 写回 GPU 显存（HBM），第二个读入 $S$ 并写回 $P$，第三个读入 $P$ 和 $V$ 计算 $O$。对两个 $T\times T$ 的中间矩阵，各有一次完整的写和读。

![图 1a. 三个独立 kernel 与 FlashAttention-2 的中间结果读写对比](figures/112041-flash-io.png#0.5)

以 $T=32768$、$d_k=d_v=128$、BF16 为例，单个 head 的 $Q$ 只占 $32768\times128\times2=8$ MiB，而显式存储的 $S$ 就占 $32768^2\times2=2$ GiB。若 $S$ 和 $P$ 均按完整方阵存取，仅这两者的累计读写量就是 **8 GiB**。这里算的是中间张量的逻辑读写量，峰值显存还取决于能否复用存储。

FlashAttention 将当前块的分数和指数权重留在寄存器、共享内存等片上存储中。图 1a 下半部分采用 FlashAttention-2 的前向遍历顺序。固定一组 Q，依次读入各块 K/V。处理完所有可见块后，写出这一组 Q 的输出。训练时再为每行保存一个 log-sum-exp（LSE），供反向恢复概率。

### 1.3.2. 一个线程块如何遍历 Q/K/V？

设一个 GPU 线程块（thread block）负责 $B_r$ 行 Q，每轮加载 $B_c$ 行 K 及对应的 V。第 $i$ 个 Q 块和第 $j$ 个 K 块相乘，只产生一个 $B_r\times B_c$ 的分数块。块内每行 query 各自维护最大分数 $m$、指数和 $\ell$ 和加权和 $u$，所有行复用这一轮加载的 K/V。

![图 1b. 以 8 个 token 为例，一个线程块处理 q4、q5，读取三个 KV 块并跳过未来块](figures/112130-flash-tiles.png#0.5)

图 1b 中，$T=8$，$B_r=B_c=2$。只看负责 $q_4,q_5$ 的线程块。

- **块 A、B** 覆盖位置 0 到 3。两个 query 都能看到这四个位置，整块参与计算。
- **块 C** 覆盖位置 4、5。$q_4$ 不能看 $k_5$，将这一项设为 $-\infty$。$q_5$ 可以看两项。即使共用一块 K/V，两行的有效范围也不同。
- **位置 6、7** 对这两个 query 都不可见，可直接跳过整个块。其他 query 块是否读取它，由各自的行号决定。

真正的难点在于，算完块 A 时还不知道后面的分数，因而不知道整行 softmax 的分母。要在丢弃 A 之前用它更新输出，需要把归一化推迟到最后。

### 1.3.3. Online softmax 如何合并不同块？

固定一行 query，记位置 $j$ 的分数和 value 为 $s_j,v_j$。对已处理的位置集合 $\mathcal J$，只保留三个量：

$$
m=\max_{j\in\mathcal J}s_j,\qquad
\ell=\sum_{j\in\mathcal J}e^{s_j-m},\qquad
u=\sum_{j\in\mathcal J}e^{s_j-m}v_j.
$$

$m$ 是当前最大分数，$\ell$ 是减去最大值后的指数和，$u$ 是尚未归一化的加权和。前两者是标量，$u$ 是 $d_v$ 维向量。若序列此时结束，这一行的输出就是 $u/\ell$。

读入新块 $B$ 后，令 $m'=\max(m,\max_{j\in B}s_j)$。若最大值变大，所有历史项都应改用 $m'$ 计算。关键是**每一项需要乘的系数相同**：

$$
e^{s_j-m'}=e^{s_j-m}\underbrace{e^{m-m'}}_{a}.
$$

因此，无需重新读取历史分数或 value。把旧分母和旧加权和同时乘以 $a$，再加上新块的贡献即可。

$$
\begin{aligned}
\ell' &= a\ell+\sum_{j\in B}e^{s_j-m'},\\
u' &= au+\sum_{j\in B}e^{s_j-m'}v_j.
\end{aligned}
$$

如果新块没有更大的分数，$a=1$，直接累加。若最大值变大，$0<a<1$，旧贡献按相同比例缩小。只缩放分母或只缩放分子都会改变结果。

**手算图 1 中的 $q_4$。** 沿用 5 个可见分数 $(0,\ln 2,\ln 4,0,\ln 2)$。为了便于计算，只取每个 value 的同一个分量，依次为 $(2,4,8,2,6)$。每次读两个位置。

![图 1c. q4 的三轮更新，第二轮出现新最大值，两项旧状态都乘以二分之一](figures/112206-flash-online.png#0.5)

1. **块 A** 的最大值是 $\ln 2$，指数权重为 $(0.5,1)$。所以 $\ell=1.5$，$u=0.5\times2+1\times4=5$。
2. **块 B** 将最大值提高到 $\ln 4$，旧贡献要乘 $a=e^{\ln 2-\ln 4}=0.5$。新块的指数权重为 $(1,0.25)$，更新后 $\ell=0.5\times1.5+1.25=2$，$u=0.5\times5+8+0.25\times2=11$。
3. **块 C** 只有位置 4 有效。最大值不变，新增权重为 $0.5$，所以 $\ell=2.5$，$u=11+0.5\times6=14$。最终输出为 $14/2.5=5.6$。

直接用图 1 的整行概率计算，结果也是 $0.1\times2+0.2\times4+0.4\times8+0.1\times2+0.2\times6=5.6$。分块改变了求和顺序，在实数运算下结果相同，浮点运算下可能有舍入差异。

### 1.3.4. 前向伪代码

与 1.1 节的 `attend_one_head` 对照，输入仍是一个 query 和可见前缀。区别在于每轮只保留一个块的分数。`running_max`、`denom`、`numerator` 分别对应 $m,\ell,u$。这里沿用前文的 NumPy，实际 GPU kernel 会并行处理多行。

```python
def flash_one_row(query, keys, values, block_size):
    # keys 和 values 已截到可见前缀，至少包含当前 token
    scale = 1 / np.sqrt(len(query))
    running_max = -np.inf
    denom = 0.0
    numerator = np.zeros(values.shape[1], dtype=np.float32)

    for start in range(0, len(keys), block_size):
        end = start + block_size
        scores = (keys[start:end] @ query) * scale

        # 1. 统一新旧两块的指数基准
        new_max = max(running_max, scores.max())
        rescale = np.exp(running_max - new_max)
        weights = np.exp(scores - new_max)   # 此时还没有归一化

        # 2. 缩放历史贡献，再累加当前块
        denom = rescale * denom + weights.sum()
        numerator = rescale * numerator + weights @ values[start:end]
        running_max = new_max

    # 3. 整行只在最后归一化一次
    output = numerator / denom
    lse = running_max + np.log(denom)
    return output, lse
```

第一次循环中，旧最大值为 $-\infty$，因此 `rescale` 为 0。最后一块若不足 `block_size`，切片自动在可见前缀末尾截断。若实现保留了完整的二维块，则要在求最大值前施加掩码，并跳过对该行完全不可见的块，避免计算 $-\infty-(-\infty)$。

可以直接复现图 1c。令 query 只有一个分量且等于 1，取 key 为目标分数，点积就会得到图中的分数。这里用一维向量仅为方便手算。

```python
query = np.array([1.0])
keys = np.log([1., 2., 4., 1., 2.]).reshape(5, 1)
values = np.array([2., 4., 8., 2., 6.]).reshape(5, 1)
out, lse = flash_one_row(query, keys, values, block_size=2)
# out[0] = 5.6，lse = ln(10)
```

### 1.3.5. 反向没有保存 P，如何计算梯度？

训练时保留 Q、K、V、输出 $O$ 及每行的 $\mathrm{LSE}_i$。这里 $i$ 表示 query 的行号。由前向维护的状态可得

$$
\mathrm{LSE}_i=m_i+\log\ell_i=\log\sum_j e^{S_{ij}},\qquad
P_{ij}=e^{S_{ij}-\mathrm{LSE}_i}.
$$

反向重新计算当前块的 $QK^\top$，使用与前向相同的缩放和掩码，减去已保存的**整行** LSE，再取指数，就能恢复该块的全局概率。若直接对块内分数做 softmax，得到的概率只在块内归一化，会改变梯度。

下面省略 dropout，用 $dO$ 表示上游传入的输出梯度。由 $O=PV$ 得 $dV=P^\top dO$、$dP=dO\,V^\top$。softmax 反向需要每一行的加权和 $D_i$。利用前向输出，可以提前算好这个标量：

$$
D_i=\sum_j P_{ij}\,dP_{ij}
=\sum_j P_{ij}(dO_i\cdot v_j)
=dO_i\cdot O_i.
$$

这样就不必为了求 $D_i$ 再扫一遍所有位置。每个块恢复出 $P_{ij}$ 后，立即计算 $dS_{ij}=P_{ij}(dP_{ij}-D_i)$，再累加到对应的梯度块。以下用 $I,J$ 分别表示当前 query 和 key 的行切片。为方便对照图 1b，行块和列块取相同大小，按前向顺序遍历。示例使用 FP32 输入，`lse` 是将各行 `flash_one_row` 返回的 LSE 依次堆叠得到的一维数组。

```python
def flash_backward(Q, K, V, O, lse, dO, block_size):
    # 一个 head，Q/K: [T, dk]，V/O/dO: [T, dv]，lse: [T]
    T, dk = Q.shape
    scale = 1 / np.sqrt(dk)
    D = (dO * O).sum(axis=1)                 # 每个 query 一项
    dQ = np.zeros_like(Q)
    dK = np.zeros_like(K)
    dV = np.zeros_like(V)

    for i in range(0, T, block_size):
        I = slice(i, min(i + block_size, T))
        for j in range(0, i + 1, block_size):  # 跳过对角线右侧的块
            J = slice(j, min(j + block_size, T))
            scores = (Q[I] @ K[J].T) * scale
            if i == j:                       # 只对对角块做因果掩码
                future = np.triu_indices(len(scores), k=1)
                scores[future] = -np.inf

            # [:, None] 把每行一个标量变成列向量，沿列广播
            prob = np.exp(scores - lse[I, None])
            dV[J] += prob.T @ dO[I]
            dP_block = dO[I] @ V[J].T
            dS_block = prob * (dP_block - D[I, None])
            dQ[I] += (dS_block @ K[J]) * scale
            dK[J] += (dS_block.T @ Q[I]) * scale

    return dQ, dK, dV
```

同一个 Q 块会从多个 K/V 块收到 $dQ$，同一个 K/V 块也会从多个 Q 块收到 $dK,dV$，因此这里用 `+=`。实际并行实现还要安排好不同线程块之间的梯度规约。

### 1.3.6. 性能分析

- **训练**　固定 head 维度时，有效位置对仍为 $T(T+1)/2$，核心计算量仍是 $O(T^2)$。额外保存的归一化统计量只有每头 $T$ 个标量。32K 长度下，一头的 FP32 LSE 仅占 128 KiB。反向增加了重算分数的 FLOPs，但省去了完整概率矩阵的存取。
- **Prefill**　同一块 K/V 可供多行 query 复用。粗略地说，若一块 K/V 供 $B_r$ 行完整使用，且每个元素占 $b$ bytes，仅相对本次 K/V 加载的算术强度约为 $2B_r/b$ FLOPs/byte。不同线程块仍可能重复加载 K/V，块大小也受寄存器和共享内存容量限制。
- **单 token decode**　每个 head 只有一行新 query，无法像 prefill 一样跨 query 行复用 K/V。第 1.2 节中 BF16 MHA 的估算仍为 $2/2=1$ FLOP/byte。分块可以减少中间结果读写，但 dense attention 仍要访问全部可见 K/V，也不会缩小常驻 KV cache。

### 1.3.7. 不同 FA 版本的核心优化

如下图 1d. 所示，FA/FA2/FA3 各自的核心优化分别为：

 - **FlashAttention** 通过分块、算子融合和反向重算减少 HBM 读写。

 - **FlashAttention-2**（FA2）在前向时**将同一 head 的不同 Q 块（即不同 Q 行）分给多个线程块并行处理**，让小 batch 的长序列也能充分利用 GPU。在线程块内，各 warp 共享 K/V，分别负责不同的 Q 行。每个 warp 都能独立累加对应的输出行，无需跨 warp 合并部分结果。每行输出只在遍历完所有可见的 K/V 块后归一化一次。

 - **FlashAttention-3**（FA3）利用 **Hopper 的异步指令重叠访存与计算**。生产者 warp 通过 TMA 预取下一块 K/V 时，消费者 warpgroup 通过 WGMMA 对当前块做矩阵乘。两个消费者 warpgroup 还可以交替分工，一组计算 softmax 时，另一组继续在 Tensor Core 上做矩阵乘，减少 Tensor Core 的空闲时间。

![图 1d. FA1 分块减少显存读写，FA2 按 Q 行并行计算，FA3 重叠数据预取、矩阵乘与 softmax](figures/124605-flash-versions.png#0.5)

# 2. MQA (Multi-Query Attention) · 2019.11

**核心思路**　MQA 保留 $H$ 个 query heads，让它们共享 1 个 KV head。每处理一个新 token，只需在缓存中追加一对 key 和 value。各个 head 仍用自己的 query 计算注意力权重。

图 2 展示处理第 3 个 token（位置 2）时的一步 decode。**按行看，Head 0 到 Head 3 的 query 都来自同一个 token**，由它的 hidden state 分别经过 4 组投影得到。**按列看，位置 0、1、2 对应 3 个不同的 token**，每列上方的 $(k_j,v_j)$ 是位置 $j$ 的 key 和 value，供 4 个 head 共同读取。

![图 2. 当前 token 的 4 个 query heads 共享 3 个位置的 K/V。每行显示一个 head 的注意力权重及其输出](figures/141347-mqa.png#0.5)

图中，每个 head 用自己的 query 与 3 个 key 分别做点积，将分数缩放后沿位置维做 softmax，得到一行和为 1 的注意力权重 (attention weights)。以第一行为例，Head 0 的权重为 $(0.7,0.2,0.1)$，输出为 $0.7v_0+0.2v_1+0.1v_2$。再看同一列，位置 0 的 $v_0$ 在 Head 0 中乘以 $0.7$，在 Head 1 中只乘以 $0.2$。两个 head 读取的是同一个向量，给它的权重却不同。

### 2.1. 共享 K/V 的实现

设当前可见的 token 数为 $L$，query 和 key 的维度为 $d_k$，value 的维度为 $d_v$。代码中，`q[h]` 表示当前 token 在第 `h` 个 head 上的 query，`keys[j]` 和 `values[j]` 表示位置 `j` 的共享 K/V。图 2 中 $H=4$、$L=3$，循环执行 4 次，每次都读取相同的 3 对 K/V。

```python
def mqa_step(q, keys, values):
    # q: [H, dk]    keys: [L, dk]    values: [L, dv]
    outputs = []
    for h in range(len(q)):
        # 每个 head 使用自己的 q[h]，共享同一份 keys 和 values
        outputs.append(attend_one_head(q[h], keys, values))
    return np.stack(outputs)               # [H, dv]
```

### 2.2. 性能分析

设每个缓存元素占 $b$ bytes。KV cache 从 MHA 的 $bLH(d_k+d_v)$ 降为 $bL(d_k+d_v)$。K/V 投影的计算量同样降为原来的 $1/H$。但每个 head 仍需访问全部 $L$ 个位置，单步打分和加权求和仍需约 $2HL(d_k+d_v)$ FLOPs。只有在多个 heads 复用读入的 K/V 时，缓存缩减才能充分转化为带宽收益。

## 3. SWA (Sliding Window Attention) · 2020.04

**核心思路**　窗口大小 $W$ 表示每个 query 最多能访问多少个 token，含自身。对位置 $t$ 的 query，只有落在 $\max(0,t-W+1)\le s\le t$ 内的 key 位置 $s$ 可见。窗口随 query 的位置移动，无需额外打分来选择位置。

2019 年的 [Sparse Transformer](https://arxiv.org/abs/1904.10509) 已在部分 head 中使用局部因果窗口。这里按 [Longformer](https://arxiv.org/abs/2004.05150) 明确使用 Sliding Window Attention 这一名称的时间排序。下图展示的是自回归解码中的单向窗口，Mistral 7B 后来也使用了这种机制。

![图 3. 保留四个位置的环形 KV cache，逻辑位置与物理槽位分离](figures/135037-swa.png#0.5)

## 3.1. 环形 KV cache

以共享 K/V 的 MQA 为例，用长度为 $W$ 的数组保存 K/V。逻辑位置 $\text{pos}$ 对应的物理槽位为 $\text{pos}\bmod W$。先覆盖刚离开窗口的位置，再按从旧到新的顺序读取。最后调用第 2 节的 `mqa_step`。

```python
def swa_step(q, k, v, key_cache, value_cache, t):
    # key_cache: [W, dk]    value_cache: [W, dv]
    W = len(key_cache)
    write_slot = t % W
    key_cache[write_slot] = k
    value_cache[write_slot] = v

    first = max(0, t - W + 1)              # 窗口中最早的位置
    slots = []
    for pos in range(first, t + 1):         # 包含当前位置 t
        slots.append(pos % W)

    keys = key_cache[slots]
    values = value_cache[slots]
    return mqa_step(q, keys, values)
```

图 3 中 $t=6$ 时，逻辑位置 $[3,4,5,6]$ 对应物理槽位 $[3,0,1,2]$。若使用 RoPE，位置编码必须使用逻辑位置。实际 kernel 可分两段读取环形缓冲区，避免额外拷贝。

## 3.2. 性能分析

设前缀长为 $L=t+1$，key 和 value 的维度分别为 $d_k,d_v$，每个元素占 $b$ bytes。上例只有一份 K/V，有效缓存占 $b\min(L,W)(d_k+d_v)$ bytes。若有 $G$ 个 KV heads，容量再乘 $G$。预分配的环形缓冲区按 $W$ 个位置分配。

图 3a 以序列长度 $T=5$、窗口大小 $W=3$（含当前位置）为例。左图每个带白点的格子代表一个有效的 query–key 位置对。右图沿箭头追踪输入信息如何跨层传递。

![图 3a. 单层 SWA 有 12 个有效位置对。输入位置 0 的信息可经第 1 层的位置 2 传到第 2 层的位置 4](figures/144958-swa-window.png#0.5)

- **训练 / prefill**　计算左图的全部 5 行。前两行的窗口还没填满，分别只有 1、2 个可见位置，之后每行有 3 个。每头共 $1+2+3+3+3=12$ 个有效位置对，全局因果注意力有 15 个。一般地，位置 $t$ 能看到 $\min(t+1,W)$ 个位置，整段合计 $\sum_{t=0}^{T-1}\min(t+1,W)$ 对。若 kernel 跳过窗口外的整块计算，固定 head 维度时，计算复杂度为 $O(TW)$。先算完整的 $QK^\top$ 再加 mask 仍需 $O(T^2)$。
- **Decode**　处理位置 4 时只算左图最后一行。$q_4$ 只与 $k_2,k_3,k_4$ 打分，再对 $v_2,v_3,v_4$ 加权求和。每步每头最多读取 $W$ 个位置的 K/V，计算复杂度为 $O(W)$。
- **感受野**　右图中，第 2 层的位置 4 只能直接访问第 1 层的位置 2、3、4。其中位置 2 已融合输入位置 0、1、2 的信息，因此两层后，全部 5 个输入位置都可能影响位置 4。每层窗口包含自身，最多向前扩展 $W-1$ 个位置。叠加 $n$ 层后，位置 $t$ 的理论感受野为 $\min(t+1,1+n(W-1))$。窗口外的信息必须经中间层传递，当前层无法直接读取远处的 K/V。

# 4. GQA (Grouped-Query Attention) · 2023.05

**核心思路**　GQA 在 MHA 每头独立和 MQA 全部共享之间做折中。保留 $H$ 个 Q heads，把 KV heads 减到 $G$ 个。假设 $H$ 能被 $G$ 整除，每组 $R=H/G$ 个连续的 Q heads 共享一份 K/V。从 0 开始编号，第 $h$ 个 Q head 使用第 $\lfloor h/R\rfloor$ 个 KV head。$G=H$ 时为 MHA，$G=1$ 时为 MQA。

![图 4. 固定四个 query heads，比较四份、两份和一份 KV 的映射](figures/135158-sharing.png#0.5)

以图 4 中间为例，Q0 和 Q1 都访问 KV0，但各自的 query 不同，因而各自有一行 softmax 权重。**共享的是 K/V，保留的是每个 Q head 独立的注意力分布。**

## 4.1. 按组计算

当前 token 的 K/V 已写入缓存。$L$ 是含当前 token 的可见长度，$d_k$ 是每头 Q/K 维度，$d_v$ 是每头 V 维度。沿用第 1 节的 `attend_one_head`，只改一处下标。

```python
def gqa_step(q, keys, values):
    # q: [H, dk]    keys: [L, G, dk]    values: [L, G, dv]
    H = len(q)
    G = keys.shape[1]
    assert H % G == 0
    group_size = H // G

    outputs = []
    for h in range(H):
        g = h // group_size                # 例如 4 个 Q 头映射到 [0, 0, 1, 1]
        out = attend_one_head(q[h], keys[:, g], values[:, g])
        outputs.append(out)
    return np.stack(outputs)               # [H, dv]
```

以图 4 中的 Q1 为例，`h = 1`，`group_size = 2`，所以 `g = 0`。它用自己的 `q[1]` 和第 0 组 K/V 计算，和 Q0 的区别只在 query。

直接将 K/V 沿 head 维 `repeat_interleave(R)` 再调用 MHA，数值上等价。若中间张量真的展开到 $H$ 份，临时显存和读写流量都会增加。上面的写法保留 $G$ 份 K/V，实际 kernel 还需要让同组 query 复用加载到片上的同一个 KV tile。

## 4.2. 性能分析

设输入序列长度为 $T$，hidden size 为 $D$，每个缓存元素占 $b$ bytes。

- **KV cache** 降至 $bLG(d_k+d_v)$ bytes，为 MHA 的 $G/H$。例如 $H=32,G=8$ 时，每个 token 追加的 KV 变为原来的 $1/4$。
- **计算量**中，K/V 投影从 $2TDH(d_k+d_v)$ 降到 $2TDG(d_k+d_v)$。Q/O 投影及 $QK^\top,PV$ 的计算量保持不变，仍有 $H$ 个 query heads 对全部位置打分。
- **Decode** 理想算术强度提高到 $2H/(bG)$ FLOPs/byte。在 tensor parallel 中，若 KV heads 少于 TP ranks，按 head 切分可能需要复制部分 KV，此时单卡实际节省量还取决于布局。

**与 SWA 组合**　GQA 决定不同 query heads 共享哪份 K/V，SWA 决定每份 K/V 要读哪些位置。将第 3 节环形缓存的形状改为 `[W, G, dk]` 和 `[W, G, dv]`，最后一行改为 `return gqa_step(q, keys, values)`，就得到第 8 节算例中的 SWA + GQA。

# 5. MLA (Multi-Head Latent Attention) · 2024.05

**核心思路**　MLA 让每个 head 保留自己的 query、key 和 value，同时压缩推理时的 KV cache。以单步 decode 为例，当前位置 $t$ 的输入向量（hidden state）$x_t$ 经过两条独立的投影路径。**Q 分支生成当前步的 query，KV 分支生成需要留给后续 token 的缓存。**

## 5.1. 从 hidden state 到 Q、K、V

采用行向量记法。下标 $h$ 表示 head 编号，$t$ 表示当前 token 的位置，$s$ 表示任一可见位置（含当前）。上标 $C$ 表示内容分量，$R$ 表示应用了 RoPE 的位置分量。

![图 5. 从当前 token 的输入向量出发，Q 分支生成各 head 的 query，KV 分支写入共享缓存。底部展示吸收投影后的打分和聚合](figures/113604-mla.png#0.5)

**Q 分支。** 以 DeepSeek-V2 的维度配置为例，归一化步骤沿用 DeepSeek-V3 的参考实现。先把 $x_t$ 下投影并归一化，得到所有 $H$ 个 heads 共用的中间向量 $c_t^Q$（Q latent）。第 $h$ 个 head 再用自己的两组投影权重 $U_h^{QC}$ 和 $U_h^{QR}$ 生成 query 的两部分：

$$
c_t^Q=\operatorname{RMSNorm}(x_t W^{DQ}),\qquad
q_h^C=c_t^Q U_h^{QC},\qquad
q_h^R=\operatorname{RoPE}_t(c_t^Q U_h^{QR}).
$$

这里 $W^{DQ}$ 是 Q 的下投影矩阵。图 5 中，5120 维的 $x_t$ 先压缩到 1536 维，再为每个 head 生成 $d_c=128$ 维的内容 query 和 $d_p=64$ 维的位置 query。两者拼接成 192 维的 $q_h=[q_h^C,q_h^R]$。只有后 64 维做 RoPE。实现中可以一次投影出全部 heads 的结果，再按 head 和特征维拆分。

**KV 分支。** 每个位置 $s$ 在到达时，用另一组权重 $W^{DKV}$ 和 $W^{KR}$ 从 $x_s$ 生成 KV latent $c_s$ 和共享位置 key $k_s^R$：

$$
c_s=\operatorname{RMSNorm}(x_s W^{DKV}),\qquad
k_s^R=\operatorname{RoPE}_s(x_s W^{KR}).
$$

采用压缩缓存时，每层每个 token 只缓存这两项，共 $r+d_p=512+64=576$ 个元素，其中 $r$ 是 KV latent 的维度。**$c_t^Q$ 只用于生成当前 query，$c_s$ 则供所有 head 恢复各自的内容 key 和 value。** 对第 $h$ 个 head，设 $U_h^K$ 和 $U_h^V$ 是它在 K、V 升维矩阵中对应的权重块，value 维度为 $d_v$，则

$$
k_{s,h}^C=c_s U_h^K,\qquad v_{s,h}=c_s U_h^V,\qquad
k_{s,h}=[k_{s,h}^C,k_s^R].
$$

把 query 和 key 的拼接向量做点积，就能看出两条分支怎样配合。内容与内容匹配，位置与位置匹配，两项相加后再统一缩放、做 softmax：

$$
q_h k_{s,h}^\top
= q_h^C(k_{s,h}^C)^\top + q_h^R(k_s^R)^\top.
$$

## 5.2. 通过矩阵结合律吸收升维矩阵 (Weight Absorption)

设可见前缀长为 $L=t+1$。把各位置的 $c_s$ 和 $k_s^R$ 按行堆叠，得到共享缓存 $C\in\mathbb R^{L\times r}$ 和 $K^R\in\mathbb R^{L\times d_p}$。直接展开时，每个 head 都要为 $L$ 个位置生成内容 key 和 value：

$$
K_h^C=CU_h^K,\quad V_h=CU_h^V,\qquad
U_h^K\in\mathbb R^{r\times d_c},\quad U_h^V\in\mathbb R^{r\times d_v}.
$$

单步 decode 时，每个 head 只有一个新的 query。利用矩阵乘法的结合律，可以让两次投影都只作用于一个向量，省去对整个前缀的展开。

**第一步，把 key 的升维移到 query 侧。** 对当前 query，只需做一次 $q_h^C(U_h^K)^\top$，把 $d_c$ 维内容 query 变成 $r$ 维的 `latent_query`（图中为 $128\to512$ 维）。这样就能直接与缓存中的每一行 $c_s$ 做点积：

$$
q_h^C(K_h^C)^\top=q_h^C(CU_h^K)^\top
=\underbrace{q_h^C(U_h^K)^\top}_{1\times r}C^\top.
$$

**第二步，把 value 的升维移到加权求和后。** 加上独立的 RoPE 分支，得到第 $h$ 个 head 的位置权重 $p_h$ 和输出 $o_h$：

$$
p_h=\operatorname{softmax}\left(
\frac{[q_h^C(U_h^K)^\top]C^\top+q_h^R(K^R)^\top}{\sqrt{d_c+d_p}}
\right),\qquad
o_h=p_h(CU_h^V)=(p_h C)U_h^V.
$$

这里 $p_h C$ 是用同一行注意力权重对 $L$ 个 latent 求出的加权和。只需对这个 $r$ 维向量做一次投影，就得到 $d_v$ 维的输出。最后拼接各 head 的输出，再做输出投影。

**为什么要解耦 RoPE？** 记 $R_t$、$R_s$ 分别为 query 位置 $t$、key 位置 $s$ 的旋转矩阵。若给展开后的内容 query 和 key 都做 RoPE，打分中会出现 $q_h^C R_t R_s^\top (U_h^K)^\top c_s^\top$。中间的 $R_s$ 随 key 位置变化，无法预先算出一个对所有 $s$ 通用的吸收后 query。将位置相关部分单独拿出来，content 分支就能复用同一个变换结果。

## 5.3. 伪代码实现

下面用伪代码展示 DeepSeek-V3 的 `MLA.forward` 在启用低秩 Q 投影时如何生成当前 query、更新共享 KV 缓存。以单个 token 为例，`q_down`、`q_up` 和 `kv_down` 是线性层，`q_norm` 和 `kv_norm` 是各自的 RMSNorm，`rope(x, t)` 按位置 $t$ 旋转向量。用 `C` 和 `pos_keys` 分别表示预分配的 KV latent 和位置 key 缓存。

```python
def mla_project(x_t, t, C, pos_keys, H, dc, dp, q_down, q_norm, q_up,
                kv_down, kv_norm, rope):
    # Q 分支：先生成一个 Q latent，再一次性投影出所有 head 的 query
    q_latent = q_norm(q_down(x_t))             # [1536]
    q = q_up(q_latent).reshape(H, dc + dp)     # [128, 192]
    q_content = q[:, :dc]                      # [128, 128]，不做 RoPE
    q_pos = rope(q[:, dc:], t)                 # [128, 64]

    # KV 分支：每个 token 只写一行，共享缓存没有 head 维
    kv = kv_down(x_t)                          # [512 + 64]
    r = C.shape[1]
    C[t] = kv_norm(kv[:r])                     # [512]
    pos_keys[t] = rope(kv[r:], t)              # [64]
    return q_content, q_pos
```

注释中的形状沿用图 5 的配置。固定第 $h$ 个 head，取返回值的第 $h$ 行 `q_content[h]` 和 `q_pos[h]`，即 $q_h^C$ 和 $q_h^R$。下面两个函数都接收这个 head 的 query、可见缓存 `C[:t+1]` 和 `pos_keys[:t+1]`，以及该 head 的 `U_key` 和 `U_value`。

**直接展开 K/V。**

```python
def mla_expanded(q_content, q_pos, C, pos_keys, U_key, U_value):
    # C: [L, r]    pos_keys: [L, dp]
    keys = C @ U_key                       # [L, dc]，每个位置都升维
    values = C @ U_value                   # [L, dv]

    content_score = keys @ q_content       # [L]
    position_score = pos_keys @ q_pos      # [L]
    scale = 1 / np.sqrt(len(q_content) + len(q_pos))
    weights = softmax((content_score + position_score) * scale)
    return weights @ values                # [dv]
```

再看吸收后的写法。打分前只变换一次 query，聚合后只变换一次加权结果。对照上面的代码，位置分支和 softmax 完全相同。

```python
def mla_absorbed(q_content, q_pos, C, pos_keys, U_key, U_value):
    latent_query = q_content @ U_key.T     # [dc] → [r]
    content_score = C @ latent_query       # [L]，直接和缓存打分
    position_score = pos_keys @ q_pos      # [L]
    scale = 1 / np.sqrt(len(q_content) + len(q_pos))
    weights = softmax((content_score + position_score) * scale)

    latent_output = weights @ C            # [L] @ [L, r] → [r]
    return latent_output @ U_value         # [r] → [dv]
```

注意 `scale` 沿用吸收前的维度 $d_c+d_p$，即使现在实际计算点积的维度为 $r+d_p$。这里忽略 YaRN 等额外的缩放。两条路径在实数算术下等价，低精度计算可能因运算顺序不同产生舍入误差。

## 5.4. 性能分析

沿用图 5 的配置，$H=128$，$r=512$，$d_c=d_v=128$，$d_p=64$。FLOPs 按单个 head 计算。显存读写按单层、单步 decode 估算，前缀长 $L=32768$，BF16 每个元素占 $b=2$ bytes。假设位置 key 跨头共享，每份缓存只读一次。

| 路径     | 每个有效位置对的核心 FLOPs | 额外投影 FLOPs                    | KV 显存读写（全部 heads）                                    |
| -------- | -------------------------: | --------------------------------- | ------------------------------------------------------------ |
| 展开 K/V |       $2(d_c+d_p+d_v)=640$ | 每个 KV 位置 $2r(d_c+d_v)=262144$ | 读展开缓存 $bL[H(d_c+d_v)+d_p]/2^{20}=2052$ MiB，写 $b[H(d_c+d_v)+d_p]=65664$ bytes |
| 吸收投影 |           $2(2r+d_p)=2176$ | 每个 query $2r(d_c+d_v)=262144$   | 读压缩缓存 $bL(r+d_p)/2^{20}=36$ MiB，写 $b(r+d_p)=1152$ bytes |

- **训练 / prefill**　多行 query 可复用展开的 K/V，通常先展开，每对的核心 FLOPs 为吸收路径的 $640/2176\approx29.4\%$。Prefill 结束后仍可只保留压缩缓存。
- **Decode**　每头只有一行新 query，通常用权重吸收直接读取压缩缓存，避免每步重新展开整个前缀。理想 KV 读写量为常驻展开 K/V 时的 $(r+d_p)/[H(d_c+d_v)+d_p]=1/57$。

# 6. DSA (DeepSeek Sparse Attention) · 2025.09

**核心思路**　[DeepSeek-V3.2-Exp](https://api-docs.deepseek.com/news/news250929/) 首次公开了 DSA。它在 MLA 的基础上训练一个轻量的 Lightning Indexer。当前 query 位于 $t$，前缀有 $L=t+1$ 个可见位置（含自身）。indexer 从中选出得分最高的至多 $K$ 个位置。全部 $H$ 个主 attention heads 共享这组选中位置，各自计算 softmax 权重。

![图 6. 八个候选位置中选中 1、4、7，两个主 heads 共享位置但概率不同](figures/135415-dsa.png#0.5)

图 6 中，indexer 选出的位置集合为 $\{1,4,7\}$。按位置升序列出，head 0 最关注位置 4，head 1 最关注位置 1。两者都可以与 indexer 的排序不同。未入选的位置也保留在缓存里，下一个 query 仍有机会选中它们。

## 6.1. Lightning Indexer 与主 attention

**第一步，生成 index key、index query 和标量权重。** 以 [DeepSeek-V3.2 的实现](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/inference/model.py#L401) 为例，indexer 有 $H_I=64$ 个 heads，每头维度 $d_I=128$。每来一个 token，indexer 只需缓存 **1 个共享 key**，当步使用的 **64 个 query 和 64 个标量权重** 用完即可丢弃。

沿用行向量记法。$x_t$ 是当前层 attention 的输入，$c_t^Q=\operatorname{RMSNorm}(x_tW^{DQ})$ 是 MLA 已经算好的 Q latent。记 $R_t^I$ 为 indexer 的部分 RoPE，它只旋转向量的前 64 维，后 64 维保持不变。

$$
\begin{aligned}
k_s^I &= R_s^I\!\left(\operatorname{LayerNorm}(x_s W_K^I)\right),\\
q_{t,j}^I &= R_t^I\!\left(c_t^Q W_{Q,j}^I\right),\\
w_{t,j} &= \frac{(x_t W_w^I)_j}{\sqrt{H_I d_I}}.
\end{aligned}
$$

- **Index key**　位置 $s$ 到达时，$W_K^I$ 将 7168 维的 $x_s$ 直接投影到 128 维，经 LayerNorm 和部分 RoPE 后写入索引缓存。所有 index heads 共享这一行，后续 query 可以反复读取它。它与 MLA 缓存的 $c_s$、$k_s^R$ 分开存储。
- **Index query**　indexer 与 MLA 共享 1536 维的 $c_t^Q$，再用自己的升维矩阵一次投影出 $64\times128$ 个元素。$W_{Q,j}^I$ 是其中第 $j$ 个 head 的权重块，每头单独做部分 RoPE。
- **标量权重**　$W_w^I$ 将 $x_t$ 直接投影成 64 个数，每头一个。上式把跨头求和的缩放 $1/\sqrt{H_I}$ 和点积的缩放 $1/\sqrt{d_I}$ 都并入了 $w_{t,j}$。标量权重随当前 token 和 head 变化，对所有候选位置 $s$ 共用，不做 softmax，可以为负。

下面用 `index_k`、`index_q` 和 `weights_proj` 表示这三个线性层。`q_latent` 直接复用 MLA 的中间结果，`rope` 只旋转传入的切片。

```python
def index_project(x_t, q_latent, t, key_cache, index_q, index_k,
                  k_norm, weights_proj, rope):
    k = k_norm(index_k(x_t))                  # [128]，LayerNorm
    k[:64] = rope(k[:64], t)
    key_cache[t] = k                         # 每步只追加一个共享 key

    q = index_q(q_latent).reshape(64, 128)    # [64, 128]
    q[:, :64] = rope(q[:, :64], t)
    w = weights_proj(x_t) / np.sqrt(64 * 128) # [64]
    return q, key_cache[:t + 1], w
```

为突出投影过程，这里省略了 Hadamard 变换和 FP8 量化。参考实现先对 Q、K 做相同的归一化 Hadamard 变换，量化前点积保持不变。量化后，代码将 `q_scale` 乘入权重，`k_scale` 随 key 一起缓存。

**第二步，选位置。** 对每个可见位置 $s$，各头先计算点积并做 ReLU，再乘以各自的标量权重。将各头的贡献相加得到总分 $I_{t,s}$，取分数最高的至多 $K$ 个位置组成 $\mathcal S_t$。

$$
I_{t,s}=\sum_{j=1}^{H_I} w_{t,j}
\operatorname{ReLU}\left(q_{t,j}^I\cdot k_s^I\right),\qquad
\mathcal S_t=\operatorname{TopKIndices}_{s\le t}(I_{t,s},\min(K,t+1)).
$$

```python
def select_positions(index_queries, index_keys, head_weights, top_k):
    # index_queries: [HI, dI]    index_keys: [L, dI]
    L = len(index_keys)
    if L <= top_k:
        return np.arange(L)                # 全部可见，无需筛选

    scores = np.zeros(L, dtype=np.float32)
    for j in range(len(index_queries)):
        dots = index_keys @ index_queries[j]
        positive = np.maximum(dots, 0)     # ReLU
        scores += head_weights[j] * positive

    ranked = np.argsort(-scores)           # 按分数从高到低排列位置
    return ranked[:top_k]                  # 只返回位置编号
```

**第三步，取出对应的缓存，再算主 attention。** 令 `C` 的每行是一个 $r$ 维 MLA latent，`pos_keys` 的每行是一个 $d_p$ 维位置 key。`ids` 是上一步得到的位置编号。第 5 节的 `mla_absorbed` 只需换掉这两份输入。

```python
def dsa_step(ids, q_content, q_pos, C, pos_keys, U_key, U_value):
    selected_C = C[ids]                    # 只取选中的 latent
    selected_pos = pos_keys[ids]           # 同一批位置，顺序必须一致

    outputs = []
    for h in range(len(q_content)):
        out = mla_absorbed(q_content[h], q_pos[h],
                           selected_C, selected_pos, U_key[h], U_value[h])
        outputs.append(out)
    return np.stack(outputs)
```

将 `index_project` 返回的三个量依次传给 `select_positions`，再把选出的 `ids` 传给 `dsa_step`。图 6 中 `ranked[:3]` 返回 `[4, 1, 7]`，图中按原位置显示为 `[1, 4, 7]`。只要两份缓存使用相同的排列，最终加权和就相同。实际 kernel 可直接做 Top-K，省去示例中的全排序。

整段 prefill 时，每行 query 的可见前缀都不同，必须先排除未来位置，再做 top-K。先做 top-K 再给 attention 加 casual mask 可能 mask 掉 top-K 选到的 token，其会抢走本该留给可见 token 的 top-K 名额。

## 6.2. Top-K 不可导，indexer 如何训练？

DeepSeek-V3.2 技术报告采用两阶段训练：

1. **Dense warm-up**。冻结主模型，保留 dense attention。将主 attention 各头的 softmax 概率相加，再在 token 维归一化得到目标分布 $p$，用 $D_{\mathrm{KL}}(p\parallel\operatorname{softmax}(I))$ 训练 indexer。
2. **Sparse training**。对每个 query，indexer 先选出得分最高的 $K$ 个位置，主 attention 只在这些位置上计算注意力。将各头的注意力概率取平均，得到目标分布 $p$，再对同一批位置的 indexer 分数做 softmax，得到预测分布 $q$。训练时，Top-$K$ 选出的索引视为常量，语言建模 loss 的梯度无法通过索引传给 indexer，因此只更新主模型。indexer 则通过最小化 $D_{\mathrm{KL}}(p\parallel q)$ 学习给主 attention 更关注的位置打更高的分。对 indexer 的输入和目标分布 $p$ 做 `detach`，可阻止该损失的梯度回传到主模型。

## 6.3. 性能分析

以采用 Weight Absorption 的 MLA 为基准，比较开启 DSA 前后的计算量和显存开销。设可见序列长度为 $L$，主 attention 有 $H$ 个 heads，KV latent 维度为 $r$，RoPE 维度为 $d_p$。Lightning Indexer 有 $H_I$ 个 heads，每头维度为 $d_I$，最多选取 $K$ 个位置。以下假设 $L>K$。

### 6.3.1. FLOPs

单步 decode 时，MLA 的每个 head 都需要与全部 $L$ 个位置计算注意力。其中，计算 attention scores 需要 $2L(r+d_p)$ FLOPs，对 KV latent 加权求和需要 $2Lr$ FLOPs。开启 DSA 后，主 attention 只需处理选中的 $K$ 个位置，但 indexer 仍需扫描全部 $L$ 个位置。

$$
\begin{aligned}
\mathrm{FLOPs}_{\mathrm{MLA}}
&= 2HL(2r+d_p),\\
\mathrm{FLOPs}_{\mathrm{DSA}}
&= \underbrace{2H_ILd_I}_{\text{Indexer}}
+ \underbrace{2HK(2r+d_p)}_{\text{Sparse MLA}}.
\end{aligned}
$$

因此，开启 DSA 后的计算量占原来的比例为

$$
\frac{\mathrm{FLOPs}_{\mathrm{DSA}}}{\mathrm{FLOPs}_{\mathrm{MLA}}}
=\frac{H_Id_I}{H(2r+d_p)}+\frac{K}{L}.
$$

以 DeepSeek-V3.2 的配置为例，$H=128$，$r=512$，$d_p=64$，$H_I=64$，$d_I=128$，$K=2048$。当 $L=32768$ 时，indexer 的计算量约为原 MLA 的 5.9%，稀疏主 attention 的计算量为原来的 6.25%，合计约为 **12.1%（计算量降低至约 1/8.2）**。

对于训练和 prefill，设整段序列长度为 $T$。主 attention 的计算复杂度从 $O(T^2)$ 降至 $O(TK)$，但 indexer 仍需为每个 query 扫描全部可见位置，保留了 $O(T^2)$ 的计算复杂度。由于 indexer 的 head 数量更少、维度更小，且无需对 value 加权求和，其计算开销远低于原来的 dense MLA。

### 6.3.2. 显存

**显存容量（KV Cache）。** DSA 仍需保留全部历史位置的 MLA cache，因为当前未被选中的 token 可能被后续 query 选中。此外，每个位置还需要额外缓存一个所有 index heads 共享的 index key。设 MLA cache 每个元素占 $b$ bytes，每个位置的 index key 连同量化 scale 占 $b_I$ bytes，则

$$
\begin{aligned}
\mathrm{Cache}_{\mathrm{MLA}} &= Lb(r+d_p),\\
\mathrm{Cache}_{\mathrm{DSA}} &= Lb(r+d_p)+Lb_I.
\end{aligned}
$$

沿用上述配置，MLA cache 使用 BF16（$b=2$），index key 使用 FP8，每个位置存储 128 个 FP8 元素和 1 个 FP32 scale（$b_I=132$）。当 $L=32768$ 时，单层缓存从 36 MiB 增加至 40.125 MiB，**显存容量开销增加约 11.5%**。

**显存读写（Memory Access）。** 单步 decode 时，MLA 需要读取全部历史缓存，而 DSA 只需读取全部 index keys 和选中位置的 MLA cache。假设不同 heads 能充分复用读取的数据，则每步理想缓存读取量为

$$
\begin{aligned}
\mathrm{Read}_{\mathrm{MLA}} &= Lb(r+d_p),\\
\mathrm{Read}_{\mathrm{DSA}} &= \underbrace{Lb_I}_{\text{Indexer}}
+\underbrace{Kb(r+d_p)}_{\text{Sparse MLA}}.
\end{aligned}
$$

当 $L=32768$ 时，DSA 每步读取 4.125 MiB 的 index keys 和 2.25 MiB 的 MLA cache，合计 6.375 MiB，相比原来的 36 MiB，**显存读取量降低至约 1/5.6**。

| 单层、单步 decode（32K context） | MLA | DSA + MLA |
| --- | ---: | ---: |
| 计算量（GFLOPs） | 9.127 | 1.107 |
| 缓存容量（MiB） | 36 | 40.125 |
| 理想缓存读取量（MiB） | 36 | 6.375 |

**DSA 的核心收益是以少量额外的显存容量，换取长上下文下显著减少的计算量和显存读取量。** 当 $K$ 固定时，序列越长，稀疏主 attention 的相对开销越低，但 indexer 的全量扫描仍会限制整体加速比。上述估算只考虑 attention 打分、加权求和及缓存读取，实际性能还受到额外投影、Top-K 筛选、非连续访存和稀疏 kernel 执行效率的影响。

# 7. Linear Attention / DeltaNet / Gated DeltaNet

**核心思路**　把历史 K/V 压缩到一张固定大小的状态矩阵里。三种方法的区别在于如何处理新信息。Linear Attention 直接累加，DeltaNet 先读出已有的预测，只写入差额，Gated DeltaNet 还会在读写前衰减历史。

以下只看一个 head。位置 $t$ 的输入经投影得到 $d_k$ 维的 query $q_t$、key $k_t$ 和 $d_v$ 维的 value $v_t$，均用列向量表示。状态 $S_t\in\mathbb R^{d_k\times d_v}$ 从全零矩阵开始更新，$o_t$ 是当前输出。

## 7.1. Linear Attention · 2020.06

先看不带 softmax 和归一化的点积 attention。用 $s$ 遍历所有可见位置，借助矩阵乘法的结合律，可以把与当前 query 无关的部分提前算好。

$$
o_t=\sum_{s\le t}v_s(k_s^\top q_t)
=\underbrace{\left(\sum_{s\le t}k_s v_s^\top\right)^\top}_{S_t^\top}q_t,
\qquad S_t=S_{t-1}+k_t v_t^\top.
$$

每步只需把当前 key 和 value 的外积加到 $S$，再用 query 读一次 $S$。例如 $k_t=(1,0)^\top$ 时，外积只把 $v_t^\top$ 加到第一行。若同一个 key 先后写入两个 value，再用它查询，得到的是两者之和。

原论文用非负特征映射 $\phi$ 变换 Q/K，并用权重之和归一化。此时还要维护一个累加向量 $z_t$，初值为零。

$$
S_t=S_{t-1}+\phi(k_t)v_t^\top,\qquad
z_t=z_{t-1}+\phi(k_t),\qquad
o_t=\frac{S_t^\top\phi(q_t)}{z_t^\top\phi(q_t)}.
$$

如果只写入同一个 key 两次，归一化后读出的是两个 value 的平均值。为了单独比较写入规则，下文的 Linear Attention 统一采用第一种无归一化形式。

## 7.2. DeltaNet · 2021.02

如果新 value 是对旧值的修正，直接累加就会保留过多旧信息。DeltaNet 先用 **key** 读出更新前的预测 $\hat v_t$，再按写入门 $\beta_t$ 修正预测误差，最后用 **query** 读取更新后的状态。

$$
\hat v_t=S_{t-1}^\top k_t,\qquad
S_t=S_{t-1}+\beta_t k_t(v_t-\hat v_t)^\top,\qquad
o_t=S_t^\top q_t.
$$

$\beta_t\in[0,1]$ 是由当前输入生成的标量。若 $\|k_t\|_2=1$，更新后用同一个 key 查询，得到

$$
S_t^\top k_t=(1-\beta_t)\hat v_t+\beta_t v_t.
$$

因此 $\beta_t=0.5$ 时只修正一半误差，$\beta_t=1$ 时旧预测被完整替换。与 $k_t$ 正交的 key 读数不变，其他 key 的读数可能受到影响。

这条更新规则也称为 **Delta Rule**。它等价于对重构误差 $\tfrac12\|S^\top k_t-v_t\|_2^2$ 做一步学习率为 $\beta_t$ 的梯度下降。这里更新的是前向过程中的序列状态 $S$，模型参数保持不变。

## 7.3. Gated DeltaNet · 2024.12

当话题切换时，旧信息可能分布在许多 key 上。Gated DeltaNet 为每个 token 的每个 head 再生成一个标量 $\alpha_t\in[0,1]$，先让整张状态保留原来的 $\alpha_t$ 倍，再执行 Delta Rule。

$$
\bar S_t=\alpha_t S_{t-1},\qquad
\hat v_t=\bar S_t^\top k_t,\qquad
S_t=\bar S_t+\beta_t k_t(v_t-\hat v_t)^\top,\qquad
o_t=S_t^\top q_t.
$$

**$\alpha_t$ 控制保留多少历史，$\beta_t$ 控制修正多少误差。** 当 $\alpha_t=1$ 时，更新退化为 DeltaNet。当 $\beta_t=0$ 时，只执行衰减。

![图 7. 对同一个 key，分别累加 value、修正误差、先衰减再修正](figures/171957-linear-delta.png#0.5)

图 7 中，$q_t=k_t=(1,0)^\top$，目标 $v_t=(8,3)^\top$。DeltaNet 从第一行读出 $(4,2)$，修正一半误差后得到 $(6,2.5)$。Gated DeltaNet 先把两行都减半，再从第一行读出 $(2,1)$，修正后得到 $(5,2)$。**第二行没有参与写入，却也从 $(2,4)$ 变成了 $(1,2)$**，第 8 节的 KDA 可以单独保留这一行。

## 7.4. 伪代码与性能分析

以下函数每次处理一个 token。`state` 的形状为 `[dk, dv]`，其余向量均为一维数组。`np.outer(key, value)` 的第 `i` 行等于 `key[i] * value`。

```python
def linear_step(query, key, value, state):
    updated = state + np.outer(key, value)        # 直接累加
    return query @ updated, updated

def delta_step(query, key, value, beta, state):
    prediction = key @ state                     # 写入前，用 key 预测
    error = value - prediction
    updated = state + np.outer(key, beta * error)
    return query @ updated, updated              # 写入后，用 query 读取

def gated_delta_step(query, key, value, alpha, beta, state):
    decayed = alpha * state                      # 所有行共享一个衰减系数
    return delta_step(query, key, value, beta, decayed)
```

按每个 head、每个 decode 步统计，一次乘加计 2 FLOPs。设状态元素占 $b_s$ bytes，假设 kernel 只从显存读一次旧状态、写一次新状态，忽略投影、门值生成和低阶向量运算。

| 方法             | 核心计算           | 近似 FLOPs | 状态读写合计 (bytes) |
| ---------------- | ------------------ | ---------: | -------------------: |
| Linear Attention | 外积累加、输出     |  $4d_kd_v$ |        $2b_s d_kd_v$ |
| DeltaNet         | 多一次 key 预测    |  $6d_kd_v$ |        $2b_s d_kd_v$ |
| Gated DeltaNet   | 再多一次整矩阵衰减 |  $7d_kd_v$ |        $2b_s d_kd_v$ |

处理长度为 $T$ 的序列，每头前向计算量为 $\Theta(Td_kd_v)$。Decode 时每头只保留 $d_kd_v$ 个状态元素，单步开销与历史长度无关。训练时可在块内并行计算、块间传递状态，仍需保存或重算中间激活。

# 8. KDA (Kimi Delta Attention) · 2025.10

**核心思路**　在位置 $t$，每个 head 接收 $d_k$ 维的 query $q_t$ 和 key $k_t$，以及 $d_v$ 维的 value $v_t$。历史保存在固定大小的状态矩阵 $S_t\in\mathbb R^{d_k\times d_v}$ 中。到达一个新 token 时，先逐通道衰减历史，用当前 key 读出旧预测，再只写入预测与目标 value 之间的差值，最后用 query 读出更新后的状态。

## 8.1. 从整张矩阵衰减到逐行衰减

沿用图 7 的例子。如果希望第一行减半，同时完整保留第二行，Gated DeltaNet 的单个标量无法满足这两个要求。KDA 将衰减门改为 $d_k$ 维向量 $\alpha_t$，第 $i$ 个分量只控制 $S_{t-1}$ 第 $i$ 行的保留比例。

记 $\bar S_t$ 为衰减后的状态，$\hat v_t$ 为当前 key 读出的预测，标量 $\beta_t$ 控制误差修正比例，$o_t$ 为输出。各向量均为列向量。

$$
\begin{aligned}
\bar S_t &= \operatorname{Diag}(\alpha_t)S_{t-1},\\
\hat v_t &= \bar S_t^\top k_t,\\
S_t &= \bar S_t+\beta_t k_t(v_t-\hat v_t)^\top,\\
o_t &= S_t^\top q_t.
\end{aligned}
$$

![图 8. 二维 KDA 状态的逐通道衰减和秩一修正](figures/172210-kda.png#0.5)

图 8 中取 $\alpha_t=(0.5,1)^\top$。由于 $k_t=(1,0)^\top$，残差只写入第一行。若下一次用 $(0,1)^\top$ 查询此时的状态，KDA 能读出完整的 $(2,4)$，而图 7 中的 Gated DeltaNet 只能读出 $(1,2)$。

## 8.2. 伪代码实现

Kimi Linear 中，Q/K/V 投影后经过短因果卷积和 SiLU，Q/K 再做 L2 normalization。$\alpha$ 由低秩投影和衰减函数生成，$\beta$ 由标量投影加 sigmoid 得到。

下面只更新一个 head。序列开始时 `state` 为全零矩阵。`alpha` 给出每一行保留多少，标量 `beta` 控制本次写入多少。

```python
def kda_step(query, key, value, alpha, beta, state):
    # state: [dk, dv]    query, key, alpha: [dk]    value: [dv]
    decayed = state.copy()
    for i in range(len(key)):
        decayed[i] *= alpha[i]             # 1. 每一行独立衰减

    prediction = key @ decayed             # 2. 旧状态对当前 key 的预测
    error = value - prediction             # 3. 还差多少

    updated = decayed.copy()
    for i in range(len(key)):
        updated[i] += beta * key[i] * error  # 4. 按 key 的分量修正每一行

    output = query @ updated               # 5. 读更新后的状态
    return output, updated                 # updated 传给下一个 token
```

代入图 8 的数值，令 query 和 key 都取第一行。两次读操作的结果分别是 `[2, 1]` 和 `[5, 2]`，中间的写入量为 `0.5 * ([8, 3] - [2, 1]) = [3, 1]`。

```python
state = np.array([[4, 2], [2, 4]], dtype=np.float32)
query = key = np.array([1., 0.])
value = np.array([8., 3.])
alpha = np.array([0.5, 1.0])
output, state = kda_step(query, key, value, alpha, 0.5, state)
# output = [5, 2]，state = [[5, 2], [2, 4]]
```

随后对每个 head 的 `output` 做 RMSNorm，与由当前输入计算的 sigmoid 输出门逐元素相乘，再拼接并做 output projection。实际 decode 除了 $S$ 还需保存短卷积的历史。处理 packed sequences 时，两个独立样本之间要同时重置这两类状态。

## 8.3. 递推如何并行训练？

令 $I$ 为 $d_k$ 阶单位矩阵，$A_t$ 表示旧状态的变换，$B_t$ 表示新写入项。将一次更新写为 $S_t=A_tS_{t-1}+B_t$，其中

$$
A_t=(I-\beta_t k_t k_t^\top)\operatorname{Diag}(\alpha_t),\qquad
B_t=\beta_t k_t v_t^\top.
$$

连续两步可合成为 $(A_2A_1,\ A_2B_1+B_2)$。一整块 token 同样能表示成对块首状态的一次仿射变换。直接构造稠密 $A_t$ 并逐个相乘很贵，KDA 的 chunkwise 算法利用对角衰减和秩一修正，在块内批量计算 key 之间的依赖，通过下三角求解得到修正量，再在块之间传递状态。这样能用矩阵乘处理块内工作，避免训练时按 token 发射大量小 kernel。

- **训练 / prefill** 对长度为 $T$ 的序列和 $H$ 个 heads，逐步递推的算术复杂度为 $\Theta(THd_kd_v)$。固定 head 维度和 chunk size 时，分块算法也随 $T$ 线性增长，但有额外的块内计算。训练时仍需保存或重算中间激活，只有推理的递推状态大小与长度无关。
- **Decode** 设一个状态元素占 $b_s$ bytes，每步读写 $b_sHd_kd_v$ bytes 的状态各一次，核心更新为 $\Theta(Hd_kd_v)$。需要避免把 `decayed`、外积和 `updated` 分别写回 HBM。短上下文时，一张 FP32 状态矩阵可能比短 KV cache 更大。
- **混合架构**中，Kimi Linear 每 3 层 KDA 配 1 层全局 MLA，后者使用 NoPE。按位置增长的缓存仍存在于全局层中。报告第 6.3 节在 1M 上下文讨论的 2.3 倍加速和考虑扩大 batch 后最高 6.3 倍的理论加速，比较口径不同，不能直接套用到单个 KDA kernel。

# 9. 性能对比

## 9.1. 序列变长时，开销如何变化？

训练和 prefill 看整段长度 $T$，decode 看当前可见长度 $L$。DSA 每步最多选 $K$ 个位置，实际选中 $K'=\min(K,L)$ 个。SWA 的窗口大小为 $W$，有效长度为 $W'=\min(W,L)$。

计算单层单序列的容量时，$H$、$G$ 分别表示 Q、KV 的 head 数，$d_k,d_v$ 分别表示每头 Q/K、V 的维度。MLA 每个位置保存 $r$ 维 latent 和 $d_p$ 维位置 key。每个 KV 元素、每个递推状态元素分别占 $b,b_s$ bytes，DSA 还需为每个位置保存 $b_I$ bytes 的索引数据。

| 单层方法                                                | 训练 / prefill 前向           | Decode 一步                     | 常驻状态 (bytes)          |
| ------------------------------------------------------- | ----------------------------- | ------------------------------- | ------------------------- |
| MHA                                                     | $O(T^2)$                      | $O(L)$                          | $bLH(d_k+d_v)$            |
| MQA                                                     | $O(T^2)$                      | $O(L)$                          | $bL(d_k+d_v)$             |
| SWA + GQA                                               | $O(TW)$                       | $O(W')$                         | $bW'G(d_k+d_v)$ 有效数据  |
| GQA                                                     | $O(T^2)$                      | $O(L)$                          | $bLG(d_k+d_v)$            |
| MLA                                                     | $O(T^2)$                      | $O(L)$                          | $bL(r+d_p)$               |
| DSA + MLA                                               | 主分支 $O(TK)$，索引 $O(T^2)$ | 主分支 $O(K')$，索引扫描 $O(L)$ | $L[b(r+d_p)+b_I]$         |
| Linear Attention（无归一化）/ DeltaNet / Gated DeltaNet | $O(T)$                        | $O(1)$                          | $b_sHd_kd_v$              |
| KDA                                                     | $O(T)$                        | $O(1)$                          | $b_sHd_kd_v$ 加短卷积状态 |

## 9.2. 一个 32K decode 的例子

取 $L=32768,H=128,d_k=d_v=128$。GQA 和 SWA + GQA 均用 $G=8$，后者的窗口大小为 $W=4096$。MLA 的每头内容维度 $d_c=128$，位置维度 $d_p=64$，latent 维度 $r=512$。DSA 的 indexer 有 $H_I=64$ 个 heads，每头维度 $d_I=128$，每次最多选 $K=2048$ 个位置。这些 MLA、DSA 维度取自 DeepSeek-V3.2，其他行是为对照构造的配置。统一用 BF16 KV、FP32 递推状态。indexer 每个位置存 128 个 FP8 元素和 1 个 FP32 scale，即 $b_I=132$ bytes。

| 方法                         | 常驻容量 (MiB) | 一步理想读取 (MiB) |        一步核心计算 (GFLOPs) |
| ---------------------------- | -------------: | -----------------: | ---------------------------: |
| MHA                          |           2048 |               2048 |                        2.147 |
| MQA，1 KV head               |             16 |                 16 |                        2.147 |
| SWA + GQA                    |             16 |                 16 |                        0.268 |
| GQA，8 KV heads              |            128 |                128 |                        2.147 |
| MLA，吸收投影                |             36 |                 36 |                        9.127 |
| DSA + MLA                    |         40.125 |              6.375 |                        1.107 |
| Linear Attention（无归一化） |              8 |          8，另写 8 | $4Hd_kd_v/10^9\approx 0.008$ |
| DeltaNet                     |              8 |          8，另写 8 | $6Hd_kd_v/10^9\approx 0.013$ |
| Gated DeltaNet / KDA         |              8 |          8，另写 8 | $7Hd_kd_v/10^9\approx 0.015$ |

$1\ \mathrm{MiB}=2^{20}$ bytes，$1\ \mathrm{GFLOP}=10^9$ FLOPs。理想读取量按每份所需数据跨头复用、只读一次计算。一次乘加计 2 FLOPs。递推层按第 7.4 节估算，KDA 逐行衰减与 Gated DeltaNet 整体衰减的乘法次数相同。每层状态占 $4Hd_kd_v/2^{20}=8$ MiB，每步读写各一次，忽略短卷积和低阶项。其余行只计打分与加权求和，DSA 加上 indexer 点积。不计 Top-K、权重读取、额外投影、片上缓存命中和并行通信。以上是**算术估算，不是端到端测速**。

几个容易误判的地方：

1. **为什么 MLA 还比 MQA 多占 20 MiB？** 本例 MQA 每个 token 只存 $128+128=256$ 个元素，MLA 存 576 个。MLA 的优势是以一个共享 latent 支持各头不同的 K/V 升维矩阵。它能大幅压缩 MHA 的缓存，但未必比单个 KV head 更小。
2. **为什么 DSA 保存得更多，却读得更少？** 主缓存为 $32768\times576\times2=36$ MiB，索引缓存另占 $32768\times132=4.125$ MiB。每步读取完整索引和 $2048/32768$ 的主缓存，合计 $4.125+2.25=6.375$ MiB。主分支计算缩小 16 倍，加入索引点积后，dense MLA 的核心计算量约为 DSA 的 $9.127/1.107\approx8.2$ 倍。
3. **KDA 何时才更省容量？** 本例中 FP32 状态占 8 MiB，GQA 每个 token 占 $8\times256\times2=4096$ bytes，两者在 $L=2048$ 时一样大。若改和每 token 1152 bytes 的 MLA 比，则需要约 7282 tokens 才相等。这是容量交点，实际速度交点还受状态写回和 kernel 效率影响。

# References

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)，第 3.2 节，scaled dot-product attention 与 MHA。
2. [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)，MQA 与增量推理。
3. [Sparse Transformer](https://arxiv.org/abs/1904.10509) 第 4.3 节和 [Longformer](https://arxiv.org/abs/2004.05150) 第 3 节，局部因果窗口与滑动窗口注意力。
4. [Mistral 7B](https://arxiv.org/abs/2310.06825)，滑动窗口与 rolling buffer cache。
5. [GQA](https://arxiv.org/abs/2305.13245)，分组共享 K/V。
6. [DeepSeek-V2](https://arxiv.org/abs/2405.04434)，第 2.1 节的 MLA 与 decoupled RoPE。实现可对照 [DeepSeek-V3 的 MLA.forward](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)。
7. [DeepSeek-V3.2-Exp 发布公告](https://api-docs.deepseek.com/news/news250929/) 及 [DeepSeek-V3.2](https://arxiv.org/html/2512.02556v1)，第 2 节的 indexer、训练和推理。另见 [模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json) 与 [Indexer、MLA 参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/inference/model.py)。
8. [Transformers are RNNs](https://arxiv.org/abs/2006.16236)，Linear Attention 的特征映射、归一化与因果递推。
9. [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174)，Delta Rule 与关联记忆的更新。
10. [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484)，DeltaNet 的分块并行算法。
11. [Gated Delta Networks](https://arxiv.org/abs/2412.06464)，标量衰减门与 Delta Rule 的结合。
12. [Kimi Linear](https://arxiv.org/html/2510.26692v1)，式 (1)、第 4 节、第 6.3 节及附录 B/C。另见 [Flash Linear Attention 的 KDA kernels](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda)。
13. [FlashAttention](https://arxiv.org/abs/2205.14135)，分块 softmax、HBM 访问及反向重算。
14. [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)，在线更新归一化分母。
15. [FlashAttention-2](https://arxiv.org/abs/2307.08691)，算法 1、2，分块前反向与线程块并行。
16. [FlashAttention-3](https://arxiv.org/abs/2407.08608)，异步数据搬运与计算重叠。
17. [Chunyu Xue · Post cards](https://dicardox.github.io/#post-cards)，同系列文章 *Training Techniques: ZeRO / FSDP / HSDP* 和 *Training Techniques: Mixed Precision Training*。
