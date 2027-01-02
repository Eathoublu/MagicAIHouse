---
title: "一个词如何穿过 Transformer：Prefill 与逐层流动"
date: "2026-12-30"
column: "AI 原理实验室"
tags: ["Transformer", "注意力", "Prefill"]
summary: "从 Embedding 到每一层的 Q/K/V、因果注意力、MLP 与残差连接，讲清一次 Prefill 过程中 Token 的表示是如何被逐层更新的。"
---

> 一次前向传播（Prefill）就是把长度为 `T` 的 Token 序列，依次穿过 `N` 个相同的 Transformer Block，每一层都在更新每个位置的“上下文向量”。

![Transformer 流水线：Tokenize → Embedding → Block1..N → Final Norm → Logits → Sample](blog/img/pipeline.svg)

## 1. Embedding：从 ID 到向量

每个 Token ID 去词表矩阵里查出一行向量，长度为 `d_model`（本实验室取 64）。再加上位置向量，得到第一层残差流的输入 `x`，形状为 `[T, d_model]`。

> 注意：这里的矩阵每一格都是一个真实数字；在 [实验室](#/lab) 里以**矩阵色块**显示——蓝色为负、橙/红为正，颜色深浅代表绝对值大小。

## 2. Transformer Block 内部

每个 Block 按顺序做四件事：

1. **RMSNorm**：把每个位置的向量归一化，数值更稳定。
2. **因果自注意力（Causal Self-Attention）**：
   - 输入分别乘 `Wq / Wk / Wv`，得到 Query、Key、Value；
   - 拆成多个头（本实验室为 4 头），计算 `score = Q·Kᵀ / √d_head`；
   - 施加**因果掩码**：第 `t` 个 Token 只能看见 `≤ t` 的位置；
   - Softmax 得到注意力权重矩阵 `[H, T, T]`，加权求和 V，再经 `Wo` 投影。

   > **常见疑问**：H=4 是哪来的？为什么固定权重 `Wq/Wk/Wv` 只有一个矩阵，难道 4 个头共用权重？——H 是配置里的超参数 `n_heads`（手动设定，约束 `d = H × d_head`，Toy 取 4 是为了看得清）；一个 `Wq` `[64×64]` 本身就是 4 个 `[64×16]` 头列块的横向拼接，每个头用自己那段列块（**参数不共享，输入 X 共享**），先算 `Q = X·Wq` 再 reshape 拆头与逐头算 `X·Wq^h` 完全等价。详见 [多头注意力：4 个头是怎么来的？为什么 W_Q 只有一个矩阵？](#/blog/multi-head-attention)。
3. **残差连接**：把注意力输出加回输入（`x = x + attn(norm(x))`）。
4. **前馈网络 MLP**：`Linear → GELU → Linear`（中间维度 `d_mlp = 128`），再做一次残差加法。

```python
# 伪代码：一个 Block 的前向过程
h = rms_norm(x)
attn = causal_attention(h @ Wq, h @ Wk, h @ Wv) @ Wo
x = x + attn
h = rms_norm(x)
x = x + gelu(h @ W1) @ W2
```

## 3. 层与层之间发生了什么？

每一层输出的 `[T, d_model]` 又成为下一层的输入。你可以把它想象成：**每个 Token 一边带着自己的信息往前走，一边通过注意力从其他 Token 那里“借”信息**。层数越多，表示越抽象。

在 [实验室](#/lab) 里：

- **整模型视角**：所有层沿深度方向排列、彼此隔开，连接曲线与流动粒子展示信息从输入到输出的方向；
- **点击任意一层**：镜头推进，层内展开为 8 个中间张量面板（Input、Q、K、V、注意力矩阵、残差后、MLP 隐层、输出）；
- **输入你自己的文本**：每一层的色块热力图都会随之前向计算实时刷新——你看到的是真实的数字，而不是示意图。

## 4. 为什么要残差和归一化？

- **残差连接**让梯度和信息可以“跳过”子层直接流动，深层网络才训练得动；
- **RMSNorm** 把向量缩放到稳定范围，避免数值爆炸/消失；
- 前归一化（pre-norm）顺序（先 Norm 再进注意力/MLP）是现代大模型更常见的选择。

下一层是最后的输出阶段：如何从最后一个位置的向量得到“下一个词”？
