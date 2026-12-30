---
title: "最后一层之后：Logits、Softmax 与采样"
date: "2026-12-30"
column: "AI 原理实验室"
tags: ["Logits", "Softmax", "采样", "自回归"]
summary: "最后一个位置的隐状态如何变成词表上的概率分布，Temperature 与 Top-K 如何改变采样结果，以及自回归生成是如何一步步继续的。"
---

> 逐层流动结束后，模型只在**最后一个位置**给出下一个词的预测。它先输出词表大小的分数向量（Logits），再变成概率分布，最后按采样策略选出一个 Token。

![从 Logits 到概率分布再到采样：Temperature 与 Top-K 如何影响结果](blog/img/sampling.svg)

## 1. Logits：每个候选词的分数

最终 RMSNorm 之后，取最后一个位置的向量 `x[T-1]`，与词表投影矩阵相乘：

```
logits[v] = x[T-1] · lm_head[v]      v = 0 … vocab_size-1
```

本实验室词表大小为 640，所以每一步都会得到 512 个分数。分数有正有负，本身不是概率。

## 2. Softmax：分数 → 概率

```
p[v] = exp(logits[v] / temperature) / Σ_u exp(logits[u] / temperature)
```

所有概率非负且和为 1。在 [实验室](#/lab) 的 **Logits · Softmax** 层，3D 色块会变成 Top-8 概率条形图。

## 3. Temperature（温度）

- **温度 < 1**：分布更“尖”，高概率词更容易被选中（更保守、更确定）；
- **温度 > 1**：分布更“平”，低概率词机会变大（更多样，也更容易出错）。

## 4. Top-K 采样

只在概率最高的 K 个候选里按概率重新归一化后采样，把长尾里的极低概率词直接排除，避免“胡言乱语”。

```js
// 简化示意：温度 + top-k 采样
const scaled = logits.map(v => v / temperature);
const top = topKIndices(scaled, k);
const probs = softmax(top.map(i => scaled[i]));
const nextId = sampleFrom(probs, top);
```

## 5. 自回归：生成是怎么继续的？

1. 把采样出的 Token 追加到输入序列末尾；
2. 再把整个序列（或使用 KV Cache 只处理新 Token）送进模型；
3. 重复以上步骤，每次产出一个新 Token，直到达到长度上限或采样到结束符。

> 在实验室里点击“**采样下一个词 →**”，可以看到序列变长、每层热力图重算、采样结果不断接龙的过程。真实大模型会用 KV Cache 避免重复计算前面的 Token——这是后续可以扩展的架构主题。

## 6. 本实验室模型的边界

- 权重是**确定性随机初始化**的，不是训练好的权重：所以它输出的是“结构上正确但语义随机”的分布，用来演示机制而非生成通顺文章；
- 模型很小（4 层、d=64），但每一步运算都是真实的矩阵计算，可复现、可交互；
- 架构由 `spec` 数据驱动，未来可以加入 GQA、RoPE、MoE 等新架构/算法而不必重写整个可视化系统。
