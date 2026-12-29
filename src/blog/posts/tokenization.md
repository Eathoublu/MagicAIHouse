---
title: "从词到 Token：模型看到的不是文字"
date: "2026-12-30"
column: "AI 原理实验室"
tags: ["分词", "Token", "入门"]
summary: "大模型的第一步不是理解句子，而是把文本切成 Token 并映射成整数 ID。本文讲清子词分词、字节回退，以及为什么同一个词可能被切成不同片段。"
---

> 大模型并不直接“读”文字。它读的是 **Token ID 序列**——一串整数。理解这一步，是理解后面所有矩阵运算的前提。

## 为什么要分词？

神经网络只会做数字运算。把任意文本变成数字序列，有两个朴素办法：

1. **按字符切**：每个汉字/字母一个 Token。词表小，但序列很长，一个词的语义被拆散了。
2. **按词切**：每个词一个 Token。语义完整，但词表会爆炸（中文尤其明显），还会遇到没见过的词。

现代大模型通常采用折中方案：**子词（subword）分词**，常见的是 BPE（Byte Pair Encoding）族算法。高频片段（如 `ing`、`大模型`）保留为一个 Token，罕见词则拆成更小的片段或退回到原始字节。

![分词与 Token 映射：文本 → UTF-8 字节 → 子词/字节 Token → 整数 ID](blog/img/tokenization.svg)

## Token 里到底存了什么？

分词器维护一张**词表**：`id → 字节片段`。编码时，从左到右做最长匹配（或按 BPE 的合并顺序），每一步输出一个 `id`。编码是不可逆的——ID 序列可以还原成原始字节，再解码成文字。

| 文本片段 | 匹配结果 | Token ID | 类型 |
|---|---|---:|---|
| `大模型` | `大模型` | 300+ | 子词 |
| `transformer` | `transformer` | 257 | 子词 |
| `🦄` | 4 个字节 | 4 个 byte token | 字节回退 |

> 在 [实验室](#/lab) 中输入任意文本，点击 **运行推理 Prefill**，左侧流水线第一步就会把每个 Token、它的 ID 和切分方式展示出来。

## 一个最小例子

下面这段 Python 演示了“查表 → 得到 ID 序列”的核心思想（真实分词器还会做 BPE 合并与规范化）：

```python
vocab = {"大模型": 300, "原理": 301, "transformer": 257, "的": 302}

def encode(text: str) -> list[int]:
    ids, i = [], 0
    while i < len(text):
        for piece in sorted(vocab, key=len, reverse=True):
            if text.startswith(piece, i):
                ids.append(vocab[piece])
                i += len(piece)
                break
        else:
            ids.append(ord(text[i]) % 256)  # 字节回退
            i += 1
    return ids

print(encode("大模型的原理"))  # [300, 302, 301]
```

## 为什么 Token 数很重要？

- 模型上下文窗口以 **Token** 计价：同样一句话，切出的 Token 越少，能塞进窗口的信息越多。
- 推理成本、延迟也与 Token 数成正比：Prefill 阶段要处理全部输入 Token，解码阶段每生成一个 Token 就要做一次完整前向传播。
- 同一个词在不同上下文里可能被切成不同片段，所以“词级直觉”并不总是可靠。

下一步：这些 Token ID 如何变成向量、又如何穿过一层层 Transformer？请继续阅读《一个词如何穿过 Transformer：Prefill 与逐层流动》。
