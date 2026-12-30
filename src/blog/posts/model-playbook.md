---
title: "如何低成本加入一个新模型：MagicAIHouse 实验室的平行扩展 Playbook"
date: "2026-12-30"
column: "使用指南"
tags: ["Playbook", "架构", "扩展"]
summary: "实验室的模型预设是数据驱动的：新增 GPT/Qwen 类模型约 100 行配置，新增 DeepSeek 类模型复用 MLA/MoE 构造器，全新算子族只需补一个 builder 和几条词条，渲染与交互全部复用。"
---

> 每当社区出现新模型（Qwen4、Llama4、DeepSeek-V5……），我们希望它能在实验室里“平行出现”，而不是重写前端。下面是这套扩展机制的方案与操作手册。

## 三层解耦

1. **数据层**（`src/model/architectures.ts`）：`ModelPreset` 描述维度、层计划与每层的计算图步骤；`build*LayerGraph()` 生成节点（张量）与步骤（算子 + 公式 + 残差边）。
2. **自动补全层**（`src/model/enrich.ts`）：自动补全每一步的数学/信息论意义、固定权重清单（公式中的金色符号）、节点角色（输入/动态激活/输出）与形状来源推导；`buildGlossary()` 生成符号表。
3. **通用渲染/交互层**（`src/viz/*`、`src/ui/lab.ts`）：整模型总览、层内 3D 计算图、公式↔张量映射、放映动画、Debug 时间切片、采样 7 步与张量弹窗，全部由数据驱动，所有模型自动共享。

## 三条落地路径

| 路径 | 适用模型 | 做法 | 工作量 |
|---|---|---|---|
| A 复用标准 Block | GPT / Qwen / Llama / Mistral 等 | 调 `buildStandardLayerGraph`，只需选 norm/attn/mlp/rope 组合 | ~80–150 行 |
| B 复用 MLA + MoE | DeepSeek-V2/V3/R1/V3.2 类 | 调 `buildDeepSeekLayerGraph`，dims 填官方 config | ~120–250 行 |
| C 新构造器 | 结构差异大（如 V4.1 的 Hyper-Connections / Engram） | 新建 `src/model/<model>.ts`，写 nodes + steps，末尾 `enrichLayerGraph()` | ~250–400 行 |

## Checklist（六步）

1. **查证参数**：HuggingFace `config.json`、官方仓库配置、论文；来源/日期写进调研台账与 `sources[]`。
2. **写 preset**：`dims`、`arch`、`layerPlan`（数量合计 = nLayers）、`layerKindAt`、`layerGraph`、`sources`。
3. **注册**：`PRESET_FACTORIES` + `PRESET_ORDER`。
4. **补充词条**：新算子 → `MEANINGS`；新权重 → `weightsForStep`；新形状 → `originForNode`；新符号 → `buildGlossary`。
5. **测试**：`npm test`（配置数值核对 + 通用结构校验）+ `python3 tests/e2e.py`（切换与代表层检查）。
6. **自动提交发布**：push `main` → GitHub Actions 跑 `npm test` + 构建 + 推 `gh-pages` → 用 `BASE_URL` 对线上跑 e2e 验证。

> 完整版见仓库 `docs/MODEL_PLAYBOOK.md`。以最新 DeepSeek-V4.1-Flash-1214 为例：C 路径只新增了一个 ~250 行的 `src/model/v41.ts` 并在 enrich 里补了 4 条词条，其余（3D 图、公式、动画、调试、采样）全部自动获得。
