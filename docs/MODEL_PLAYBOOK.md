# 低成本加入平行新模型的方案 + Playbook

> 目标：当出现新的 LLM 架构（如 GPT-5、Qwen4、Llama4、DeepSeek-V5…），能以**最小改动、不影响已有模型**的方式把它加入 3D 实验室。

## 设计：三层解耦（所以加模型很便宜）

```
① 数据层  src/model/architectures.ts（ModelPreset + ModelDims + layerPlan + sources）
        │  build*LayerGraph(dims, opts, T) → LayerGraphSpec（节点=张量、步骤=算子、公式、残差边）
        ▼
② 自动补全层  src/model/enrich.ts（enrichLayerGraph / buildGlossary）
        │  自动为每个节点补：role（输入/动态激活/输出）、origin（形状来源推导）
        │  自动为每个步骤补：meaning（数学/信息论意义）、weights（固定权重清单）、公式里权重符号拆分
        ▼
③ 通用渲染/交互层  src/viz/{overview,layerGraph,scene}.ts + src/ui/lab.ts
        任何 preset 都共享：整模型总览、层内 3D 计算图、公式↔张量映射、放映动画、Debug 时间切片、采样 7 步、张量弹窗
```

新增模型**只需写 ①（必要时加少量 ②）**，③ 完全复用。

## 三条复用路径（按成本从低到高）

| 路径 | 适用模型 | 工作量 | 做法 |
|---|---|---|---|
| A. 复用标准 Block 构造器 | GPT / Qwen / Llama / Mistral / Gemma 等 decoder-only | ~80–150 行 + 测试 | 调用 `buildStandardLayerGraph(dims, {norm, attn, mlp, rope}, T, ...)`；有 GQA 传 `attn:'gqa'`、SwiGLU 传 `mlp:'swiglu'`、RoPE 传 `rope:true` |
| B. 复用 DeepSeek MLA/MoE 构造器 | DeepSeek-V2/V3/R1/V3.2 类（MLA + MoE + 可选 DSA） | ~120–250 行 + 测试 | 调用 `buildDeepSeekLayerGraph(dims, {moe, dsa}, T, ...)`；dims 填官方 config 即可（q/kv_lora_rank、n_routed_experts、index_topk…） |
| C. 新增专用构造器 | 结构差异大（如 V4.1 的 Hyper-Connections / Engram / 压缩 KV） | ~250–400 行 + 测试 | 新建 `src/model/<model>.ts`：照 `v41.ts` 写 `nodes[] + steps[]`，末尾 `return enrichLayerGraph(spec, dims, T)`；新算子词在 `enrich.ts` 的 `MEANINGS` / `weightsForStep` / `originForNode` / `buildGlossary` 各加一条 |

## Playbook：加一个新模型（Checklist）

1. **查证参数（不拍脑袋）**
   - 来源优先：HuggingFace `config.json`（可用 `hf-mirror.com/<org>/<model>/raw/main/config.json`）、官方 GitHub 仓库 config、技术报告/论文。
   - 把关键字段抄进 `research/README.md` 台账：日期、URL、证据等级。把来源链接写进 preset 的 `sources[]`。
2. **写 preset（`src/model/architectures.ts` 或新文件）**
   - `dims: ModelDims`：d、nLayers、nHeads、nKvHeads、dHead、dFF、vocab、maxSeq；MLA/MoE/DSA/HC/Engram 等专有维度放对应可选字段。
   - `arch`：norm / attn / mlp / pos / tieEmbed / notes（每条一句话，注明数值来源）。
   - `layerPlan`：按层类型拆 count（总和必须 = nLayers）。
   - `layerKindAt(i)`：返回 {kind,label}（如第 2/15 层启用 Engram → 不同 kind）。
   - `layerGraph(kind, T)`：返回 `LayerGraphSpec`（A/B/C 路径）。
   - `params`、`subtitle`、`sources`、`realCompute:false`（除非你实现了真实前向）。
3. **注册**
   - `PRESET_FACTORIES[id] = factory`、`PRESET_ORDER` 末尾追加（下拉自动出现）。
4. **补充 enrich 词条（仅当出现新概念/新权重）**
   - `MEANINGS[stepId]`：数学/信息论意义（1–3 句，讲“为什么这样算”）。
   - `weightsForStep`：该步使用的固定权重（symbol/name/shape/note），公式里的同名字符串会被自动渲染为金色权重 chip。
   - `originForNode`：新节点的形状推导（`T × (H·d_head)` 这类公式）。
   - `buildGlossary`：新符号（如 `d_v`、`n_groups`）的解释，写清数值。
5. **测试（必须）**
   - `tests/unit.test.ts`：加一段 `dims matches released config`（核对层数/维度/专家数）+ `structure`（通用测试会自动遍历 PRESET_ORDER 校验：节点形状、公式符号引用、meaning 非空、weights 结构、残差边）。
   - `tests/e2e.py`：在模型切换用例里加该模型与代表层（检查关键步骤名与形状）。
6. **自动提交发布**
   - `npm test && npm run build && python3 tests/e2e.py` 全绿 → `git add -A && git commit && git push origin main` → 等 GitHub Actions 成功 → 用 `BASE_URL=https://eathoublu.github.io/MagicAIHouse/ python3 tests/e2e.py` 验证线上。

## 典型时间预算

| 类型 | 预计（AI 执行） | 产出 |
|---|---|---|
| A 路径（同族 decoder） | 1 轮（~10–20 分钟） | preset + 测试 + 上线 |
| B 路径（MLA/MoE 族） | 1–2 轮 | 同上 |
| C 路径（新算子族） | 2–3 轮 | 新 builder + enrich 词条 + glossary + 测试 |

## 已内置的增量提示

- 采样阶段的 7 步（Final Norm → Logits → Temperature → Top-K → Softmax → Sample → Vocab Lookup）与新模型无关，自动共享。
- 算法演示（RMSNorm / Softmax / SwiGLU / 位置编码 / 采样 / Dropout）独立于模型预设（`src/model/algos.ts`）。
- 权重 vs 动态激活、公式符号映射、残差、时间切片、环绕高亮全部由 `enrichLayerGraph` 的元数据自动驱动，新模型无需重复实现。
