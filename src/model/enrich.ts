import type { FormulaPart, GraphNodeSpec, GraphStepSpec, LayerGraphSpec, ModelDims, WeightSpec } from './architectures';

// ---------------------------------------------------------------------------
// 权重（训练时固定） vs 动态激活 的标注、公式拆分、形状来源、计算意义
// ---------------------------------------------------------------------------

function shapeList(dims: number[]): string {
  return dims.join(' × ');
}

function splitPartByWeights(part: FormulaPart, weights: WeightSpec[]): FormulaPart[] {
  if (typeof part !== 'string') return [part];
  const syms = weights.map((w) => w.symbol).sort((a, b) => b.length - a.length);
  let segments: FormulaPart[] = [part];
  for (const sym of syms) {
    const next: FormulaPart[] = [];
    for (const seg of segments) {
      if (typeof seg !== 'string') {
        next.push(seg);
        continue;
      }
      const idxs: number[] = [];
      let from = 0;
      while (true) {
        const i = seg.indexOf(sym, from);
        if (i < 0) break;
        idxs.push(i);
        from = i + sym.length;
      }
      if (idxs.length === 0) {
        next.push(seg);
        continue;
      }
      let cursor = 0;
      for (const i of idxs) {
        if (i > cursor) next.push(seg.slice(cursor, i));
        next.push({ sym: `weight:${sym}`, text: sym, weight: true });
        cursor = i + sym.length;
      }
      if (cursor < seg.length) next.push(seg.slice(cursor));
    }
    segments = next;
  }
  return segments;
}

function weightsForStep(st: GraphStepSpec, dims: ModelDims): WeightSpec[] {
  const d = dims.d;
  const H = dims.nHeads;
  const Hkv = dims.nKvHeads;
  const dHead = dims.dHead;
  const dFF = dims.dFF;
  const qDim = H * dHead;
  const kvDim = Hkv * dHead;
  const qLora = dims.qLoraRank ?? 1536;
  const kvLora = dims.kvLoraRank ?? 512;
  const qkNope = dims.qkNopeHeadDim ?? 128;
  const qkRope = dims.qkRopeHeadDim ?? 64;
  const vHead = dims.vHeadDim ?? 128;
  const nExp = dims.nRoutedExperts ?? 0;
  const moeInter = dims.moeInter ?? 0;

  const id = st.id;
  const formulaText = st.formulas.map((l) => l.map((p) => (typeof p === 'string' ? p : p.text)).join('')).join(' ');
  const isLayerNorm = formulaText.includes('μ') || st.title.includes('LayerNorm');
  const isRms2 = id === 'norm2';

  if (id === 'norm1' || id === 'norm2' || id.startsWith('norm')) {
    const gammaSym = isRms2 ? 'γ₂' : 'γ';
    const betaSym = isRms2 ? 'β₂' : 'β';
    const ws: WeightSpec[] = [{ symbol: gammaSym, name: `${isLayerNorm ? 'LayerNorm' : 'RMSNorm'} 缩放向量`, shape: shapeList([d]), note: '训练后固定的逐维缩放' }];
    if (isLayerNorm) ws.push({ symbol: betaSym, name: 'LayerNorm 偏置向量', shape: shapeList([d]), note: '训练后固定的逐维偏移' });
    return ws;
  }
  if (id === 'qkv') {
    const splitNote = `1 个矩阵 = H=${H} 个头子矩阵横向拼接 [W⁰ | … | W^${H - 1}]，每块 [${d} × ${dHead}]；每头用自己那块（参数不共享，输入 X 共享）`;
    const kvNote = Hkv < H ? `GQA：只有 H_kv=${Hkv} 个 KV 头列块，每 ${H / Hkv} 个 Q 头共享 1 块` : splitNote;
    const ws: WeightSpec[] = [
      { symbol: 'W_Q', name: 'Query 投影矩阵', shape: shapeList([d, qDim]), note: splitNote },
      { symbol: 'W_K', name: 'Key 投影矩阵', shape: shapeList([d, kvDim]), note: kvNote },
      { symbol: 'W_V', name: 'Value 投影矩阵', shape: shapeList([d, kvDim]), note: kvNote },
    ];
    return ws;
  }
  if (id === 'o_proj')
    return [
      {
        symbol: 'W_O',
        name: '注意力输出投影矩阵',
        shape: shapeList([qDim, d]),
        note: `纵向堆叠 H=${H} 个行块 [d_head × d]：A_out = Σ_h O_h · W_O^h（各头分别投影回 d 维再相加，跨头混合）`,
      },
    ];
  if (id === 'mlp_fc1') {
    return [
      { symbol: 'W₁', name: 'FFN 升维矩阵', shape: shapeList([d, dFF]) },
      { symbol: 'b₁', name: 'FFN 偏置', shape: shapeList([dFF]) },
    ];
  }
  if (id === 'mlp_gate_up') {
    return [
      { symbol: 'W_gate', name: 'SwiGLU 门控投影', shape: shapeList([d, dFF]) },
      { symbol: 'W_up', name: 'SwiGLU 内容投影', shape: shapeList([d, dFF]) },
    ];
  }
  if (id === 'mlp_down') {
    const sym = formulaText.includes('W₂') ? 'W₂' : 'W_down';
    return [{ symbol: sym, name: 'FFN 降维矩阵', shape: shapeList([dFF, d]) }];
  }
  if (id === 'kv_compress') return [{ symbol: 'W_DKV', name: 'KV 压缩投影（下投影）', shape: shapeList([d, kvLora]), note: 'MLA：把 K/V 共同压缩到低秩潜空间' }];
  if (id === 'kv_expand') {
    return [
      { symbol: 'W_UK', name: 'K 上投影（nope 部分）', shape: shapeList([kvLora, H * qkNope]) },
      { symbol: 'W_UV', name: 'V 上投影', shape: shapeList([kvLora, H * vHead]) },
      { symbol: 'W_KR', name: 'RoPE Key 投影', shape: shapeList([d, qkRope]), note: '每头共享的 RoPE 分量' },
    ];
  }
  if (id === 'q_compress') {
    return [
      { symbol: 'W_DQ', name: 'Q 压缩投影（下投影）', shape: shapeList([d, qLora]) },
      { symbol: 'W_UQ', name: 'Q 上投影', shape: shapeList([qLora, H * (qkNope + qkRope)]) },
    ];
  }
  if (id === 'moe_router') {
    return [{ symbol: 'W_router', name: 'Router 门控网络', shape: shapeList([d, nExp || 256]), note: '给每个 token 对每个专家打分' }];
  }
  if (id === 'moe_experts') {
    return [
      { symbol: 'Expert_k', name: `路由专家权重（${nExp || 256} 个专家，每个 SwiGLU FFN）`, shape: shapeList([d, moeInter || dFF]) + ' ×3', note: '门控/内容/降维三个矩阵，训练后固定；推理时只激活选中的专家' },
    ];
  }
  if (id === 'shared_expert') return [{ symbol: 'Expert_shared', name: '共享专家权重（SwiGLU FFN）', shape: shapeList([d, moeInter || dFF]) + ' ×3' }];
  if (id === 'lightning_indexer') return [{ symbol: 'W_idx', name: 'Lightning Indexer 权重', shape: shapeList([d, (dims.indexNHeads ?? 64) * (dims.indexHeadDim ?? 128)]), note: '轻量稀疏检索头' }];
  // v4.1
  if (id === 'hc_mix') return [{ symbol: 'W_HC', name: 'Hyper-Connection 混合矩阵', shape: shapeList([dims.hcMult ?? 4, dims.hcMult ?? 4]), note: 'Sinkhorn 归一化的流间路由矩阵（可学习）' }];
  if (id === 'kv_group_out') return [{ symbol: 'W_O', name: '分组低秩输出投影', shape: shapeList([H * vHead, dims.oLoraRank ?? 1024]) + ' + ' + shapeList([dims.oLoraRank ?? 1024, d]), note: `o_groups=${dims.oGroups ?? 8}，降低输出投影参数` }];
  if (id === 'engram') return [{ symbol: 'Engram_table', name: 'Engram n-gram 记忆表', shape: '表项 × ' + shapeList([dims.engramNHeads ?? 8, dims.engramHeadDim ?? 256]), note: '超大规模查表记忆（训练时固定），按 n-gram 哈希检索' }];
  return [];
}

const MEANINGS: Record<string, string> = {
  norm1: '归一化把每个 token 的 d 维向量投影到稳定尺度：RMSNorm 除以均方根（不中心化），LayerNorm 做零均值+单位方差。信息论视角：去掉整体“强度/偏移”这个冗余自由度，保留方向信息，使后续点积与非线性处在一致数值区间。',
  norm2: '同一类归一化，作用在进入 FFN/MoE 之前：让 MLP 的输入分布稳定，从而其权重矩阵能对固定尺度的输入做稳定变换。',
  qkv: '线性投影把同一隐状态映射到三个语义子空间：Q=“我在找什么”，K=“我有什么可被匹配”，V=“我提供的内容”。此时每个 token 还是 1 个 d 维向量（形状 [T × d]），但输出列数按 H 个头的总宽排列（T × H·d_head），下一步就按 [H × d_head] 拆开。信息角度：把特征重新编码成可检索的键值对，使注意力按内容寻址。',
  split_heads: '多头（multi-head）：头数 H 是模型的超参数 n_heads（手动配置，如 4 / 12 / 28 / 128；约束 d = H × d_head，d_head 常取 64/128），每头维度 d_head = d / H。注意：固定权重层只画 1 个 W_Q 不代表各头共用权重——W_Q 是 [d × (H·d_head)] 大矩阵，它本身就是 H 个头子矩阵横向拼接 W_Q = [W_Q⁰ | … | W_Q^{H-1}]，每块 [d × d_head]；第 h 个头用自己的第 h 列块（参数不共享，共享的是同一个输入 X）。把 [T × (H·d_head)] reshape 为 [T × H × d_head] 再转置/切片成 H 个平行的 [T × d_head] 矩阵，与逐头计算 X·W_Q^h 完全等价（分块矩阵乘法）——只是改变张量分块的形状，没有任何额外计算。为什么要拆？让同一个注意力层在 H 个不同的低维子空间里学 H 种不同的关系模式（语法、指代、位置等），而不是只能学 1 种。',
  merge_heads: '合并多头：把 H 个头的输出 [T × d_head] 转置回 [T × H × d_head] 后沿特征维拼接（concat，不是相加），得到 [T × (H·d_head)]；随后经 W_O 跨头混合并压回 d 维。信息论上：先分而治之（各头独立看不同关系），再通过拼接 + W_O 把多路信息融合回一个统一向量。',
  rope: 'RoPE 用旋转把相对位置编码进 Q/K 的内积：位置差 Δ 决定旋转角差，q_mᵀk_n 只依赖 m−n。它把位置信息以相位差注入内积，无需可学习参数，并对训练长度外的相对距离更友好。',
  attn_scores: 'H 个头并行计算（形状里的第一个维度 H 就是头数）：每个头 h 用自己那份 Q_h [T×d_head] 与 K_h [T×d_head] 做点积 Q_h K_hᵀ/√d_head 得到 [T×T] 相似度；缩放 1/√d_head 使点积方差≈1，加因果 mask（未来位置 −∞）再按行 Softmax。合起来是 [H × T × T]：H 张独立的 T×T 注意力图，互不干扰。Softmax 把相似度变成概率分布 = 按相关性分配的信息通道。',
  attn_values: '逐头加权：对每个头 h，用它的 A_h [T×T] 对 V_h [T×d_head] 做凸组合（每行权重和为 1），得到 O_h [T×d_head]；H 个头合起来 [H×T×d_head]。信息融合视角：注意力是可微的软索引（soft dictionary lookup）——查询 Q 匹配键 K，取出值 V；多头 = H 个并行的软索引器。',
  o_proj: '输出投影 W_O（形状 [H·d_head × d]）：它是 1 个矩阵 = H 个行块纵向堆叠 [W_O⁰ ; … ; W_O^{H-1}]，每块 [d_head × d]；A_out = Σ_h O_h · W_O^h（每头先各自投影回 d 维再相加），把拼接后的 H 个头子向量跨头混合，压回 d 维的一个上下文向量（这一步完成“多头合并”的融合部分），使其能被残差流统一承载并送往下一层。',
  residual1: '残差连接 x + f(x)：网络学习修正量而非完整映射，梯度可沿恒等路径直达浅层，缓解梯度消失；信息论上保留输入的“直通通道”，避免每层变换丢失原有信息。',
  residual2: '第二次残差加法：把 MLP/MoE 输出加回残差流，维持恒等信息通道。',
  mlp_fc1: '逐 token 升维投影（d → d_ff）：在更高维空间里线性方向更容易被非线性分离（过参数化的核技巧视角），且逐 token 意味着这里不做跨 token 交互。',
  mlp_act: '非线性激活引入表达能力：GELU 是平滑的 ReLU 近似；SwiGLU（SiLU(G)⊙U）是乘性门控，让输入动态决定信息通过多少，等价于可学习的软信息开关。',
  mlp_down: '降维投影（d_ff → d）把变换结果写回残差流。可把 FFN 理解为按 token 存取的键值记忆（key-value memory），降维即读出。',
  mlp_gate_up: 'SwiGLU 需要两路升维：gate 路作为门、up 路作为内容；这是现代开源 LLM 主流 FFN 结构（比 GELU 同参数下通常更优）。',
  kv_compress: 'MLA 把每个 token 的 K/V 压成低秩潜变量 c_KV（如 512 维）：KV Cache 只需存 c_KV + 少量 RoPE 分量，而非完整多头 K/V，显存大降。信息论上假设 K/V 共享低秩子空间（压缩=去除跨头冗余）。',
  kv_expand: '从 c_KV 上投影出各头 K 的非 RoPE 部分和 V；RoPE 分量由输入单独投影。压缩再解压 = 低秩因式分解：用共享潜变量换取缓存和计算节省。',
  q_compress: 'Q 同样先压到低秩 c_Q 再解压成 H 个头，减少参数与计算；与 KV 压缩配合，注意力可在低秩空间高效计算。',
  lightning_indexer: 'DSA 的 Lightning Indexer 用少量轻量头为每个 query 快速给历史 key 打分，选 top-k 参与真正注意力。像“粗召回 → 精排”：把长上下文注意力从 O(L²) 降到 O(L·k)。',
  moe_router: 'Router 给每个 token 对每个专家打分并选 top-K：稀疏激活=条件计算（conditional computation），总参数大但每 token 只算少数专家，用专业化专家覆盖不同模式。',
  moe_experts: '每个被选中的专家是独立 SwiGLU FFN，输出按门控权重加权求和：相当于按相似度把 token 路由到专门处理某类模式的子空间（divide and conquer）。',
  shared_expert: '共享专家对所有 token 激活（学通用知识），路由专家学细分知识，二者互补（DeepSeekMoE 核心设计）。',
  moe_combine: '把路由专家输出与共享专家输出相加写回残差流：MoE 输出与残差流维度一致 [T×d]，可直接残差相加。',
  hc_mix: 'Hyper-Connections：用多条残差流（hc_mult）替代单条残差流，层间用 Sinkhorn 归一化的矩阵做流间混合（近似双随机约束）。信息视角：可学习的多通道信息路由，比单残差流有更强表达能力，常用于缓解深层残差稀释。',
  kv_group_out: '分组低秩输出投影（o_groups 组，低秩 o_lora_rank）：各头按组压缩再合并，减少输出投影参数量，同时保留跨头交互。',
  engram: 'Engram 记忆模块：对 n-gram（最大 4-gram）哈希查表（多 head 的静态记忆表），像外挂的可寻址知识库，通过门控注入残差流；只在指定层启用（如 layer 1、14）。',
};

function meaningForStep(st: GraphStepSpec): string {
  if (MEANINGS[st.id]) return MEANINGS[st.id];
  if (st.id === 'attn_scores' && st.formulas.flat().some((p) => typeof p === 'object' && p.text.includes('Idx'))) {
    return 'DSA 稀疏注意力：只在 Lightning Indexer 选出的 top-k key 上计算 QKᵀ/√d 并做因果 Softmax，其余 key 注意力为 0；长上下文注意力复杂度从 O(L²) 降到 O(L·k)。';
  }
  if (st.id === 'lightning_indexer') return MEANINGS.lightning_indexer;
  if (st.residual) return MEANINGS.residual1;
  switch (st.op) {
    case 'norm':
      return MEANINGS.norm1;
    case 'linear':
      return '线性变换（矩阵乘法 + 偏置）：把输入从一种特征空间映射到另一种，权重在预训练后固定，不随输入动态改变。';
    case 'attention':
      return MEANINGS.attn_scores;
    case 'matmul':
      return MEANINGS.attn_values;
    case 'gelu':
    case 'swiglu':
      return MEANINGS.mlp_act;
    case 'moe_router':
      return MEANINGS.moe_router;
    default:
      return st.description;
  }
}

function originForNode(node: GraphNodeSpec, dims: ModelDims, T: number): string {
  const { d, nHeads: H, nKvHeads: Hkv, dHead, dFF, vocab } = dims;
  const qDim = H * dHead;
  const kvDim = Hkv * dHead;
  const common = `T = 输入 token 数 = ${T}；d = hidden_size = ${d}`;
  const qHead = dims.qkNopeHeadDim && dims.qkRopeHeadDim ? dims.qkNopeHeadDim + dims.qkRopeHeadDim : dHead;
  const vHead = dims.vHeadDim ?? dHead;
  switch (node.id) {
    case 'X':
    case 'Y':
    case 'X1':
    case 'H1':
    case 'H2':
    case 'AO':
      return `${common}；形状 T × d = ${T} × ${d}：W_O 把拼接的 H=${H} 个头（共 ${H * dHead} 维）跨头混合压回 ${d} 维（不是只剩 1 个头，而是合并成一个 d 维向量）`;
    case 'Qh':
      return `H × T × d_head = ${H} × ${T} × ${dHead}：把 Q [T × (H·d_head)] reshape 成 [T × H × d_head] 再转置，切成 H=${H} 个平行的 [T × d_head]（H = n_heads，d_head = d/H = ${d}/${H}）`;
    case 'Kh':
    case 'Vh':
      return `H_kv × T × d_head = ${Hkv} × ${T} × ${dHead}：K/V 按 KV 头数 H_kv=${Hkv} 拆分（GQA 时少于 Q 头数 H=${H}，${H / Hkv} 个 Q 头共享一组 K/V），每头 [T × d_head]`;
    case 'Oh':
      return `H × T × d_head = ${H} × ${T} × ${dHead}：每个头用 A_h [T×T] 乘 V_h [T×d_head] 得该头输出 [T×d_head]，H=${H} 个头合起来 ${H} 份`;
    case 'Oin':
      return `T × (H·d_head) = ${T} × (${H} × ${dHead}) = ${T} × ${H * dHead}：把 H=${H} 个头的 [T × ${dHead}] 转置回 [T × H × ${dHead}] 后沿最后一维拼接（concat，不是相加）`;
    case 'M':
      return `${common}；形状 T × d（每个 token 一个 d 维上下文向量）`;
    case 'Q':
      return `T × (H·d_head) = ${T} × (${H} × ${qHead}) = ${T} × ${H * qHead}；d_head = d / H = ${d} / ${H}`;
    case 'K':
    case 'V':
      if (Hkv !== H) return `T × (H_kv·d_head) = ${T} × (${Hkv} × ${dHead}) = ${T} × ${kvDim}；GQA：${H / Hkv} 个 Q 头共享 1 组 K/V`;
      return `T × (H·d_head) = ${T} × (${H} × ${dHead}) = ${T} × ${qDim}`;
    case 'A':
      return `H × T × T = ${H} × ${T} × ${T}：第一个维度 H=${H} 就是头数（n_heads），每个头独立一张 T×T 注意力权重矩阵（下三角为因果可见区域）`;
    case 'Idx':
      return `T × T = ${T} × ${T}（Lightning Indexer 对每个 query 给出对历史 key 的分数，再取 top-k）`;
    case 'Oin':
      return `T × (H·v_head) = ${T} × (${H} × ${vHead}) = ${T} × ${H * vHead}（各头 A_h·V_h 的 ${H} 个头输出拼接回来）`;
    case 'U':
    case 'Ua':
    case 'G':
      return `T × d_ff = ${T} × ${dFF}（d_ff = FFN 中间维，逐 token 升维）`;
    case 'Ckv':
      return `T × kv_lora_rank = ${T} × ${dims.kvLoraRank ?? 512}（MLA 的 KV 低秩潜变量，是 KV Cache 实际存储的内容）`;
    case 'Cq':
      return `T × q_lora_rank = ${T} × ${dims.qLoraRank ?? 1536}（MLA 的 Q 低秩潜变量）`;
    case 'K_mla':
      return '';
    case 'R':
      return `T × n_experts = ${T} × ${dims.nRoutedExperts ?? 256}（每个 token 对所有路由专家的打分）`;
    case 'Er':
    case 'Es':
      return `T × d = ${T} × ${d}（专家 FFN 输出与残差流同维，便于相加）`;
    case 'HC':
      return `(hc_mult × T) × d = ${(dims.hcMult ?? 4) * T} × ${d}（多条残差流）`;
    case 'En':
      return `T × (engram_heads·head_dim) = ${T} × ${(dims.engramNHeads ?? 8) * (dims.engramHeadDim ?? 256)}（从 n-gram 记忆表检索到的向量经门控注入）`;
    default:
      return `形状 ${node.shape}（来源：${'模型配置维度 / T = ' + T + '；d = ' + d + '；vocab = ' + vocab}）`;
  }
}

export function enrichLayerGraph(spec: LayerGraphSpec, dims: ModelDims, T: number): LayerGraphSpec {
  const nodes = spec.nodes.map((n) => ({
    ...n,
    role: n.role ?? (n.isInput ? 'input' : n.isOutput ? 'output' : 'activation'),
    origin: n.origin ?? originForNode(n, dims, T),
    heat: n.heat,
  })) as GraphNodeSpec[];
  const steps = spec.steps.map((st) => {
    const weights = st.weights ?? weightsForStep(st, dims);
    const formulas = st.formulas.map((line) => line.flatMap((part) => splitPartByWeights(part, weights)));
    return {
      ...st,
      meaning: st.meaning ?? meaningForStep(st),
      weights,
      formulas,
    } as GraphStepSpec;
  });
  return { ...spec, nodes, steps };
}

// ---------------------------------------------------------------------------
// 符号表（Glossary）：解释公式/形状中出现的全部符号
// ---------------------------------------------------------------------------

export interface GlossaryEntry {
  term: string;
  name: string;
  desc: string;
}

export function buildGlossary(dims: ModelDims, T: number): GlossaryEntry[] {
  const d = dims.d;
  const H = dims.nHeads;
  const Hkv = dims.nKvHeads;
  const dHead = dims.dHead;
  const entries: GlossaryEntry[] = [
    { term: 'T', name: '序列长度（token 数）', desc: `T = ${T}，由输入文本分词后得到；超过 max seq (${dims.maxSeq}) 会被截断。` },
    { term: 'd / d_model', name: '模型隐藏维度', desc: `d = ${d}；残差流每个 token 用一个 d 维向量表示。` },
    { term: 'H / n_heads', name: '注意力头数', desc: `H = ${H}；把 d 维拆成 H 个头并行计算注意力。` },
    { term: 'H_kv / n_kv_heads', name: 'KV 头数', desc: `H_kv = ${Hkv}${Hkv < H ? `（GQA：${H / Hkv} 个 Q 头共享 1 组 K/V）` : '（= H，标准 MHA）'}。` },
    { term: 'd_head', name: '每个头的维度', desc: `d_head = d / H = ${d} / ${H} = ${dHead}。这是把 d 维均分给 H 个头后，每个 Q/K/V 头的向量长度；注意力的点积在每个头内进行。` },
    { term: 'd_ff / d_mlp', name: 'FFN 中间维度', desc: `d_ff = ${dims.dFF}（常见的 FFN 内部宽度，通常是 d 的约 4 倍或 SwiGLU 的 2.7 倍）。` },
    { term: 'V / vocab', name: '词表大小', desc: `V = ${dims.vocab}；最终 logits 是对词表中每个 token 算一个分数，形状 [T × V]。` },
    { term: 'd_kv', name: 'KV 投影维度', desc: `d_kv = H_kv × d_head = ${Hkv} × ${dHead} = ${Hkv * dHead}（K/V 矩阵的列数）。` },
    { term: 'mask', name: '因果掩码（causal mask）', desc: '自回归模型不能看到未来：把注意力分数矩阵的上三角（s > t）位置设为 −∞，Softmax 后这些权重变成 0，只允许看当前及之前的 token。' },
    { term: 'ε', name: '数值稳定小量', desc: '加在分母/方差里防止除以零（如 RMSNorm 里 √(mean(x²)+ε)）。' },
    { term: 'γ / β', name: '归一化可学习参数', desc: 'γ 是逐维缩放、β 是逐维偏移，属于【预训练固定权重】，不是动态激活。' },
    { term: 'σ', name: 'Sigmoid / Softmax 记号', desc: 'σ(x)=1/(1+e⁻ˣ) 用于门控/路由打分；在 Softmax 上下文中 softmax(z)_i = e^{z_i}/Σe^{z_j}。' },
    { term: 'W_*', name: '线性投影权重矩阵', desc: '如 W_Q/W_K/W_V/W_O/W₁/W₂/W_gate/W_up/W_down：形状为 [输入维 × 输出维]，全部是【预训练后固定】的参数，推理时不更新；动态变化的是经过它们乘出来的激活。注意多头：W_Q/W_K/W_V 的列按头分成 H=n_heads 个连续列块（每个头用自己的列块 W^h [d × d_head]，参数不共享、输入 X 共享）；W_O 的行按头分成 H 个行块（A_out = Σ_h O_h·W_O^h）。H 是模型配置里手动设定的超参数。' },
    { term: 'logits', name: '词表分数向量', desc: '最后一个位置的隐状态 × lm_head 得到长度 V 的分数向量，尚未归一化（可为负）。' },
    { term: 'Softmax', name: '指数归一化', desc: 'softmax(z)_i = e^{z_i/T} / Σ_j e^{z_j/T}：把任意实数分数变成和为 1 的概率分布；温度 T 控制尖锐/平坦。' },
    { term: 'temperature', name: '采样温度 T（≠ token 数 T）', desc: 'logits 除以 T 后再 softmax：T<1 更确定，T>1 更随机。' },
    { term: 'top-k', name: 'Top-K 截断采样', desc: '只保留概率最高的 K 个候选重新归一化后采样，截掉长尾噪声。' },
    { term: 'top-p', name: 'Top-P（核）采样', desc: '从高到低累加概率，保留累计达到 p 的最小候选集合，再归一化采样。' },
    { term: 'entropy', name: '香农熵 H(p)=−Σ p log p', desc: '衡量预测分布的不确定性（bit）。熵低=模型很确定；熵高=更犹豫。' },
    { term: 'RoPE', name: '旋转位置编码', desc: '把位置写成复数旋转：q_m=RoPE(q,m)，q_mᵀk_n 只依赖相对距离 m−n。' },
    { term: 'SiLU / SwiGLU', name: '门控激活', desc: 'SiLU(x)=x·σ(x)；SwiGLU = SiLU(W_gate x) ⊙ (W_up x)，再用 W_down 降维。' },
    { term: 'GELU', name: '高斯误差线性单元', desc: 'GELU(x)=0.5x(1+tanh(√(2/π)(x+0.0447x³)))，平滑版 ReLU。' },
  ];
  if (dims.kvLoraRank) {
    entries.push(
      { term: 'kv_lora_rank', name: 'KV 压缩秩', desc: `MLA 的 KV 潜变量维度 = ${dims.kvLoraRank}；KV Cache 只存它 + RoPE 分量。` },
      { term: 'q_lora_rank', name: 'Q 压缩秩', desc: `MLA 的 Q 潜变量维度 = ${dims.qLoraRank}。` },
      { term: 'qk_nope / qk_rope', name: 'MLA 的 K 头维度分解', desc: `每头 K = nope(${dims.qkNopeHeadDim ?? 128}) 部分 + rope(${dims.qkRopeHeadDim ?? 64}) 部分；v_head_dim = ${dims.vHeadDim ?? 128}。` },
    );
  }
  if (dims.nRoutedExperts) {
    entries.push(
      { term: 'n_experts / top-K', name: 'MoE 路由', desc: `共 ${dims.nRoutedExperts} 个路由专家，每个 token 只激活 ${dims.topKExperts ?? 8} 个 + ${dims.nSharedExperts ?? 1} 个共享专家；每个专家中间维 d_moe = ${dims.moeInter ?? 2048}。` },
      { term: 'router', name: '门控路由', desc: '对每个 token 给每个专家打分并取 top-K（稀疏激活），权重决定专家输出的加权系数。' },
    );
  }
  if (dims.indexTopK) {
    entries.push({ term: 'DSA / Indexer', name: 'DeepSeek Sparse Attention', desc: `Lightning Indexer（${dims.indexNHeads ?? 64} 头 × ${dims.indexHeadDim ?? 128} 维）为每个 query 选出 top-${dims.indexTopK} 个 key，只在选中的 key 上做注意力，复杂度 O(L·k)。` });
  }
  if (dims.hcMult) {
    entries.push(
      { term: 'hc_mult', name: 'Hyper-Connections 流数', desc: `用 ${dims.hcMult} 条残差流替代单条，流间用 Sinkhorn 归一化（${dims.hcSinkhornIters ?? 20} 次迭代）的矩阵混合。` },
      { term: 'o_groups / o_lora_rank', name: '分组低秩输出投影', desc: `o_groups = ${dims.oGroups ?? 8}，o_lora_rank = ${dims.oLoraRank ?? 1024}：各头按组压缩再合并。` },
      { term: 'Engram', name: 'n-gram 记忆表', desc: `对最大 ${dims.engramMaxNgram ?? 4}-gram 哈希查表（${dims.engramNHeads ?? 8} 头 × ${dims.engramHeadDim ?? 256} 维），只在指定层（如 layer 1、14）启用。` },
      { term: 'SwiGLU limit', name: 'SwiGLU 截断', desc: `swiglu_limit = ${dims.swigluLimit ?? 10}：对门控分支做截断以提升训练稳定性。` },
    );
  }
  return entries;
}
