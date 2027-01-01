// DeepSeek-V4.1-Flash-1214（2026-12-14 最新发布）架构预设。
// 数据来源：HuggingFace model card + config.json（hf-mirror 2026-12-30 核对）；
// 论文标题：DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression (DeepSeek-AI, 2026)。
import { S, capHeat, fmt, finalizeEdges, type GraphEdgeSpec, type GraphNodeSpec, type GraphStepSpec, type LayerGraphSpec, type ModelDims, type ModelPreset } from './architectures';
import { enrichLayerGraph } from './enrich';

const DIMS: ModelDims = {
  d: 5120,
  nLayers: 40,
  nHeads: 64,
  nKvHeads: 1,
  dHead: 512,
  dFF: 2304,
  vocab: 129280,
  maxSeq: 1048576,
  qLoraRank: 1280,
  kvLoraRank: 512,
  qkNopeHeadDim: 448,
  qkRopeHeadDim: 64,
  vHeadDim: 512,
  nRoutedExperts: 384,
  nSharedExperts: 1,
  topKExperts: 6,
  moeInter: 2304,
  firstKDense: 0,
  indexNHeads: 32,
  indexHeadDim: 128,
  indexTopK: 512,
  oLoraRank: 1024,
  oGroups: 8,
  hcMult: 4,
  hcSinkhornIters: 20,
  swigluLimit: 10,
  engramNHeads: 8,
  engramHeadDim: 256,
  engramMaxNgram: 4,
  slidingWindow: 128,
  kvSourceLayers: [2, 8, 14, 20],
};

function buildV41LayerGraph(dims: ModelDims, engram: boolean, T: number): LayerGraphSpec {
  const d = dims.d;
  const H = dims.nHeads;
  const dHead = dims.dHead;
  const qkNope = dims.qkNopeHeadDim ?? 448;
  const qkRope = dims.qkRopeHeadDim ?? 64;
  const vHead = dims.vHeadDim ?? 512;
  const qLora = dims.qLoraRank ?? 1280;
  const kvLora = dims.kvLoraRank ?? 512;
  const nExp = dims.nRoutedExperts ?? 384;
  const topK = dims.topKExperts ?? 6;
  const moeInter = dims.moeInter ?? 2304;
  const rows = capHeat(d, T);
  const hc = dims.hcMult ?? 4;

  const nodes: GraphNodeSpec[] = [
    { id: 'X', symbol: 'X', label: '输入', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 0, formula: 'x (输入)', isInput: true },
    { id: 'HC', symbol: 'HC', label: `Hyper-Connection 残差流 ×${hc}`, shape: fmt(T * hc, d), heat: [Math.min(24, hc * 6), Math.min(T, 24)], visual: 'matrix', row: 0, formula: 'HC = Sinkhorn_Mix(x, streams)' },
    { id: 'H1', symbol: 'H₁', label: 'RMSNorm₁ (ε=1e-20)', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 0, formula: 'h = x/√(mean(x²)+ε)⊙γ' },
    { id: 'Ckv', symbol: 'c_KV', label: `压缩 KV（${kvLora} 维，1 个 KV 头）`, shape: fmt(T, kvLora), heat: rows, visual: 'matrix', row: 0, formula: 'c_KV = h₁·W_DKV' },
    { id: 'K', symbol: 'K', label: `Key (${H} 头)`, shape: `${fmt(T, H * dHead)} (T × H × ${dHead})`, heat: rows, visual: 'matrix', row: 0, formula: 'K = [c_KV·W_UK ; RoPE(h₁·W_KR)]' },
    { id: 'V', symbol: 'V', label: `Value (${H} 头)`, shape: `${fmt(T, H * vHead)} (T × H × ${vHead})`, heat: rows, visual: 'matrix', row: 0, formula: 'V = c_KV·W_UV' },
    { id: 'Cq', symbol: 'c_Q', label: `Q 压缩（${qLora} 维）`, shape: fmt(T, qLora), heat: rows, visual: 'matrix', row: 0, formula: 'c_Q = h₁·W_DQ' },
    { id: 'Q', symbol: 'Q', label: `Query (${H} 头)`, shape: `${fmt(T, H * dHead)} (T × H × ${dHead})`, heat: rows, visual: 'matrix', row: 0, formula: 'Q = c_Q·W_UQ' },
    { id: 'Idx', symbol: 'I', label: `Lightning Indexer Top-k（k=${dims.indexTopK ?? 512}，${dims.indexNHeads ?? 32} 头）`, shape: fmt(T, T), heat: capHeat(T, T), visual: 'attention', row: 0, formula: 'I = TopK_k(Indexer(q, k))' },
    { id: 'A', symbol: 'A', label: `稀疏注意力 A（H=${H} 张 [T×T]）`, shape: `${fmt(H, T, T)} (H=${H} 个头 × T × T)`, heat: capHeat(T, T), visual: 'attention', row: 0, formula: 'A_h = softmax(Q_h K_hᵀ/√d + mask) [sparse]' },
    { id: 'Oin', symbol: 'O', label: '多头拼接 O', shape: `${fmt(T, H * vHead)} (T × H × ${vHead})`, heat: rows, visual: 'matrix', row: 0, formula: 'O = Concat_h(O_h)' },
    { id: 'AO', symbol: 'A_out', label: '分组低秩输出投影', shape: `${fmt(T, d)} (T × d)`, heat: rows, visual: 'matrix', row: 0, formula: 'A_out = GroupLowRank(O)·W_O' },
    { id: 'X1', symbol: 'X₁', label: '残差后（Attn）', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 0, formula: 'x₁ = HC + A_out' },
    { id: 'H2', symbol: 'H₂', label: 'RMSNorm₂', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: 'h₂ = RMSNorm(x₁)' },
    { id: 'R', symbol: 'R', label: `Router（${nExp} 专家，sqrtsoftplus）`, shape: fmt(T, nExp), heat: [Math.min(nExp, 24), Math.min(T, 24)], visual: 'bars', row: 1, formula: 's = sqrtsoftplus(h₂·W_router)' },
    { id: 'Er', symbol: 'E_r', label: `Top-${topK} 路由专家（SwiGLU，d_ff=${moeInter}）`, shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: `E_r = Σ_{k=1..${topK}} g_k·Expert_k(h₂)` },
    { id: 'Es', symbol: 'E_s', label: '共享专家（×1）', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: 'E_s = Expert_shared(h₂)' },
    { id: 'M', symbol: 'M', label: 'MoE 合并输出', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: engram ? 'M = E_r + E_s + g·Engram' : 'M = 1.5·(E_r + E_s)' },
    { id: 'Y', symbol: 'Y', label: '本层输出（写回 HC 残差流）', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: 'y = x₁ + M', isOutput: true },
  ];
  if (engram) {
    nodes.splice(nodes.length - 1, 0, {
      id: 'En',
      symbol: 'En',
      label: `Engram n-gram 记忆（max ${dims.engramMaxNgram ?? 4}-gram，${dims.engramNHeads ?? 8}×${dims.engramHeadDim ?? 256}）`,
      shape: fmt(T, (dims.engramNHeads ?? 8) * (dims.engramHeadDim ?? 256)),
      heat: [Math.min(24, (dims.engramNHeads ?? 8) * 3), Math.min(T, 24)],
      visual: 'matrix',
      row: 1,
      formula: 'En = Gate(n-gram lookup)',
    });
  }

  const steps: GraphStepSpec[] = [
    {
      id: 'hc_mix',
      title: `Hyper-Connections：${hc} 条残差流混合（Sinkhorn ${dims.hcSinkhornIters ?? 20} 次迭代）`,
      op: 'hc_mix',
      description: '用多条残差流（hc_mult=4）替代单条残差流，层间用 Sinkhorn 归一化矩阵做流间路由：f(x) 进入哪条流、如何回流，都由可学习的近似双随机矩阵决定。',
      formulas: [[S('HC', 'HC'), ' = Sinkhorn_{' + (dims.hcSinkhornIters ?? 20) + '}(', S('X', 'x'), ', W_HC)']],
      inputs: ['X'],
      outputs: ['HC'],
      meaning:
        'Hyper-Connections：把残差流扩成多条通道，并用 Sinkhorn 算法（交替行列归一化的迭代）投影到近似双随机矩阵，让信息在多条流之间可学习地路由。数学上是在做近似 Birkhoff 多面体约束下的混合，信息可多通道并行传递，缓解单条残差流的“稀释”问题。',
    },
    {
      id: 'norm1',
      title: 'RMSNorm₁（eps=1e-20）',
      op: 'norm',
      description: 'V4.1 使用极小 eps 的 RMSNorm，保持归一化尺度精度。',
      formulas: [[S('H1', 'h₁'), ' = ', S('HC', 'hc'), ' / √(mean(', S('HC', 'hc'), '²) + ε) ⊙ γ']],
      inputs: ['HC'],
      outputs: ['H1'],
    },
    {
      id: 'kv_compress',
      title: `KV 压缩到 ${kvLora} 维潜变量（KV Cache 压缩）`,
      op: 'mla_compress',
      description: `深层共享/压缩 KV：把每 token 的 KV 压到 ${kvLora} 维潜变量（1 个 KV 头、head_dim=${dHead}），并按层压缩比（compress_ratios）与 kv_source_layer_ids=[2,8,14,20] 在层间复用，大幅压缩长上下文 KV Cache。`,
      formulas: [[S('Ckv', 'c_KV'), ' = ', S('H1', 'h₁'), ' · W_DKV']],
      inputs: ['H1'],
      outputs: ['Ckv'],
    },
    {
      id: 'kv_expand',
      title: 'KV 解压 + RoPE（64 维）',
      op: 'mla_expand',
      description: `从 c_KV 解压出各头 K（nope ${qkNope} 维）与 V（${vHead} 维）；RoPE 仅作用于 ${qkRope} 维分量。`,
      formulas: [
        [S('K', 'K'), ' = [ ', S('Ckv', 'c_KV'), ' · W_UK ; RoPE(', S('H1', 'h₁'), ' · W_KR) ]'],
        [S('V', 'V'), ' = ', S('Ckv', 'c_KV'), ' · W_UV'],
      ],
      inputs: ['Ckv', 'H1'],
      outputs: ['K', 'V'],
    },
    {
      id: 'q_compress',
      title: `Q 低秩压缩/解压（${qLora} → ${H}×${dHead}）`,
      op: 'mla_q',
      description: `Q 先压到 ${qLora} 维 c_Q，再解压成 ${H} 个头。`,
      formulas: [
        [S('Cq', 'c_Q'), ' = ', S('H1', 'h₁'), ' · W_DQ'],
        [S('Q', 'Q'), ' = ', S('Cq', 'c_Q'), ' · W_UQ'],
      ],
      inputs: ['H1'],
      outputs: ['Cq', 'Q'],
    },
    {
      id: 'split_heads',
      title: `拆分为多头（reshape → 转置）：H=${H} 个头，每头 [T × ${dHead}]`,
      op: 'split_heads',
      description: `头数 H=${H} 来自配置 n_heads，每头维度 d_head=${dHead}。把 [T × (H·d_head)] 的 Q/K/V 重新解释为 H 个平行的 [T × d_head] 矩阵（仅 reshape/转置，无计算；单 KV 头时 K/V 各只有 1 个 512 维头，被 H 个 Q 头共享）。`,
      formulas: [
        [S('Q', 'Q'), ' [T × ', String(H * dHead), `] → `, S('Q', 'Q_h'), ` [H × T × ${dHead}]（H=${H} 个平行矩阵）`],
        [S('K', 'K'), ' → ', S('K', 'K_h'), ` [1 × T × ${dHead}]（1 个 KV 头，H=${H} 个 Q 头共享） , `, S('V', 'V'), ' → ', S('V', 'V_h'), ` [1 × T × ${vHead}]`],
      ],
      inputs: ['Q', 'K', 'V'],
      outputs: ['Q', 'K', 'V'],
    },
    {
      id: 'lightning_indexer',
      title: `Lightning Indexer：稀疏检索 top-${dims.indexTopK ?? 512} 个 key`,
      op: 'dsa_indexer',
      description: `DSA 稀疏注意力：${dims.indexNHeads ?? 32} 头 × ${dims.indexHeadDim ?? 128} 维的轻量 indexer 给每个 query 的历史 key 打分，只取 top-${dims.indexTopK ?? 512}；同时叠加滑动窗口 ${dims.slidingWindow ?? 128} 的局部注意力。`,
      formulas: [[S('Idx', 'I'), ` = TopK_{k=${dims.indexTopK ?? 512}}( Σ_j w_j·ReLU(q_I · k_I) ) `, '+ 滑动窗口 ' + (dims.slidingWindow ?? 128)]],
      inputs: ['H1', 'K'],
      outputs: ['Idx'],
    },
    {
      id: 'attn_scores',
      title: 'DSA 稀疏注意力权重',
      op: 'attention',
      description: '只在 indexer 选出的 top-k key 与滑动窗口内计算 QKᵀ/√d 并做因果 Softmax；其余位置权重为 0。',
      formulas: [[S('A', 'A'), ' = softmax( ', S('Q', 'Q'), ' ', S('K', 'K'), 'ᵀ / √d + mask ) · 1[', S('Idx', 'I'), ' selected]']],
      inputs: ['Q', 'K', 'Idx'],
      outputs: ['A'],
    },
    {
      id: 'attn_values',
      title: `逐头加权求和 A_h·V_h（v_head_dim=${vHead}，H=${H} 个头各一份）`,
      op: 'matmul',
      description: `每个头 h 用自己那张 [T×T] 注意力权重 A_h 对 V_h [T × ${vHead}] 加权求和，得到该头输出 [T × ${vHead}]，H=${H} 个头合起来是 [H × T × ${vHead}]。`,
      formulas: [[S('Oin', 'O'), '_h = ', S('A', 'A'), '_h · ', S('V', 'V'), `_h → H=${H} 份 [T × ${vHead}]`]],
      inputs: ['A', 'V'],
      outputs: ['Oin'],
    },
    {
      id: 'merge_heads',
      title: `合并多头：H=${H} 个 [T × v_head] 拼回 [T × (H·v_head)]`,
      op: 'merge_heads',
      description: `把 H=${H} 个头各自的输出 [T × ${vHead}] 转置回 [T × H × ${vHead}] 后沿特征维拼接（concat），得到 [T × ${H * vHead}]。`,
      formulas: [[S('Oin', 'O'), ' = Concat_h(', S('Oin', 'O_h'), `) ∈ [T × (H·v_head)] = [${T} × ${H * vHead}]`]],
      inputs: ['Oin'],
      outputs: ['Oin'],
    },
    {
      id: 'o_proj',
      title: `分组低秩输出投影（H=${H} 头混合回 d=${d} 维；o_groups=${dims.oGroups ?? 8}，rank=${dims.oLoraRank ?? 1024}）`,
      op: 'linear',
      description: `输出投影改为分组低秩形式：把拼接后的 ${H} 个头按 ${dims.oGroups ?? 8} 组分别压缩到 rank=${dims.oLoraRank ?? 1024} 再合并压回 ${d} 维（多头合并的融合步骤），显著降低输出投影参数量。`,
      formulas: [[S('AO', 'A_out'), ' = GroupLowRank(', S('Oin', 'O'), ') · W_O', ` → [T × ${d}]`]],
      inputs: ['Oin'],
      outputs: ['AO'],
    },
    {
      id: 'residual1',
      title: '残差连接 ①：X₁ = HC + A_out',
      op: 'residual',
      description: '注意力输出加回残差流。',
      formulas: [[S('X1', 'x₁'), ' = ', S('HC', 'HC'), ' + ', S('AO', 'A_out')]],
      inputs: ['HC', 'AO'],
      outputs: ['X1'],
      residual: { from: 'HC', to: 'X1', label: '残差 +' },
    },
    {
      id: 'norm2',
      title: 'RMSNorm₂',
      op: 'norm',
      description: '进入 MoE 前归一化。',
      formulas: [[S('H2', 'h₂'), ' = RMSNorm(', S('X1', 'x₁'), ')']],
      inputs: ['X1'],
      outputs: ['H2'],
    },
    {
      id: 'moe_router',
      title: `MoE Router：${nExp} 选 ${topK}（sqrtsoftplus + noaux_tc）`,
      op: 'moe_router',
      description: `384 个路由专家，用 sqrtsoftplus 打分、noaux_tc 无辅助损失负载均衡选 top-6；routed_scaling_factor=1.5。`,
      formulas: [[S('R', 's'), ' = sqrtsoftplus(', S('H2', 'h₂'), ' · W_router ) ∈ ℝ^', String(nExp)]],
      inputs: ['H2'],
      outputs: ['R'],
    },
    {
      id: 'moe_experts',
      title: `路由专家：${topK} 个 SwiGLU（d_ff=${moeInter}，swiglu_limit=${dims.swigluLimit ?? 10}）`,
      op: 'moe_experts',
      description: `只计算选中的 ${topK} 个专家；每个专家是 SwiGLU FFN（中间维 ${moeInter}，门控带 swiglu_limit=${dims.swigluLimit ?? 10} 截断）。`,
      formulas: [[S('Er', 'E_r'), ' = Σ_{k=1..' + topK + '} g_k · Expert_k(', S('H2', 'h₂'), ')']],
      inputs: ['H2', 'R'],
      outputs: ['Er'],
    },
    {
      id: 'shared_expert',
      title: '共享专家（×1）',
      op: 'shared_expert',
      description: '所有 token 都经过的共享 SwiGLU 专家。',
      formulas: [[S('Es', 'E_s'), ' = Expert_shared(', S('H2', 'h₂'), ')']],
      inputs: ['H2'],
      outputs: ['Es'],
    },
  ];
  if (engram) {
    steps.push({
      id: 'engram',
      title: `Engram n-gram 记忆（第 2 / 15 层启用）`,
      op: 'engram',
      description: `对最大 ${dims.engramMaxNgram ?? 4}-gram 做哈希查表记忆（表大小 ~1600 万、${dims.engramNHeads ?? 8} 头 × ${dims.engramHeadDim ?? 256} 维），通过门控注入残差流。`,
      formulas: [[S('En', 'En'), ' = Gate( EngramTable[ hash(n-gram) ] )']],
      inputs: ['H2'],
      outputs: ['En'],
    });
    steps.push({
      id: 'moe_combine',
      title: '合并：M = E_r + E_s + g·Engram',
      op: 'add',
      description: '把路由专家、共享专家和 Engram 记忆输出合并。',
      formulas: [[S('M', 'M'), ' = ', S('Er', 'E_r'), ' + ', S('Es', 'E_s'), ' + g · ', S('En', 'En')]],
      inputs: ['Er', 'Es', 'En'],
      outputs: ['M'],
    });
  } else {
    steps.push({
      id: 'moe_combine',
      title: '合并：M = 1.5·(E_r + E_s)',
      op: 'add',
      description: '路由专家与共享专家输出相加并乘 routed_scaling_factor=1.5。',
      formulas: [[S('M', 'M'), ' = 1.5 · (', S('Er', 'E_r'), ' + ', S('Es', 'E_s'), ')']],
      inputs: ['Er', 'Es'],
      outputs: ['M'],
    });
  }
  steps.push({
    id: 'residual2',
    title: '残差连接 ②：Y = X₁ + M',
    op: 'residual',
    description: 'MoE 输出加回残差流，写回 Hyper-Connection 多流残差。',
    formulas: [[S('Y', 'y'), ' = ', S('X1', 'x₁'), ' + ', S('M', 'M')]],
    inputs: ['X1', 'M'],
    outputs: ['Y'],
    residual: { from: 'X1', to: 'Y', label: '残差 +' },
  });

  const edges: GraphEdgeSpec[] = finalizeEdges(steps);
  const spec: LayerGraphSpec = {
    templateId: engram ? 'dsv41-moe-engram' : 'dsv41-moe',
    title: engram ? 'DeepSeek-V4.1-Flash · MoE + Engram Layer' : 'DeepSeek-V4.1-Flash · MoE Layer',
    badge: `Compressed-KV 512 · DSA top-${dims.indexTopK ?? 512} + SW ${dims.slidingWindow ?? 128} · MoE ${nExp}→${topK} · HC×${hc}`,
    description: `输入 [T×d] → Hyper-Connections（${hc} 流）→ 压缩 KV（${kvLora} 维）+ DSA 稀疏注意力（indexer top-${dims.indexTopK ?? 512} + 滑动窗 ${dims.slidingWindow ?? 128}）→ 分组低秩输出投影 → 残差 → MoE（${nExp} 选 ${topK} + ${dims.nSharedExperts ?? 1} 共享，sqrtsoftplus 路由，routed_scale=1.5）${engram ? ' → Engram n-gram 记忆' : ''} → 残差。`,
    nodes,
    steps,
    edges,
  };
  return enrichLayerGraph(spec, dims, T);
}

export function createDeepSeekV41Preset(): ModelPreset {
  return {
    id: 'deepseek-v41-flash',
    name: 'DeepSeek-V4.1-Flash-1214（最新）',
    short: 'DeepSeek-V4.1',
    subtitle: '40 层、d=5120、64 头 / 1 KV 头（512 维）、压缩 KV + DSA、MoE 384 选 6 + 1 共享、Hyper-Connections ×4、Engram 记忆',
    params: '~Flash 级（MoE，FP8 权重 + FP4 专家）',
    realCompute: false,
    seed: 41,
    dims: DIMS,
    arch: {
      norm: 'RMSNorm（eps 1e-20，pre-norm）',
      attn: '压缩 KV（kv 潜变量 512 维、1 个 KV 头 × head_dim 512；kv_source_layer_ids=[2,8,14,20] 跨层共享）+ RoPE 64 维 + DSA 稀疏注意力（indexer 32 头×128 维，top-512）+ 滑动窗口 128',
      mlp: 'MoE：384 路由专家选 top-6 + 1 共享专家（SwiGLU，moe_intermediate=2304，swiglu_limit=10，routed_scaling_factor=1.5，scoring=sqrtsoftplus，topk=noaux_tc）',
      pos: 'RoPE（rope_theta=1e4，YaRN ×16 → 1M 上下文；compress_rope_theta=1.6e5）',
      tieEmbed: false,
      notes: [
        'Hyper-Connections：hc_mult=4 条残差流，Sinkhorn 迭代 20 次（hc_eps=1e-6）',
        'Engram n-gram 记忆：只在 engram_layer_ids=[1,14]（第 2、15 层）启用；max n-gram=4，8 头 × 256 维，词表 1600 万',
        'KV Cache 压缩（论文标题：Pushing the Limits of KV Cache Compression）：compress_ratios 逐层配置，kv_source_layer_ids=[2,8,14,20] 共享 KV，index_source_layer_ids=[2,8,14,20,24,28,32,36] 共享 indexer',
        '分组低秩输出投影：o_groups=8，o_lora_rank=1024',
        '量化：FP8 权重（block 32×32）+ FP4 专家；多模态（vision_config，image_token_id=129264）',
        '训练/推理加速：num_nextn_predict_layers=3（MTP）；DSpark（block_size=5，target_layer_ids=[37,38,39]，128 专家选 3，markov_rank=256）',
      ],
    },
    layerPlan: [
      { kind: 'moe', label: 'MoE Layer', count: 40, description: '压缩 KV + DSA 稀疏注意力 + MoE（384 选 6 + 1 共享）；其中第 2、15 层额外启用 Engram 记忆' },
    ],
    sources: [
      { label: 'HuggingFace model card: deepseek-ai/DeepSeek-V4.1-Flash-1214（2026-12-14；bibtex 标题：DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression, 2026）', url: 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214', note: '经 hf-mirror 2026-12-30 核对' },
      { label: 'config.json（text_config）：hidden=5120, layers=40, heads=64, kv_heads=1, head_dim=512, qk_rope=64, q_lora=1280, o_lora=1024, o_groups=8, experts=384, top-6, moe_inter=2304, index_topk=512, sliding_window=128, hc_mult=4, engram_layers=[1,14]', url: 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json' },
    ],
    layerKindAt: (i) => (i === 1 || i === 14 ? { kind: 'moe_engram', label: 'MoE + Engram' } : { kind: 'moe', label: 'MoE' }),
    layerGraph: (kind, T) => buildV41LayerGraph(DIMS, kind === 'moe_engram', T),
  };
}
