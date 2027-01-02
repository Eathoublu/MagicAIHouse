// 模型架构预设（数据驱动）：Toy / GPT-2 / Qwen2.5 / DeepSeek-V3 / DeepSeek-V3.2(DSA)
// 每个预设描述：维度、层计划、每层的计算图（节点=张量、步骤=算子、公式、形状）。
// 只有 Toy 预设做真实前向计算；其余预设展示真实架构的计算图与形状（值为确定性合成示意）。

export type FormulaPart = string | { sym: string; text: string; weight?: boolean; glossary?: string };

export interface WeightSpec {
  symbol: string; // e.g. W_Q
  name: string;
  shape: string;
  note?: string;
}

export type NodeVisual = 'matrix' | 'attention' | 'bars' | 'text' | 'token';

export interface GraphNodeSpec {
  id: string;
  symbol: string;
  label: string;
  shape: string; // 明确形状，如 "18 × 64"
  heat: [number, number]; // 热力图渲染维度 [rows, cols]（大张量会降采样显示）
  visual: NodeVisual;
  row: number; // 0 = Attention 子层行, 1 = MLP/MoE 子层行
  formula?: string;
  isInput?: boolean;
  isOutput?: boolean;
  /** 形状来源说明（维度如何推导） */
  origin?: string;
  /** 张量角色：输入 / 动态激活 / 输出（权重不在此列，在 step.weights 中标记） */
  role?: 'input' | 'activation' | 'output';
}

export interface GraphStepSpec {
  id: string;
  title: string;
  op: string;
  description: string;
  formulas: FormulaPart[][];
  inputs: string[];
  outputs: string[];
  residual?: { from: string; to: string; label: string };
  /** 数学 / 信息论角度的计算意义 */
  meaning?: string;
  /** 本步使用的预训练固定权重（与动态激活区分） */
  weights?: WeightSpec[];
}

export interface GraphEdgeSpec {
  from: string;
  to: string;
  kind: 'flow' | 'residual';
  label?: string;
}

export interface LayerGraphSpec {
  templateId: string;
  title: string;
  badge: string;
  description: string;
  nodes: GraphNodeSpec[];
  steps: GraphStepSpec[];
  edges: GraphEdgeSpec[];
}

export interface ModelDims {
  d: number;
  nLayers: number;
  nHeads: number;
  nKvHeads: number;
  dHead: number;
  dFF: number;
  vocab: number;
  maxSeq: number;
  qLoraRank?: number;
  kvLoraRank?: number;
  qkNopeHeadDim?: number;
  qkRopeHeadDim?: number;
  vHeadDim?: number;
  nRoutedExperts?: number;
  nSharedExperts?: number;
  topKExperts?: number;
  moeInter?: number;
  firstKDense?: number;
  indexNHeads?: number;
  indexHeadDim?: number;
  indexTopK?: number;
  oLoraRank?: number;
  oGroups?: number;
  hcMult?: number;
  hcSinkhornIters?: number;
  swigluLimit?: number;
  engramNHeads?: number;
  engramHeadDim?: number;
  engramMaxNgram?: number;
  slidingWindow?: number;
  compressRatioHint?: string;
  kvSourceLayers?: number[];
}

export interface ArchInfo {
  norm: string;
  attn: string;
  mlp: string;
  pos: string;
  tieEmbed: boolean;
  notes: string[];
}

export interface LayerPlanItem {
  kind: string;
  label: string;
  count: number;
  description: string;
}

export interface ModelPreset {
  id: string;
  name: string;
  short: string;
  subtitle: string;
  params: string;
  realCompute: boolean;
  seed: number;
  dims: ModelDims;
  arch: ArchInfo;
  layerPlan: LayerPlanItem[];
  sources: { label: string; url: string; note?: string }[];
  layerGraph(kind: string, T: number): LayerGraphSpec;
  layerKindAt(layerIndex: number): { kind: string; label: string };
}

import { enrichLayerGraph } from './enrich';
import { createDeepSeekV41Preset } from './v41';

export const S = (sym: string, text: string): FormulaPart => ({ sym, text });
const sym = (id: string) => ({ sym: id });

export function capHeat(rows: number, cols: number): [number, number] {
  return [Math.min(rows, 24), Math.min(cols, 24)];
}

export function fmt(...xs: number[]): string {
  return xs.join(' × ');
}

export function finalizeEdges(steps: GraphStepSpec[]): GraphEdgeSpec[] {
  const edges: GraphEdgeSpec[] = [];
  const seen = new Set<string>();
  for (const st of steps) {
    for (const out of st.outputs) {
      for (const inp of st.inputs) {
        if (st.residual && inp === st.residual.from && out === st.residual.to) continue;
        const key = `${inp}->${out}:flow`;
        if (seen.has(key)) continue;
        seen.add(key);
        edges.push({ from: inp, to: out, kind: 'flow' });
      }
    }
    if (st.residual) {
      const key = `${st.residual.from}->${st.residual.to}:residual`;
      if (!seen.has(key)) {
        seen.add(key);
        edges.push({ from: st.residual.from, to: st.residual.to, kind: 'residual', label: st.residual.label });
      }
    }
  }
  return edges;
}

// ---------------------------------------------------------------------------
// 通用 Transformer Block（GPT-2 / Qwen2.5 / Toy）
// ---------------------------------------------------------------------------

interface StandardLayerOpts {
  norm: 'rmsnorm' | 'layernorm';
  attn: 'mha' | 'gqa';
  mlp: 'gelu' | 'swiglu';
  rope: boolean;
}

function buildStandardLayerGraph(dims: ModelDims, opts: StandardLayerOpts, T: number, templateId: string, title: string): LayerGraphSpec {
  const d = dims.d;
  const dHead = dims.dHead;
  const dFF = dims.dFF;
  const H = dims.nHeads;
  const Hkv = opts.attn === 'gqa' ? dims.nKvHeads : H;
  const kvDim = Hkv * dHead;
  const qDim = H * dHead;
  const rows = capHeat(d, T);

  const nodes: GraphNodeSpec[] = [
    { id: 'X', symbol: 'X', label: '输入残差流', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 0, formula: 'x (输入)', isInput: true },
    { id: 'H1', symbol: 'H₁', label: 'Norm₁(x)', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 0, formula: opts.norm === 'rmsnorm' ? 'x / √(mean(x²)+ε) ⊙ γ' : '(x−μ)/√(σ²+ε)⊙γ+β' },
    { id: 'Q', symbol: 'Q', label: 'Query 投影', shape: `${fmt(T, qDim)} (T × H × d_head = ${T} × ${H} × ${dHead})`, heat: rows, visual: 'matrix', row: 0, formula: 'Q = H₁ · W_Q' },
    { id: 'K', symbol: 'K', label: `Key 投影${opts.attn === 'gqa' ? ` (${Hkv} KV 头)` : ''}`, shape: `${fmt(T, kvDim)} (T × H_kv × d_head = ${T} × ${Hkv} × ${dHead})`, heat: rows, visual: 'matrix', row: 0, formula: 'K = H₁ · W_K' },
    { id: 'V', symbol: 'V', label: `Value 投影${opts.attn === 'gqa' ? ` (${Hkv} KV 头)` : ''}`, shape: `${fmt(T, kvDim)} (T × H_kv × d_head = ${T} × ${Hkv} × ${dHead})`, heat: rows, visual: 'matrix', row: 0, formula: 'V = H₁ · W_V' },
    { id: 'Qh', symbol: 'Q_h', label: `Query 拆成 H=${H} 个头`, shape: fmt(H, T, dHead), heat: rows, visual: 'matrix', row: 0, formula: 'Q_h [H][T][d_head]' },
    { id: 'Kh', symbol: 'K_h', label: `Key 拆成 H_kv=${Hkv} 个头`, shape: fmt(Hkv, T, dHead), heat: rows, visual: 'matrix', row: 0, formula: 'K_h [H_kv][T][d_head]' },
    { id: 'Vh', symbol: 'V_h', label: `Value 拆成 H_kv=${Hkv} 个头`, shape: fmt(Hkv, T, dHead), heat: rows, visual: 'matrix', row: 0, formula: 'V_h [H_kv][T][d_head]' },
    { id: 'A', symbol: 'A', label: `注意力 A（H=${H} 张 [T×T]）`, shape: `${fmt(H, T, T)} (H=${H} 个头 × T × T)`, heat: capHeat(T, T), visual: 'attention', row: 0, formula: 'A_h = softmax(Q_h K_hᵀ/√d_head + mask)' },
    { id: 'Oh', symbol: 'O_h', label: `各头输出 O_h`, shape: fmt(H, T, dHead), heat: rows, visual: 'matrix', row: 0, formula: 'O_h = A_h · V_h' },
    { id: 'Oin', symbol: 'O', label: `多头拼接 O`, shape: `${fmt(T, qDim)} (T × H × d_head = ${T} × ${H} × ${dHead})`, heat: rows, visual: 'matrix', row: 0, formula: 'O = Concat_h(O_h)' },
    { id: 'AO', symbol: 'A_out', label: `输出投影 A_out`, shape: `${fmt(T, d)} (T × d，合并回 d_model)`, heat: rows, visual: 'matrix', row: 0, formula: 'A_out = O · W_O' },
    { id: 'X1', symbol: 'X₁', label: '残差后（Attn 输出）', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 0, formula: 'x₁ = x + A_out' },
    { id: 'H2', symbol: 'H₂', label: 'Norm₂(x₁)', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: 'Norm(x₁)' },
  ];

  if (opts.mlp === 'gelu') {
    nodes.push(
      { id: 'U', symbol: 'U', label: 'FC₁ 输出（激活前）', shape: fmt(T, dFF), heat: rows, visual: 'matrix', row: 1, formula: 'U = H₂·W₁ + b₁' },
      { id: 'Ua', symbol: 'Ũ', label: 'GELU 激活后', shape: fmt(T, dFF), heat: rows, visual: 'matrix', row: 1, formula: 'Ũ = GELU(U)' },
    );
  } else {
    nodes.push(
      { id: 'G', symbol: 'G', label: 'Gate 投影', shape: fmt(T, dFF), heat: rows, visual: 'matrix', row: 1, formula: 'G = H₂·W_gate' },
      { id: 'U', symbol: 'U', label: 'Up 投影', shape: fmt(T, dFF), heat: rows, visual: 'matrix', row: 1, formula: 'U = H₂·W_up' },
      { id: 'Ua', symbol: 'Ũ', label: 'SwiGLU 激活', shape: fmt(T, dFF), heat: rows, visual: 'matrix', row: 1, formula: 'Ũ = SiLU(G) ⊙ U' },
    );
  }
  nodes.push(
    { id: 'M', symbol: 'M', label: 'Down 投影', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: 'M = Ũ · W_down' },
    { id: 'Y', symbol: 'Y', label: '本层输出', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: 'y = x₁ + M', isOutput: true },
  );

  const steps: GraphStepSpec[] = [];
  // 1. Norm1
  steps.push({
    id: 'norm1',
    title: opts.norm === 'rmsnorm' ? 'RMSNorm₁' : 'LayerNorm₁',
    op: 'norm',
    description:
      opts.norm === 'rmsnorm'
        ? '对每个 token 的 d 维向量做均方根归一化，再逐维乘以可学习缩放 γ。'
        : '对每个 token 的 d 维向量做标准化（减均值 / 除标准差），再乘 γ 加 β。',
    formulas:
      opts.norm === 'rmsnorm'
        ? [[S('H1', 'h'), ' = ', S('X', 'x'), ' / √(mean(', S('X', 'x'), '²) + ε) ⊙ γ']]
        : [[S('H1', 'h'), ' = (', S('X', 'x'), ' − μ) / √(σ² + ε) ⊙ γ + β']],
    inputs: ['X'],
    outputs: ['H1'],
  });
  // 2. QKV
  steps.push({
    id: 'qkv',
    title: opts.attn === 'gqa' ? 'Q / K / V 投影（GQA）' : 'Q / K / V 投影（MHA）',
    op: 'linear',
    description:
      opts.attn === 'gqa'
        ? `Q 有 ${H} 个头，K/V 只有 ${Hkv} 个头（每组 ${H / Hkv} 个 Q 头共享一组 K/V），大幅减少 KV Cache。W_Q 是 1 个 [${d} × ${qDim}] 矩阵，横向切成 ${H} 个头列块（每块 [${d} × ${dHead}]）；W_K/W_V 各是 [${d} × ${kvDim}] = ${Hkv} 个 KV 头列块。每个头只用自己那块列块，参数不共享，共享的是同一个输入 h。`
        : `Q/K/V 各 ${H} 个头、每头 ${dHead} 维。注意：W_Q 是 1 个 [${d} × ${qDim}] 矩阵，但它是 ${H} 个头子矩阵横向拼接而成的 W_Q = [ W_Q⁰ | W_Q¹ | … | W_Q^${H - 1} ]（每块 [${d} × ${dHead}]）——每个头用自己的列块，参数不共享、输入 h 共享。`,
    formulas: [
      [S('Q', 'Q'), ' = ', S('H1', 'h'), ' · W_Q'],
      [S('K', 'K'), ' = ', S('H1', 'h'), ' · W_K'],
      [S('V', 'V'), ' = ', S('H1', 'h'), ' · W_V'],
      [`W_Q = [ W_Q⁰ | W_Q¹ | … | W_Q^${H - 1} ]（1 个矩阵 = ${H} 个头列块横向拼接，每块 [${d} × ${dHead}]；H=${H} 是配置 n_heads 超参数）`],
    ],
    inputs: ['H1'],
    outputs: ['Q', 'K', 'V'],
  });
  // 3. 拆分多头（reshape + 转置）：[T × H·d_head] → H 个 [T × d_head]
  steps.push({
    id: 'split_heads',
    title: `拆分为多头（reshape → 转置）：1 个 [T × d] 矩阵 → H=${H} 个 [T × d_head] 矩阵`,
    op: 'split_heads',
    description: `头数 H=${H} 来自模型配置的 n_heads（手动设定的超参数，不是从数据算出来的）；每个头的维度 d_head = d / H = ${d} / ${H} = ${dHead}。注意：固定权重层只画 1 个 W_Q 不代表 ${H} 个头共用同一个矩阵——W_Q 本来就是 ${H} 个头子矩阵横向拼接的 [${d} × ${qDim}] 矩阵 = [W_Q⁰ | … | W_Q^${H - 1}]，每块 [${d} × ${dHead}]；第 h 个头的权重就是它的第 h 段列块，Q_h = X · W_Q^h。这里把 Q（形状 [T × ${qDim}]）的最后一维按 [H × d_head] 重新解释：reshape 成 [T × ${H} × ${dHead}] 再转置成 [${H} × T × ${dHead}]，即 ${H} 个平行的 [T × ${dHead}] 矩阵（每个头一份）。K/V 同理（GQA 时只有 H_kv=${Hkv} 个头）。`,
    formulas: [
      [S('Q', 'Q'), ' [T × (H·d_head)]  → reshape [T × H × d_head] → ', S('Qh', 'Q_h'), ` [H × T × d_head]`],
      [S('K', 'K'), ' → ', S('Kh', 'K_h'), ` [H_kv × T × d_head] ,  `, S('V', 'V'), ' → ', S('Vh', 'V_h'), ` [H_kv × T × d_head]`],
      [`每头用自己的列块：Q_h = X · W_Q^h，W_Q^h = W_Q[:, h·d_head : (h+1)·d_head] ∈ [${d} × ${dHead}]（与先算 Q=X·W_Q 再拆头完全等价）`],
      [`H = n_heads = ${H}；d_head = d / H = ${d} / ${H} = ${dHead}；每头独立做后面的注意力`],
    ],
    inputs: ['Q', 'K', 'V'],
    outputs: ['Qh', 'Kh', 'Vh'],
  });
  // 4. RoPE（可选，逐头旋转）
  if (opts.rope) {
    steps.push({
      id: 'rope',
      title: 'RoPE 旋转位置编码（对每个头分别施加旋转）',
      op: 'rope',
      description: '把位置信息以二维旋转的方式注入每个头的 Q/K（每对相邻维度按角度 θ_i 旋转），无需可学习位置参数；H 个头各自旋转同样的角度。',
      formulas: [[S('Qh', 'Q̃_h'), ' = RoPE(', S('Qh', 'Q_h'), ', pos) ,   ', S('Kh', 'K̃_h'), ' = RoPE(', S('Kh', 'K_h'), ', pos)']],
      inputs: ['Qh', 'Kh'],
      outputs: ['Qh', 'Kh'],
    });
  }
  // 5. Attention scores（逐头）
  steps.push({
    id: 'attn_scores',
    title: `逐头注意力分数 Q_h·K_hᵀ → 因果掩码 → Softmax（${H} 个头各算一份 [T×T]）`,
    op: 'attention',
    description: `对每个头 h ∈ {0..${H - 1}} 独立计算：Q_h·K_hᵀ/√d_head（每头 ${T}×${dHead} 与 ${T}×${dHead} 相乘得 ${T}×${T}），加因果掩码（只能看自己和之前），再按行 Softmax。H=${H} 个头堆叠起来就是张量 [${H} × ${T} × ${T}]（形状里的第一个维度 ${H} 就是头数 H，不是别的）。`,
    formulas: [
      [S('A', 'A'), '_h = softmax( ', S('Qh', 'Q_h'), ' ', S('Kh', 'K_h'), 'ᵀ / √d_head + mask )，h = 0,…,', String(H - 1)],
      [`堆叠：`, S('A', 'A'), ` ∈ [H × T × T] = [${H} × ${T} × ${T}]`],
    ],
    inputs: ['Qh', 'Kh'],
    outputs: ['A'],
  });
  // 6. 逐头加权求和 A_h · V_h
  steps.push({
    id: 'attn_values',
    title: `逐头加权求和 A_h · V_h（${H} 个头各自得到一个 [T × d_head]）`,
    op: 'matmul',
    description: `每个头用自己那张 [T×T] 注意力权重对 V_h（[T × ${dHead}]）加权求和，得到该头的输出 [T × ${dHead}]；${H} 个头合起来是 [${H} × T × ${dHead}]。`,
    formulas: [[S('Oh', 'O_h'), ' = ', S('A', 'A'), '_h · ', S('Vh', 'V_h'), `，h = 0,…,${H - 1} → [H × T × d_head] = [${H} × ${T} × ${dHead}]`]],
    inputs: ['A', 'Vh'],
    outputs: ['Oh'],
  });
  // 7. 合并多头：转置回 [T × H × d_head] 再拼接
  steps.push({
    id: 'merge_heads',
    title: `合并多头（转置 → 拼接）：H=${H} 个 [T × d_head] 拼回 1 个 [T × (H·d_head)]`,
    op: 'merge_heads',
    description: `把 ${H} 个头的输出 [T × ${dHead}] 转置成 [T × H × d_head] 后沿最后一维拼接（concat，不是相加），得到 [T × (H·d_head)] = [${T} × ${H * dHead}]；每个 token 又变回一行向量（内容由 ${H} 个头的子向量首尾相接）。`,
    formulas: [
      [S('Oin', 'O'), ' = Concat_h(', S('Oh', 'O_h'), `) ∈ [T × (H·d_head)] = [${T} × ${H * dHead}]`],
      [`即：`, S('Oh', 'O_h'), ` [${H} × T × ${dHead}] 转置为 [T × ${H} × ${dHead}]，再 reshape 成 [T × ${H * dHead}]`],
    ],
    inputs: ['Oh'],
    outputs: ['Oin'],
  });
  // 8. Out proj
  steps.push({
    id: 'o_proj',
    title: `输出投影 W_O：把拼接后的多头信息混合成 1 个 d=${d} 维向量`,
    op: 'linear',
    description: `W_O 的形状是 [${qDim} × ${d}]（${H * dHead} → ${d}）：它是 1 个矩阵、但可看作 ${H} 个行块纵向堆叠 [W_O⁰ ; … ; W_O^${H - 1}]（每块 [${dHead} × ${d}]），A_out = Σ_h O_h · W_O^h——每个头的输出先各自投影回 ${d} 维再相加，把 ${H} 个头子向量线性混合（跨头交换信息），输出 [T × ${d}]。这是“多头合并”的最后一步，之后每个 token 只有一个 ${d} 维向量（不是只剩 1 个头，而是各头信息已融合进 d 维），再与残差流相加。`,
    formulas: [[S('AO', 'A_out'), ' = ', S('Oin', 'O'), ' · W_O', `，W_O: [${qDim} × ${d}] → [T × ${d}]`]],
    inputs: ['Oin'],
    outputs: ['AO'],
  });
  // 7. Residual 1
  steps.push({
    id: 'residual1',
    title: '残差连接 ①：X₁ = X + A_out',
    op: 'residual',
    description: '把注意力输出直接加回输入残差流，信息可以“绕过”子层直通，梯度更容易回传。',
    formulas: [[S('X1', 'x₁'), ' = ', S('X', 'x'), ' + ', S('AO', 'A_out')]],
    inputs: ['X', 'AO'],
    outputs: ['X1'],
    residual: { from: 'X', to: 'X1', label: '残差 +' },
  });
  // 8. Norm2
  steps.push({
    id: 'norm2',
    title: opts.norm === 'rmsnorm' ? 'RMSNorm₂' : 'LayerNorm₂',
    op: 'norm',
    description: '进入 MLP 前再次归一化。',
    formulas:
      opts.norm === 'rmsnorm'
        ? [[S('H2', 'h₂'), ' = ', S('X1', 'x₁'), ' / √(mean(', S('X1', 'x₁'), '²) + ε) ⊙ γ₂']]
        : [[S('H2', 'h₂'), ' = (', S('X1', 'x₁'), ' − μ) / √(σ² + ε) ⊙ γ₂ + β₂']],
    inputs: ['X1'],
    outputs: ['H2'],
  });
  // 9-11 MLP
  if (opts.mlp === 'gelu') {
    steps.push({
      id: 'mlp_fc1',
      title: `FFN 升维 W₁（d → d_ff = ${dFF}）`,
      op: 'linear',
      description: `把每个 token 从 ${d} 维升到 ${dFF} 维（4 倍），做逐 token 的非线性变换。`,
      formulas: [[S('U', 'U'), ' = ', S('H2', 'h₂'), ' · W₁ + b₁']],
      inputs: ['H2'],
      outputs: ['U'],
    });
    steps.push({
      id: 'mlp_act',
      title: 'GELU 激活',
      op: 'gelu',
      description: '逐元素非线性激活。',
      formulas: [[S('Ua', 'Ũ'), ' = GELU(', S('U', 'U'), ') = 0.5·U·(1 + tanh(√(2/π)(U + 0.0447U³)))']],
      inputs: ['U'],
      outputs: ['Ua'],
    });
    steps.push({
      id: 'mlp_down',
      title: `FFN 降维 W₂（d_ff → d）`,
      op: 'linear',
      description: `把 ${dFF} 维压回 ${d} 维。`,
      formulas: [[S('M', 'M'), ' = ', S('Ua', 'Ũ'), ' · W₂']],
      inputs: ['Ua'],
      outputs: ['M'],
    });
  } else {
    steps.push({
      id: 'mlp_gate_up',
      title: `SwiGLU 双投影 W_gate / W_up（d → ${dFF}）`,
      op: 'linear',
      description: 'SwiGLU 需要两路升维：一路作为门控（后面过 SiLU），一路作为内容。',
      formulas: [
        [S('G', 'G'), ' = ', S('H2', 'h₂'), ' · W_gate'],
        [S('U', 'U'), ' = ', S('H2', 'h₂'), ' · W_up'],
      ],
      inputs: ['H2'],
      outputs: ['G', 'U'],
    });
    steps.push({
      id: 'mlp_act',
      title: 'SiLU(G) ⊙ U 门控激活',
      op: 'swiglu',
      description: '门控支路过 SiLU 后与内容支路逐元素相乘——现代开源 LLM 主流 FFN。',
      formulas: [[S('Ua', 'Ũ'), ' = SiLU(', S('G', 'G'), ') ⊙ ', S('U', 'U'), ' = ', S('G', 'G'), '·σ(', S('G', 'G'), ') ⊙ ', S('U', 'U')]],
      inputs: ['G', 'U'],
      outputs: ['Ua'],
    });
    steps.push({
      id: 'mlp_down',
      title: `Down 投影 W_down（${dFF} → d）`,
      op: 'linear',
      description: `把 ${dFF} 维压回 ${d} 维。`,
      formulas: [[S('M', 'M'), ' = ', S('Ua', 'Ũ'), ' · W_down']],
      inputs: ['Ua'],
      outputs: ['M'],
    });
  }
  // 12. Residual 2
  steps.push({
    id: 'residual2',
    title: '残差连接 ②：Y = X₁ + M',
    op: 'residual',
    description: '把 MLP 输出加回残差流，得到本层输出（送入下一层）。',
    formulas: [[S('Y', 'y'), ' = ', S('X1', 'x₁'), ' + ', S('M', 'M')]],
    inputs: ['X1', 'M'],
    outputs: ['Y'],
    residual: { from: 'X1', to: 'Y', label: '残差 +' },
  });

  return enrichLayerGraph({
    templateId,
    title,
    badge: `${opts.norm === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'} · ${opts.attn === 'gqa' ? 'GQA' : 'MHA'}${opts.rope ? '+RoPE' : ''} · ${opts.mlp === 'swiglu' ? 'SwiGLU' : 'GELU'}`,
    description: `输入 [T×d] 残差流 → 注意力子层（含残差）→ MLP 子层（含残差）→ 输出 [T×d]。T = ${T}，d = ${d}，h = ${H}${opts.attn === 'gqa' ? `（KV 头 ${Hkv}）` : ''}，d_head = ${dHead}，d_ff = ${dFF}。`,
    nodes,
    steps,
    edges: finalizeEdges(steps),
  }, dims, T);
}

// ---------------------------------------------------------------------------
// DeepSeek MLA + MoE 层（V3 / V3.2）+ 可选 DSA 稀疏注意力
// ---------------------------------------------------------------------------

interface DeepSeekLayerOpts {
  moe: boolean;
  dsa: boolean;
}

function buildDeepSeekLayerGraph(dims: ModelDims, opts: DeepSeekLayerOpts, T: number, templateId: string, title: string): LayerGraphSpec {
  const d = dims.d;
  const H = dims.nHeads;
  const qkNope = dims.qkNopeHeadDim ?? 128;
  const qkRope = dims.qkRopeHeadDim ?? 64;
  const vHead = dims.vHeadDim ?? 128;
  const qLora = dims.qLoraRank ?? 1536;
  const kvLora = dims.kvLoraRank ?? 512;
  const qHeadDim = qkNope + qkRope;
  const rows = capHeat(d, T);

  const nodes: GraphNodeSpec[] = [
    { id: 'X', symbol: 'X', label: '输入残差流', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 0, formula: 'x (输入)', isInput: true },
    { id: 'H1', symbol: 'H₁', label: 'RMSNorm₁', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 0, formula: 'h = x/√(mean(x²)+ε)⊙γ' },
    { id: 'Ckv', symbol: 'c_KV', label: 'KV 压缩潜变量', shape: fmt(T, kvLora), heat: rows, visual: 'matrix', row: 0, formula: 'c_KV = h₁·W_DKV' },
    { id: 'K', symbol: 'K', label: `Key（nope ${qkNope} + rope ${qkRope}）`, shape: fmt(T, H * qHeadDim), heat: rows, visual: 'matrix', row: 0, formula: 'K = [c_KV W_UK ; RoPE(h₁ W_KR)]' },
    { id: 'V', symbol: 'V', label: 'Value（解压）', shape: fmt(T, H * vHead), heat: rows, visual: 'matrix', row: 0, formula: 'V = c_KV · W_UV' },
    { id: 'Cq', symbol: 'c_Q', label: 'Q 压缩潜变量', shape: fmt(T, qLora), heat: rows, visual: 'matrix', row: 0, formula: 'c_Q = h₁ · W_DQ' },
    { id: 'Q', symbol: 'Q', label: `Query（${H} 头 × ${qHeadDim}）`, shape: fmt(T, H * qHeadDim), heat: rows, visual: 'matrix', row: 0, formula: 'Q = c_Q · W_UQ' },
  ];

  if (opts.dsa) {
    nodes.push({
      id: 'Idx',
      symbol: 'I',
      label: `Lightning Indexer Top-k（k=${dims.indexTopK ?? 2048}）`,
      shape: fmt(T, T),
      heat: capHeat(T, T),
      visual: 'attention',
      row: 0,
      formula: 'I = TopK( Σ_j w_j·ReLU(q_I·k_I) )',
    });
  }
  nodes.push(
    { id: 'A', symbol: 'A', label: `${opts.dsa ? '稀疏 ' : ''}注意力 A（H=${H} 张 [T×T]）`, shape: `${fmt(H, T, T)} (H=${H} 个头 × T × T)`, heat: capHeat(T, T), visual: 'attention', row: 0, formula: opts.dsa ? 'A_h = softmax(Q_h K_hᵀ/√d + mask) over top-k' : 'A_h = softmax(Q_h K_hᵀ/√d + mask)' },
    { id: 'Oin', symbol: 'O', label: '多头拼接 O', shape: `${fmt(T, H * vHead)} (T × H × ${vHead})`, heat: rows, visual: 'matrix', row: 0, formula: 'O = Concat_h(O_h)' },
    { id: 'AO', symbol: 'A_out', label: '输出投影 A_out', shape: `${fmt(T, d)} (T × d)`, heat: rows, visual: 'matrix', row: 0, formula: 'A_out = O · W_O' },
    { id: 'X1', symbol: 'X₁', label: '残差后（Attn）', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 0, formula: 'x₁ = x + A_out' },
    { id: 'H2', symbol: 'H₂', label: 'RMSNorm₂', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: 'h₂ = RMSNorm(x₁)' },
  );

  if (opts.moe) {
    const nExp = dims.nRoutedExperts ?? 256;
    const topK = dims.topKExperts ?? 8;
    const moeInter = dims.moeInter ?? 2048;
    nodes.push(
      { id: 'R', symbol: 'R', label: `Router 门控分数（${nExp} 专家）`, shape: fmt(T, nExp), heat: [Math.min(nExp, 24), Math.min(T, 24)], visual: 'bars', row: 1, formula: 's = σ(h₂·W_router)' },
      { id: 'Er', symbol: 'E_r', label: `Top-${topK} 路由专家输出`, shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: `E_r = Σ_{k=1..${topK}} g_k·Expert_k(h₂)` },
      { id: 'Es', symbol: 'E_s', label: `共享专家输出（×${dims.nSharedExperts ?? 1}）`, shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: 'E_s = Expert_shared(h₂)' },
      { id: 'M', symbol: 'M', label: 'MoE 合并输出', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: 'M = E_r + E_s' },
    );
    void moeInter;
  } else {
    nodes.push(
      { id: 'G', symbol: 'G', label: 'Gate 投影', shape: fmt(T, dims.dFF), heat: rows, visual: 'matrix', row: 1, formula: 'G = H₂·W_gate' },
      { id: 'U', symbol: 'U', label: 'Up 投影', shape: fmt(T, dims.dFF), heat: rows, visual: 'matrix', row: 1, formula: 'U = H₂·W_up' },
      { id: 'Ua', symbol: 'Ũ', label: 'SwiGLU 激活', shape: fmt(T, dims.dFF), heat: rows, visual: 'matrix', row: 1, formula: 'Ũ = SiLU(G)⊙U' },
      { id: 'M', symbol: 'M', label: 'Down 投影', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: 'M = Ũ·W_down' },
    );
  }
  nodes.push({ id: 'Y', symbol: 'Y', label: '本层输出', shape: fmt(T, d), heat: rows, visual: 'matrix', row: 1, formula: 'y = x₁ + M', isOutput: true });

  const steps: GraphStepSpec[] = [];
  steps.push({
    id: 'norm1',
    title: 'RMSNorm₁',
    op: 'norm',
    description: '进入 MLA 前对残差流做 RMSNorm。',
    formulas: [[S('H1', 'h₁'), ' = ', S('X', 'x'), ' / √(mean(', S('X', 'x'), '²) + ε) ⊙ γ']],
    inputs: ['X'],
    outputs: ['H1'],
  });
  steps.push({
    id: 'kv_compress',
    title: `KV 压缩到低秩潜变量（d=7168 → ${kvLora}）`,
    op: 'mla_compress',
    description: 'MLA 的核心：不直接存多头 K/V，而是把输入压成一个很低维的共享潜变量 c_KV（512 维），推理时只需缓存它 + 少量 RoPE 分量。',
    formulas: [[S('Ckv', 'c_KV'), ' = ', S('H1', 'h₁'), ' · W_DKV']],
    inputs: ['H1'],
    outputs: ['Ckv'],
  });
  steps.push({
    id: 'kv_expand',
    title: `KV 解压 + RoPE（c_KV → K/V 多头）`,
    op: 'mla_expand',
    description: `从 c_KV 线性上投影出 K 的非 RoPE 部分（${qkNope} 维/头）与 V（${vHead} 维/头）；K 的 RoPE 部分（${qkRope} 维/头）由 h₁ 单独投影。`,
    formulas: [
      [S('K', 'K'), ' = [ ', S('Ckv', 'c_KV'), ' · W_UK  ;  RoPE(', S('H1', 'h₁'), '·W_KR) ]'],
      [S('V', 'V'), ' = ', S('Ckv', 'c_KV'), ' · W_UV'],
    ],
    inputs: ['Ckv', 'H1'],
    outputs: ['K', 'V'],
  });
  steps.push({
    id: 'q_compress',
    title: `Q 低秩压缩 + 解压（${qLora} → ${H}×${qHeadDim}）`,
    op: 'mla_q',
    description: `Q 也先压到 ${qLora} 维的 c_Q，再解压成 ${H} 个头（每头 ${qkNope}+${qkRope} 维，RoPE 只作用于其中 ${qkRope} 维）。`,
    formulas: [
      [S('Cq', 'c_Q'), ' = ', S('H1', 'h₁'), ' · W_DQ'],
      [S('Q', 'Q'), ' = ', S('Cq', 'c_Q'), ' · W_UQ'],
    ],
    inputs: ['H1'],
    outputs: ['Cq', 'Q'],
  });
  steps.push({
    id: 'split_heads',
    title: `拆分为多头（reshape → 转置）：H=${H} 个头，每头 [T × d_head]`,
    op: 'split_heads',
    description: `头数 H=${H} 来自配置 n_heads；Q/K 每头 ${qHeadDim} 维、V 每头 ${vHead} 维。把 [T × (H·head_dim)] 的 Q/K/V 重新解释为 H 个平行的 [T × head_dim] 矩阵（仅 reshape/转置，无计算）。`,
    formulas: [
      [S('Q', 'Q'), ' [T × ', String(H * qHeadDim), `] → `, S('Q', 'Q_h'), ` [H × T × ${qHeadDim}]（H=${H} 个平行矩阵）`],
      [S('K', 'K'), ' → ', S('K', 'K_h'), ` [H × T × ${qHeadDim}] , `, S('V', 'V'), ' → ', S('V', 'V_h'), ` [H × T × ${vHead}]`],
    ],
    inputs: ['Q', 'K', 'V'],
    outputs: ['Q', 'K', 'V'],
  });
  if (opts.dsa) {
    const idxHeads = dims.indexNHeads ?? 64;
    const idxHeadDim = dims.indexHeadDim ?? 128;
    const idxTopK = dims.indexTopK ?? 2048;
    steps.push({
      id: 'lightning_indexer',
      title: `Lightning Indexer：选出 top-${idxTopK} 个 key`,
      op: 'dsa_indexer',
      description: `DSA 先用一个很小的 indexer（${idxHeads} 头 × ${idxHeadDim} 维）为每个 query 对所有历史 key 打分，只用少量头做粗筛，选出最相关的 top-k 个 token。`,
      formulas: [[S('Idx', 'I'), ' = TopK_{k=' + idxTopK + '}( Σ_{j=0..' + (idxHeads - 1) + '} w_j · ReLU(q_{I,j} · ', S('K', 'k'), '_{I}) )']],
      inputs: ['H1', 'K'],
      outputs: ['Idx'],
    });
    steps.push({
      id: 'attn_scores',
      title: `DSA 稀疏注意力权重（H=${H} 个头各一份 [T×T]，仅在 top-k 上 Softmax）`,
      op: 'attention',
      description: `每个头 h 独立在 indexer 选出的 top-k token 上计算 Q_h K_hᵀ/√d 并做因果 Softmax（H=${H} 个头堆叠成 [${H} × T × T]）——长上下文注意力复杂度从 O(T²) 降到 O(T·k)。`,
      formulas: [[S('A', 'A'), ' = softmax( ', S('Q', 'Q'), ' ', S('K', 'K'), 'ᵀ / √d + mask ) · 1[', S('Idx', 'I'), ' selected]']],
      inputs: ['Q', 'K', 'Idx'],
      outputs: ['A'],
    });
  } else {
    steps.push({
      id: 'attn_scores',
      title: `逐头注意力分数 Q_h K_hᵀ → 因果掩码 → Softmax（H=${H} 个头各算一份 [T×T]）`,
      op: 'attention',
      description: `H=${H} 个头并行：每个头用 Q_h（${qHeadDim} 维/头）与 K_h（nope ${qkNope} + rope ${qkRope}）做点积并因果 Softmax，堆叠成 [H × T × T] = [${H} × ${T} × ${T}]（第一个维度 ${H} 就是头数 H）。`,
      formulas: [[S('A', 'A'), ' = softmax( ', S('Q', 'Q'), ' ', S('K', 'K'), 'ᵀ / √d_head + mask )']],
      inputs: ['Q', 'K'],
      outputs: ['A'],
    });
  }
  steps.push({
    id: 'attn_values',
    title: `逐头加权求和 A_h·V_h（v_head_dim=${vHead}，H=${H} 个头各一份）`,
    op: 'matmul',
    description: `每个头 h 用自己那张 [T×T] 注意力权重 A_h 对 V_h [T × ${vHead}] 加权求和，得到该头输出 [T × ${vHead}]，H=${H} 个头合起来是 [H × T × ${vHead}]。`,
    formulas: [[S('Oin', 'O'), '_h = ', S('A', 'A'), '_h · ', S('V', 'V'), `_h → H=${H} 份 [T × ${vHead}]`]],
    inputs: ['A', 'V'],
    outputs: ['Oin'],
  });
  steps.push({
    id: 'merge_heads',
    title: `合并多头：H=${H} 个 [T × v_head] 拼回 [T × (H·v_head)]`,
    op: 'merge_heads',
    description: `把 H=${H} 个头各自的输出 [T × ${vHead}] 转置回 [T × H × ${vHead}] 后沿特征维拼接（concat，不是相加），得到 [T × ${H * vHead}]。`,
    formulas: [[S('Oin', 'O'), ' = Concat_h(', S('Oin', 'O_h'), `) ∈ [T × (H·v_head)] = [${T} × ${H * vHead}]`]],
    inputs: ['Oin'],
    outputs: ['Oin'],
  });
  steps.push({
    id: 'o_proj',
    title: `输出投影 W_O（H=${H} 头混合回 d=${d} 维）`,
    op: 'linear',
    description: `W_O: [${H * vHead} × ${d}] 把拼接的 ${H} 个头输出跨头混合并压回 ${d} 维（多头合并的融合步骤），之后每个 token 只有一个 ${d} 维向量进入残差流。`,
    formulas: [[S('AO', 'A_out'), ' = ', S('Oin', 'O'), ' · W_O', ` → [T × ${d}]`]],
    inputs: ['Oin'],
    outputs: ['AO'],
  });
  steps.push({
    id: 'residual1',
    title: '残差连接 ①：X₁ = X + A_out',
    op: 'residual',
    description: '注意力输出加回残差流。',
    formulas: [[S('X1', 'x₁'), ' = ', S('X', 'x'), ' + ', S('AO', 'A_out')]],
    inputs: ['X', 'AO'],
    outputs: ['X1'],
    residual: { from: 'X', to: 'X1', label: '残差 +' },
  });
  steps.push({
    id: 'norm2',
    title: 'RMSNorm₂',
    op: 'norm',
    description: '进入 FFN / MoE 之前归一化。',
    formulas: [[S('H2', 'h₂'), ' = RMSNorm(', S('X1', 'x₁'), ')']],
    inputs: ['X1'],
    outputs: ['H2'],
  });

  if (opts.moe) {
    const nExp = dims.nRoutedExperts ?? 256;
    const topK = dims.topKExperts ?? 8;
    const moeInter = dims.moeInter ?? 2048;
    steps.push({
      id: 'moe_router',
      title: `MoE Router：${nExp} 选 ${topK}`,
      op: 'moe_router',
      description: `对每个 token 计算 ${nExp} 个路由专家的亲和度分数（sigmoid），选出得分最高的 ${topK} 个专家；其余专家本步不参与计算。`,
      formulas: [
        [S('R', 's'), ' = σ(', S('H2', 'h₂'), ' · W_router ) ∈ ℝ^', String(nExp)],
        ['Top-', String(topK), ' 专家集合 = argtopk(', S('R', 's'), ', ', String(topK), ')'],
      ],
      inputs: ['H2'],
      outputs: ['R'],
    });
    steps.push({
      id: 'moe_experts',
      title: `路由专家计算（${topK} 个 SwiGLU 专家，每个 d_ff=${moeInter}）`,
      op: 'moe_experts',
      description: `只计算选中的 ${topK} 个专家，输出按门控权重 g_k 加权求和。每个专家本身是一个 SwiGLU FFN（中间维 ${moeInter}），稀疏激活大幅降低计算量。`,
      formulas: [
        [S('Er', 'E_r'), ' = Σ_{k=1..' + topK + '} g_k · Expert_k(', S('H2', 'h₂'), '),  g_k = softmax/renorm(', S('R', 's'), '_k)'],
      ],
      inputs: ['H2', 'R'],
      outputs: ['Er'],
    });
    steps.push({
      id: 'shared_expert',
      title: `共享专家（${dims.nSharedExperts ?? 1} 个，所有 token 都过）`,
      op: 'shared_expert',
      description: '共享专家对所有 token 都激活，负责通用知识；路由专家负责细分知识。',
      formulas: [[S('Es', 'E_s'), ' = Expert_shared(', S('H2', 'h₂'), ')']],
      inputs: ['H2'],
      outputs: ['Es'],
    });
    steps.push({
      id: 'moe_combine',
      title: '合并：M = E_routed + E_shared',
      op: 'add',
      description: '路由专家与共享专家的输出直接相加，得到 MoE 子层输出。',
      formulas: [[S('M', 'M'), ' = ', S('Er', 'E_r'), ' + ', S('Es', 'E_s')]],
      inputs: ['Er', 'Es'],
      outputs: ['M'],
    });
  } else {
    steps.push({
      id: 'mlp_gate_up',
      title: `SwiGLU 双投影（d → ${dims.dFF}）`,
      op: 'linear',
      description: `前 ${dims.firstKDense ?? 3} 层使用密集 FFN（中间维 ${dims.dFF}）。`,
      formulas: [
        [S('G', 'G'), ' = ', S('H2', 'h₂'), ' · W_gate'],
        [S('U', 'U'), ' = ', S('H2', 'h₂'), ' · W_up'],
      ],
      inputs: ['H2'],
      outputs: ['G', 'U'],
    });
    steps.push({
      id: 'mlp_act',
      title: 'SiLU(G) ⊙ U',
      op: 'swiglu',
      description: '门控激活。',
      formulas: [[S('Ua', 'Ũ'), ' = SiLU(', S('G', 'G'), ') ⊙ ', S('U', 'U')]],
      inputs: ['G', 'U'],
      outputs: ['Ua'],
    });
    steps.push({
      id: 'mlp_down',
      title: `Down 投影（${dims.dFF} → d）`,
      op: 'linear',
      description: '压回模型维度。',
      formulas: [[S('M', 'M'), ' = ', S('Ua', 'Ũ'), ' · W_down']],
      inputs: ['Ua'],
      outputs: ['M'],
    });
  }
  steps.push({
    id: 'residual2',
    title: '残差连接 ②：Y = X₁ + M',
    op: 'residual',
    description: 'FFN/MoE 输出加回残差流。',
    formulas: [[S('Y', 'y'), ' = ', S('X1', 'x₁'), ' + ', S('M', 'M')]],
    inputs: ['X1', 'M'],
    outputs: ['Y'],
    residual: { from: 'X1', to: 'Y', label: '残差 +' },
  });

  return enrichLayerGraph({
    templateId,
    title,
    badge: `MLA${opts.dsa ? '+DSA' : ''} · ${opts.moe ? 'DeepSeekMoE' : 'SwiGLU FFN'} · RMSNorm`,
    description: `输入 [T×d] → MLA（KV 压缩到 ${kvLora} 维，Q 压缩到 ${qLora} 维${opts.dsa ? `，DSA 选 top-${dims.indexTopK ?? 2048} 个 key` : ''}）→ 残差 → ${opts.moe ? `MoE（${dims.nRoutedExperts ?? 256} 专家选 ${dims.topKExperts ?? 8} + ${dims.nSharedExperts ?? 1} 共享）` : 'SwiGLU FFN'} → 残差。`,
    nodes,
    steps,
    edges: finalizeEdges(steps),
  }, dims, T);
}

// ---------------------------------------------------------------------------
// 预设模型
// ---------------------------------------------------------------------------

export function createToyPreset(): ModelPreset {
  const dims: ModelDims = { d: 64, nLayers: 4, nHeads: 4, nKvHeads: 4, dHead: 16, dFF: 128, vocab: 640, maxSeq: 48 };
  return {
    id: 'toy',
    name: 'Toy-64（本实验真实计算模型）',
    short: 'Toy-64',
    subtitle: '最小示例：4 层、d=64、4 头、GELU MLP；权重随机种子生成，浏览器内真实前向计算',
    params: '~0.3M',
    realCompute: true,
    seed: 20261230,
    dims,
    arch: {
      norm: 'RMSNorm (pre-norm)',
      attn: 'MHA（4 头 × 16 维）；无 RoPE（可学习位置向量）',
      mlp: 'GELU MLP（d_ff=128）',
      pos: '可学习位置嵌入 [48×64]',
      tieEmbed: false,
      notes: [
        '权重由确定性种子生成（可一键换种子），但所有数值都来自真实前向计算',
        '词表 640：256 个字节 token + 常用中英文子词/字/标点 + 单字符补齐',
        'lm_head 独立权重（非 tied）',
      ],
    },
    layerPlan: [{ kind: 'dense', label: 'Transformer Block', count: 4, description: 'RMSNorm + 因果 MHA + GELU MLP（pre-norm）' }],
    sources: [
      { label: '本项目实现：MagicAIHouse src/model/transformer.ts', url: 'https://github.com/Eathoublu/MagicAIHouse' },
      { label: 'Vaswani et al., Attention Is All You Need (2017)', url: 'https://arxiv.org/abs/1706.03762', note: '原始 Transformer 结构' },
    ],
    layerKindAt: () => ({ kind: 'dense', label: 'Block' }),
    layerGraph: (kind, T) => buildStandardLayerGraph(dims, { norm: 'rmsnorm', attn: 'mha', mlp: 'gelu', rope: false }, T, 'toy-dense', 'Transformer Block（Toy-64）'),
  };
}

export function createGPT2Preset(): ModelPreset {
  const dims: ModelDims = { d: 768, nLayers: 12, nHeads: 12, nKvHeads: 12, dHead: 64, dFF: 3072, vocab: 50257, maxSeq: 1024 };
  return {
    id: 'gpt2',
    name: 'GPT-2 (124M, small)',
    short: 'GPT-2',
    subtitle: '12 层、d=768、12 头、GELU、LayerNorm、可学习位置嵌入、tied embedding',
    params: '124M',
    realCompute: false,
    seed: 11,
    dims,
    arch: {
      norm: 'LayerNorm pre-norm（eps 1e-5，含 γ/β）',
      attn: 'MHA 12 头 × 64 维（causal），QKV 合并投影',
      mlp: 'GELU MLP（d_ff = 4d = 3072），GELU 为 tanh 近似（gelu_new）',
      pos: '可学习绝对位置嵌入 [1024×768]',
      tieEmbed: true,
      notes: ['输出头与词表嵌入（wte）共享权重（tied）', '词表 50257（BPE）', '残差在 sub-layer 之后相加（pre-norm）'],
    },
    layerPlan: [{ kind: 'dense', label: 'GPT-2 Block', count: 12, description: 'LayerNorm → MHA → 残差 → LayerNorm → GELU FFN → 残差' }],
    sources: [
      { label: 'Radford et al., GPT-2: Language Models are Unsupervised Multitask Learners (2019)', url: 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf' },
      { label: 'HF config openai-community/gpt2（n_layer=12, n_embd=768, n_head=12, n_positions=1024, vocab_size=50257）', url: 'https://huggingface.co/openai-community/gpt2/blob/main/config.json' },
    ],
    layerKindAt: () => ({ kind: 'dense', label: 'GPT-2 Block' }),
    layerGraph: (kind, T) => buildStandardLayerGraph(dims, { norm: 'layernorm', attn: 'mha', mlp: 'gelu', rope: false }, T, 'gpt2-dense', 'GPT-2 Block'),
  };
}

export function createQwen25Preset(): ModelPreset {
  const dims: ModelDims = { d: 3584, nLayers: 28, nHeads: 28, nKvHeads: 4, dHead: 128, dFF: 18944, vocab: 152064, maxSeq: 131072 };
  return {
    id: 'qwen25',
    name: 'Qwen2.5-7B',
    short: 'Qwen2.5',
    subtitle: '28 层、d=3584、28 头、GQA（4 KV 头）、RoPE、SwiGLU、RMSNorm',
    params: '7.6B',
    realCompute: false,
    seed: 25,
    dims,
    arch: {
      norm: 'RMSNorm（eps 1e-6，pre-norm）',
      attn: 'GQA：28 个 Q 头 / 4 个 KV 头 × 128 维（每组 7 个 Q 头共享 1 组 KV）；RoPE（θ=1e6）',
      mlp: 'SwiGLU：gate/up（18944）+ SiLU 门控 + down；hidden_act=silu',
      pos: 'RoPE 旋转位置编码（最大 131072 上下文）',
      tieEmbed: false,
      notes: ['无 attention bias（Qwen2.5 系列）', '词表 152064（151643 BOS）', 'untied lm_head', '支持长上下文（YaRN 外推）'],
    },
    layerPlan: [{ kind: 'dense', label: 'Qwen2.5 Block', count: 28, description: 'RMSNorm → GQA+RoPE 注意力 → 残差 → RMSNorm → SwiGLU → 残差' }],
    sources: [
      { label: 'Qwen2.5 技术报告（Qwen Team, 2024）', url: 'https://arxiv.org/abs/2412.15115' },
      { label: 'Qwen2.5-7B config：hidden_size=3584, intermediate_size=18944, num_hidden_layers=28, num_attention_heads=28, num_key_value_heads=4, vocab_size=152064, rope_theta=1000000', url: 'https://huggingface.co/Qwen/Qwen2.5-7B/blob/main/config.json', note: '2026-12-30 核对' },
    ],
    layerKindAt: () => ({ kind: 'dense', label: 'Qwen2.5 Block' }),
    layerGraph: (kind, T) => buildStandardLayerGraph(dims, { norm: 'rmsnorm', attn: 'gqa', mlp: 'swiglu', rope: true }, T, 'qwen25-dense', 'Qwen2.5 Block（GQA + RoPE + SwiGLU）'),
  };
}

export function createDeepSeekV3Preset(): ModelPreset {
  const dims: ModelDims = {
    d: 7168, nLayers: 61, nHeads: 128, nKvHeads: 128, dHead: 192, dFF: 18432, vocab: 129280, maxSeq: 163840,
    qLoraRank: 1536, kvLoraRank: 512, qkNopeHeadDim: 128, qkRopeHeadDim: 64, vHeadDim: 128,
    nRoutedExperts: 256, nSharedExperts: 1, topKExperts: 8, moeInter: 2048, firstKDense: 3,
  };
  return {
    id: 'deepseek-v3',
    name: 'DeepSeek-V3 (671B, 37B active)',
    short: 'DeepSeek-V3',
    subtitle: '61 层、d=7168、MLA（KV 压缩 512 维）+ DeepSeekMoE（256 选 8 + 1 共享）',
    params: '671B（激活 37B）',
    realCompute: false,
    seed: 31,
    dims,
    arch: {
      norm: 'RMSNorm（pre-norm）',
      attn: 'MLA 多头潜在注意力：KV 压缩到 512 维潜变量（解压 128 nope + 64 rope/头），Q 压缩到 1536 维；128 头，v_head_dim=128',
      mlp: '前 3 层密集 FFN（d_ff=18432），其余 58 层 DeepSeekMoE：256 个路由专家（每个 d_ff=2048）+ 1 个共享专家，每 token 激活 8 个路由专家',
      pos: 'RoPE 仅作用于 MLA / indexer 的 64 维分量',
      tieEmbed: false,
      notes: ['Router 用 sigmoid 打分 + 分组路由（8 组，每组取 top-k，最多 4 组）', '训练时用 FP8 混合精度，含 MTP 多 token 预测模块', '词表 129280', '总参数 671B，每 token 激活约 37B'],
    },
    layerPlan: [
      { kind: 'dense', label: 'Dense FFN 层', count: 3, description: '前 3 层：MLA 注意力 + 密集 SwiGLU FFN' },
      { kind: 'moe', label: 'MoE 层', count: 58, description: '后 58 层：MLA 注意力 + DeepSeekMoE（256 路由专家选 8 + 1 共享）' },
    ],
    sources: [
      { label: 'DeepSeek-V3 技术报告（arXiv:2412.19437）', url: 'https://arxiv.org/abs/2412.19437' },
      { label: 'DeepSeek-V3 仓库 config_671B.json（dim=7168, n_layers=61, n_heads=128, q_lora_rank=1536, kv_lora_rank=512, n_routed_experts=256, n_activated_experts=8, n_shared_experts=1, moe_inter_dim=2048）', url: 'https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/configs/config_671B.json', note: '2026-12-30 核对' },
    ],
    layerKindAt: (i) => (i < 3 ? { kind: 'dense', label: 'Dense FFN' } : { kind: 'moe', label: 'MoE' }),
    layerGraph: (kind, T) =>
      buildDeepSeekLayerGraph(dims, { moe: kind === 'moe', dsa: false }, T, `dsv3-${kind}`, kind === 'moe' ? 'DeepSeek-V3 · MoE Layer（MLA + MoE）' : 'DeepSeek-V3 · Dense Layer（MLA + SwiGLU）'),
  };
}

export function createDeepSeekV32Preset(): ModelPreset {
  const dims: ModelDims = {
    d: 7168, nLayers: 61, nHeads: 128, nKvHeads: 128, dHead: 192, dFF: 18432, vocab: 129280, maxSeq: 163840,
    qLoraRank: 1536, kvLoraRank: 512, qkNopeHeadDim: 128, qkRopeHeadDim: 64, vHeadDim: 128,
    nRoutedExperts: 256, nSharedExperts: 1, topKExperts: 8, moeInter: 2048, firstKDense: 3,
    indexNHeads: 64, indexHeadDim: 128, indexTopK: 2048,
  };
  return {
    id: 'deepseek-v32',
    name: 'DeepSeek-V3.2-Exp（DSA 稀疏注意力，最新开源架构）',
    short: 'DeepSeek-V3.2',
    subtitle: '基于 V3.1-Terminus 引入 DeepSeek Sparse Attention：Lightning Indexer 选 top-2048 key，长上下文注意力 O(L·k)',
    params: '671B（激活 37B）',
    realCompute: false,
    seed: 32,
    dims,
    arch: {
      norm: 'RMSNorm（pre-norm）',
      attn: 'MLA + DSA：Lightning Indexer（64 头 × 128 维，FP8，ReLU 打分）为每个 query 选出 top-2048 个 key，注意力只在选中的 key 上计算；其余同 V3 MLA（KV 压缩 512 维、Q 压缩 1536 维、128 头）',
      mlp: '同 V3：前 3 层密集 FFN（18432），其余 58 层 DeepSeekMoE（256 路由专家选 8 + 1 共享，d_ff=2048）',
      pos: 'RoPE（indexer 用非交错布局、MLA 用交错布局——官方 2025.11.17 修复说明）',
      tieEmbed: false,
      notes: ['DSA 将长上下文注意力复杂度从 O(L²) 降到 O(L·k)，k=2048', '训练配置与 V3.1-Terminus 对齐（同底座）', '路由与 MLA 细节同 DeepSeek-V3'],
    },
    layerPlan: [
      { kind: 'dense_dsa', label: 'Dense FFN + DSA', count: 3, description: '前 3 层：MLA+DSA 稀疏注意力 + 密集 SwiGLU FFN' },
      { kind: 'moe_dsa', label: 'MoE + DSA', count: 58, description: '后 58 层：MLA+DSA 稀疏注意力 + DeepSeekMoE' },
    ],
    sources: [
      { label: 'DeepSeek-V3.2-Exp 官方仓库 README（2025-09-29 发布，2025-11-17 更新 RoPE 修复；介绍 DeepSeek Sparse Attention）', url: 'https://github.com/deepseek-ai/DeepSeek-V3.2-Exp', note: '2026-12-30 检索：deepseek-ai 最新开源 LLM 架构仓库' },
      { label: 'DeepSeek-V3 架构基线 config_671B.json（MLA 参数 / MoE 参数）', url: 'https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/configs/config_671B.json' },
    ],
    layerKindAt: (i) => (i < 3 ? { kind: 'dense_dsa', label: 'Dense+DSA' } : { kind: 'moe_dsa', label: 'MoE+DSA' }),
    layerGraph: (kind, T) =>
      buildDeepSeekLayerGraph(
        dims,
        { moe: kind.startsWith('moe'), dsa: true },
        T,
        `dsv32-${kind}`,
        kind.startsWith('moe') ? 'DeepSeek-V3.2 · MoE + DSA Layer' : 'DeepSeek-V3.2 · Dense + DSA Layer',
      ),
  };
}

export const PRESET_FACTORIES: Record<string, () => ModelPreset> = {
  toy: createToyPreset,
  gpt2: createGPT2Preset,
  qwen25: createQwen25Preset,
  'deepseek-v3': createDeepSeekV3Preset,
  'deepseek-v32': createDeepSeekV32Preset,
  'deepseek-v41-flash': createDeepSeekV41Preset,
};

export const PRESET_ORDER = ['toy', 'gpt2', 'qwen25', 'deepseek-v3', 'deepseek-v32', 'deepseek-v41-flash'];

export function getPreset(id: string): ModelPreset {
  const f = PRESET_FACTORIES[id] ?? PRESET_FACTORIES.toy;
  return f();
}

export function presetLayerKind(preset: ModelPreset, layerIndex: number): { kind: string; label: string } {
  const k = preset.layerKindAt(layerIndex);
  return k;
}
