// 多头注意力的权重分块：回答「为什么固定权重层每个 W_Q/W_K/W_V/W_O 只有一个矩阵？」
// W_Q / W_K / W_V 是 [d × (H·d_head)] 大矩阵 = H 个头子矩阵横向拼接（每个头用自己的列块，参数不共享、输入 X 共享）
// W_O 是 [(H·d_head) × d] 大矩阵 = H 个头子矩阵纵向堆叠（每头各自投影回 d 维再相加）
// H = n_heads 是模型配置里手动设定的超参数（d = H × d_head，需整除）。

export interface MultiHeadDims {
  nHeads: number;
  nKvHeads: number;
  dModel: number;
  dHead: number;
}

export interface HeadWeightBlock {
  index: number;
  label: string;
  shape: string;
  /** 该块服务/对应的 Q 头编号（GQA 时一个 KV 头对应多个 Q 头） */
  qHeads: number[];
}

export interface HeadWeightSplit {
  symbol: string;
  /** 整个权重矩阵的形状，如 "64 × 64" */
  matrixShape: string;
  /** 按列切（Q/K/V）还是按行切（O） */
  axis: 'columns' | 'rows';
  blocks: HeadWeightBlock[];
  note: string;
}

const SUP = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
export function supNum(n: number): string {
  return String(n)
    .split('')
    .map((d) => SUP[Number(d)] ?? d)
    .join('');
}

/** 给定权重符号与维度，返回按头切分后的子矩阵块；非标准注意力权重返回 null */
export function headBlocksForWeight(symbol: string, dims: MultiHeadDims): HeadWeightSplit | null {
  const H = dims.nHeads;
  const Hkv = dims.nKvHeads;
  const d = dims.dModel;
  const dh = dims.dHead;
  if (!H || !dh) return null;

  if (symbol === 'W_Q') {
    const blocks: HeadWeightBlock[] = Array.from({ length: H }, (_, i) => ({
      index: i,
      label: `W_Q${supNum(i)}`,
      shape: `${d} × ${dh}`,
      qHeads: [i],
    }));
    return {
      symbol,
      matrixShape: `${d} × ${H * dh}`,
      axis: 'columns',
      blocks,
      note: `W_Q 是 1 个 [${d} × ${H * dh}] 矩阵 = ${H} 个头子矩阵横向拼接 [${blocks.map((b) => b.label).join(' | ')}]，每块 [${d} × ${dh}]；第 h 个头只用第 h 列块：Q_h = X · W_Q^h（参数不共享，共享输入 X）。`,
    };
  }

  if (symbol === 'W_K' || symbol === 'W_V') {
    const group = Math.max(1, Math.floor(H / Math.max(1, Hkv)));
    const blocks: HeadWeightBlock[] = Array.from({ length: Hkv }, (_, i) => {
      const qHeads: number[] = [];
      for (let q = i * group; q < Math.min(H, (i + 1) * group); q++) qHeads.push(q);
      return { index: i, label: `${symbol}${supNum(i)}`, shape: `${d} × ${dh}`, qHeads };
    });
    const gqaNote =
      Hkv < H
        ? `GQA：${symbol} 是 1 个 [${d} × ${Hkv * dh}] 矩阵 = ${Hkv} 个 KV 头列块（每块 [${d} × ${dh}]）；每 ${group} 个 Q 头共享 1 个 KV 头：${blocks.map((b) => `Q[${b.qHeads.join(',')}]→${b.label}`).join('，')}（共享只发生在同一组内）。`
        : `${symbol} 同样是 1 个 [${d} × ${H * dh}] 矩阵横向切成 ${H} 个列块，每块 [${d} × ${dh}] = 1 个头的参数。`;
    return {
      symbol,
      matrixShape: `${d} × ${Hkv * dh}`,
      axis: 'columns',
      blocks,
      note: gqaNote,
    };
  }

  if (symbol === 'W_O') {
    const blocks: HeadWeightBlock[] = Array.from({ length: H }, (_, i) => ({
      index: i,
      label: `W_O${supNum(i)}`,
      shape: `${dh} × ${d}`,
      qHeads: [i],
    }));
    return {
      symbol,
      matrixShape: `${H * dh} × ${d}`,
      axis: 'rows',
      blocks,
      note: `W_O 是 1 个 [${H * dh} × ${d}] 矩阵 = ${H} 个头输出行块纵向堆叠 [${blocks.map((b) => b.label).join('; ')}]，每块 [${dh} × ${d}]；A_out = Σ_h O_h · W_O^h（每头各自投影回 d 维再相加，跨头混合）。`,
    };
  }

  return null;
}
