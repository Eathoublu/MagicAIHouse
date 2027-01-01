import type { GraphNodeSpec, LayerGraphSpec, ModelPreset } from './architectures';
import type { LayerTrace } from './types';
import { Rng } from './rng';

export interface NodeValues {
  rows: number;
  cols: number;
  data: Float32Array;
  maxAbs: number;
  real: boolean;
  /** 完整张量（Toy 真实计算时保留，用于「查看全部元素」弹窗；大模型预设仅保留展示采样矩阵） */
  full?: { rows: number; cols: number; data: Float32Array };
}

function hashStr(s: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

/** 把 [T, D] 行主序重采样成 [rows, cols] 的展示矩阵（横轴=token，纵轴=特征维） */
export function resampleTD(data: Float32Array, T: number, D: number, rows: number, cols: number): Float32Array {
  const out = new Float32Array(rows * cols);
  let maxAbs = 0;
  for (let r = 0; r < rows; r++) {
    const srcR = Math.min(D - 1, Math.floor((r * D) / rows));
    for (let c = 0; c < cols; c++) {
      const srcC = Math.min(T - 1, Math.floor((c * T) / cols));
      const v = data[srcC * D + srcR];
      out[r * cols + c] = v;
      const a = Math.abs(v);
      if (a > maxAbs) maxAbs = a;
    }
  }
  return out;
}

function maxAbsOf(data: Float32Array): number {
  let m = 0;
  for (let i = 0; i < data.length; i++) {
    const a = Math.abs(data[i]);
    if (a > m) m = a;
  }
  return m || 1;
}

/** 把 [T, T]（例如注意力矩阵）重采样到 [rows, cols] */
export function resampleMatrix(data: Float32Array, srcRows: number, srcCols: number, rows: number, cols: number): Float32Array {
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const sr = Math.min(srcRows - 1, Math.floor((r * srcRows) / rows));
    for (let c = 0; c < cols; c++) {
      const sc = Math.min(srcCols - 1, Math.floor((c * srcCols) / cols));
      out[r * cols + c] = data[sr * srcCols + sc];
    }
  }
  return out;
}

function transposeTD(data: Float32Array, T: number, D: number): Float32Array {
  const out = new Float32Array(D * T);
  for (let t = 0; t < T; t++) {
    for (let j = 0; j < D; j++) out[j * T + t] = data[t * D + j];
  }
  return out;
}

function resampleTT(data: Float32Array, T: number, rows: number, cols: number): Float32Array {
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const sr = Math.min(T - 1, Math.floor((r * T) / rows));
    for (let c = 0; c < cols; c++) {
      const sc = Math.min(T - 1, Math.floor((c * T) / cols));
      out[r * cols + c] = data[sr * T + sc];
    }
  }
  return out;
}

function meanAttention(weights: Float32Array, H: number, T: number): Float32Array {
  const out = new Float32Array(T * T);
  for (let h = 0; h < H; h++) {
    for (let i = 0; i < T * T; i++) out[i] += weights[h * T * T + i] / H;
  }
  return out;
}

function realNodeFull(node: GraphNodeSpec, trace: LayerTrace, T: number, d: number, dMlp: number, H: number, kvDim: number): { rows: number; cols: number; data: Float32Array } | null {
  const fullTD = (arr: Float32Array | undefined, dim: number) => (arr ? transposeTD(arr, T, dim) : null);
  const pick = (arr: Float32Array | undefined, dim: number) => {
    if (!arr) return null;
    return { rows: dim, cols: T, data: arr };
  };
  void fullTD;
  switch (node.id) {
    case 'X':
      return pick(trace.input, d);
    case 'H1':
      return pick(trace.norm1, d);
    case 'Q':
    case 'Qh':
      return pick(trace.q, d);
    case 'K':
    case 'Kh':
      return pick(trace.k, kvDim);
    case 'V':
    case 'Vh':
      return pick(trace.v, kvDim);
    case 'Oh':
      return pick(trace.attnPreOut, d);
    case 'A':
      return trace.attnWeights ? { rows: T, cols: T, data: meanAttention(trace.attnWeights, H, T) } : null;
    case 'Oin':
      return pick(trace.attnPreOut, d);
    case 'AO':
      return pick(trace.attnOut, d);
    case 'X1':
      return pick(trace.afterAttn, d);
    case 'H2':
      return pick(trace.norm2, d);
    case 'U':
      return pick(trace.mlpPre, dMlp);
    case 'Ua':
      return pick(trace.mlpHidden, dMlp);
    case 'M':
      return pick(trace.mlpOut, d);
    case 'Y':
      return pick(trace.output, d);
    default:
      return null;
  }
}

function syntheticNodeData(node: GraphNodeSpec, seed: number): Float32Array {
  const [rows, cols] = node.heat;
  const rng = new Rng(seed ^ hashStr(node.id));
  const data = new Float32Array(rows * cols);
  if (node.visual === 'attention') {
    // 因果注意力形态：下三角有值、上三角为 0，并带一点噪声
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const causal = c <= r || cols !== rows;
        if (!causal) {
          data[r * cols + c] = 0;
          continue;
        }
        const decay = 1 / (1 + Math.abs(r - c) * 0.35);
        data[r * cols + c] = decay * (0.6 + rng.uniform() * 0.4) * (r === 0 ? 1 : 0.9);
      }
    }
    return data;
  }
  if (node.visual === 'bars') {
    // Router：每个 token 仅少数专家高分（top-k 稀疏）
    const perRowKeep = Math.max(1, Math.min(8, Math.floor(cols / 6)));
    for (let r = 0; r < rows; r++) {
      const picks = new Set<number>();
      while (picks.size < perRowKeep) picks.add(rng.int(cols));
      for (let c = 0; c < cols; c++) {
        data[r * cols + c] = picks.has(c) ? 0.6 + rng.uniform() * 0.4 : rng.uniform() * 0.12;
      }
    }
    return data;
  }
  for (let i = 0; i < data.length; i++) data[i] = rng.normal() * 0.5;
  return data;
}

export function computeLayerValues(
  preset: ModelPreset,
  graph: LayerGraphSpec,
  trace: LayerTrace | null,
  T: number,
  layerIndex: number,
): Record<string, NodeValues> {
  const out: Record<string, NodeValues> = {};
  const dims = preset.dims;
  const H = dims.nHeads;
  for (const node of graph.nodes) {
    let data: Float32Array | null = null;
    let real = false;
    let full: { rows: number; cols: number; data: Float32Array } | undefined;
    if (preset.realCompute && trace) {
      const f = realNodeFull(node, trace, T, dims.d, dims.dFF, H, dims.nKvHeads * dims.dHead);
      if (f) {
        real = true;
        // f.data 为 [T × D] 行主序（或注意力 [T×T]）；转换为 [rows=特征维 × cols=T]
        let transposed: Float32Array;
        let fullRows: number;
        let fullCols: number;
        if (node.id === 'A') {
          transposed = f.data;
          fullRows = T;
          fullCols = T;
        } else {
          transposed = transposeTD(f.data, T, f.rows);
          fullRows = f.rows;
          fullCols = T;
        }
        full = { rows: fullRows, cols: fullCols, data: transposed };
        data = resampleMatrix(transposed, fullRows, fullCols, node.heat[0], node.heat[1]);
      }
    }
    if (!data) {
      const seed = (preset.seed * 2654435761) ^ (layerIndex * 40503 + 17);
      data = syntheticNodeData(node, seed);
    }
    out[node.id] = { rows: node.heat[0], cols: node.heat[1], data, maxAbs: maxAbsOf(data), real, full };
  }
  return out;
}
