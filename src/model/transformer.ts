import { Rng, gaussianMatrix } from './rng';
import { createTokenizer, type Tokenizer } from './tokenizer';
import type { LayerTrace, ModelSpec, RunResult, TokenLogit } from './types';

interface LayerWeights {
  n1: Float32Array;
  wq: Float32Array;
  wk: Float32Array;
  wv: Float32Array;
  wo: Float32Array;
  n2: Float32Array;
  w1: Float32Array;
  w2: Float32Array;
}

export interface ModelWeights {
  embed: Float32Array; // [V, d]
  pos: Float32Array; // [maxSeq, d]
  layers: LayerWeights[];
  finalNorm: Float32Array; // [d]
  lmHead: Float32Array; // [V, d]
}

export class ToyTransformer {
  spec: ModelSpec;
  weights: ModelWeights;
  tokenizer: Tokenizer;

  constructor(spec: ModelSpec) {
    this.spec = spec;
    this.tokenizer = createTokenizer();
    this.weights = buildWeights(spec);
  }

  /** 用新种子重新随机生成全部参数 */
  reseed(seed: number): void {
    this.spec.seed = seed;
    this.weights = buildWeights(this.spec);
  }

  forwardWithIds(ids: number[]): RunResult {
    const t0 = performance.now();
    const { spec, weights } = this;
    const d = spec.dModel;
    const H = spec.nHeads;
    const dHead = d / H;
    const dMlp = spec.dMlp;
    const V = spec.vocabSize;
    const T = Math.min(ids.length, spec.maxSeq);

    const tokens = ids.slice(0, T).map((id) => ({
      id,
      piece: this.tokenizer.piece(id),
      text: this.tokenizer.piece(id),
      bytes: [],
      kind: 'subword' as const,
    }));

    // embedding + position
    const embedding = new Float32Array(T * d);
    const posEmbedding = new Float32Array(T * d);
    const x0 = new Float32Array(T * d);
    for (let t = 0; t < T; t++) {
      const id = ids[t];
      for (let j = 0; j < d; j++) {
        const e = weights.embed[id * d + j];
        const p = weights.pos[t * d + j];
        embedding[t * d + j] = e;
        posEmbedding[t * d + j] = p;
        x0[t * d + j] = e + p;
      }
    }

    let x = x0;
    const layers: LayerTrace[] = [];

    for (let li = 0; li < spec.blocks.length; li++) {
      const block = spec.blocks[li];
      const lw = weights.layers[li];
      const trace: LayerTrace = {
        index: li,
        input: copy(x),
        output: x,
      };

      // 按 spec 的 ops 顺序执行（当前只实现 norm/attention/residual/mlp 四类）
      let norm1Done = false;
      let attnDone = false;
      let afterAttnSet = false;
      let norm2Done = false;
      let mlpDone = false;

      for (const op of block.ops) {
        if (op.kind === 'norm') {
          if (!norm1Done) {
            const n = rmsNorm(x, T, d, lw.n1);
            trace.norm1 = n;
            x = n;
            norm1Done = true;
          } else if (!norm2Done) {
            const n = rmsNorm(x, T, d, lw.n2);
            trace.norm2 = n;
            x = n;
            norm2Done = true;
          }
        } else if (op.kind === 'attention') {
          const { q, k, v, weights: attn, out, preOut } = causalAttention(x, T, d, H, dHead, lw.wq, lw.wk, lw.wv, lw.wo);
          trace.q = q;
          trace.k = k;
          trace.v = v;
          trace.attnWeights = attn;
          trace.attnPreOut = preOut;
          trace.attnOut = out;
          x = out;
          attnDone = true;
        } else if (op.kind === 'residual') {
          if (attnDone && !afterAttnSet) {
            x = addMatrices(trace.input, x);
            trace.afterAttn = x;
            afterAttnSet = true;
          } else if (mlpDone) {
            x = addMatrices(trace.afterAttn ?? trace.input, x);
          }
        } else if (op.kind === 'mlp') {
          const { pre, hidden, out } = mlp(x, T, d, dMlp, lw.w1, lw.w2);
          trace.mlpPre = pre;
          trace.mlpHidden = hidden;
          trace.mlpOut = out;
          x = out;
          mlpDone = true;
        }
      }
      trace.output = x;
      layers.push(trace);
    }

    const finalNorm = rmsNorm(x, T, d, weights.finalNorm);
    const logits = new Float32Array(T * V);
    for (let t = 0; t < T; t++) {
      const xt = finalNorm.subarray(t * d, t * d + d);
      for (let v = 0; v < V; v++) {
        let s = 0;
        const off = v * d;
        for (let j = 0; j < d; j++) s += xt[j] * weights.lmHead[off + j];
        logits[t * V + v] = s;
      }
    }

    const lastLogits = logits.subarray((T - 1) * V, T * V);
    const probs = softmax(lastLogits, 1);

    // 每个位置的 top-? 由调用方按需取；这里返回最后一位置的 top-K（K=12）
    const topK = topLogits(probs, this.tokenizer.piece, lastLogits, 12);

    return {
      spec,
      tokens,
      T,
      embedding,
      posEmbedding,
      x0,
      layers,
      finalNorm,
      logits,
      probs,
      topK,
      sampledTokenId: null,
      sampledPiece: null,
      elapsedMs: performance.now() - t0,
    };
  }

  run(text: string): RunResult {
    const tokens = this.tokenizer.encode(text);
    const ids = tokens.map((t) => t.id);
    if (ids.length === 0) ids.push(0);
    const result = this.forwardWithIds(ids);
    result.tokens = tokens.slice(0, result.T);
    // 采样下一个词（默认 temperature=1, topK=8）
    const pick = sampleNext(this.logitsOfLast(result), 1.0, 8, new Rng(this.spec.seed + result.T * 131 + 7));
    result.sampledTokenId = pick.id;
    result.sampledPiece = this.tokenizer.piece(pick.id);
    return result;
  }

  logitsOfLast(result: RunResult): Float32Array {
    const V = this.spec.vocabSize;
    return result.logits.subarray((result.T - 1) * V, result.T * V);
  }
}

function copy(a: Float32Array): Float32Array {
  return new Float32Array(a);
}

function addMatrices(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
  return out;
}

export function buildWeights(spec: ModelSpec): ModelWeights {
  const rng = new Rng(spec.seed);
  const { dModel: d, dMlp, vocabSize: V, nLayers: L, maxSeq } = spec;
  const matStd = 0.5 / Math.sqrt(d);
  const embed = gaussianMatrix(rng, V * d, 0.4);
  const pos = gaussianMatrix(rng, maxSeq * d, 0.12);
  const layers: LayerWeights[] = [];
  for (let i = 0; i < L; i++) {
    const n1 = new Float32Array(d).fill(1);
    const n2 = new Float32Array(d).fill(1);
    layers.push({
      n1,
      n2,
      wq: gaussianMatrix(rng, d * d, matStd),
      wk: gaussianMatrix(rng, d * d, matStd),
      wv: gaussianMatrix(rng, d * d, matStd),
      wo: gaussianMatrix(rng, d * d, matStd),
      w1: gaussianMatrix(rng, d * dMlp, matStd),
      w2: gaussianMatrix(rng, dMlp * d, matStd),
    });
  }
  const finalNorm = new Float32Array(d).fill(1);
  const lmHead = gaussianMatrix(rng, V * d, 0.25);
  return { embed, pos, layers, finalNorm, lmHead };
}

export function rmsNorm(x: Float32Array, T: number, d: number, gamma: Float32Array): Float32Array {
  const out = new Float32Array(T * d);
  const eps = 1e-5;
  for (let t = 0; t < T; t++) {
    let sum = 0;
    for (let j = 0; j < d; j++) {
      const v = x[t * d + j];
      sum += v * v;
    }
    const inv = 1 / Math.sqrt(sum / d + eps);
    for (let j = 0; j < d; j++) out[t * d + j] = x[t * d + j] * inv * gamma[j];
  }
  return out;
}

function causalAttention(
  x: Float32Array,
  T: number,
  d: number,
  H: number,
  dHead: number,
  wq: Float32Array,
  wk: Float32Array,
  wv: Float32Array,
  wo: Float32Array,
): { q: Float32Array; k: Float32Array; v: Float32Array; weights: Float32Array; out: Float32Array; preOut: Float32Array } {
  const q = linear(x, T, d, wq, d);
  const k = linear(x, T, d, wk, d);
  const v = linear(x, T, d, wv, d);
  const attn = new Float32Array(H * T * T);
  const headOut = new Float32Array(T * d);
  const scale = 1 / Math.sqrt(dHead);

  for (let h = 0; h < H; h++) {
    const hoff = h * dHead;
    for (let t = 0; t < T; t++) {
      // scores for s <= t (causal)
      let maxScore = -Infinity;
      const scores = new Float32Array(t + 1);
      for (let s = 0; s <= t; s++) {
        let dot = 0;
        for (let j = 0; j < dHead; j++) {
          dot += q[t * d + hoff + j] * k[s * d + hoff + j];
        }
        const sc = dot * scale;
        scores[s] = sc;
        if (sc > maxScore) maxScore = sc;
      }
      let sumExp = 0;
      for (let s = 0; s <= t; s++) {
        scores[s] = Math.exp(scores[s] - maxScore);
        sumExp += scores[s];
      }
      for (let s = 0; s <= t; s++) {
        attn[h * T * T + t * T + s] = scores[s] / sumExp;
      }
      // weighted sum of v
      for (let j = 0; j < dHead; j++) {
        let acc = 0;
        for (let s = 0; s <= t; s++) acc += attn[h * T * T + t * T + s] * v[s * d + hoff + j];
        headOut[t * d + hoff + j] = acc;
      }
    }
  }
  const out = linear(headOut, T, d, wo, d);
  return { q, k, v, weights: attn, out, preOut: headOut };
}

function linear(x: Float32Array, T: number, din: number, W: Float32Array, dout: number): Float32Array {
  const out = new Float32Array(T * dout);
  for (let t = 0; t < T; t++) {
    for (let j = 0; j < dout; j++) {
      let acc = 0;
      for (let i = 0; i < din; i++) acc += x[t * din + i] * W[i * dout + j];
      out[t * dout + j] = acc;
    }
  }
  return out;
}

function gelu(v: number): number {
  const c = 0.7978845608028654; // sqrt(2/pi)
  return 0.5 * v * (1 + Math.tanh(c * (v + 0.044715 * v * v * v)));
}

function mlp(x: Float32Array, T: number, d: number, dMlp: number, w1: Float32Array, w2: Float32Array): { pre: Float32Array; hidden: Float32Array; out: Float32Array } {
  const pre = linear(x, T, d, w1, dMlp);
  const hidden = new Float32Array(T * dMlp);
  for (let i = 0; i < pre.length; i++) hidden[i] = gelu(pre[i]);
  const out = linear(hidden, T, dMlp, w2, d);
  return { pre, hidden, out };
}

export function softmax(logits: Float32Array, temperature: number): Float32Array {
  const out = new Float32Array(logits.length);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i] / temperature;
    if (v > max) max = v;
  }
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] / temperature - max);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) out[i] /= sum;
  return out;
}

function topLogits(probs: Float32Array, piece: (id: number) => string, logits: Float32Array, k: number): TokenLogit[] {
  const idx = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]).slice(0, k);
  return idx.map((id) => ({ id, piece: piece(id), logit: logits[id], prob: probs[id] }));
}

export function sampleNext(
  logits: Float32Array,
  temperature: number,
  topK: number,
  rng: Rng,
): { id: number; probs: Float32Array } {
  const scaled = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) scaled[i] = logits[i] / Math.max(0.05, temperature);
  const order = Array.from(logits.keys()).sort((a, b) => scaled[b] - scaled[a]);
  const keep = new Set(order.slice(0, Math.max(1, Math.min(topK, logits.length))));
  let max = -Infinity;
  for (const i of keep) if (scaled[i] > max) max = scaled[i];
  const probs = new Float32Array(logits.length);
  let sum = 0;
  for (const i of keep) {
    const e = Math.exp(scaled[i] - max);
    probs[i] = e;
    sum += e;
  }
  for (const i of keep) probs[i] /= sum;
  let r = rng.uniform();
  let picked = order[0];
  for (const i of order) {
    if (!keep.has(i)) continue;
    picked = i;
    r -= probs[i];
    if (r <= 0) break;
  }
  return { id: picked, probs };
}

export function topKFromProbs(probs: Float32Array, piece: (id: number) => string, k: number): TokenLogit[] {
  const idx = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]).slice(0, k);
  return idx.map((id) => ({ id, piece: piece(id), logit: 0, prob: probs[id] }));
}
