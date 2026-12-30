export interface EncodedToken {
  id: number;
  piece: string;
  text: string;
  bytes: number[];
  kind: 'subword' | 'byte';
}

export type OpKind = 'norm' | 'attention' | 'mlp' | 'residual' | (string & {});

export interface OpSpec {
  kind: OpKind;
  label: string;
  params?: Record<string, number | string | boolean>;
}

export interface BlockSpec {
  index: number;
  label: string;
  ops: OpSpec[];
}

export interface ModelSpec {
  name: string;
  architecture: string;
  seed: number;
  vocabSize: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  dMlp: number;
  maxSeq: number;
  blocks: BlockSpec[];
}

export interface TokenLogit {
  id: number;
  piece: string;
  logit: number;
  prob: number;
}

export interface LayerTrace {
  index: number;
  input: Float32Array; // [T, d]
  norm1?: Float32Array; // [T, d]
  q?: Float32Array; // [T, d]
  k?: Float32Array; // [T, d]
  v?: Float32Array; // [T, d]
  attnWeights?: Float32Array; // [H, T, T]
  attnPreOut?: Float32Array; // [T, H*dHead] 各头加权 V 拼接（O 投影之前）
  attnOut?: Float32Array; // [T, d]
  afterAttn?: Float32Array; // [T, d]
  norm2?: Float32Array; // [T, d]
  mlpPre?: Float32Array; // [T, dMlp] 激活前
  mlpHidden?: Float32Array; // [T, dMlp] 激活后
  mlpOut?: Float32Array; // [T, d]
  output: Float32Array; // [T, d]
}

export interface RunResult {
  spec: ModelSpec;
  tokens: EncodedToken[];
  T: number;
  embedding: Float32Array; // [T, d]
  posEmbedding: Float32Array; // [T, d]
  x0: Float32Array; // [T, d]
  layers: LayerTrace[];
  finalNorm: Float32Array; // [T, d]
  logits: Float32Array; // [T, V]
  probs: Float32Array; // [V] 最后一个位置
  topK: TokenLogit[];
  sampledTokenId: number | null;
  sampledPiece: string | null;
  elapsedMs: number;
}
