import type { BlockSpec, ModelSpec, OpSpec } from './types';

// 架构规格（数据驱动）：
// 整个前向计算与 3D 渲染都由 spec 驱动。要支持新架构/新算子，只需：
//   1) 在 transformer.ts 中实现新 op 的计算；
//   2) 在 viz 中注册该 op 的渲染方式；
//   3) 在这里修改 blocks 的定义即可，无需改动整体流程。
export function defaultOpTemplates(): OpSpec[] {
  return [
    { kind: 'norm', label: 'RMSNorm', params: { eps: 1e-5 } },
    { kind: 'attention', label: 'Causal Self-Attention', params: { causal: true } },
    { kind: 'residual', label: 'Residual Add' },
    { kind: 'norm', label: 'RMSNorm', params: { eps: 1e-5 } },
    { kind: 'mlp', label: 'MLP (GELU)', params: { activation: 'gelu' } },
    { kind: 'residual', label: 'Residual Add' },
  ];
}

export interface DemoSpecOverrides {
  seed?: number;
  dModel?: number;
  nLayers?: number;
  nHeads?: number;
  dMlp?: number;
  maxSeq?: number;
  vocabSize?: number;
}

export function createDemoSpec(overrides: DemoSpecOverrides = {}): ModelSpec {
  const dModel = overrides.dModel ?? 64;
  const nLayers = overrides.nLayers ?? 4;
  const nHeads = overrides.nHeads ?? 4;
  const dMlp = overrides.dMlp ?? 128;
  const maxSeq = overrides.maxSeq ?? 48;
  const vocabSize = overrides.vocabSize ?? 768;

  const blocks: BlockSpec[] = [];
  for (let i = 0; i < nLayers; i++) {
    blocks.push({
      index: i,
      label: `Block ${i + 1}`,
      ops: defaultOpTemplates().map((op) => ({ ...op, params: { ...(op.params ?? {}) } })),
    });
  }

  return {
    name: 'MagicAIHouse Toy-64',
    architecture: 'decoder-only transformer (pre-norm, RMSNorm, causal MHA, GELU MLP)',
    seed: overrides.seed ?? 20261230,
    vocabSize,
    dModel,
    nLayers,
    nHeads,
    dMlp,
    maxSeq,
    blocks,
  };
}

export const OP_COLORS: Record<string, string> = {
  norm: '#22d3ee',
  attention: '#a78bfa',
  mlp: '#fb7185',
  residual: '#fbbf24',
  embedding: '#34d399',
  logits: '#60a5fa',
  sample: '#f472b6',
  tokenize: '#e2e8f0',
};

export function describeStage(stage: string): string {
  switch (stage) {
    case 'tokenize':
      return '把输入文本切成 Token（子词/字节），每个 Token 映射为词表中的一个整数 ID。';
    case 'embed':
      return 'Embedding 查表：每个 Token ID 变成一个 d_model 维向量，并与位置编码相加。';
    default:
      if (stage.startsWith('block:')) {
        return '一个 Transformer Block：RMSNorm → 因果自注意力（Q/K/V、注意力权重、输出投影）→ 残差加 → RMSNorm → MLP → 残差加。';
      }
      if (stage === 'final') {
        return '最终 RMSNorm：把残差流归一化，准备计算词表上的 logits。';
      }
      if (stage === 'logits') {
        return 'Logits：最后一个位置的隐状态与词表投影矩阵相乘，得到每个候选 Token 的分数，再经 Softmax 得到概率。';
      }
      if (stage === 'sample') {
        return '采样：按温度 / top-k 从概率分布中采样下一个 Token，然后把它接到输入后面继续生成（自回归）。';
      }
      return '';
  }
}
