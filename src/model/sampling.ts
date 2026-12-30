// 采样阶段（层之后的 7 个步骤）：Final Norm → Logits → Temperature → Top-K → Softmax → Sample → Vocab Lookup
import type { FormulaPart } from './architectures';

export interface SamplingStepSpec {
  id: string;
  title: string;
  subtitle: string;
  formula: FormulaPart[][];
  meaning: string;
  description: string;
}

const S = (sym: string, text: string): FormulaPart => ({ sym, text });

export const SAMPLING_STEPS: SamplingStepSpec[] = [
  {
    id: 'final',
    title: 'Final RMSNorm',
    subtitle: '最终归一化',
    formula: [[S('__grammar', 'x_final'), ' = RMSNorm(', S('__grammar', 'x_L'), ')']],
    meaning:
      '把最后一层输出的残差流做最后一次归一化：消除整体尺度差异，使词表投影（lm_head）的点积在不同输入长度/幅度下都落在稳定区间。信息上这是一种白化操作，避免“数值大”主导 logits。',
    description: '对每个 token 的 d 维隐状态做 RMSNorm，输出形状 [T × d]。',
  },
  {
    id: 'logits',
    title: 'Logits = x · lm_headᵀ',
    subtitle: '词表投影',
    formula: [[S('__grammar', 'z'), ' = ', S('__grammar', 'x_final'), ' · ', { sym: 'weight:lm_head', text: 'W_lm_head', weight: true }, 'ᵀ']],
    meaning:
      '用词表投影矩阵把最后一个位置的 d 维隐状态映射成词表大小 V 的分数向量（logits）。这相当于用每个候选词向量和上下文向量做内积：分数越高表示两者方向越一致。权重 W_lm_head 是预训练固定的参数。',
    description: '只取最后一个位置（第 T 个 token）的隐状态，乘以 lm_head [d × V]，得到 [V] 的 logits（所有可选下一个词的原始分数）。',
  },
  {
    id: 'temperature',
    title: 'Temperature 缩放',
    subtitle: 'z / T',
    formula: [[S('__grammar', 'z′'), ' = ', S('__grammar', 'z'), ' / Temperature']],
    meaning:
      '除以温度 T 会改变分布的“尖锐程度”：T<1 放大差异（分布更尖、更确定），T>1 缩小差异（分布更平、更随机）。在信息论上，温度是控制输出熵 H(p) 的旋钮：T→0 熵→0（argmax），T→∞ 熵→log V（均匀）。',
    description: '对 logits 逐元素除以温度。默认 Temperature=1（不改变分布）。',
  },
  {
    id: 'topk',
    title: 'Top-K 截断',
    subtitle: '只保留前 K 个候选',
    formula: [[S('__grammar', 'z″'), '_i = ', S('__grammar', 'z′'), '_i  if i ∈ argtopk(', S('__grammar', 'z′'), ', K)  else −∞']],
    meaning:
      '把排在 Top-K 之外的候选分数设为 −∞（概率为 0）。作用：直接切掉长尾中的低概率噪声 token，避免偶尔“抽风”生成离谱内容；这是对采样分布做截断（支撑集收缩），可看作在质量和多样性之间的硬约束。',
    description: '对缩放后的 logits 排序，仅保留概率最高的 K 个候选，其余置为 −∞。',
  },
  {
    id: 'softmax',
    title: 'Softmax 得到概率分布',
    subtitle: 'p = softmax(z″)',
    formula: [[S('__grammar', 'p'), '_i = exp(', S('__grammar', 'z″'), '_i) / Σ_j exp(', S('__grammar', 'z″'), '_j)']],
    meaning:
      '指数化后归一化得到合法概率分布（非负且和为 1）。它把“分数差”映射为概率比：差 Δ 对应概率比 e^Δ，是一个平滑的玻尔兹曼分布（Gibbs distribution）。截断后只在 Top-K 支持集上归一化。',
    description: '对 Top-K 截断后的 logits 做 Softmax，得到 [V] 概率向量（仅 Top-K 个非零）。',
  },
  {
    id: 'sample',
    title: '按概率采样下一个 Token',
    subtitle: 'i* ~ p',
    formula: [[S('__grammar', 'i*'), ' ~ Multinomial(', S('__grammar', 'p'), ')  （用确定性伪随机数 r）']],
    meaning:
      '按概率分布 p 抽取一个 token id。采样引入了随机性：即使概率略低的候选也有机会被选中，使生成有多样性；用固定随机种子可复现实验。若取 argmax 则是贪心解码（熵为 0）。',
    description: '用随机数落在累积概率区间的位置决定最终选中的 token id。',
  },
  {
    id: 'lookup',
    title: '词表查表：id → Token',
    subtitle: '下一次生成的结果',
    formula: [[S('__grammar', 'token = vocab['), S('__grammar', 'i*'), ']']],
    meaning:
      '最后一步：用采样得到的整数 id 回到词表查出对应的 Token 文本，它会被接到输入序列末尾，进入下一次自回归前向传播。这就是“一个词一个词往外蹦”的闭环。',
    description: '把选中的 token id 映射回词表里的 Token 文本，作为本轮前向传播的输出与下一轮输入。',
  },
];

export const SAMPLING_STEP_COUNT = SAMPLING_STEPS.length;
