// 独立「原理 / 算法」展示（不依赖 token 序列）：可单独选中渲染并解释
export interface AlgoParam {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  default: number;
}

export interface AlgoSpec {
  id: string;
  name: string;
  en: string;
  tag: string;
  formulas: string[];
  meaning: string; // 数学/信息论意义
  description: string;
  params: AlgoParam[];
  glossary: { term: string; desc: string }[];
}

export const ALGOS: AlgoSpec[] = [
  {
    id: 'rmsnorm',
    name: 'RMSNorm 归一化',
    en: 'RMSNorm',
    tag: '归一化 · 稳定数值尺度',
    formulas: ['RMSNorm(x) = x / √(mean(x²) + ε) ⊙ γ', 'L2 范数: ‖x‖₂ = √(Σ x_i²)'],
    meaning:
      'RMSNorm 只除以均方根（不减去均值），再乘可学习缩放 γ。数学上它把向量投影到固定 RMS 的球面方向上，保留方向信息、去掉整体尺度这个冗余自由度；信息论上减少通道振幅差异带来的数值熵，让后续线性层对不同输入都处在稳定的动态范围。LayerNorm 额外减去均值（零均值单位方差）。',
    description: '逐 token 对 d 维向量做归一化；γ 是训练后固定的权重，输入 x 是动态激活。',
    params: [{ key: 'seed', label: '随机向量种子', min: 1, max: 99, step: 1, default: 7 }],
    glossary: [
      { term: 'ε', desc: '数值稳定小量（1e-5 / 1e-6 / 1e-20），避免除零' },
      { term: 'γ', desc: '可学习的逐维缩放向量（预训练固定权重）' },
      { term: 'mean(x²)', desc: '每个 token 的 d 个分量平方的平均值' },
    ],
  },
  {
    id: 'softmax',
    name: 'Softmax 与温度',
    en: 'Softmax',
    tag: '把分数变成概率分布',
    formulas: ['softmax(z)_i = exp(z_i / T) / Σ_j exp(z_j / T)', 'H(p) = −Σ p_i log p_i  （信息熵，bit）'],
    meaning:
      'Softmax 是指数化后归一化：把任意实数分数变成和为 1 的概率分布。它把分数差 Δ 转化为概率比 e^Δ——是一个玻尔兹曼分布（Gibbs distribution）。温度 T 控制分布熵：T→0 分布收敛到 argmax（熵→0，完全确定）；T→∞ 趋于均匀分布（熵→log n，最大不确定性）。所以温度是在确定性与多样性之间连续调节信息熵的旋钮。',
    description: '左：logits（原始分数）；右：softmax 概率。拖动温度滑块观察分布尖锐/平坦与熵的变化。',
    params: [{ key: 'temperature', label: 'Temperature T', min: 0.2, max: 2.0, step: 0.05, default: 1.0 }],
    glossary: [
      { term: 'logits', desc: '模型输出的未归一化分数，可正可负' },
      { term: 'H(p)', desc: '香农熵：分布不确定性，单位 bit' },
    ],
  },
  {
    id: 'swiglu',
    name: 'SwiGLU 门控激活',
    en: 'SwiGLU',
    tag: 'FFN 中的乘法门控',
    formulas: ['SiLU(x) = x · σ(x) = x / (1 + e⁻ˣ)', 'SwiGLU(x) = SiLU(x·W_gate) ⊙ (x·W_up)', 'FFN(x) = SwiGLU(x) · W_down'],
    meaning:
      'SwiGLU 用两路线性投影：一路过 SiLU 作为“门”（0~1 的软开关，由输入决定放行多少信息），另一路作为“内容”，逐元素相乘后再降维。数学上它是乘性交互（bilinear gating），比逐元素 GELU 多了一个条件维度；信息论上相当于输入自适应的信息门控（information gating）。图中曲面是 z = SiLU(x) ⊙ y。',
    description: '3D 曲面展示 SiLU(x)·y 的联合非线性；参数 swiglu_limit 对大值做截断以稳定训练（图中钳制 x）。',
    params: [{ key: 'limit', label: 'swiglu_limit', min: 2, max: 12, step: 0.5, default: 10 }],
    glossary: [
      { term: 'σ', desc: 'Sigmoid 函数 σ(x)=1/(1+e⁻ˣ)' },
      { term: '⊙', desc: '逐元素相乘（Hadamard 积）' },
    ],
  },
  {
    id: 'positional',
    name: '位置编码（正弦 / RoPE）',
    en: 'Positional Encoding',
    tag: '把顺序信息注入注意力',
    formulas: ['PE(pos, 2i) = sin(pos / 10000^(2i/d))', 'PE(pos, 2i+1) = cos(pos / 10000^(2i/d))', 'RoPE: q_m = R(mθ)q , q_mᵀk_n 只依赖 m−n'],
    meaning:
      'Transformer 的注意力本身对顺序不敏感。正弦位置编码用不同频率的 sin/cos 给每个位置一个可区分的相位向量；RoPE 更进一步，把位置写成旋转矩阵作用在 Q/K 上，使内积只依赖相对距离 m−n——信息论上，它把“绝对位置”编码为相位差这种平移等变的相对信息，因此能外推到训练时未见过的长度（配合 YaRN 可到 1M 上下文）。',
    description: '热力图：位置 pos（纵轴）× 维度 dim（横轴），交替 sin/cos 的不同频率波形。',
    params: [{ key: 'theta', label: '基础频率 θ (×10³)', min: 1, max: 100, step: 1, default: 10 }],
    glossary: [
      { term: 'pos', desc: 'token 在序列中的位置（0,1,2,…）' },
      { term: 'd', desc: '每个位置编码向量的维度' },
    ],
  },
  {
    id: 'sampling',
    name: '采样算法（Temperature / Top-K / Top-P）',
    en: 'Sampling',
    tag: '从概率分布到最终 token',
    formulas: ['Top-K: 保留概率最高的 K 个候选项，其余置 0 后重新归一化', 'Top-P: 保留累计概率 ≥ p 的最小候选集', 'i* ~ p ,  p 已施加温度 T'],
    meaning:
      '给定概率分布 p，采样是按 p 抽一个 token，引入随机性让输出有多样性。Top-K 把支撑集截断到 K 个（收缩分布支撑、去掉长尾噪声）；Top-P（核采样）按累计概率动态决定截断大小，分布尖锐时保留少、平坦时保留多——用分布的“形状”自适应决定保留多少信息量（有效熵控制在 log p 附近）。温度则先改变整体熵。',
    description: '柱状图为施加温度后的概率；金色=保留候选（Top-K/Top-P 交集），灰色=被截断；上方金色球=随机采样选中的 token。',
    params: [
      { key: 'temperature', label: 'Temperature T', min: 0.2, max: 2.0, step: 0.05, default: 1.0 },
      { key: 'topk', label: 'Top-K', min: 1, max: 10, step: 1, default: 8 },
      { key: 'topp', label: 'Top-P', min: 0.1, max: 1.0, step: 0.05, default: 1.0 },
    ],
    glossary: [
      { term: 'p', desc: '候选 token 的概率分布' },
      { term: 'i*', desc: '最终采样出的 token id' },
    ],
  },
  {
    id: 'dropout',
    name: '正则化：Dropout',
    en: 'Dropout',
    tag: '防止过拟合与共适应',
    formulas: ['训练：y_i = m_i · x_i / (1 − p) ,  m_i ~ Bernoulli(1−p)', '推理：y = x （不丢弃）'],
    meaning:
      'Dropout 在训练时以概率 p 随机把激活置零，并放大保留的激活（inverted dropout 除以 1−p）以保持期望不变（E[y_i]=x_i）。信息论上它对噪声注入做模型平均（近似 bagging 多个子网络），防止神经元之间共适应（co-adaptation），是一种结构正则化。注意：推理（PreFill / 采样）时 Dropout 关闭——权重固定、激活按确定性计算。',
    description: '网格展示一次训练步的丢弃掩码：蓝色=保留（并放大 1/(1−p)），暗红色=被丢弃。',
    params: [
      { key: 'p', label: 'dropout 概率 p', min: 0.05, max: 0.8, step: 0.05, default: 0.3 },
      { key: 'seed', label: '随机种子', min: 1, max: 99, step: 1, default: 3 },
    ],
    glossary: [
      { term: 'p', desc: '每个激活被置零的概率' },
      { term: 'E[y]', desc: '期望值；inverted dropout 保持 E[y]=x' },
    ],
  },
];

export function getAlgo(id: string): AlgoSpec {
  return ALGOS.find((a) => a.id === id) ?? ALGOS[0];
}
