// 教学用小型子词分词器（Byte-level + 常用片段表）。
// 设计目标：让「文字 → Token → ID → 字节」的过程在页面上完全可见且确定性可复现。

import type { EncodedToken } from './types';

export const VOCAB_SIZE = 640;
const BYTE_TOKENS = 256; // id 0..255 表示单个原始字节（UTF-8 byte-level fallback）

// 常用英文片段 / 常用中文词与字 / 标点。会按 UTF-8 字节长度降序做最长匹配。
const CURATED_PIECES: string[] = [
  // 英文常见词与词片段
  'transformer', 'attention', 'embedding', 'prefill', 'sampling', 'softmax', 'logits', 'tokenizer',
  'language', 'language model', 'neural', 'network', 'matrix', 'vector', 'weight', 'layer', 'model',
  'token', 'tokens', 'layer', 'layers', 'input', 'output', 'next', 'word', 'words', 'learn',
  'the', 'and', 'of', 'to', 'in', 'is', 'a', 'for', 'with', 'that', 'this', 'it', 'on', 'as', 'be',
  'are', 'from', 'at', 'by', 'or', 'an', 'not', 'can', 'will', 'how', 'what', 'why', 'use', 'AI', 'LLM',
  'GPT', 'MLP', 'QKV', 'KV', 'RAG', 'GPU', 'HTML', 'CSS', 'JS', 'TS', '3D', '2D',
  'ing', 'tion', 'ed', 'er', 'ly', 're', 'un', 'pre', 'pro', 'con', 'tion', 'ment', 'ness',
  // 中文常见词（长词优先匹配）
  '大模型', '人工智能', '机器学习', '深度学习', '神经网络', '注意力', '分词', '词元', '向量', '矩阵',
  '模型', '原理', '推理', '训练', '采样', '概率', '分布', '权重', '参数', '输入', '输出', '输入法',
  '每一层', '层', '注意力机制', '残差', '归一化', '激活函数', '前向传播', '生成', '下一个词',
  '我们', '的', '了', '是', '在', '和', '与', '它', '这', '那', '一个', '可以', '用', '看', '到',
  '让', '理解', '人类', '学习', '使用', '世界', '文字', '信息', '过程', '结果', '内部', '结构',
  '把', '被', '从', '向', '为', '而', '就', '都', '也', '很', '更', '最', '不', '有', '没有',
  // 标点与符号
  '，', '。', '：', '；', '！', '？', '、', '（', '）', '「', '」', '《', '》', '…', '—',
  '.', ',', ':', ';', '!', '?', '(', ')', '[', ']', '{', '}', '"', "'", '-', '_', '/', '\\',
  '+', '=', '*', '&', '%', '$', '#', '@', '<', '>', '|', '~', '`', '^',
  '每个', '人', '能', '词', '懂', '等', '于', '加', '减', '乘', '除', '数', '字', '符', '号', '空', '间', '时', '间', '速', '度', '次', '深', '度', '高', '低', '大', '小', '长', '短', '多', '少', '好', '坏', '新', '旧', '开', '关', '上', '下', '前', '后', '左', '右', '里', '外', '内', '中', '心', '点', '线', '面', '体', '网', '络', '脑', '记忆', '思', '考', '问', '题', '答', '案', '方', '法', '步', '骤', '结', '构', '模', '块', '组', '合', '连', '接', '变', '换', '映', '射', '投', '影', '查', '询', '键', '值', '输', '出', '归', '一', '化', '残', '差', '前', '馈', '采', '样', '概', '率', '分', '布', '温', '度', '阈', '值', '权', '重', '矩', '阵', '量', '张', '量', '维', '度', '参', '数', '随', '机', '种', '子', '演', '示', '实', '验', '交', '互', '可', '视', '化', '图', '表', '色', '块', '蓝', '橙', '红', '深', '浅', '正', '负', '零', '平', '均', '高', '低', '概', '率', '预', '测', '下', '一', '个', '生', '成', '自', '回', '归', '上', '下', '文', '窗', '口', '长', '度', '限', '制', '截', '断', '补', '齐', '标', '记', '开', '始', '结', '束', '符',
  '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
  ' ', '\n', '\t',
];

export interface Tokenizer {
  vocabSize: number;
  /** 每个 id 对应的可显示文本（byte token 显示为字节；curated token 显示为原字符串） */
  piece(id: number): string;
  encode(text: string): EncodedToken[];
}

interface CuratedEntry {
  id: number;
  text: string;
  bytes: Uint8Array;
}

function toBytes(s: string): Uint8Array {
  return new TextEncoder().encode(s);
}

export function createTokenizer(): Tokenizer {
  // 去重，按 id 256 起分配
  const seen = new Set<string>();
  const entries: CuratedEntry[] = [];
  let nextId = BYTE_TOKENS;
  for (const text of CURATED_PIECES) {
    if (seen.has(text)) continue;
    if (nextId >= VOCAB_SIZE) break;
    seen.add(text);
    entries.push({ id: nextId, text, bytes: toBytes(text) });
    nextId++;
  }
  // 用单字符（A-Z, a-z, 常用符号）把词表填满到 VOCAB_SIZE
  const pad = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz~!@#$%^&*()_+-=[]{}|;:,.<>?';
  for (const ch of pad) {
    if (nextId >= VOCAB_SIZE) break;
    if (seen.has(ch)) continue;
    seen.add(ch);
    entries.push({ id: nextId, text: ch, bytes: toBytes(ch) });
    nextId++;
  }
  // 最长匹配：按字节长度降序
  const byLength = [...entries].sort((a, b) => b.bytes.length - a.bytes.length || a.text.localeCompare(b.text));

  const pieceCache: string[] = [];
  for (let b = 0; b < 256; b++) {
    const ch = b >= 32 && b < 127 ? String.fromCharCode(b) : '';
    pieceCache[b] = ch ? (b === 32 ? '␣' : b === 10 ? '↵' : ch) : `<0x${b.toString(16).padStart(2, '0')}>`;
  }
  for (const e of entries) pieceCache[e.id] = e.text;

  function encode(text: string): EncodedToken[] {
    const bytes = toBytes(text);
    const out: EncodedToken[] = [];
    let i = 0;
    while (i < bytes.length) {
      let matched: CuratedEntry | null = null;
      for (const e of byLength) {
        const len = e.bytes.length;
        if (len === 0 || i + len > bytes.length) continue;
        let ok = true;
        for (let k = 0; k < len; k++) {
          if (bytes[i + k] !== e.bytes[k]) {
            ok = false;
            break;
          }
        }
        if (ok) {
          matched = e;
          break;
        }
      }
      if (matched) {
        out.push({
          id: matched.id,
          piece: matched.text,
          text: matched.text,
          bytes: Array.from(matched.bytes),
          kind: 'subword',
        });
        i += matched.bytes.length;
      } else {
        const b = bytes[i];
        out.push({
          id: b,
          piece: pieceCache[b] ?? `<0x${b.toString(16)}>`,
          text: pieceCache[b] ?? `<0x${b.toString(16)}>`,
          bytes: [b],
          kind: 'byte',
        });
        i += 1;
      }
    }
    return out;
  }

  return {
    vocabSize: VOCAB_SIZE,
    piece: (id: number) => pieceCache[id] ?? `<id ${id}>`,
    encode,
  };
}
