import { describe, it, expect } from 'vitest';
import { createTokenizer, VOCAB_SIZE } from '../src/model/tokenizer';
import { createDemoSpec } from '../src/model/spec';
import { ToyTransformer, sampleNext, softmax, topKFromProbs } from '../src/model/transformer';
import { Rng } from '../src/model/rng';
import { PRESET_ORDER, getPreset } from '../src/model/architectures';
import { computeLayerValues, resampleTD } from '../src/model/values';
import { buildGlossary } from '../src/model/enrich';
import { SAMPLING_STEPS } from '../src/model/sampling';
import { ALGOS, getAlgo } from '../src/model/algos';
import { headBlocksForWeight, supNum } from '../src/model/multihead';

describe('tokenizer', () => {
  const tk = createTokenizer();
  it('encodes Chinese + English + punctuation deterministically', () => {
    const a = tk.encode('AI 让 每个人 理解 大模型 的原理！');
    const b = tk.encode('AI 让 每个人 理解 大模型 的原理！');
    expect(a.map((t) => t.id)).toEqual(b.map((t) => t.id));
    expect(a.length).toBeGreaterThan(4);
    for (const t of a) {
      expect(t.id).toBeGreaterThanOrEqual(0);
      expect(t.id).toBeLessThan(VOCAB_SIZE);
      expect(t.piece.length).toBeGreaterThan(0);
    }
  });
  it('handles empty string and emoji (byte fallback)', () => {
    expect(tk.encode('')).toEqual([]);
    const emoji = tk.encode('🦄');
    expect(emoji.length).toBeGreaterThan(0);
    for (const t of emoji) expect(t.id).toBeLessThan(256);
  });
  it('every vocab id has a displayable piece', () => {
    for (let i = 0; i < VOCAB_SIZE; i++) {
      const p = tk.piece(i);
      expect(typeof p).toBe('string');
      expect(p.length).toBeGreaterThan(0);
      expect(p.startsWith('<id')).toBe(false);
    }
  });
});

describe('toy transformer forward pass', () => {
  const spec = createDemoSpec();
  const model = new ToyTransformer(spec);
  const res = model.run('AI 大模型 原理');

  it('produces finite activations and shapes', () => {
    const T = res.T;
    expect(T).toBeGreaterThan(0);
    expect(res.embedding.length).toBe(T * spec.dModel);
    expect(res.layers.length).toBe(spec.nLayers);
    for (const layer of res.layers) {
      expect(layer.output.length).toBe(T * spec.dModel);
      expect(layer.q?.length).toBe(T * spec.dModel);
      expect(layer.attnWeights?.length).toBe(spec.nHeads * T * T);
      expect(layer.attnPreOut?.length).toBe(T * spec.dModel);
      expect(layer.mlpPre?.length).toBe(T * spec.dMlp);
      expect(layer.mlpHidden?.length).toBe(T * spec.dMlp);
    }
    for (const v of res.probs) {
      expect(Number.isFinite(v)).toBe(true);
      expect(v).toBeGreaterThanOrEqual(0);
    }
  });

  it('attention weights are causal and normalized per row', () => {
    const T = res.T;
    const H = spec.nHeads;
    const w = res.layers[0].attnWeights!;
    for (let h = 0; h < H; h++) {
      for (let t = 0; t < T; t++) {
        let sum = 0;
        for (let s = 0; s < T; s++) {
          const val = w[h * T * T + t * T + s];
          sum += val;
          if (s > t) expect(val).toBe(0);
        }
        expect(sum).toBeCloseTo(1, 4);
      }
    }
  });

  it('probabilities sum to 1 and topK is sorted', () => {
    const sum = res.probs.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 4);
    for (let i = 1; i < res.topK.length; i++) {
      expect(res.topK[i - 1].prob).toBeGreaterThanOrEqual(res.topK[i].prob);
    }
  });

  it('deterministic for same seed, different for different seed', () => {
    const other = new ToyTransformer(createDemoSpec({ seed: 12345 }));
    const a = new ToyTransformer(createDemoSpec({ seed: 42 })).run('hello 大模型');
    const b = new ToyTransformer(createDemoSpec({ seed: 42 })).run('hello 大模型');
    const c = other.run('hello 大模型');
    expect(Array.from(a.probs.slice(0, 20))).toEqual(Array.from(b.probs.slice(0, 20)));
    expect(Array.from(a.probs.slice(0, 20))).not.toEqual(Array.from(c.probs.slice(0, 20)));
  });

  it('sampling is deterministic with seeded Rng and respects topK', () => {
    const logits = model.logitsOfLast(res);
    const s1 = sampleNext(logits, 1.0, 5, new Rng(7));
    const s2 = sampleNext(logits, 1.0, 5, new Rng(7));
    expect(s1.id).toBe(s2.id);
    const order = Array.from(logits.keys()).sort((x, y) => logits[y] - logits[x]).slice(0, 5);
    expect(order).toContain(s1.id);
    const sm = softmax(new Float32Array([1, 2, 3]), 1);
    expect(sm.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 5);
    const tk = topKFromProbs(sm, (id) => String(id), 2);
    expect(tk.length).toBe(2);
    expect(tk[0].id).toBe(2);
  });

  it('next-token continuation keeps sequence growing', () => {
    const t1 = model.run('AI');
    const ids = t1.tokens.map((t) => t.id);
    ids.push(t1.sampledTokenId!);
    const t2 = model.forwardWithIds(ids);
    expect(t2.T).toBe(t1.T + 1);
  });
});

describe('model presets & layer graphs', () => {
  it('exposes 6 presets in order', () => {
    expect(PRESET_ORDER).toEqual(['toy', 'gpt2', 'qwen25', 'deepseek-v3', 'deepseek-v32', 'deepseek-v41-flash']);
  });

  it('deepseek-v41-flash preset matches released config', () => {
    const p = getPreset('deepseek-v41-flash');
    const d = p.dims;
    expect([d.nLayers, d.d, d.nHeads, d.nKvHeads, d.dHead, d.qLoraRank, d.oLoraRank, d.oGroups, d.nRoutedExperts, d.topKExperts, d.moeInter, d.indexTopK, d.hcMult, d.engramNHeads]).toEqual([40, 5120, 64, 1, 512, 1280, 1024, 8, 384, 6, 2304, 512, 4, 8]);
    expect(p.layerPlan.reduce((a, x) => a + x.count, 0)).toBe(40);
    expect(p.layerKindAt(1).kind).toBe('moe_engram');
    expect(p.layerKindAt(14).kind).toBe('moe_engram');
    expect(p.layerKindAt(0).kind).toBe('moe');
    const gEngram = p.layerGraph('moe_engram', 10);
    expect(gEngram.steps.some((s) => s.id === 'engram')).toBe(true);
    expect(gEngram.steps.some((s) => s.id === 'hc_mix')).toBe(true);
    expect(gEngram.steps.some((s) => s.id === 'lightning_indexer')).toBe(true);
    expect(gEngram.nodes.find((n) => n.id === 'Ckv')?.shape).toBe('10 × 512');
    expect(gEngram.nodes.find((n) => n.id === 'R')?.shape).toBe('10 × 384');
  });

  it('every graph step has meaning + weights metadata, every node has origin + role', () => {
    for (const id of PRESET_ORDER) {
      const preset = getPreset(id);
      const kinds = new Set<string>();
      for (let i = 0; i < preset.dims.nLayers; i++) kinds.add(preset.layerKindAt(i).kind);
      for (const kind of kinds) {
        const g = preset.layerGraph(kind, 8);
        for (const n of g.nodes) {
          expect(n.origin && n.origin.length).toBeGreaterThan(4);
          expect(['input', 'activation', 'output']).toContain(n.role);
        }
        for (const st of g.steps) {
          expect(st.meaning && st.meaning.length).toBeGreaterThan(10);
          expect(Array.isArray(st.weights)).toBe(true);
          for (const w of st.weights!) {
            expect(w.symbol.length).toBeGreaterThan(0);
            expect(w.shape.length).toBeGreaterThan(0);
          }
        }
        // 至少一个 step 标记了固定权重
        expect(g.steps.some((s) => (s.weights?.length ?? 0) > 0)).toBe(true);
      }
    }
  });

  it('glossary explains d_head, mask and derived dims with concrete numbers', () => {
    const p = getPreset('qwen25');
    const gl = buildGlossary(p.dims, 9);
    const map = new Map(gl.map((e) => [e.term, e]));
    expect(map.get('d_head')?.desc).toContain('3584');
    expect(map.get('d_head')?.desc).toContain('28');
    expect(map.get('d_head')?.desc).toContain('128');
    expect(map.get('mask')?.desc).toContain('−∞');
    expect(map.get('T')?.desc).toContain('9');
    const ds = buildGlossary(getPreset('deepseek-v32').dims, 9).map((e) => e.term).join(',');
    expect(ds).toContain('kv_lora_rank');
    expect(ds).toContain('DSA / Indexer');
    const v41 = buildGlossary(getPreset('deepseek-v41-flash').dims, 9).map((e) => e.term).join(',');
    expect(v41).toContain('hc_mult');
    expect(v41).toContain('Engram');
  });

  it('sampling pipeline has 7 steps ending with vocab lookup', () => {
    expect(SAMPLING_STEPS.length).toBe(7);
    expect(SAMPLING_STEPS.map((s) => s.id)).toEqual(['final', 'logits', 'temperature', 'topk', 'softmax', 'sample', 'lookup']);
    for (const st of SAMPLING_STEPS) {
      expect(st.formula.length).toBeGreaterThan(0);
      expect(st.meaning.length).toBeGreaterThan(20);
    }
    expect(SAMPLING_STEPS[6].title).toContain('词表');
  });

  it('algorithm presets exist with formulas, meaning, params', () => {
    const ids = ALGOS.map((a) => a.id);
    for (const id of ['rmsnorm', 'softmax', 'swiglu', 'positional', 'sampling', 'dropout']) expect(ids).toContain(id);
    for (const a of ALGOS) {
      expect(a.formulas.length).toBeGreaterThan(0);
      expect(a.meaning.length).toBeGreaterThan(20);
      expect(a.params.length).toBeGreaterThan(0);
      for (const prm of a.params) {
        expect(prm.default).toBeGreaterThanOrEqual(prm.min);
        expect(prm.default).toBeLessThanOrEqual(prm.max);
      }
    }
    expect(getAlgo('softmax').name).toContain('Softmax');
  });

  it('dims match published configs', () => {
    const gpt2 = getPreset('gpt2').dims;
    expect([gpt2.nLayers, gpt2.d, gpt2.nHeads, gpt2.dFF, gpt2.vocab]).toEqual([12, 768, 12, 3072, 50257]);
    const qwen = getPreset('qwen25').dims;
    expect([qwen.nLayers, qwen.d, qwen.nHeads, qwen.nKvHeads, qwen.dFF, qwen.vocab]).toEqual([28, 3584, 28, 4, 18944, 152064]);
    const v3 = getPreset('deepseek-v3').dims;
    expect([v3.nLayers, v3.d, v3.nHeads, v3.nRoutedExperts, v3.topKExperts, v3.nSharedExperts, v3.kvLoraRank, v3.qLoraRank, v3.moeInter]).toEqual([61, 7168, 128, 256, 8, 1, 512, 1536, 2048]);
    const v32 = getPreset('deepseek-v32').dims;
    expect([v32.indexTopK, v32.indexNHeads, v32.indexHeadDim]).toEqual([2048, 64, 128]);
  });

  it('layer plans sum to nLayers and layerGraph is structurally valid', () => {
    const T = 12;
    for (const id of PRESET_ORDER) {
      const preset = getPreset(id);
      const planSum = preset.layerPlan.reduce((a, p) => a + p.count, 0);
      expect(planSum).toBe(preset.dims.nLayers);
      const kinds = new Set<string>();
      for (let i = 0; i < preset.dims.nLayers; i++) kinds.add(preset.layerKindAt(i).kind);
      for (const kind of kinds) {
        const g = preset.layerGraph(kind, T);
        expect(g.steps.length).toBeGreaterThan(3);
        const nodeIds = new Set(g.nodes.map((n) => n.id));
        for (const n of g.nodes) {
          expect(n.shape).toMatch(/\d+ × \d+/);
          expect(n.heat[0]).toBeGreaterThan(0);
          expect(n.heat[1]).toBeGreaterThan(0);
        }
        for (const st of g.steps) {
          for (const inp of st.inputs) expect(nodeIds.has(inp)).toBe(true);
          for (const out of st.outputs) expect(nodeIds.has(out)).toBe(true);
          for (const line of st.formulas) {
            for (const part of line) {
              if (typeof part !== 'string' && !part.weight && !part.sym.startsWith('weight:')) expect(nodeIds.has(part.sym)).toBe(true);
            }
          }
        }
        for (const e of g.edges) {
          expect(nodeIds.has(e.from)).toBe(true);
          expect(nodeIds.has(e.to)).toBe(true);
        }
        expect(g.edges.some((e) => e.kind === 'residual')).toBe(true);
        expect(g.edges.some((e) => e.kind === 'flow')).toBe(true);
      }
    }
  });

  it('architecture-specific ops and shapes appear', () => {
    const T = 12;
    const gpt2 = getPreset('gpt2').layerGraph('dense', T);
    expect(gpt2.nodes.find((n) => n.id === 'Q')?.shape).toBe(`${T} × ${768} (T × H × d_head = ${T} × 12 × 64)`);
    expect(gpt2.steps.some((x) => x.id === 'split_heads')).toBe(true);
    expect(gpt2.steps.some((x) => x.id === 'merge_heads')).toBe(true);
    expect(gpt2.nodes.find((n) => n.id === 'Qh')?.shape).toBe(`12 × ${T} × 64`);
    expect(gpt2.nodes.find((n) => n.id === 'A')?.shape).toContain('H=12 个头');
    const actStep = gpt2.steps.find((s) => s.id === 'mlp_act')!;
    const actText = actStep.formulas.map((l) => l.map((p) => (typeof p === 'string' ? p : p.text)).join('')).join(' ');
    expect(actText).toContain('GELU');

    const qwen = getPreset('qwen25').layerGraph('dense', T);
    expect(qwen.nodes.find((n) => n.id === 'K')?.shape).toBe(`${T} × ${4 * 128} (T × H_kv × d_head = ${T} × 4 × 128)`);
    expect(qwen.nodes.find((n) => n.id === 'Q')?.shape).toBe(`${T} × ${28 * 128} (T × H × d_head = ${T} × 28 × 128)`);
    expect(qwen.nodes.find((n) => n.id === 'Kh')?.shape).toBe(`4 × ${T} × 128`);
    expect(qwen.steps.some((s) => s.id === 'rope')).toBe(true);
    expect(qwen.steps.some((s) => s.id === 'mlp_act')).toBe(true);
    expect(qwen.nodes.some((n) => n.id === 'G')).toBe(true);

    const v3moe = getPreset('deepseek-v3').layerGraph('moe', T);
    expect(v3moe.nodes.find((n) => n.id === 'Ckv')?.shape).toBe(`${T} × 512`);
    expect(v3moe.steps.some((s) => s.id === 'moe_router')).toBe(true);
    expect(v3moe.steps.some((s) => s.id === 'lightning_indexer')).toBe(false);
    expect(v3moe.steps.some((s) => s.id === 'split_heads')).toBe(true);
    expect(v3moe.steps.some((s) => s.id === 'merge_heads')).toBe(true);
    expect(v3moe.nodes.find((n) => n.id === 'A')?.shape).toContain('H=128 个头');
    expect(v3moe.nodes.find((n) => n.id === 'R')?.shape).toBe(`${T} × 256`);

    const v32moe = getPreset('deepseek-v32').layerGraph('moe_dsa', T);
    expect(v32moe.steps.some((s) => s.id === 'lightning_indexer')).toBe(true);
    expect(v32moe.nodes.find((n) => n.id === 'Idx')?.shape).toBe(`${T} × ${T}`);
    expect(v32moe.steps.some((s) => s.id === 'moe_router')).toBe(true);

    const v3dense = getPreset('deepseek-v3').layerGraph('dense', T);
    expect(v3dense.steps.some((s) => s.id === 'moe_router')).toBe(false);
  });
});

describe('layer node values', () => {
  it('toy uses real activation values; big models use deterministic synthetic', () => {
    const toy = getPreset('toy');
    const model = new ToyTransformer(createDemoSpec({ seed: toy.seed }));
    const r = model.run('AI 大模型');
    const g = toy.layerGraph('dense', r.T);
    const vals = computeLayerValues(toy, g, r.layers[0], r.T, 0);
    expect(vals.X.real).toBe(true);
    expect(vals.Y.real).toBe(true);
    expect(vals.A.real).toBe(true);
    expect(vals.Y.data.length).toBe(g.nodes.find((n) => n.id === 'Y')!.heat[0] * g.nodes.find((n) => n.id === 'Y')!.heat[1]);
    // Toy 保留完整张量（用于“查看全部元素”弹窗）
    expect(vals.Y.full?.rows).toBe(64);
    expect(vals.Y.full?.cols).toBe(r.T);
    expect(vals.Y.full?.data.length).toBe(64 * r.T);
    expect(vals.A.full?.rows).toBe(r.T);

    const ds = getPreset('deepseek-v32');
    const g2 = ds.layerGraph('moe_dsa', 10);
    const v1 = computeLayerValues(ds, g2, null, 10, 5);
    const v2 = computeLayerValues(ds, g2, null, 10, 5);
    expect(v1.Ckv.real).toBe(false);
    expect(v1.R.data.length).toBe(g2.nodes.find((n) => n.id === 'R')!.heat[0] * g2.nodes.find((n) => n.id === 'R')!.heat[1]);
    expect(Array.from(v1.Ckv.data.slice(0, 10))).toEqual(Array.from(v2.Ckv.data.slice(0, 10)));
  });

  it('resampleTD produces requested dimensions', () => {
    const data = new Float32Array(10 * 64);
    data.fill(1.5);
    const out = resampleTD(data, 10, 64, 4, 5);
    expect(out.length).toBe(20);
    expect(out[0]).toBe(1.5);
  });
});


describe('multi-head weight partition (W_Q / W_K / W_V / W_O)', () => {
  it('toy W_Q = 1 matrix [64×64] = 4 head column-blocks [64×16]', () => {
    const p = getPreset('toy');
    const cfg = { nHeads: p.dims.nHeads, nKvHeads: p.dims.nKvHeads, dModel: p.dims.d, dHead: p.dims.dHead };
    const wq = headBlocksForWeight('W_Q', cfg)!;
    expect(wq.matrixShape).toBe('64 × 64');
    expect(wq.axis).toBe('columns');
    expect(wq.blocks.length).toBe(4);
    expect(wq.blocks.map((b) => b.label)).toEqual(['W_Q⁰', 'W_Q¹', 'W_Q²', 'W_Q³']);
    for (const b of wq.blocks) expect(b.shape).toBe('64 × 16');
    expect(wq.note).toContain('参数不共享');
    const wo = headBlocksForWeight('W_O', cfg)!;
    expect(wo.axis).toBe('rows');
    expect(wo.matrixShape).toBe('64 × 64');
    expect(wo.blocks.length).toBe(4);
    expect(wo.blocks[0].shape).toBe('16 × 64');
    expect(wo.note).toContain('Σ_h');
  });

  it('GQA qwen2.5: W_K/W_V have 4 KV blocks shared by groups of 7 Q heads', () => {
    const p = getPreset('qwen25');
    const cfg = { nHeads: p.dims.nHeads, nKvHeads: p.dims.nKvHeads, dModel: p.dims.d, dHead: p.dims.dHead };
    const wk = headBlocksForWeight('W_K', cfg)!;
    expect(wk.matrixShape).toBe('3584 × 512');
    expect(wk.blocks.length).toBe(4);
    expect(wk.blocks[0].shape).toBe('3584 × 128');
    expect(wk.blocks[0].qHeads).toEqual([0, 1, 2, 3, 4, 5, 6]);
    expect(wk.blocks[1].qHeads).toEqual([7, 8, 9, 10, 11, 12, 13]);
    expect(wk.note).toContain('GQA');
    expect(wk.note).toContain('每 7 个 Q 头共享 1 个 KV 头');
  });

  it('returns null for non-attention weights and non-standard symbols', () => {
    const cfg = { nHeads: 4, nKvHeads: 4, dModel: 64, dHead: 16 };
    expect(headBlocksForWeight('W_1', cfg)).toBeNull();
    expect(headBlocksForWeight('W_DKV', cfg)).toBeNull();
    expect(supNum(12)).toBe('¹²');
  });
});
