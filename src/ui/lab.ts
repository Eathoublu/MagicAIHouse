import { createDemoSpec, OP_COLORS, describeStage } from '../model/spec';
import type { ModelSpec, RunResult } from '../model/types';
import { ToyTransformer, sampleNext, topKFromProbs } from '../model/transformer';
import { Rng } from '../model/rng';
import { Model3D } from '../viz/model3d';
import { matrixStats } from '../viz/colors';

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, html?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html !== undefined) e.innerHTML = html;
  return e;
}
function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

export function initLab(root: HTMLElement): void {
  const spec: ModelSpec = createDemoSpec();
  let model = new ToyTransformer(spec);
  let currentResult: RunResult | null = null;
  let ids: number[] = [];
  let selectedStage: string | null = null;
  let openedLayer: number | null = null;
  let temperature = 1.0;
  let topK = 8;
  let rng = new Rng(Date.now() & 0xffffffff);

  root.innerHTML = `
    <div class="lab">
      <div id="canvas-wrap"></div>
      <aside class="lab-panel left">
        <div class="panel-title">输入与推理</div>
        <textarea id="input-text" spellcheck="false">AI 让 每个 人 都能 理解 大模型 的 原理</textarea>
        <div class="hint">输入文本 → 分词 → Embedding → 4 层 Transformer → Logits → 采样。支持中文/英文/标点；超出 ${spec.maxSeq} 个 token 会被截断。</div>
        <div class="btn-row">
          <button class="btn primary" id="btn-run">▶ 运行推理 Prefill</button>
        </div>
        <div class="btn-row">
          <button class="btn" id="btn-next">采样下一个词 →</button>
          <button class="btn" id="btn-reseed">🎲 换随机参数</button>
        </div>
        <div class="section-title">推理流水线（点击聚焦）</div>
        <ol class="stage-list" id="stage-list"></ol>
        <div class="section-title">采样设置</div>
        <div class="slider-row"><label>Temperature</label><input id="temp" type="range" min="0.1" max="2" step="0.05" value="${temperature}" /><span class="val" id="temp-val">${temperature.toFixed(2)}</span></div>
        <div class="slider-row"><label>Top-K</label><input id="topk" type="range" min="1" max="30" step="1" value="${topK}" /><span class="val" id="topk-val">${topK}</span></div>
        <div class="btn-row">
          <button class="btn" id="btn-whole">🏔 整模型视角</button>
        </div>
        <div class="section-title">模型配置</div>
        <div class="kv-list" id="model-info"></div>
      </aside>
      <aside class="lab-panel right">
        <div class="panel-title">检视器 Inspector</div>
        <div id="inspector"></div>
      </aside>
      <div class="lab-hint">拖拽旋转 · 滚轮缩放 · 右键平移 · 点击层 / Token 聚焦</div>
    </div>
  `;

  const canvasWrap = root.querySelector('#canvas-wrap') as HTMLElement;
  const stageListEl = root.querySelector('#stage-list') as HTMLElement;
  const inspectorEl = root.querySelector('#inspector') as HTMLElement;
  const inputEl = root.querySelector('#input-text') as HTMLTextAreaElement;
  const modelInfoEl = root.querySelector('#model-info') as HTMLElement;

  modelInfoEl.innerHTML = `
    <div><b>${esc(spec.name)}</b></div>
    <div>架构：decoder-only · pre-norm</div>
    <div>d_model = <b>${spec.dModel}</b> · layers = <b>${spec.nLayers}</b> · heads = <b>${spec.nHeads}</b></div>
    <div>d_mlp = <b>${spec.dMlp}</b> · vocab = <b>${spec.vocabSize}</b></div>
    <div>参数：确定性随机种子 · <b id="seed-val">${spec.seed}</b></div>
    <div style="color:#64748b;margin-top:4px">所有数值来自真实前向计算（非贴图）</div>
  `;

  const model3d = new Model3D(canvasWrap, spec, (stageId) => {
    selectStage(stageId);
  });

  // ---------- pipeline execution ----------
  function tokenizeAndSetIds(text: string): void {
    if (text.trim().length === 0) {
      inputEl.value = 'AI';
    }
    const toks = model.tokenizer.encode(inputEl.value);
    ids = toks.map((t) => t.id).slice(0, spec.maxSeq);
    if (ids.length === 0) ids = [0];
  }

  function prefill(): void {
    const res = model.forwardWithIds(ids);
    res.tokens = ids.map((id) => {
      const piece = model.tokenizer.piece(id);
      return { id, piece, text: piece, bytes: [], kind: id < 256 ? 'byte' : 'subword' };
    });
    const lastLogits = model.logitsOfLast(res);
    const pick = sampleNext(lastLogits, temperature, topK, rng);
    res.probs = pick.probs;
    res.topK = topKFromProbs(pick.probs, (id) => model.tokenizer.piece(id), 12);
    res.sampledTokenId = pick.id;
    res.sampledPiece = model.tokenizer.piece(pick.id);
    currentResult = res;
    model3d.setResult(res);
    refreshStageList();
    renderInspector();
  }

  function refreshStageList(): void {
    const stages = model3d.getStages();
    stageListEl.innerHTML = '';
    for (const st of stages) {
      const li = el('li', 'stage-item' + (selectedStage === st.id ? ' active' : ''));
      const color = OP_COLORS[st.kind] ?? '#94a3b8';
      let short = st.label;
      if (st.id.startsWith('block:')) short = `Block ${(st.index ?? 0) + 1} 层`;
      else if (st.id === 'tokenize') short = 'Tokenize · 分词';
      else if (st.id === 'embed') short = 'Embedding + 位置';
      else if (st.id === 'final') short = 'Final RMSNorm';
      else if (st.id === 'logits') short = 'Logits · Softmax';
      else if (st.id === 'sample') short = 'Sample · 下一个词';
      li.innerHTML = `<span class="stage-dot" style="background:${color};box-shadow:0 0 8px ${color}"></span><span class="stage-title">${esc(short)}</span><span class="stage-badge">${esc(st.id)}</span>`;
      li.addEventListener('click', () => selectStage(st.id));
      stageListEl.appendChild(li);
    }
  }

  function selectStage(stageId: string | null): void {
    if (stageId === null) {
      selectedStage = null;
      openedLayer = null;
      model3d.resetView();
      refreshStageList();
      renderInspector();
      return;
    }
    selectedStage = stageId;
    if (!stageId.startsWith('block:')) {
      openedLayer = null;
      model3d.focusStage(stageId);
    } else {
      if (openedLayer !== null) {
        openedLayer = null;
        model3d.openLayer(null);
      }
      model3d.focusStage(stageId);
    }
    refreshStageList();
    renderInspector();
  }

  function toggleOpenLayer(index: number): void {
    if (openedLayer === index) {
      openedLayer = null;
      model3d.focusStage(`block:${index}`);
    } else {
      openedLayer = index;
      model3d.openLayer(index);
    }
    renderInspector();
  }

  // ---------- inspector ----------
  function renderInspector(): void {
    const res = currentResult;
    if (!res) {
      inspectorEl.innerHTML = `<p class="inspect-desc">点击「运行推理 Prefill」开始。随后可点击左侧流水线任意一层，或直接点击 3D 场景中的层 / Token。</p>`;
      return;
    }
    const T = res.T;
    const d = spec.dModel;

    if (selectedStage === null) {
      const last = res.topK[0];
      inspectorEl.innerHTML = `
        <div class="inspect-title">整模型总览</div>
        <p class="inspect-desc">一次前向传播 = 把长度为 <b>${T}</b> 的 Token 序列，逐层变成新的上下文向量，最后在最后一个位置预测下一个 Token。</p>
        <div class="stat-grid">
          <div class="stat-card"><div class="k">Tokens (T)</div><div class="v">${T}</div></div>
          <div class="stat-card"><div class="k">d_model</div><div class="v">${d}</div></div>
          <div class="stat-card"><div class="k">层数</div><div class="v">${spec.nLayers}</div></div>
          <div class="stat-card"><div class="k">前向耗时</div><div class="v">${res.elapsedMs.toFixed(1)} ms</div></div>
        </div>
        <div class="kv-list">
          <div>输入 token：<b>${res.tokens.map((t) => esc(t.piece)).join(' · ')}</b></div>
          <div>最高概率下一个词：<b>${esc(last?.piece ?? '—')}</b>（p=${last ? last.prob.toFixed(3) : '—'}）</div>
          <div>已采样：<b>${esc(res.sampledPiece ?? '—')}</b></div>
        </div>
        <div class="hint">提示：点击左侧流水线的一项，或直接点击 3D 场景中的层（打开单层可看 Q/K/V、注意力矩阵、MLP 隐层）。</div>
      `;
      return;
    }

    if (selectedStage === 'tokenize') {
      const chips = res.tokens
        .map((t, i) => `<span class="token-chip">${esc(t.piece)}<span class="id">#${t.id}·t${i}</span></span>`)
        .join('');
      inspectorEl.innerHTML = `
        <div class="inspect-title">Tokenize · 分词</div>
        <p class="inspect-desc">${describeStage('tokenize')} 本实验室使用教学级子词+字节分词器（词表 768）。</p>
        <div class="token-chips">${chips}</div>
        <div class="stat-grid">
          <div class="stat-card"><div class="k">Token 数 T</div><div class="v">${T}</div></div>
          <div class="stat-card"><div class="k">词表大小</div><div class="v">${spec.vocabSize}</div></div>
        </div>
        <div class="kv-list">
          ${res.tokens
            .slice(0, 10)
            .map((t, i) => `<div>t${i}: <b>${esc(t.piece)}</b> → id=<b>${t.id}</b> (${t.id < 256 ? 'byte token' : 'subword'})</div>`)
            .join('')}
          ${T > 10 ? `<div style="color:#64748b">… 其余 ${T - 10} 个 token 已在左侧面板压缩显示</div>` : ''}
        </div>
      `;
      return;
    }

    if (selectedStage === 'embed') {
      const s = matrixStats(res.embedding);
      const first = Array.from(res.embedding.subarray(0, Math.min(8, d)))
        .map((v) => v.toFixed(2))
        .join(', ');
      inspectorEl.innerHTML = `
        <div class="inspect-title">Embedding + Position</div>
        <p class="inspect-desc">${describeStage('embed')} 色块热力图：横轴=Token（T=${T}），纵轴=特征维（d=${d}），颜色=数值大小/符号。</p>
        <div class="stat-grid">
          <div class="stat-card"><div class="k">矩阵形状</div><div class="v">${T} × ${d}</div></div>
          <div class="stat-card"><div class="k">max |v|</div><div class="v">${s.maxAbs.toFixed(2)}</div></div>
          <div class="stat-card"><div class="k">min / max</div><div class="v">${s.min.toFixed(2)} / ${s.max.toFixed(2)}</div></div>
          <div class="stat-card"><div class="k">mean</div><div class="v">${s.mean.toFixed(3)}</div></div>
        </div>
        <div class="kv-list">
          <div>x[t, 0..7] = <b>[${first}]</b></div>
          <div>每个 Token ID 从词表矩阵查出一个向量，再与位置向量相加。</div>
          <div>参数来自确定性随机种子，可复现。</div>
        </div>
      `;
      return;
    }

    if (selectedStage.startsWith('block:')) {
      const idx = parseInt(selectedStage.split(':')[1], 10);
      const trace = res.layers[idx];
      if (!trace) return;
      const block = spec.blocks[idx];
      const outStats = matrixStats(trace.output);
      const mlpStats = trace.mlpHidden ? matrixStats(trace.mlpHidden) : null;
      // attention 最强连接
      let best = { h: 0, t: 0, s: 0, w: 0 };
      if (trace.attnWeights) {
        const H = spec.nHeads;
        for (let h = 0; h < H; h++) {
          for (let t = 0; t < T; t++) {
            for (let s = 0; s <= t; s++) {
              if (s === t && T > 1) continue; // 排除对角线（自己看自己），让结果更有信息量
              const w = trace.attnWeights[h * T * T + t * T + s];
              if (w > best.w) best = { h, t, s, w };
            }
          }
        }
      }
      const isOpen = openedLayer === idx;
      inspectorEl.innerHTML = `
        <div class="inspect-title">Block ${idx + 1} · Transformer Layer</div>
        <p class="inspect-desc">${describeStage('block:' + idx)} 算子序列：<code>${block.ops.map((o) => o.label).join(' → ')}</code></p>
        <div class="btn-row">
          <button class="btn ${isOpen ? 'active' : ''}" id="btn-open-layer">${isOpen ? '✕ 关闭单层展开' : '🔍 打开这一层（Q/K/V · Attention · MLP）'}</button>
        </div>
        <div class="stat-grid">
          <div class="stat-card"><div class="k">残差流 [T×d]</div><div class="v">${T} × ${d}</div></div>
          <div class="stat-card"><div class="k">output max|v|</div><div class="v">${outStats.maxAbs.toFixed(2)}</div></div>
          <div class="stat-card"><div class="k">MLP 隐层</div><div class="v">${T} × ${spec.dMlp}</div></div>
          <div class="stat-card"><div class="k">MLP mean</div><div class="v">${mlpStats ? mlpStats.mean.toFixed(3) : '—'}</div></div>
        </div>
        <div class="kv-list">
          <div>注意力最强连接：head <b>${best.h}</b>，token <b>t${best.t}「${esc(res.tokens[best.t]?.piece ?? '')}」</b> 看向 <b>t${best.s}「${esc(res.tokens[best.s]?.piece ?? '')}」</b>，权重 <b>${best.w.toFixed(3)}</b></div>
          <div>注意力形状：[heads=${spec.nHeads}, T=${T}, T=${T}]（因果掩码：只能看自己和前面）</div>
          <div>残差连接：输入 + Attention 输出 → 送入 MLP → 再 + 残差。</div>
        </div>
        <div class="hint">${isOpen ? '3D 前方已展开本层的 8 个中间张量面板。' : '点击「打开这一层」查看层内 Q / K / V / 注意力矩阵 / MLP 隐层。'}</div>
      `;
      const openBtn = inspectorEl.querySelector('#btn-open-layer');
      openBtn?.addEventListener('click', () => toggleOpenLayer(idx));
      return;
    }

    if (selectedStage === 'final') {
      const s = matrixStats(res.finalNorm);
      inspectorEl.innerHTML = `
        <div class="inspect-title">Final RMSNorm</div>
        <p class="inspect-desc">${describeStage('final')}</p>
        <div class="stat-grid">
          <div class="stat-card"><div class="k">矩阵形状</div><div class="v">${T} × ${d}</div></div>
          <div class="stat-card"><div class="k">max |v|</div><div class="v">${s.maxAbs.toFixed(2)}</div></div>
          <div class="stat-card"><div class="k">min / max</div><div class="v">${s.min.toFixed(2)} / ${s.max.toFixed(2)}</div></div>
          <div class="stat-card"><div class="k">mean</div><div class="v">${s.mean.toFixed(3)}</div></div>
        </div>
      `;
      return;
    }

    if (selectedStage === 'logits' || selectedStage === 'sample') {
      const top = res.topK.slice(0, 8);
      const maxP = top[0]?.prob ?? 1;
      const bars = top
        .map(
          (t) => `<div class="bar-row"><span class="lbl">${esc(t.piece)}</span><span class="bar-track"><span class="bar-fill" style="width:${Math.max(2, (t.prob / maxP) * 100).toFixed(1)}%"></span></span><span class="pct">${(t.prob * 100).toFixed(1)}%</span></div>`,
        )
        .join('');
      inspectorEl.innerHTML = `
        <div class="inspect-title">${selectedStage === 'logits' ? 'Logits · Softmax' : 'Sample · 下一个词'}</div>
        <p class="inspect-desc">${describeStage(selectedStage)}</p>
        <div class="sampled-box">
          <div class="tok">${esc(res.sampledPiece ?? '—')}</div>
          <div class="sub">已采样 token · id=${res.sampledTokenId ?? '—'} · T=${temperature.toFixed(2)} · topK=${topK}</div>
        </div>
        <div class="bar-list">${bars}</div>
        <div class="hint">调整左侧 Temperature / Top-K 后点击「采样下一个词」可看到不同结果；点击「采样下一个词」会把结果接到序列末尾继续生成。</div>
      `;
      return;
    }
  }

  // ---------- events ----------
  root.querySelector('#btn-run')?.addEventListener('click', () => {
    tokenizeAndSetIds(inputEl.value);
    prefill();
  });
  root.querySelector('#btn-next')?.addEventListener('click', () => {
    if (!currentResult || currentResult.sampledTokenId === null) {
      tokenizeAndSetIds(inputEl.value);
      prefill();
      return;
    }
    ids.push(currentResult.sampledTokenId);
    if (ids.length > spec.maxSeq) ids = ids.slice(ids.length - spec.maxSeq);
    prefill();
  });
  root.querySelector('#btn-reseed')?.addEventListener('click', () => {
    const newSeed = (Math.floor(Math.random() * 1e9) + 1) >>> 0;
    model.reseed(newSeed);
    const seedEl = modelInfoEl.querySelector('#seed-val');
    if (seedEl) seedEl.textContent = String(newSeed);
    if (ids.length === 0) tokenizeAndSetIds(inputEl.value);
    prefill();
  });
  root.querySelector('#btn-whole')?.addEventListener('click', () => selectStage(null));

  const tempEl = root.querySelector('#temp') as HTMLInputElement;
  const tempVal = root.querySelector('#temp-val') as HTMLElement;
  tempEl.addEventListener('input', () => {
    temperature = parseFloat(tempEl.value);
    tempVal.textContent = temperature.toFixed(2);
  });
  const topkEl = root.querySelector('#topk') as HTMLInputElement;
  const topkVal = root.querySelector('#topk-val') as HTMLElement;
  topkEl.addEventListener('input', () => {
    topK = parseInt(topkEl.value, 10);
    topkVal.textContent = String(topK);
  });

  // 初次运行
  tokenizeAndSetIds(inputEl.value);
  prefill();
}
