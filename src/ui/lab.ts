import { createDemoSpec } from '../model/spec';
import type { ModelSpec } from '../model/types';
import { ToyTransformer, sampleNext, topKFromProbs } from '../model/transformer';
import { createTokenizer, type Tokenizer } from '../model/tokenizer';
import { Rng } from '../model/rng';
import type { EncodedToken, RunResult } from '../model/types';
import { getPreset, PRESET_ORDER, type FormulaPart, type LayerGraphSpec, type ModelPreset } from '../model/architectures';
import { computeLayerValues, type NodeValues } from '../model/values';
import { Stage3D, type PickEvent } from '../viz/scene';
import { Overview, type LayerState } from '../viz/overview';
import { LayerGraph } from '../viz/layerGraph';
import { matrixStats } from '../viz/colors';

function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function fmtFormulaLine(parts: FormulaPart[]): string {
  return parts
    .map((p) => {
      if (typeof p === 'string') return `<span class="f-text">${esc(p)}</span>`;
      return `<button class="sym-chip" data-sym="${esc(p.sym)}" title="点击高亮 3D 张量 ${esc(p.sym)}">${esc(p.text)}</button>`;
    })
    .join('');
}

interface GlobalLayout {
  layerStart: number[]; // global step index where layer i starts
  layerCount: number[]; // step count of layer i
  total: number; // total global steps (2 tokenize+embed + sum layers + 3 final/logits/sample)
}

export function initLab(root: HTMLElement): void {
  const tokenizer: Tokenizer = createTokenizer();
  let rng = new Rng((Date.now() & 0xffffffff) >>> 0);
  let preset: ModelPreset = getPreset('toy');
  let toySpec: ModelSpec = createDemoSpec({ seed: preset.seed });
  let toyModel: ToyTransformer | null = new ToyTransformer(toySpec);

  let ids: number[] = [];
  let encodedTokens: EncodedToken[] = [];
  let T = 0;
  let toyResult: RunResult | null = null;
  let cursor = 0; // completed global steps
  let layout: GlobalLayout = { layerStart: [], layerCount: [], total: 0 };

  let view: 'overview' | 'layer' = 'overview';
  let layerIndex = 0;
  let selectedNode: string | null = null;
  let currentGraph: LayerGraphSpec | null = null;
  let currentValues: Record<string, NodeValues> = {};
  let currentLayerGraphObj: LayerGraph | null = null;
  let layerWorldZ = 0;
  let playing = false;
  let playTimer: number | null = null;

  let temperature = 1.0;
  let topK = 8;

  root.innerHTML = `
    <div class="lab" id="lab-root">
      <div id="canvas-wrap"></div>
      <button class="fab-toggle" id="btn-toggle-left" title="显示/隐藏控制台">☰</button>

      <aside class="lab-panel left" id="lab-left">
        <div class="panel-title">模型</div>
        <select id="model-select" class="model-select"></select>
        <div class="model-sub" id="model-sub"></div>
        <div class="model-badges" id="model-badges"></div>

        <div class="section-title">输入文本</div>
        <textarea id="input-text" spellcheck="false">AI 让 每个 人 都能 理解 大模型 的 原理</textarea>
        <div class="hint" id="input-hint"></div>

        <div class="btn-row">
          <button class="btn primary" id="btn-run">▶ 运行推理 Prefill</button>
        </div>
        <div class="btn-row">
          <button class="btn" id="btn-next">采样下一个词 →</button>
          <button class="btn" id="btn-reseed">🎲 换随机参数</button>
        </div>
        <div class="btn-row">
          <button class="btn debug" id="btn-debug">🐞 Debug 单步</button>
          <button class="btn" id="btn-reset-cursor">⟲ 重置进度</button>
        </div>
        <div class="debug-status" id="status-line">—</div>

        <div class="section-title">采样设置</div>
        <div class="slider-row"><label>Temperature</label><input id="temp" type="range" min="0.1" max="2" step="0.05" value="${temperature}" /><span class="val" id="temp-val">${temperature.toFixed(2)}</span></div>
        <div class="slider-row"><label>Top-K</label><input id="topk" type="range" min="1" max="30" step="1" value="${topK}" /><span class="val" id="topk-val">${topK}</span></div>

        <div class="section-title">模型配置</div>
        <div class="kv-list" id="model-info"></div>
      </aside>

      <aside class="lab-panel right" id="lab-right">
        <div class="panel-title">检视器 Inspector</div>
        <div id="inspector"></div>
      </aside>

      <div class="lab-floating" id="floating-bar">
        <button class="fab debug-fab" id="btn-debug-fab" title="Debug 单步：执行下一个算子并跳转到正在流转的位置">🐞 Debug 单步</button>
        <button class="fab" id="btn-home" title="回到默认视角">🏠 回到默认视角</button>
        <button class="fab layer-only" id="btn-prev-layer" title="上一层">⬆ 上一层</button>
        <button class="fab layer-only" id="btn-next-layer" title="下一层">⬇ 下一层</button>
      </div>
      <div class="lab-hint" id="lab-hint">拖拽旋转 · 滚轮缩放 · 右键平移 · 点击层进入计算图</div>
    </div>
  `;

  const labRoot = root.querySelector('#lab-root') as HTMLElement;
  const canvasWrap = root.querySelector('#canvas-wrap') as HTMLElement;
  const inspectorEl = root.querySelector('#inspector') as HTMLElement;
  const inputEl = root.querySelector('#input-text') as HTMLTextAreaElement;
  const modelSelect = root.querySelector('#model-select') as HTMLSelectElement;
  const modelSubEl = root.querySelector('#model-sub') as HTMLElement;
  const modelBadgesEl = root.querySelector('#model-badges') as HTMLElement;
  const modelInfoEl = root.querySelector('#model-info') as HTMLElement;
  const statusEl = root.querySelector('#status-line') as HTMLElement;
  const hintEl = root.querySelector('#input-hint') as HTMLElement;
  const floatingBar = root.querySelector('#floating-bar') as HTMLElement;
  const labHint = root.querySelector('#lab-hint') as HTMLElement;

  modelSelect.innerHTML = PRESET_ORDER.map((id) => {
    const p = getPreset(id);
    return `<option value="${id}">${esc(p.name)}</option>`;
  }).join('');

  const scene = new Stage3D(canvasWrap, {
    onPick: (ev: PickEvent) => handlePick(ev),
  });

  // ---------------- helpers ----------------

  function setLeftCollapsed(collapsed: boolean): void {
    labRoot.classList.toggle('left-collapsed', collapsed);
  }

  function stopPlaying(): void {
    playing = false;
    if (playTimer !== null) {
      window.clearInterval(playTimer);
      playTimer = null;
    }
  }

  function computeLayout(): GlobalLayout {
    const layerStart: number[] = [];
    const layerCount: number[] = [];
    let c = 2; // tokenize + embed
    for (let i = 0; i < preset.dims.nLayers; i++) {
      layerStart.push(c);
      const kind = preset.layerKindAt(i).kind;
      const g = preset.layerGraph(kind, Math.max(1, T));
      layerCount.push(g.steps.length);
      c += g.steps.length;
    }
    return { layerStart, layerCount, total: c + 3 }; // + final, logits, sample
  }

  function layerOfStep(step: number): { layer: number; local: number } | null {
    for (let i = 0; i < layout.layerStart.length; i++) {
      const s = layout.layerStart[i];
      const e = s + layout.layerCount[i];
      if (step >= s && step < e) return { layer: i, local: step - s };
    }
    return null;
  }

  function layerStates(): LayerState[] {
    const states: LayerState[] = [];
    for (let i = 0; i < layout.layerStart.length; i++) {
      const s = layout.layerStart[i];
      const e = s + layout.layerCount[i];
      if (cursor >= e) states.push('done');
      else if (cursor >= s) states.push('active');
      else states.push('pending');
    }
    return states;
  }

  function rebuildOverview(): Overview {
    const ov = new Overview(preset, {
      onSelectLayer: (idx) => openLayer(idx),
      onSelectStage: (stageId) => {
        if (stageId === 'tokenize') {
          scene.overviewHome();
          renderInspector();
        }
      },
    });
    scene.setOverview(ov);
    return ov;
  }

  function refreshTokenChips(): void {
    const ov = scene.getOverview();
    if (!ov) return;
    ov.setTokens(encodedTokens.map((t) => ({ piece: t.piece, id: t.id })));
  }

  function tokenizeText(): void {
    const text = inputEl.value.trim().length ? inputEl.value : 'AI';
    encodedTokens = tokenizer.encode(text);
    ids = encodedTokens.map((t) => t.id).slice(0, preset.dims.maxSeq);
    if (ids.length === 0) ids = [0];
    T = ids.length;
  }

  function rebuildForModel(): void {
    stopPlaying();
    toySpec = createDemoSpec({ seed: preset.seed, dModel: preset.dims.d, nLayers: preset.dims.nLayers, nHeads: preset.dims.nHeads, dMlp: preset.dims.dFF, maxSeq: preset.dims.maxSeq, vocabSize: preset.dims.vocab });
    toyModel = preset.realCompute ? new ToyTransformer(toySpec) : null;
    tokenizeText();
    layout = computeLayout();
    rebuildOverview();
    refreshTokenChips();
    modelSubEl.textContent = preset.subtitle;
    modelBadgesEl.innerHTML = `
      <span class="badge ${preset.realCompute ? 'good' : 'arch'}">${preset.realCompute ? '⚡ 真实前向计算' : '🏗 架构 / 形状演示'}</span>
      <span class="badge">参数 ≈ ${esc(preset.params)}</span>
    `;
    modelInfoEl.innerHTML = `
      <div><b>${esc(preset.name)}</b></div>
      <div>layers = <b>${preset.dims.nLayers}</b> · d = <b>${preset.dims.d}</b> · heads = <b>${preset.dims.nHeads}</b>${preset.dims.nKvHeads < preset.dims.nHeads ? ` (KV ${preset.dims.nKvHeads})` : ''}</div>
      <div>d_head = <b>${preset.dims.dHead}</b> · d_ff = <b>${preset.dims.dFF}</b> · vocab = <b>${preset.dims.vocab}</b></div>
      <div>位置 = <b>${esc(preset.arch.pos)}</b></div>
      <div>注意力 = <b>${esc(preset.arch.attn)}</b></div>
      <div>FFN = <b>${esc(preset.arch.mlp)}</b></div>
      <div>归一化 = <b>${esc(preset.arch.norm)}</b> · tie = <b>${preset.arch.tieEmbed}</b></div>
      ${preset.arch.notes.map((n) => `<div style="color:#64748b">• ${esc(n)}</div>`).join('')}
    `;
    hintEl.textContent = preset.realCompute
      ? `输入文本 → 分词 → Embedding → ${preset.dims.nLayers} 层 Block → Logits → 采样。最多 ${preset.dims.maxSeq} 个 Token。`
      : `输入文本仅用于确定 Token 数 T=${T}；本预设为架构计算图演示（形状按真实配置，数值为确定性示意，不加载真实权重）。`;
    updateCursorUI();
  }

  function runFullPrefill(showSample = true): void {
    stopPlaying();
    tokenizeText();
    layout = computeLayout();
    if (preset.realCompute && toyModel) {
      const res = toyModel.forwardWithIds(ids);
      res.tokens = encodedTokens.slice(0, res.T);
      const lastLogits = toyModel.logitsOfLast(res);
      const pick = sampleNext(lastLogits, temperature, topK, rng);
      res.probs = pick.probs;
      res.topK = topKFromProbs(pick.probs, (id) => tokenizer.piece(id), 12);
      res.sampledTokenId = pick.id;
      res.sampledPiece = tokenizer.piece(pick.id);
      toyResult = res;
      const ov = scene.getOverview();
      if (ov) ov.setToyResult(res);
      cursor = layout.total;
    } else {
      toyResult = null;
      cursor = layout.total;
    }
    void showSample;
    if (view === 'layer') {
      // 刷新当前层图（T 可能变化）
      openLayer(layerIndex, false);
    }
    updateCursorUI();
  }

  function sampleNextToken(): void {
    stopPlaying();
    if (preset.realCompute && toyModel && toyResult) {
      // 追加已采样 token
      ids.push(toyResult.sampledTokenId ?? 0);
      if (ids.length > preset.dims.maxSeq) ids = ids.slice(ids.length - preset.dims.maxSeq);
      encodedTokens = ids.map((id) => ({ id, piece: tokenizer.piece(id), text: tokenizer.piece(id), bytes: [], kind: id < 256 ? 'byte' : 'subword' }));
      layout = computeLayout();
    } else {
      // 架构演示：追加一个示意 token
      const id = rng.int(preset.dims.vocab);
      const piece = tokenizer.piece(id);
      ids.push(id);
      if (ids.length > preset.dims.maxSeq) ids = ids.slice(ids.length - preset.dims.maxSeq);
      encodedTokens = ids.map((i) => ({ id: i, piece: tokenizer.piece(i), text: tokenizer.piece(i), bytes: [], kind: 'subword' }));
      layout = computeLayout();
    }
    refreshTokenChips();
    runFullPrefill();
  }

  // ---------------- layer detail ----------------

  function openLayer(idx: number, animate = true): void {
    stopPlaying();
    const n = preset.dims.nLayers;
    layerIndex = Math.max(0, Math.min(n - 1, idx));
    const kindInfo = preset.layerKindAt(layerIndex);
    currentGraph = preset.layerGraph(kindInfo.kind, Math.max(1, T));
    const trace = preset.realCompute && toyResult ? toyResult.layers[layerIndex] ?? null : null;
    currentValues = computeLayerValues(preset, currentGraph, trace, Math.max(1, T), layerIndex);
    const lg = new LayerGraph(currentGraph, currentValues, {
      onSelectNode: (nodeId) => selectNode(nodeId),
    });
    currentLayerGraphObj = lg;
    const ov = scene.getOverview();
    layerWorldZ = (ov ? ov.layerZOf(layerIndex) : 0) + 3.4;
    view = 'layer';
    setLeftCollapsed(true);
    scene.showLayerGraph(lg, layerWorldZ);
    if (!animate) scene.focusLayerCamera(lg, layerWorldZ);
    selectedNode = null;
    syncLayerCursor();
    renderInspector();
    updateCursorUI();
  }

  function backToOverview(): void {
    stopPlaying();
    view = 'overview';
    selectedNode = null;
    setLeftCollapsed(false);
    scene.overviewHome();
    renderInspector();
    updateCursorUI();
  }

  function switchLayer(delta: number): void {
    const n = preset.dims.nLayers;
    const next = Math.max(0, Math.min(n - 1, layerIndex + delta));
    if (next === layerIndex) return;
    openLayer(next, true);
  }

  function localDone(): number {
    if (!currentGraph) return 0;
    const start = layout.layerStart[layerIndex] ?? 0;
    const count = currentGraph.steps.length;
    return Math.max(0, Math.min(count, cursor - start));
  }

  function syncLayerCursor(): void {
    if (!currentLayerGraphObj || !currentGraph) return;
    currentLayerGraphObj.setCursor(localDone());
    currentLayerGraphObj.setSelected(selectedNode);
  }

  function setLocalCursor(local: number): void {
    if (!currentGraph) return;
    const start = layout.layerStart[layerIndex] ?? 0;
    const count = currentGraph.steps.length;
    cursor = Math.max(0, Math.min(layout.total, start + Math.max(0, Math.min(count, local))));
    syncLayerCursor();
    renderInspector();
    updateCursorUI();
  }

  function selectNode(nodeId: string | null): void {
    selectedNode = nodeId;
    if (currentLayerGraphObj) currentLayerGraphObj.setSelected(nodeId);
    renderInspector();
  }

  // ---------------- cursor / debug ----------------

  function describeStep(stepIdx: number): string {
    if (stepIdx < 0 || stepIdx >= layout.total) return '全部完成';
    if (stepIdx === 0) return 'Tokenize · 分词';
    if (stepIdx === 1) return 'Embedding + 位置编码';
    const inLayer = layerOfStep(stepIdx);
    if (inLayer) {
      const k = preset.layerKindAt(inLayer.layer).kind;
      const g = preset.layerGraph(k, Math.max(1, T));
      return `Layer ${inLayer.layer + 1} · 步骤 ${inLayer.local + 1}/${g.steps.length} · ${g.steps[inLayer.local].title}`;
    }
    const tail = stepIdx - (layout.total - 3);
    if (tail === 0) return 'Final Norm';
    if (tail === 1) return 'Logits · Softmax';
    return 'Sample · 采样下一个词';
  }

  function updateCursorUI(): void {
    const ov = scene.getOverview();
    if (ov) ov.setLayerStates(layerStates());
    statusEl.textContent = `时间切片：已完成 ${cursor} / ${layout.total} 步${cursor < layout.total ? ' · 即将执行：' + describeStep(cursor) : ' · 已完成全部步骤'}`;
    floatingBar.classList.toggle('layer-mode', view === 'layer');
    labHint.style.display = view === 'layer' ? 'none' : '';
  }

  /** 跳转到“当前正在流转的数据”的位置（全局时间切片） */
  function jumpToCursor(): void {
    const step = cursor;
    const ov = scene.getOverview();
    if (step < layout.total) {
      const inLayer = layerOfStep(step);
      if (inLayer) {
        if (view !== 'layer' || layerIndex !== inLayer.layer || !currentGraph) {
          openLayer(inLayer.layer, true);
        } else {
          syncLayerCursor();
          renderInspector();
        }
        updateCursorUI();
        return;
      }
    }
    // 非层内步骤 → 整模型视角聚焦到对应舞台
    let stageId = 'sample';
    if (step === 0) stageId = 'tokenize';
    else if (step === 1) stageId = 'embed';
    else if (step === layout.total - 3) stageId = 'final';
    else if (step === layout.total - 2) stageId = 'logits';
    else if (step >= layout.total - 1) stageId = 'sample';
    if (view === 'layer') {
      view = 'overview';
      setLeftCollapsed(false);
      scene.overviewHome(false);
      if (currentLayerGraphObj) {
        const lg = currentLayerGraphObj;
        currentLayerGraphObj = null;
        void lg;
      }
    }
    const z = ov ? ov.stageZ(stageId) : 0;
    scene.focusOverviewAt(z);
    updateCursorUI();
    renderInspector();
  }

  function debugStep(): void {
    stopPlaying();
    if (cursor >= layout.total) {
      cursor = 1; // 从第一步开始重新调试（tokenize 完成，embed 待更新）
    } else {
      cursor += 1;
    }
    jumpToCursor();
  }

  function resetCursor(): void {
    stopPlaying();
    cursor = 0;
    jumpToCursor();
  }

  function stepLocal(delta: number): void {
    stopPlaying();
    if (view !== 'layer') return;
    setLocalCursor(localDone() + delta);
  }

  function togglePlay(): void {
    if (view !== 'layer' || !currentGraph) return;
    if (playing) {
      stopPlaying();
      renderInspector();
      return;
    }
    const count = currentGraph.steps.length;
    if (localDone() >= count) setLocalCursor(0);
    playing = true;
    renderInspector();
    playTimer = window.setInterval(() => {
      const cur = localDone();
      if (cur >= count) {
        stopPlaying();
        renderInspector();
        return;
      }
      setLocalCursor(cur + 1);
    }, 950);
  }

  // ---------------- events ----------------

  modelSelect.addEventListener('change', () => {
    preset = getPreset(modelSelect.value);
    view = 'overview';
    selectedNode = null;
    currentGraph = null;
    currentLayerGraphObj = null;
    setLeftCollapsed(false);
    rebuildForModel();
    scene.overviewHome(false);
    runFullPrefill();
    renderInspector();
  });

  root.querySelector('#btn-run')?.addEventListener('click', () => {
    if (view === 'layer') view = 'overview';
    tokenizeText();
    layout = computeLayout();
    refreshTokenChips();
    const ov = scene.getOverview();
    if (ov) ov.setLayerStates(layerStates());
    runFullPrefill();
    scene.overviewHome();
    renderInspector();
  });

  root.querySelector('#btn-next')?.addEventListener('click', () => sampleNextToken());
  root.querySelector('#btn-debug')?.addEventListener('click', () => debugStep());
  root.querySelector('#btn-debug-fab')?.addEventListener('click', () => debugStep());
  root.querySelector('#btn-reset-cursor')?.addEventListener('click', () => resetCursor());
  root.querySelector('#btn-reseed')?.addEventListener('click', () => {
    const newSeed = (Math.floor(Math.random() * 1e9) + 1) >>> 0;
    preset = getPreset(preset.id);
    preset.seed = newSeed;
    if (toyModel) toyModel.reseed(newSeed);
    runFullPrefill();
    if (view === 'layer') {
      openLayer(layerIndex, false);
    } else {
      scene.overviewHome(false);
    }
    renderInspector();
  });

  root.querySelector('#btn-home')?.addEventListener('click', () => {
    if (view === 'layer' && currentLayerGraphObj) {
      scene.focusLayerCamera(currentLayerGraphObj, layerWorldZ);
    } else {
      scene.overviewHome();
    }
  });
  root.querySelector('#btn-prev-layer')?.addEventListener('click', () => switchLayer(-1));
  root.querySelector('#btn-next-layer')?.addEventListener('click', () => switchLayer(1));
  root.querySelector('#btn-toggle-left')?.addEventListener('click', () => {
    labRoot.classList.toggle('left-collapsed');
  });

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

  function handlePick(ev: PickEvent): void {
    if (ev.kind === 'layer' && ev.layerIndex !== undefined) {
      openLayer(ev.layerIndex, true);
    } else if (ev.kind === 'node' && ev.nodeId) {
      selectNode(ev.nodeId);
    } else if (ev.kind === 'stage' && ev.stageId) {
      const ov = scene.getOverview();
      if (ov) scene.focusOverviewAt(ov.stageZ(ev.stageId));
      selectNode(null);
      renderInspector();
    }
  }

  // ---------------- inspector ----------------

  function renderInspector(): void {
    if (view === 'layer') renderLayerInspector();
    else renderOverviewInspector();
  }

  function renderOverviewInspector(): void {
    const activeInLayer = cursor < layout.total ? layerOfStep(cursor) : null;
    const nextDesc = cursor < layout.total ? describeStep(cursor) : '全部完成';
    const sampledBlock =
      preset.realCompute && toyResult
        ? `
        <div class="sampled-box">
          <div class="tok">${esc(toyResult.sampledPiece ?? '—')}</div>
          <div class="sub">采样下一个词 · id=${toyResult.sampledTokenId ?? '—'} · T=${temperature.toFixed(2)} · topK=${topK} · ${toyResult.elapsedMs.toFixed(1)} ms</div>
        </div>
        <div class="bar-list">
          ${toyResult.topK
            .slice(0, 8)
            .map((t) => `<div class="bar-row"><span class="lbl">${esc(t.piece)}</span><span class="bar-track"><span class="bar-fill" style="width:${Math.max(2, (t.prob / (toyResult!.topK[0]?.prob || 1)) * 100).toFixed(1)}%"></span></span><span class="pct">${(t.prob * 100).toFixed(1)}%</span></div>`)
            .join('')}
        </div>`
        : `<div class="kv-list"><div>本预设为架构演示：<b>不加载真实权重</b>，所有张量形状来自官方配置，数值为确定性合成示意。</div><div>切换到 <b>Toy-64</b> 可体验真实前向计算与采样。</div></div>`;

    inspectorEl.innerHTML = `
      <div class="inspect-title">${esc(preset.name)}</div>
      <p class="inspect-desc">${esc(preset.subtitle)}</p>
      <div class="stat-grid">
        <div class="stat-card"><div class="k">Tokens (T)</div><div class="v">${T}</div></div>
        <div class="stat-card"><div class="k">层数</div><div class="v">${preset.dims.nLayers}</div></div>
        <div class="stat-card"><div class="k">d_model</div><div class="v">${preset.dims.d}</div></div>
        <div class="stat-card"><div class="k">Debug 切片</div><div class="v">${cursor} / ${layout.total}</div></div>
      </div>
      <div class="kv-list">
        <div>当前时间切片即将执行：<b>${esc(nextDesc)}</b>${activeInLayer ? `（Layer ${activeInLayer.layer + 1}）` : ''}</div>
        <div>已更新步骤：<b>${cursor}</b> · 未更新步骤：<b>${layout.total - cursor}</b></div>
        <div>点击 3D 场景中的任意 <b>层</b> 可进入层内计算图（垂直机位、公式、形状、动画、残差）。</div>
      </div>
      ${sampledBlock}
      <div class="section-title">架构要点</div>
      <div class="kv-list">
        <div>归一化：<b>${esc(preset.arch.norm)}</b></div>
        <div>注意力：<b>${esc(preset.arch.attn)}</b></div>
        <div>FFN：<b>${esc(preset.arch.mlp)}</b></div>
        <div>位置编码：<b>${esc(preset.arch.pos)}</b></div>
      </div>
      <div class="section-title">资料来源</div>
      <div class="source-list">
        ${preset.sources.map((s) => `<a href="${esc(s.url)}" target="_blank" rel="noreferrer">${esc(s.label)}</a>`).join('')}
      </div>
    `;
  }

  function renderLayerInspector(): void {
    const g = currentGraph;
    if (!g) return;
    const kindInfo = preset.layerKindAt(layerIndex);
    const local = localDone();
    const count = g.steps.length;
    const activeStep = local < count ? g.steps[local] : null;
    const selNode = selectedNode ? g.nodes.find((n) => n.id === selectedNode) : null;

    const stepList = g.steps
      .map((st, i) => {
        let cls = 'step-item';
        if (i < local) cls += ' done';
        if (i === local) cls += ' active';
        return `<li class="${cls}" data-step="${i}"><span class="step-idx">${i + 1}</span><span class="step-title-text">${esc(st.title)}</span></li>`;
      })
      .join('');

    const formulas = activeStep
      ? activeStep.formulas.map((line) => `<div class="formula-line">${fmtFormulaLine(line)}</div>`).join('')
      : `<div class="hint">本层步骤已全部执行完成。点击任意步骤可回看公式与中间张量。</div>`;

    const outputs = activeStep
      ? activeStep.outputs
          .map((id) => {
            const n = g.nodes.find((x) => x.id === id);
            return n ? `<button class="sym-chip" data-sym="${esc(n.id)}">${esc(n.symbol)}</button> <span class="out-shape">[ ${esc(n.shape)} ]</span>` : '';
          })
          .join(' · ')
      : '—';
    const inputs = activeStep
      ? activeStep.inputs
          .map((id) => {
            const n = g.nodes.find((x) => x.id === id);
            return n ? `<button class="sym-chip" data-sym="${esc(n.id)}">${esc(n.symbol)}</button> <span class="out-shape">[ ${esc(n.shape)} ]</span>` : '';
          })
          .join(' · ')
      : '—';

    let nodeDetail = '';
    if (selNode) {
      const v = currentValues[selNode.id];
      let statsHtml = '';
      if (v) {
        const st = matrixStats(v.data);
        statsHtml = `<div class="stat-grid">
          <div class="stat-card"><div class="k">形状</div><div class="v">${esc(selNode.shape)}</div></div>
          <div class="stat-card"><div class="k">数值来源</div><div class="v">${v.real ? '真实计算' : '示意'}</div></div>
          <div class="stat-card"><div class="k">max |v|</div><div class="v">${st.maxAbs.toFixed(2)}</div></div>
          <div class="stat-card"><div class="k">min / max</div><div class="v">${st.min.toFixed(2)} / ${st.max.toFixed(2)}</div></div>
        </div>`;
        if (v.real && v.data.length <= 20000) {
          const arr = Array.from(v.data.subarray(0, Math.min(8, v.data.length))).map((x) => x.toFixed(2)).join(', ');
          statsHtml += `<div class="kv-list"><div>展示矩阵前 8 个值：<b>[${arr}]</b>（展示维度 ${v.rows}×${v.cols}）</div></div>`;
        }
      }
      nodeDetail = `
        <div class="section-title">选中张量</div>
        <div class="kv-list">
          <div><b>${esc(selNode.symbol)} · ${esc(selNode.label)}</b></div>
          <div>形状：<b>[ ${esc(selNode.shape)} ]</b></div>
          ${selNode.formula ? `<div>公式：<code>${esc(selNode.formula)}</code></div>` : ''}
        </div>
        ${statsHtml}
      `;
    }

    inspectorEl.innerHTML = `
      <div class="layer-head">
        <div>
          <div class="layer-title" id="layer-title">Layer ${layerIndex + 1} / ${preset.dims.nLayers}</div>
          <div class="layer-kind">${esc(kindInfo.label)} · ${esc(g.badge)}</div>
        </div>
        <button class="btn small" id="btn-back-overview" title="返回整模型">✕ 返回整模型</button>
      </div>
      <div class="layer-nav">
        <button class="btn small" id="btn-prev-layer-insp" ${layerIndex <= 0 ? 'disabled' : ''}>⬆ 上一层</button>
        <button class="btn small" id="btn-next-layer-insp" ${layerIndex >= preset.dims.nLayers - 1 ? 'disabled' : ''}>⬇ 下一层</button>
      </div>
      <p class="inspect-desc">${esc(g.description)}</p>

      <div class="play-bar">
        <button class="btn small" id="btn-prev-step" ${local <= 0 ? 'disabled' : ''}>⏮ 上一步</button>
        <button class="btn small primary" id="btn-play">${playing ? '⏸ 暂停' : '▶ 播放本层'}</button>
        <button class="btn small" id="btn-next-step" ${local >= count ? 'disabled' : ''}>下一步 ⏭</button>
        <span class="step-counter" id="step-counter">步骤 ${Math.min(local, count)} / ${count}${local < count ? '（即将执行第 ' + (local + 1) + ' 步）' : '（已完成）'}</span>
      </div>

      <ol class="step-list" id="step-list">${stepList}</ol>

      <div class="section-title">当前步骤 · 公式（点击公式里的符号高亮 3D 张量）</div>
      <div class="step-detail" id="formula-panel">
        ${activeStep ? `<div class="step-head"><b>${esc(activeStep.title)}</b></div><div class="step-desc">${esc(activeStep.description)}</div>` : `<div class="step-head"><b>本层已完成</b></div>`}
        <div class="formulas">${formulas}</div>
        ${activeStep ? `<div class="io-row"><span class="io-tag">输入</span> ${inputs}</div><div class="io-row"><span class="io-tag">输出</span> ${outputs}</div>` : ''}
        ${activeStep?.residual ? `<div class="residual-note">↗ 残差连接：<b>${esc(activeStep.residual.label)}</b>（从 <button class="sym-chip" data-sym="${esc(activeStep.residual.from)}">${esc(activeStep.residual.from)}</button> 绕过子层直接加到 <button class="sym-chip" data-sym="${esc(activeStep.residual.to)}">${esc(activeStep.residual.to)}</button>）</div>` : ''}
      </div>
      ${nodeDetail}
      <div class="hint">点击 3D 节点或公式里的符号 → 高亮并查看该张量；调试单步 / 播放可观察数据从输入到输出的逐算子流动。</div>
    `;

    // bindings
    inspectorEl.querySelector('#btn-back-overview')?.addEventListener('click', () => backToOverview());
    inspectorEl.querySelector('#btn-prev-layer-insp')?.addEventListener('click', () => switchLayer(-1));
    inspectorEl.querySelector('#btn-next-layer-insp')?.addEventListener('click', () => switchLayer(1));
    inspectorEl.querySelector('#btn-prev-step')?.addEventListener('click', () => stepLocal(-1));
    inspectorEl.querySelector('#btn-next-step')?.addEventListener('click', () => stepLocal(1));
    inspectorEl.querySelector('#btn-play')?.addEventListener('click', () => togglePlay());
    inspectorEl.querySelectorAll<HTMLElement>('.step-item').forEach((li) => {
      li.addEventListener('click', () => {
        stopPlaying();
        setLocalCursor(parseInt(li.dataset.step ?? '0', 10));
      });
    });
    inspectorEl.querySelectorAll<HTMLElement>('.sym-chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        const sym = chip.dataset.sym;
        if (sym) selectNode(sym === selectedNode ? null : sym);
      });
    });
  }

  // 测试/调试钩子（不影响正常使用）
  (window as unknown as { __lab?: unknown }).__lab = {
    openLayer,
    backToOverview,
    debugStep,
    resetCursor,
    switchLayer,
    getState: () => ({ preset: preset.id, T, cursor, total: layout.total, view, layerIndex, local: localDone(), selectedNode, graphSteps: currentGraph?.steps.length ?? 0 }),
    getCamera: () => ({ pos: scene.camera.position.toArray(), target: scene.controls.target.toArray() }),
    selectNode,
  };

  // ---------------- boot ----------------
  rebuildForModel();
  runFullPrefill();
  scene.overviewHome(false);
  renderInspector();
}
