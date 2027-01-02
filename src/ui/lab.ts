import { createDemoSpec } from '../model/spec';
import type { ModelSpec } from '../model/types';
import { ToyTransformer, sampleNext, topKFromProbs } from '../model/transformer';
import { createTokenizer, type Tokenizer } from '../model/tokenizer';
import { Rng } from '../model/rng';
import type { EncodedToken, RunResult } from '../model/types';
import { getPreset, PRESET_ORDER, type FormulaPart, type LayerGraphSpec, type ModelPreset } from '../model/architectures';
import { computeLayerValues, type NodeValues } from '../model/values';
import { buildGlossary, type GlossaryEntry } from '../model/enrich';
import { SAMPLING_STEPS } from '../model/sampling';
import { ALGOS, getAlgo, type AlgoSpec } from '../model/algos';
import { Stage3D, type PickEvent } from '../viz/scene';
import { Overview, type LayerState } from '../viz/overview';
import { LayerGraph } from '../viz/layerGraph';
import { AlgoView } from '../viz/algoView';
import { matrixStats, divergingCss } from '../viz/colors';
import { getDensity, getTextScale, getTextSpriteDebug, setDensity, setTextScale } from '../viz/textures';
import { supNum } from '../model/multihead';

function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function fmtFormulaLine(parts: FormulaPart[]): string {
  return parts
    .map((p) => {
      if (typeof p === 'string') return `<span class="f-text">${esc(p)}</span>`;
      if (p.weight) {
        return `<button class="sym-chip weight" data-weight="${esc(p.text)}" title="预训练固定权重：点击查看解释">${esc(p.text)}</button>`;
      }
      if (p.sym.startsWith('__')) return `<span class="f-var">${esc(p.text)}</span>`;
      return `<button class="sym-chip" data-sym="${esc(p.sym)}" title="点击高亮 3D 张量 ${esc(p.sym)}">${esc(p.text)}</button>`;
    })
    .join('');
}

const TAIL_IDS = ['final', 'logits', 'temperature', 'topk', 'softmax', 'sample', 'lookup'] as const;

interface GlobalLayout {
  layerStart: number[];
  layerCount: number[];
  total: number; // 2 + layers + 7
  samplingStart: number;
}

export function initLab(root: HTMLElement): void {
  const tokenizer: Tokenizer = createTokenizer();
  // 3D 文字大小 / 布局疏密设置（localStorage 记忆）
  const VIEW_SETTINGS_KEY = 'magicaihouse.view3d';
  try {
    const saved = JSON.parse(localStorage.getItem(VIEW_SETTINGS_KEY) || 'null');
    if (saved && typeof saved.textScale === 'number') setTextScale(saved.textScale);
    if (saved && typeof saved.density === 'number') setDensity(saved.density);
  } catch {
    /* ignore */
  }
  function saveViewSettings(): void {
    try {
      localStorage.setItem(VIEW_SETTINGS_KEY, JSON.stringify({ textScale: getTextScale(), density: getDensity() }));
    } catch {
      /* ignore */
    }
  }
  let rng = new Rng((Date.now() & 0xffffffff) >>> 0);
  let preset: ModelPreset = getPreset('toy');
  let toySpec: ModelSpec = createDemoSpec({ seed: preset.seed });
  let toyModel: ToyTransformer | null = new ToyTransformer(toySpec);

  let mode: 'model' | 'algo' = 'model';
  let selectedAlgo: AlgoSpec | null = null;
  let algoParams: Record<string, number> = {};
  let algoViewObj: AlgoView | null = null;

  let ids: number[] = [];
  let encodedTokens: EncodedToken[] = [];
  let T = 0;
  let toyResult: RunResult | null = null;
  let cursor = 0;
  let layout: GlobalLayout = { layerStart: [], layerCount: [], total: 0, samplingStart: 0 };

  let view: 'overview' | 'layer' = 'overview';
  let layerIndex = 0;
  let selectedNode: string | null = null;
  let currentGraph: LayerGraphSpec | null = null;
  let currentValues: Record<string, NodeValues> = {};
  let currentLayerGraphObj: LayerGraph | null = null;
  let layerWorldZ = 0;
  let showWeights = true;
  let multiHead = false;

  let playing = false;
  let playTimer: number | null = null;
  let autoPlay = false;
  let autoTimer: number | null = null;
  let pausedRun = false;
  let speedMs = 320;

  let temperature = 1.0;
  let topK = 8;

  root.innerHTML = `
    <div class="lab" id="lab-root">
      <div id="canvas-wrap"></div>
      <button class="fab-toggle" id="btn-toggle-left" title="显示/隐藏控制台">☰</button>
      <div class="float-ball" id="btn-layers-ball" title="图层控制（可拖动）：点开配置 多头模式 / 固定权重矩阵"><span class="fb-ico">🧩</span><span>图层</span></div>
      <div class="layer-popover" id="layer-popover">
        <div class="lp-title">图层与 3D 显示 <span class="lp-sub">拖动左侧悬浮球可移动</span></div>
        <label class="lp-row"><input type="checkbox" id="chk-multihead" /><span class="lp-name">多头模式</span><em>把 Q/K/V/注意力按头拆开，并拆开固定权重 W_Q/W_K/W_V/W_O 的头块</em></label>
        <label class="lp-row"><input type="checkbox" id="chk-weights" /><span class="lp-name">固定权重矩阵</span><em>橙色图层：W_Q / W_K / W_V / W_O / W₁ / W₂…（预训练后固定）</em></label>
        <div class="lp-sep"></div>
        <div class="lp-section">3D 文字大小与疏密（可调 · 自动记忆）</div>
        <div class="lp-slider"><label for="rng-text-scale">字号</label><input type="range" id="rng-text-scale" min="0.6" max="2.0" step="0.05" value="1" /><span id="text-scale-val">100%</span></div>
        <div class="lp-slider"><label for="rng-density">疏密</label><input type="range" id="rng-density" min="0.75" max="1.35" step="0.05" value="1" /><span id="density-val">100%</span></div>
        <div class="lp-hint">字号：3D 空间全部文字统一放大/缩小（含节点名、形状、权重、说明）。疏密：节点/层间距与总览标签数量（松↔紧）。松手后按新间距重排。</div>
      </div>
      <button class="fab-toggle right-toggle" id="btn-toggle-right" title="显示/隐藏详情面板">ℹ️ 详情</button>

      <aside class="lab-panel left" id="lab-left">
        <button class="drawer-close left-close" id="btn-close-left" title="关闭控制台">✕</button>
        <div class="panel-title">选择模型 / 原理算法</div>
        <select id="model-select" class="model-select"></select>
        <div class="model-sub" id="model-sub"></div>
        <div class="model-badges" id="model-badges"></div>

        <div class="token-zone" id="token-zone">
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

          <div class="section-title">播放速度 & 采样设置</div>
          <div class="slider-row"><label>播放速度</label><input id="speed" type="range" min="60" max="1600" step="20" value="${speedMs}" /><span class="val" id="speed-val">${speedMs}ms</span></div>
          <div class="slider-row"><label>Temperature</label><input id="temp" type="range" min="0.1" max="2" step="0.05" value="${temperature}" /><span class="val" id="temp-val">${temperature.toFixed(2)}</span></div>
          <div class="slider-row"><label>Top-K</label><input id="topk" type="range" min="1" max="30" step="1" value="${topK}" /><span class="val" id="topk-val">${topK}</span></div>
        </div>
        <div class="algo-only-hint" id="algo-only-hint">当前是独立的「原理 / 算法」演示：不涉及 Token 序列，左侧 Token 相关操作已置灰。右侧检视器可调参数并查看公式与意义。</div>

        <div class="section-title">模型配置</div>
        <div class="kv-list" id="model-info"></div>
      </aside>

      <aside class="lab-panel right" id="lab-right">
        <button class="drawer-close" id="btn-close-right" title="关闭详情">✕</button>
        <div class="panel-title">检视器 Inspector</div>
        <div id="inspector"></div>
      </aside>

      <div class="lab-floating" id="floating-bar">
        <div class="progress-wrap" id="progress-wrap">
          <div class="progress-track"><div class="progress-fill" id="progress-fill"></div></div>
          <span class="progress-text" id="progress-text">0 / 0</span>
        </div>
        <button class="fab red" id="btn-pause-run" title="暂停自动推理">⏸ 暂停</button>
        <button class="fab green" id="btn-resume-run" title="继续自动推理">▶ 继续</button>
        <button class="fab" id="btn-prev-global" title="上一步">⏮ 上一步</button>
        <button class="fab" id="btn-next-global" title="下一步">下一步 ⏭</button>
        <button class="fab debug-fab" id="btn-debug-fab" title="Debug 单步：执行下一个算子并跳转到正在流转的位置">🐞 Debug 单步</button>
        <button class="fab" id="btn-home" title="回到默认视角">🏠 回到默认视角</button>
        <button class="fab layer-only" id="btn-prev-layer" title="上一层">⬆ 上一层</button>
        <button class="fab layer-only" id="btn-next-layer" title="下一层">⬇ 下一层</button>
      </div>
      <div class="lab-hint" id="lab-hint">拖拽旋转 · 滚轮缩放 · 右键平移 · 点击层进入计算图</div>

      <div class="modal-backdrop" id="modal-backdrop">
        <div class="modal" id="modal">
          <div class="modal-head">
            <div class="modal-title" id="modal-title"></div>
            <button class="modal-close" id="btn-close-modal" title="关闭">✕ 关闭</button>
          </div>
          <div class="modal-body" id="modal-body"></div>
        </div>
      </div>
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
  const progressFill = root.querySelector('#progress-fill') as HTMLElement;
  const progressText = root.querySelector('#progress-text') as HTMLElement;
  const chkMultihead = root.querySelector('#chk-multihead') as HTMLInputElement;
  const chkWeights = root.querySelector('#chk-weights') as HTMLInputElement;
  const layerPopover = root.querySelector('#layer-popover') as HTMLElement;
  const rngTextScale = root.querySelector('#rng-text-scale') as HTMLInputElement;
  const rngDensity = root.querySelector('#rng-density') as HTMLInputElement;
  const textScaleValEl = root.querySelector('#text-scale-val') as HTMLElement;
  const densityValEl = root.querySelector('#density-val') as HTMLElement;

  function syncViewSliderUI(): void {
    rngTextScale.value = String(getTextScale());
    rngDensity.value = String(getDensity());
    textScaleValEl.textContent = `${Math.round(getTextScale() * 100)}%`;
    densityValEl.textContent = `${Math.round(getDensity() * 100)}%`;
  }

  /** 疏密变化 → 按新间距重新排版当前 3D 视图（保持当前模式与步骤） */
  function applyLayoutRebuild(): void {
    if (mode === 'algo') {
      buildAlgoView();
      return;
    }
    if (view === 'layer') {
      openLayer(layerIndex, false);
      return;
    }
    rebuildOverview();
    const ov = scene.getOverview();
    if (ov && toyResult && preset.realCompute) ov.setToyResult(toyResult);
    refreshTokenChips();
    updateCursorUI();
    scene.overviewHome(false);
  }

  rngTextScale.addEventListener('input', () => {
    const v = setTextScale(parseFloat(rngTextScale.value));
    textScaleValEl.textContent = `${Math.round(v * 100)}%`;
    saveViewSettings();
  });
  rngTextScale.addEventListener('dblclick', () => {
    const v = setTextScale(1);
    textScaleValEl.textContent = `${Math.round(v * 100)}%`;
    syncViewSliderUI();
    saveViewSettings();
  });
  rngDensity.addEventListener('input', () => {
    const v = setDensity(parseFloat(rngDensity.value));
    densityValEl.textContent = `${Math.round(v * 100)}%`;
  });
  rngDensity.addEventListener('change', () => {
    setDensity(parseFloat(rngDensity.value));
    syncViewSliderUI();
    saveViewSettings();
    applyLayoutRebuild();
  });
  syncViewSliderUI();

  // 分组下拉：模型 + 原理/算法
  const modelOpts = PRESET_ORDER.map((id) => {
    const p = getPreset(id);
    return `<option value="${id}">${esc(p.name)}</option>`;
  }).join('');
  const algoOpts = ALGOS.map((a) => `<option value="algo:${a.id}">${esc(a.name)} · ${esc(a.tag)}</option>`).join('');
  modelSelect.innerHTML = `<optgroup label="🧠 模型架构（完整推理链路）">${modelOpts}</optgroup><optgroup label="📐 原理 / 算法（独立 3D 演示）">${algoOpts}</optgroup>`;

  const scene = new Stage3D(canvasWrap, {
    onPick: (ev: PickEvent) => handlePick(ev),
  });

  // ---------------- helpers ----------------

  function setLeftCollapsed(collapsed: boolean): void {
    labRoot.classList.toggle('left-collapsed', collapsed);
  }

  function stopLayerPlaying(): void {
    playing = false;
    if (playTimer !== null) {
      window.clearInterval(playTimer);
      playTimer = null;
    }
  }

  function stopAutoPlay(keepPausedFlag = true): void {
    autoPlay = false;
    if (autoTimer !== null) {
      window.clearInterval(autoTimer);
      autoTimer = null;
    }
    if (keepPausedFlag) pausedRun = cursor > 0 && cursor < layout.total;
  }

  function computeLayout(): GlobalLayout {
    const layerStart: number[] = [];
    const layerCount: number[] = [];
    let c = 2;
    for (let i = 0; i < preset.dims.nLayers; i++) {
      layerStart.push(c);
      const kind = preset.layerKindAt(i).kind;
      const g = preset.layerGraph(kind, Math.max(1, T));
      layerCount.push(g.steps.length);
      c += g.steps.length;
    }
    return { layerStart, layerCount, total: c + SAMPLING_STEPS.length, samplingStart: c };
  }

  function layerOfStep(step: number): { layer: number; local: number } | null {
    for (let i = 0; i < layout.layerStart.length; i++) {
      const s = layout.layerStart[i];
      const e = s + layout.layerCount[i];
      if (step >= s && step < e) return { layer: i, local: step - s };
    }
    return null;
  }

  function stepStageId(step: number): string | null {
    if (step === 0) return 'tokenize';
    if (step === 1) return 'embed';
    if (step >= layout.samplingStart && step < layout.total) return TAIL_IDS[step - layout.samplingStart];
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
        const ov2 = scene.getOverview();
        if (ov2) scene.focusOverviewAt(ov2.stageZ(stageId), stageId);
        // 点击阶段也同步跳到该阶段对应步骤（近似：置 cursor 为该 stage 的步骤）
        selectNode(null);
        renderInspector();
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
    stopLayerPlaying();
    stopAutoPlay(false);
    pausedRun = false;
    toySpec = createDemoSpec({
      seed: preset.seed,
      dModel: preset.dims.d,
      nLayers: preset.dims.nLayers,
      nHeads: preset.dims.nHeads,
      dMlp: preset.dims.dFF,
      maxSeq: preset.dims.maxSeq,
      vocabSize: preset.dims.vocab,
    });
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
      ? `输入文本 → 分词 → Embedding → ${preset.dims.nLayers} 层 Block → Final Norm → Logits → Temperature → Top-K → Softmax → Sample → Lookup。最多 ${preset.dims.maxSeq} 个 Token。`
      : `输入文本仅用于确定 Token 数 T=${T}；本预设为架构计算图演示（形状按真实配置，数值为确定性示意，不加载真实权重）。`;
    updateCursorUI();
  }

  function runFullPrefill(): void {
    stopLayerPlaying();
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
    } else {
      toyResult = null;
    }
    cursor = layout.total;
    if (mode === 'model') {
      if (view === 'layer') openLayer(layerIndex, false);
      else updateCursorUI();
    }
  }

  function sampleNextToken(): void {
    stopAutoPlay(false);
    stopLayerPlaying();
    if (preset.realCompute && toyModel && toyResult) {
      ids.push(toyResult.sampledTokenId ?? 0);
      if (ids.length > preset.dims.maxSeq) ids = ids.slice(ids.length - preset.dims.maxSeq);
      encodedTokens = ids.map((id) => ({ id, piece: tokenizer.piece(id), text: tokenizer.piece(id), bytes: [], kind: id < 256 ? 'byte' : 'subword' }));
      layout = computeLayout();
    } else {
      const id = rng.int(preset.dims.vocab);
      ids.push(id);
      if (ids.length > preset.dims.maxSeq) ids = ids.slice(ids.length - preset.dims.maxSeq);
      encodedTokens = ids.map((i) => ({ id: i, piece: tokenizer.piece(i), text: tokenizer.piece(i), bytes: [], kind: 'subword' }));
      layout = computeLayout();
    }
    refreshTokenChips();
    runFullPrefill();
    renderInspector();
  }

  // ---------------- layer detail ----------------

  function openLayer(idx: number, animate = true): void {
    if (mode !== 'model') return;
    stopLayerPlaying();
    const n = preset.dims.nLayers;
    layerIndex = Math.max(0, Math.min(n - 1, idx));
    const kindInfo = preset.layerKindAt(layerIndex);
    currentGraph = preset.layerGraph(kindInfo.kind, Math.max(1, T));
    const trace = preset.realCompute && toyResult ? toyResult.layers[layerIndex] ?? null : null;
    currentValues = computeLayerValues(preset, currentGraph, trace, Math.max(1, T), layerIndex);
    const lg = new LayerGraph(
      currentGraph,
      currentValues,
      { onSelectNode: (nodeId) => selectNode(nodeId) },
      {
        showWeights,
        multiHead,
        multiHeadCfg: { nHeads: preset.dims.nHeads, nKvHeads: preset.dims.nKvHeads, dModel: preset.dims.d, dHead: preset.dims.dHead },
      },
    );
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
    stopLayerPlaying();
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
    pausedRun = false;
    syncLayerCursor();
    renderInspector();
    updateCursorUI();
  }

  function selectNode(nodeId: string | null): void {
    selectedNode = nodeId;
    if (currentLayerGraphObj) currentLayerGraphObj.setSelected(nodeId);
    renderInspector();
  }

  // ---------------- cursor / debug / autoplay ----------------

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
    const i = stepIdx - layout.samplingStart;
    return `采样阶段 · 步骤 ${i + 1}/${SAMPLING_STEPS.length} · ${SAMPLING_STEPS[i].title}`;
  }

  function updateCursorUI(): void {
    const ov = scene.getOverview();
    if (ov) {
      if (mode === 'model') {
        ov.setLayerStates(layerStates());
        const sid = cursor < layout.total ? stepStageId(Math.min(cursor, layout.total - 1)) : null;
        ov.setActiveStage(sid && !sid.startsWith('tokenize') && !sid.startsWith('embed') ? sid : null);
      }
    }
    if (mode === 'model') {
      statusEl.textContent = `时间切片：已完成 ${cursor} / ${layout.total} 步${cursor < layout.total ? ' · 即将执行：' + describeStep(cursor) : ' · 已完成全部步骤'}`;
      const pct = layout.total > 0 ? (cursor / layout.total) * 100 : 0;
      progressFill.style.width = `${pct.toFixed(1)}%`;
      progressText.textContent = `单次前向进度 ${cursor} / ${layout.total}（${pct.toFixed(0)}%）`;
    }
    floatingBar.classList.toggle('layer-mode', view === 'layer' && mode === 'model');
    labRoot.classList.toggle('algo-mode', mode === 'algo');
    labRoot.classList.toggle('playing', autoPlay);
    labHint.style.display = view === 'layer' || mode === 'algo' ? 'none' : '';
    (root.querySelector('#btn-pause-run') as HTMLElement).style.display = autoPlay ? '' : 'none';
    (root.querySelector('#btn-resume-run') as HTMLElement).style.display = !autoPlay && pausedRun ? '' : 'none';
  }

  function jumpToCursor(): void {
    if (mode !== 'model') return;
    const step = cursor;
    const ov = scene.getOverview();
    const inLayer = step < layout.total ? layerOfStep(step) : null;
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
    const sid = stepStageId(Math.min(step, layout.total - 1)) ?? 'lookup';
    if (view === 'layer') {
      view = 'overview';
      setLeftCollapsed(false);
      scene.overviewHome(false);
    }
    if (ov) scene.focusOverviewAt(ov.stageZ(sid), sid);
    updateCursorUI();
    renderInspector();
  }

  function followAutoplayCursor(): void {
    const step = Math.max(0, Math.min(cursor, layout.total - 1));
    const inLayer = layerOfStep(step);
    const ov = scene.getOverview();
    if (inLayer) {
      if (view !== 'layer' || layerIndex !== inLayer.layer || !currentGraph) {
        openLayer(inLayer.layer, true);
      } else {
        syncLayerCursor();
        renderInspector();
      }
      return;
    }
    const sid = stepStageId(step) ?? 'lookup';
    if (view === 'layer') {
      view = 'overview';
      setLeftCollapsed(false);
      scene.overviewHome(false);
    }
    if (ov) scene.focusOverviewAt(ov.stageZ(sid), sid);
    renderInspector();
  }

  function startAutoplay(fromStart: boolean): void {
    if (mode !== 'model') return;
    stopLayerPlaying();
    if (autoTimer !== null) window.clearInterval(autoTimer);
    if (fromStart) cursor = 0;
    autoPlay = true;
    pausedRun = false;
    view = 'overview';
    selectedNode = null;
    setLeftCollapsed(false);
    scene.overviewHome(false);
    updateCursorUI();
    renderInspector();
    const tickFn = () => {
      if (!autoPlay) return;
      if (cursor >= layout.total) {
        stopAutoPlay(false);
        pausedRun = false;
        scene.overviewHome();
        updateCursorUI();
        renderInspector();
        return;
      }
      cursor += 1;
      followAutoplayCursor();
      updateCursorUI();
      if (cursor >= layout.total) {
        stopAutoPlay(false);
        pausedRun = false;
        scene.overviewHome();
        updateCursorUI();
        renderInspector();
      }
    };
    autoTimer = window.setInterval(tickFn, speedMs);
    window.setTimeout(tickFn, Math.min(120, speedMs));
  }

  function pauseAutoplay(): void {
    if (!autoPlay) return;
    stopAutoPlay(true);
    updateCursorUI();
    renderInspector();
  }

  function resumeAutoplay(): void {
    if (autoPlay || !pausedRun) return;
    startAutoplay(false);
  }

  function debugStep(): void {
    if (mode !== 'model') return;
    stopAutoPlay(false);
    stopLayerPlaying();
    if (cursor >= layout.total) cursor = 1;
    else cursor += 1;
    pausedRun = false;
    jumpToCursor();
  }

  function resetCursor(): void {
    if (mode !== 'model') return;
    stopAutoPlay(false);
    stopLayerPlaying();
    cursor = 0;
    pausedRun = false;
    jumpToCursor();
  }

  function stepGlobal(delta: number): void {
    if (mode !== 'model') return;
    stopAutoPlay(false);
    stopLayerPlaying();
    cursor = Math.max(0, Math.min(layout.total, cursor + delta));
    pausedRun = false;
    jumpToCursor();
  }

  function stepLocal(delta: number): void {
    if (view !== 'layer') return;
    stopLayerPlaying();
    stopAutoPlay(false);
    setLocalCursor(localDone() + delta);
  }

  function toggleLayerPlay(): void {
    if (view !== 'layer' || !currentGraph) return;
    if (playing) {
      stopLayerPlaying();
      renderInspector();
      return;
    }
    stopAutoPlay(false);
    const count = currentGraph.steps.length;
    if (localDone() >= count) setLocalCursor(0);
    playing = true;
    renderInspector();
    playTimer = window.setInterval(() => {
      const cur = localDone();
      if (cur >= count) {
        stopLayerPlaying();
        renderInspector();
        return;
      }
      setLocalCursor(cur + 1);
    }, 950);
  }

  // ---------------- algorithm mode ----------------

  function enterAlgo(algoId: string): void {
    stopAutoPlay(false);
    stopLayerPlaying();
    mode = 'algo';
    view = 'overview';
    selectedAlgo = getAlgo(algoId);
    algoParams = {};
    for (const p of selectedAlgo.params) algoParams[p.key] = p.default;
    setLeftCollapsed(false);
    modelSubEl.textContent = selectedAlgo.description;
    modelBadgesEl.innerHTML = `<span class="badge arch">📐 独立算法演示（不涉及 Token）</span><span class="badge">${esc(selectedAlgo.tag)}</span>`;
    modelInfoEl.innerHTML = `
      <div><b>${esc(selectedAlgo.name)}</b>（${esc(selectedAlgo.en)}）</div>
      <div>公式：</div>
      ${selectedAlgo.formulas.map((f) => `<div style="color:#7dd3fc">${esc(f)}</div>`).join('')}
      <div style="color:#64748b;margin-top:4px">在右侧检视器拖动参数可实时重绘 3D 场景。</div>
    `;
    buildAlgoView();
    renderInspector();
    updateCursorUI();
  }

  function buildAlgoView(): void {
    if (!selectedAlgo) return;
    if (algoViewObj) {
      algoViewObj.dispose();
      algoViewObj = null;
    }
    algoViewObj = new AlgoView(selectedAlgo, algoParams);
    scene.showAlgo(algoViewObj);
  }

  function exitAlgo(): void {
    if (algoViewObj) {
      algoViewObj.dispose();
      algoViewObj = null;
    }
    scene.hideAlgo();
    mode = 'model';
    selectedAlgo = null;
    view = 'overview';
    setLeftCollapsed(false);
    scene.overviewHome(false);
    renderInspector();
    updateCursorUI();
  }

  // ---------------- modal / glossary ----------------

  const modalBackdrop = root.querySelector('#modal-backdrop') as HTMLElement;
  const modalTitle = root.querySelector('#modal-title') as HTMLElement;
  const modalBody = root.querySelector('#modal-body') as HTMLElement;

  function showModal(titleHtml: string, bodyHtml: string): void {
    modalTitle.innerHTML = titleHtml;
    modalBody.innerHTML = bodyHtml;
    modalBackdrop.classList.add('open');
  }
  function closeModal(): void {
    modalBackdrop.classList.remove('open');
  }
  root.querySelector('#btn-close-modal')?.addEventListener('click', closeModal);
  modalBackdrop.addEventListener('click', (ev) => {
    if (ev.target === modalBackdrop) closeModal();
  });
  window.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') closeModal();
  });

  function openTensorModal(nodeId: string): void {
    const node = currentGraph?.nodes.find((n) => n.id === nodeId);
    const vals = currentValues[nodeId];
    if (!node || !vals) return;
    const src = vals.full ?? { rows: vals.rows, cols: vals.cols, data: vals.data };
    const maxR = Math.min(src.rows, 128);
    const maxC = Math.min(src.cols, 64);
    let maxAbs = 1e-6;
    for (let i = 0; i < src.data.length; i++) maxAbs = Math.max(maxAbs, Math.abs(src.data[i]));
    const roleBadge =
      node.role === 'input'
        ? '<span class="badge good">输入张量（动态）</span>'
        : node.role === 'output'
          ? '<span class="badge pink">输出张量（动态）</span>'
          : '<span class="badge arch">动态激活（计算产生）</span>';
    let table = '<table class="tensor-table"><thead><tr><th>#</th>';
    for (let c = 0; c < maxC; c++) table += `<th>${c}</th>`;
    table += '</tr></thead><tbody>';
    for (let r = 0; r < maxR; r++) {
      table += `<tr><th>${r}</th>`;
      for (let c = 0; c < maxC; c++) {
        const v = src.data[r * src.cols + c] ?? 0;
        const norm = v / maxAbs;
        const bg = divergingCss(norm, 0.9);
        const fg = Math.abs(norm) > 0.55 ? '#04121f' : '#e2e8f0';
        const txt = Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) < 0.005 ? '0' : v.toFixed(2);
        table += `<td style="background:${bg};color:${fg}">${txt}</td>`;
      }
      table += '</tr>';
    }
    table += '</tbody></table>';
    const truncated = src.rows > maxR || src.cols > maxC;
    const note = vals.full
      ? `完整张量：${src.rows} × ${src.cols} = ${src.rows * src.cols} 个元素（真实前向计算数值）`
      : `大模型预设：展示降采样采样矩阵 ${src.rows} × ${src.cols}（真实形状 [ ${node.shape} ]；数值为确定性示意，不加载真实权重）`;
    showModal(
      `<span class="sym-big">${esc(node.symbol)}</span> · ${esc(node.label)} <span class="shape-pill">[ ${esc(node.shape)} ]</span> ${roleBadge}`,
      `
      <div class="hint" style="margin-bottom:10px">${note}${truncated ? ` · 仅显示前 ${maxR} 行 × ${maxC} 列` : ''}</div>
      <div class="tensor-legend"><span style="background:${divergingCss(-0.8, 0.9)};color:#04121f">负值</span><span style="background:${divergingCss(0, 0.9)}">0</span><span style="background:${divergingCss(0.8, 0.9)};color:#04121f">正值</span> · 颜色深浅 = 数值大小（相对 max|v|=${maxAbs.toFixed(2)}）</div>
      <div class="tensor-scroll">${table}</div>
      ${node.origin ? `<div class="origin-box"><b>形状来源：</b>${esc(node.origin)}</div>` : ''}
      `,
    );
  }

  function glossaryForPreset(): GlossaryEntry[] {
    return buildGlossary(preset.dims, Math.max(1, T));
  }

  function showGlossaryPopup(term?: string): void {
    const all = glossaryForPreset();
    let entries = all;
    if (term) {
      const t = term.replace(/^weight:/, '');
      entries = all.filter((e) => e.term === t || e.term.includes(t) || t.includes(e.term.split(' ')[0]));
      if (entries.length === 0) {
        // 权重符号归到 W_* 条目
        const generic = all.find((e) => e.term === 'W_*');
        entries = generic ? [{ ...generic, name: `${t} · ${generic.name}`, desc: `${t}：${generic.desc}` }] : all;
      }
    }
    const html = entries
      .map((e) => `<div class="glossary-item"><div class="glossary-term">${esc(e.term)} <span>${esc(e.name)}</span></div><div class="glossary-desc">${esc(e.desc)}</div></div>`)
      .join('');
    showModal('📖 符号解释（公式与形状中出现的符号）', `<div class="glossary-list">${html}</div>`);
  }

  /** 多头解释弹窗：直接回答「H=4 哪来的」「为什么固定权重只有一个 W_Q」 */
  function showMultiHeadHelp(): void {
    const dm = preset.dims.d;
    const H = preset.dims.nHeads;
    const Hkv = preset.dims.nKvHeads;
    const dh = preset.dims.dHead;
    const qDim = H * dh;
    const kvDim = Hkv * dh;
    const colors = ['#38bdf8', '#a78bfa', '#f472b6', '#fbbf24', '#34d399', '#f97316', '#e879f9', '#2dd4bf'];
    const qBlocks = Array.from({ length: Math.min(H, 8) }, (_, i) => {
      const col = colors[i % colors.length];
      return `<div class="mh-block" style="border-color:${col}">
        <div class="mh-block-title" style="color:${col}">W_Q${supNum(i)}</div>
        <div class="mh-block-shape">[ ${dm} × ${dh} ]</div>
        <div class="mh-block-sub">第 ${i} 个头的列块<br/>Q_${i} = X · W_Q${supNum(i)}</div>
      </div>`;
    }).join('');
    const kvNote =
      Hkv < H
        ? `<div class="mh-eq">④ GQA（本模型）：W_K / W_V 是 1 个 [${dm} × ${kvDim}] 矩阵 = <b>${Hkv} 个 KV 头列块</b>（每块 [${dm} × ${dh}]）；每 <b>${H / Hkv}</b> 个 Q 头共享 1 个 KV 头的列块（Q[0..${H / Hkv - 1}] → KV 0，Q[${H / Hkv}..${2 * (H / Hkv) - 1}] → KV 1 …）。共享只发生在同一组内。</div>`
        : `<div class="mh-eq">④ K / V 同理：W_K、W_V 也是 1 个 [${dm} × ${H * dh}] 矩阵横向切成 <b>${H} 个列块</b>（每块 [${dm} × ${dh}]），第 h 个头用 W_K^h / W_V^h。</div>`;
    const rows = [
      { name: 'Toy-64（本实验室）', d: 64, h: 4, hd: 16, note: '为演示清晰手动设 4 头' },
      { name: 'GPT-2 (124M)', d: 768, h: 12, hd: 64, note: '官方 config n_head=12' },
      { name: 'Qwen2.5-7B', d: 3584, h: 28, hd: 128, note: 'GQA：28 Q 头 / 4 KV 头' },
      { name: 'DeepSeek-V3', d: 7168, h: 128, hd: 192, note: 'MLA：128 头' },
    ]
      .map((r) => `<tr><td>${esc(r.name)}</td><td>${r.d}</td><td><b>${r.h}</b></td><td>${r.hd}</td><td>${esc(r.note)}</td></tr>`)
      .join('');
    showModal(
      `🎯 多头注意力：H=${H} 怎么来？为什么固定权重只有一个 W_Q？`,
      `
      <div class="mh-sec"><b>① H=${H} 是手动配置的超参数（n_heads），不是算出来的</b></div>
      <div class="kv-list">
        <div>本预设：<b>d = ${dm}</b>，<b>n_heads = H = ${H}</b>，<b>d_head = d / H = ${dm} / ${H} = ${dh}</b>（模型配置里的三个数，设计者按经验选定）。</div>
        <div>唯一硬约束：<b>d = H × d_head</b>（要整除）；常见做法是先定 d_head（64 或 128），再让 H = d / d_head。<b>H 不是从数据学出来的、也不是公式推出来的。</b></div>
        <div>Toy-64 取 H=4 只是因为 d=64、d_head=16，演示时每个头的矩阵看得清；改成 H=8 每头就是 8 维——只改配置即可。</div>
        <div>所以「为什么是 4」= 本预设配置 <code>dims.nHeads = 4</code>；真实模型各有自己的配置：</div>
      </div>
      <table class="mh-table"><thead><tr><th>模型</th><th>d_model</th><th>n_heads</th><th>d_head</th><th>说明</th></tr></thead><tbody>${rows}</tbody></table>

      <div class="mh-sec"><b>② 为什么固定权重只有一个 W_Q？4 个头用同一个矩阵吗？——不是共用！</b></div>
      <div class="kv-list">
        <div><b>不是 ${H} 个头共用同一个矩阵！</b> W_Q 是 1 个 [${dm} × ${qDim}] 大矩阵，它本身就是 ${H} 个头子矩阵横向拼接：W_Q = [ W_Q⁰ | W_Q¹ | … | W_Q${supNum(H - 1)} ]，每块 [${dm} × ${dh}]。</div>
        <div>第 h 个头<b>只用第 h 段列块</b>：<code>Q_h = X · W_Q^h</code> → [T × ${dh}]；${H} 个头合起来就是 [T × ${H} × ${dh}]。</div>
        <div><b>输入 X 共享、参数不共享</b>（同一份 Norm 后的隐状态送进所有头）；每个头有自己独立的参数（各自那段列块），不是共用同一个矩阵。</div>
        <div>3D 图里把 W_Q 画成 1 个矩阵是存储/计算习惯：一次大矩阵乘 <code>Q = X · W_Q</code> 得到 [T × ${qDim}]，再 reshape/转置成 [T × ${H} × ${dh}] 拆头——与逐头算 <code>X · W_Q^h</code> <b>完全等价</b>（分块矩阵乘法）。</div>
      </div>
      <div class="mh-grid">${qBlocks}</div>
      <div class="mh-eq">W_Q = [ W_Q⁰ | W_Q¹ | … | W_Q${supNum(H - 1)} ] &nbsp;&nbsp;⇒&nbsp;&nbsp; X · W_Q = [ X·W_Q⁰ | X·W_Q¹ | … | X·W_Q${supNum(H - 1)} ] = [ Q₀ | Q₁ | … | Q${supNum(H - 1)} ]</div>
      ${kvNote}
      <div class="mh-eq">⑤ W_O 则相反，是<b>纵向堆叠</b>：W_O = [ W_O⁰ ; … ; W_O${supNum(H - 1)} ] ∈ [${qDim} × ${dm}]，每块 [${dh} × ${dm}]；<b>A_out = Σ_h O_h · W_O^h</b>（每个头先各自投影回 ${dm} 维再相加，跨头混合后写回残差流）。</div>
      <div class="hint" style="margin-top:10px">在实验室里验证：点「图层」悬浮球 → 勾选「多头模式」。场景顶部有同样结论的说明，底部橙色固定权重会被按头拆成彩色块（W_Q/W_K/W_V 的列块、W_O 的行块），点彩色块可看符号解释。</div>
      `,
    );
  }

  // ---------------- events ----------------

  modelSelect.addEventListener('change', () => {
    const v = modelSelect.value;
    if (v.startsWith('algo:')) {
      enterAlgo(v.slice('algo:'.length));
      return;
    }
    if (mode === 'algo') {
      if (algoViewObj) {
        algoViewObj.dispose();
        algoViewObj = null;
      }
      selectedAlgo = null;
      mode = 'model';
      scene.hideAlgo();
    }
    preset = getPreset(v);
    view = 'overview';
    selectedNode = null;
    currentGraph = null;
    currentLayerGraphObj = null;
    setLeftCollapsed(false);
    rebuildForModel();
    scene.overviewHome(false);
    runFullPrefill();
    renderInspector();
    updateCursorUI();
  });

  root.querySelector('#btn-run')?.addEventListener('click', () => {
    if (mode !== 'model') return;
    tokenizeText();
    layout = computeLayout();
    refreshTokenChips();
    runFullPrefill(); // 预计算完整前向（包含采样），随后从第 0 步开始自动逐步点亮
    startAutoplay(true);
  });

  root.querySelector('#btn-next')?.addEventListener('click', () => sampleNextToken());
  root.querySelector('#btn-debug')?.addEventListener('click', () => debugStep());
  root.querySelector('#btn-debug-fab')?.addEventListener('click', () => debugStep());
  root.querySelector('#btn-reset-cursor')?.addEventListener('click', () => resetCursor());
  root.querySelector('#btn-reseed')?.addEventListener('click', () => {
    if (mode !== 'model') return;
    const newSeed = (Math.floor(Math.random() * 1e9) + 1) >>> 0;
    preset = getPreset(preset.id);
    preset.seed = newSeed;
    if (toyModel) toyModel.reseed(newSeed);
    runFullPrefill();
    if (view === 'layer') openLayer(layerIndex, false);
    else scene.overviewHome(false);
    renderInspector();
    updateCursorUI();
  });

  root.querySelector('#btn-pause-run')?.addEventListener('click', () => pauseAutoplay());
  root.querySelector('#btn-resume-run')?.addEventListener('click', () => resumeAutoplay());
  root.querySelector('#btn-prev-global')?.addEventListener('click', () => stepGlobal(-1));
  root.querySelector('#btn-next-global')?.addEventListener('click', () => stepGlobal(1));
  root.querySelector('#btn-home')?.addEventListener('click', () => {
    if (mode === 'algo') {
      // 重新构建以回到默认相机
      buildAlgoView();
      return;
    }
    if (view === 'layer' && currentLayerGraphObj) scene.focusLayerCamera(currentLayerGraphObj, layerWorldZ);
    else scene.overviewHome();
  });
  root.querySelector('#btn-prev-layer')?.addEventListener('click', () => switchLayer(-1));
  root.querySelector('#btn-next-layer')?.addEventListener('click', () => switchLayer(1));
  root.querySelector('#btn-toggle-left')?.addEventListener('click', () => labRoot.classList.toggle('left-collapsed'));
  root.querySelector('#btn-close-left')?.addEventListener('click', () => setLeftCollapsed(true));
  // 悬浮球：可拖动 + 点击展开图层控制面板
  const ballEl = root.querySelector('#btn-layers-ball') as HTMLElement;
  const BALL_POS_KEY = 'magicaihouse.layersBallPos';
  function placeBall(x: number, y: number): void {
    const rect = labRoot.getBoundingClientRect();
    const bx = Math.max(8, Math.min(rect.width - 76, x));
    const by = Math.max(64, Math.min(rect.height - 140, y));
    ballEl.style.left = `${bx}px`;
    ballEl.style.top = `${by}px`;
    ballEl.style.right = 'auto';
    ballEl.style.bottom = 'auto';
    // 弹出面板贴着球
    const pRect = layerPopover.getBoundingClientRect();
    const pw = pRect.width || 248;
    const ph = pRect.height || 150;
    let px = bx - pw - 12;
    if (px < 8) px = Math.min(rect.width - pw - 8, bx + 70);
    let py = by - ph / 2 + 30;
    py = Math.max(60, Math.min(rect.height - ph - 12, py));
    layerPopover.style.left = `${px}px`;
    layerPopover.style.top = `${py}px`;
  }
  function initBallPos(): void {
    const rect = labRoot.getBoundingClientRect();
    try {
      const saved = JSON.parse(localStorage.getItem(BALL_POS_KEY) || 'null');
      if (saved && typeof saved.x === 'number' && typeof saved.y === 'number') {
        placeBall(saved.x, saved.y);
        return;
      }
    } catch {
      /* ignore */
    }
    placeBall(rect.width - 96, rect.height - 250);
  }
  initBallPos();
  window.addEventListener('resize', () => {
    if (ballEl.style.left) placeBall(parseFloat(ballEl.style.left), parseFloat(ballEl.style.top));
  });

  let ballDrag: { startX: number; startY: number; origX: number; origY: number; moved: boolean } | null = null;
  ballEl.addEventListener('pointerdown', (ev) => {
    ev.stopPropagation();
    ballEl.setPointerCapture(ev.pointerId);
    ballDrag = {
      startX: ev.clientX,
      startY: ev.clientY,
      origX: parseFloat(ballEl.style.left) || 0,
      origY: parseFloat(ballEl.style.top) || 0,
      moved: false,
    };
  });
  ballEl.addEventListener('pointermove', (ev) => {
    if (!ballDrag) return;
    const dx = ev.clientX - ballDrag.startX;
    const dy = ev.clientY - ballDrag.startY;
    if (Math.abs(dx) + Math.abs(dy) > 5) {
      ballDrag.moved = true;
      layerPopover.classList.remove('open');
      ballEl.classList.remove('active');
      placeBall(ballDrag.origX + dx, ballDrag.origY + dy);
    }
  });
  const endBallDrag = (ev: PointerEvent) => {
    if (!ballDrag) return;
    const wasMoved = ballDrag.moved;
    ballDrag = null;
    try {
      ballEl.releasePointerCapture(ev.pointerId);
    } catch {
      /* ignore */
    }
    if (wasMoved) {
      try {
        localStorage.setItem(BALL_POS_KEY, JSON.stringify({ x: parseFloat(ballEl.style.left), y: parseFloat(ballEl.style.top) }));
      } catch {
        /* ignore */
      }
    } else {
      // 视为点击：展开/收起图层控制面板
      const open = !layerPopover.classList.contains('open');
      layerPopover.classList.toggle('open', open);
      ballEl.classList.toggle('active', open);
      if (open) placeBall(parseFloat(ballEl.style.left), parseFloat(ballEl.style.top));
    }
  };
  ballEl.addEventListener('pointerup', endBallDrag);
  ballEl.addEventListener('pointercancel', endBallDrag);
  chkMultihead.addEventListener('change', () => {
    if (chkMultihead.checked !== multiHead) toggleMultiHead();
  });
  chkWeights.addEventListener('change', () => {
    if (chkWeights.checked !== showWeights) toggleWeights();
  });
  // 点击其他区域关闭图层面板
  canvasWrap.addEventListener('pointerdown', () => {
    layerPopover.classList.remove('open');
    ballEl.classList.remove('active');
  });
  // 手机端：点击 3D 画布收起左侧面板（避免弹开后收不回去）
  canvasWrap.addEventListener('pointerdown', () => {
    if (window.innerWidth <= 900 && !labRoot.classList.contains('left-collapsed')) setLeftCollapsed(true);
  });
  root.querySelector('#btn-toggle-right')?.addEventListener('click', () => labRoot.classList.toggle('right-open'));
  root.querySelector('#btn-close-right')?.addEventListener('click', () => labRoot.classList.remove('right-open'));

  const speedEl = root.querySelector('#speed') as HTMLInputElement;
  const speedVal = root.querySelector('#speed-val') as HTMLElement;
  speedEl.addEventListener('input', () => {
    speedMs = parseInt(speedEl.value, 10);
    speedVal.textContent = `${speedMs}ms`;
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
    if (mode !== 'model') return;
    if (ev.kind === 'layer' && ev.layerIndex !== undefined) {
      openLayer(ev.layerIndex, true);
    } else if (ev.kind === 'node' && ev.nodeId) {
      selectNode(ev.nodeId);
    } else if (ev.kind === 'weight' && ev.symbol) {
      showGlossaryPopup(ev.symbol);
    } else if (ev.kind === 'stage' && ev.stageId) {
      const ov = scene.getOverview();
      if (ov) scene.focusOverviewAt(ov.stageZ(ev.stageId), ev.stageId);
      selectNode(null);
      renderInspector();
    }
  }

  // ---------------- toggles: weights layer / multi-head ----------------

  function syncLayerPanel(): void {
    if (chkMultihead) chkMultihead.checked = multiHead;
    if (chkWeights) chkWeights.checked = showWeights;
  }

  function toggleWeights(): void {
    showWeights = !showWeights;
    syncLayerPanel();
    if (view === 'layer' && currentLayerGraphObj) {
      currentLayerGraphObj.setShowWeights(showWeights);
      // 不重置视角
      renderInspector();
    } else if (mode === 'model' && showWeights && view === 'overview') {
      openLayer(0, true);
    } else {
      renderInspector();
    }
  }

  function toggleMultiHead(): void {
    multiHead = !multiHead;
    syncLayerPanel();
    if (view === 'layer' && currentLayerGraphObj) {
      currentLayerGraphObj.setMultiHead(multiHead);
      // 不重置视角：保持用户当前观察机位
      renderInspector();
    } else if (mode === 'model' && multiHead) {
      openLayer(0, true);
    } else {
      renderInspector();
    }
  }

  // ---------------- inspector ----------------

  function renderInspector(): void {
    if (mode === 'algo') {
      renderAlgoInspector();
      return;
    }
    if (view === 'layer') renderLayerInspector();
    else renderOverviewInspector();
  }

  function formulaHtmlPlain(parts: FormulaPart[]): string {
    return parts
      .map((p) => {
        if (typeof p === 'string') return esc(p);
        if (p.weight) return `<span class="sym-chip weight">${esc(p.text)}</span>`;
        return `<span class="f-var">${esc(p.text)}</span>`;
      })
      .join('');
  }

  function samplingNumeric(idx: number): string {
    if (!(preset.realCompute && toyModel && toyResult)) return '';
    const st = SAMPLING_STEPS[idx].id;
    const lastLogits = toyModel.logitsOfLast(toyResult);
    const top = toyResult.topK.slice(0, 6);
    if (st === 'temperature') {
      const rows = top.map((t) => `<div class="kv-line"><b>${esc(t.piece)}</b> logit=${lastLogits[t.id].toFixed(2)} → z/T=${(lastLogits[t.id] / temperature).toFixed(2)}</div>`).join('');
      return `<div class="kv-list">${rows}</div>`;
    }
    if (st === 'topk') {
      return `<div class="kv-list"><div>Top-K = <b>${topK}</b>；保留候选：${top.map((t) => `<b>${esc(t.piece)}</b>`).join(' · ')}</div></div>`;
    }
    if (st === 'softmax' || st === 'sample') {
      const bars = top
        .map((t) => `<div class="bar-row"><span class="lbl">${esc(t.piece)}</span><span class="bar-track"><span class="bar-fill" style="width:${Math.max(2, (t.prob / (toyResult!.topK[0]?.prob || 1)) * 100).toFixed(1)}%"></span></span><span class="pct">${(t.prob * 100).toFixed(1)}%</span></div>`)
        .join('');
      return `<div class="bar-list">${bars}</div>`;
    }
    if (st === 'lookup') {
      return `<div class="kv-list"><div>i* = <b>${toyResult.sampledTokenId ?? '—'}</b> → vocab[i*] = <b>${esc(toyResult.sampledPiece ?? '—')}</b>（接入下一轮输入）</div></div>`;
    }
    return '';
  }

  function renderSamplingPanel(): string {
    if (cursor < layout.samplingStart || cursor >= layout.total) return '';
    const idx = cursor - layout.samplingStart;
    const st = SAMPLING_STEPS[idx];
    const formulas = st.formula.map((line) => `<div class="formula-line">${formulaHtmlPlain(line)}</div>`).join('');
    return `
      <div class="section-title">采样阶段 · 步骤 ${idx + 1}/${SAMPLING_STEPS.length}</div>
      <div class="step-detail">
        <div class="step-head"><b>${esc(st.title)}</b> <span class="out-shape">${esc(st.subtitle)}</span></div>
        <div class="step-desc">${esc(st.description)}</div>
        <div class="formulas">${formulas}</div>
        <div class="meaning-box"><b>💡 数学 / 信息论意义：</b>${esc(st.meaning)}</div>
        ${samplingNumeric(idx)}
      </div>`;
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
        <div>点击 3D 场景中的任意 <b>层</b> 可进入层内计算图；点击下方阶段 slab 可聚焦采样阶段。</div>
      </div>
      ${renderSamplingPanel()}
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
    // 全部完成后仍回显最后一步的公式/意义，便于回看
    const shownStep = activeStep ?? (count > 0 && local >= count ? g.steps[count - 1] : null);
    const selNode = selectedNode ? g.nodes.find((n) => n.id === selectedNode) : null;
    const glossary = glossaryForPreset();

    const stepList = g.steps
      .map((st, i) => {
        let cls = 'step-item';
        if (i < local) cls += ' done';
        if (i === local) cls += ' active';
        return `<li class="${cls}" data-step="${i}"><span class="step-idx">${i + 1}</span><span class="step-title-text">${esc(st.title)}</span></li>`;
      })
      .join('');

    const formulas = shownStep
      ? shownStep.formulas.map((line) => `<div class="formula-line">${fmtFormulaLine(line)}</div>`).join('')
      : `<div class="hint">本层步骤已全部执行完成。点击任意步骤可回看公式与中间张量。</div>`;

    const outputs = shownStep
      ? shownStep.outputs
          .map((id) => {
            const n = g.nodes.find((x) => x.id === id);
            return n ? `<button class="sym-chip" data-sym="${esc(n.id)}">${esc(n.symbol)}</button> <span class="out-shape">[ ${esc(n.shape)} ]</span>` : '';
          })
          .join(' · ')
      : '—';
    const inputs = shownStep
      ? shownStep.inputs
          .map((id) => {
            const n = g.nodes.find((x) => x.id === id);
            return n ? `<button class="sym-chip" data-sym="${esc(n.id)}">${esc(n.symbol)}</button> <span class="out-shape">[ ${esc(n.shape)} ]</span>` : '';
          })
          .join(' · ')
      : '—';

    const weightsHtml =
      shownStep && shownStep.weights && shownStep.weights.length
        ? `<div class="weights-box"><div class="weights-title">🔒 本步使用的预训练固定权重（金色，推理时不更新）</div>${shownStep.weights
            .map((w) => `<div class="weight-row"><button class="sym-chip weight" data-weight="${esc(w.symbol)}">${esc(w.symbol)}</button> <b>${esc(w.name)}</b> <span class="out-shape">[ ${esc(w.shape)} ]</span>${w.note ? `<div class="weight-note">${esc(w.note)}</div>` : ''}</div>`)
            .join('')}</div>`
        : `<div class="hint">本步没有可学习的预训练权重（纯确定性运算/路由/激活）。</div>`;

    let nodeDetail = '';
    if (selNode) {
      const v = currentValues[selNode.id];
      const roleText = selNode.role === 'input' ? '输入张量（动态）' : selNode.role === 'output' ? '输出张量（动态）' : '动态激活（计算产生）';
      let statsHtml = '';
      if (v) {
        const st = matrixStats(v.data);
        statsHtml = `<div class="stat-grid">
          <div class="stat-card"><div class="k">形状</div><div class="v">${esc(selNode.shape)}</div></div>
          <div class="stat-card"><div class="k">数值来源</div><div class="v">${v.real ? '真实计算' : '示意'}</div></div>
          <div class="stat-card"><div class="k">max |v|</div><div class="v">${st.maxAbs.toFixed(2)}</div></div>
          <div class="stat-card"><div class="k">min / max</div><div class="v">${st.min.toFixed(2)} / ${st.max.toFixed(2)}</div></div>
        </div>`;
      }
      nodeDetail = `
        <div class="section-title">选中张量（动态激活）</div>
        <div class="kv-list">
          <div><b>${esc(selNode.symbol)} · ${esc(selNode.label)}</b> <span class="badge">${roleText}</span></div>
          <div>形状：<b>[ ${esc(selNode.shape)} ]</b></div>
          <div>形状来源：${esc(selNode.origin ?? '—')}</div>
          ${selNode.formula ? `<div>公式：<code>${esc(selNode.formula)}</code></div>` : ''}
        </div>
        ${statsHtml}
        <div class="btn-row"><button class="btn small primary" id="btn-open-tensor">🔍 查看全部元素（矩阵弹窗）</button></div>
      `;
    }

    const glossaryHtml = glossary
      .map((e) => `<div class="glossary-item"><div class="glossary-term">${esc(e.term)} <span>${esc(e.name)}</span></div><div class="glossary-desc">${esc(e.desc)}</div></div>`)
      .join('');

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
      <div class="legend-row">
        <span><i class="sw" style="background:#34d399"></i>输入张量</span>
        <span><i class="sw" style="background:#38bdf8"></i><i class="sw" style="background:#a78bfa"></i>动态激活（计算产生）</span>
        <span><i class="sw" style="background:#f472b6"></i>输出张量</span>
        <span><i class="sw" style="background:#f59e0b"></i>固定权重（橙色图层 · 预训练后不变）</span>
      </div>
      <div class="layer-toggles">
        <button class="btn small ${showWeights ? 'active' : ''}" id="btn-toggle-weights">🔒 固定权重矩阵图层：${showWeights ? '显示中' : '已隐藏'}</button>
        <button class="btn small ${multiHead ? 'active' : ''}" id="btn-toggle-multihead">🎯 多头模式：${multiHead ? '开' : '关'}</button>
        <button class="btn small" id="btn-multihead-help">❓ H=${preset.dims.nHeads} 怎么来？为什么 W_Q 只有一个？</button>
      </div>

      <div class="play-bar">
        <button class="btn small" id="btn-prev-step" ${local <= 0 ? 'disabled' : ''}>⏮ 上一步</button>
        <button class="btn small primary" id="btn-play">${playing ? '⏸ 暂停' : '▶ 播放本层'}</button>
        <button class="btn small" id="btn-next-step" ${local >= count ? 'disabled' : ''}>下一步 ⏭</button>
        <span class="step-counter" id="step-counter">步骤 ${Math.min(local, count)} / ${count}${local < count ? '（即将执行第 ' + (local + 1) + ' 步）' : '（已完成）'}</span>
      </div>

      <ol class="step-list" id="step-list">${stepList}</ol>

      <div class="section-title">当前步骤 · 公式（符号可点击）</div>
      <div class="step-detail" id="formula-panel">
        ${activeStep ? `<div class="step-head"><b>${esc(activeStep.title)}</b></div><div class="step-desc">${esc(activeStep.description)}</div>` : `<div class="step-head"><b>本层已完成 · 最后一步公式回看</b></div>`}
        <div class="formulas">${formulas}</div>
        ${shownStep ? `<div class="meaning-box"><b>💡 计算意义（数学 / 信息论）：</b>${esc(shownStep.meaning ?? '—')}</div>` : ''}
        ${shownStep ? `<div class="io-row"><span class="io-tag">输入</span> ${inputs}</div><div class="io-row"><span class="io-tag">输出</span> ${outputs}</div>` : ''}
        ${shownStep?.residual ? `<div class="residual-note">↗ 残差连接：<b>${esc(shownStep.residual.label)}</b>（从 <button class="sym-chip" data-sym="${esc(shownStep.residual.from)}">${esc(shownStep.residual.from)}</button> 绕过子层直接加到 <button class="sym-chip" data-sym="${esc(shownStep.residual.to)}">${esc(shownStep.residual.to)}</button>）</div>` : ''}
        ${weightsHtml}
      </div>
      ${nodeDetail}
      <details class="glossary-details" id="glossary-details">
        <summary>📖 符号解释（本层公式 / 形状中的符号，共 ${glossary.length} 条）</summary>
        <div class="glossary-list">${glossaryHtml}</div>
      </details>
      <div class="hint">点击 3D 节点或公式里的符号 → 高亮并查看该张量；金色符号 = 预训练固定权重；Debug / 播放可观察逐算子时间切片。</div>
    `;

    inspectorEl.querySelector('#btn-back-overview')?.addEventListener('click', () => backToOverview());
    inspectorEl.querySelector('#btn-prev-layer-insp')?.addEventListener('click', () => switchLayer(-1));
    inspectorEl.querySelector('#btn-next-layer-insp')?.addEventListener('click', () => switchLayer(1));
    inspectorEl.querySelector('#btn-prev-step')?.addEventListener('click', () => stepLocal(-1));
    inspectorEl.querySelector('#btn-next-step')?.addEventListener('click', () => stepLocal(1));
    inspectorEl.querySelector('#btn-play')?.addEventListener('click', () => toggleLayerPlay());
    inspectorEl.querySelector('#btn-open-tensor')?.addEventListener('click', () => {
      if (selectedNode) openTensorModal(selectedNode);
    });
    inspectorEl.querySelector('#btn-toggle-weights')?.addEventListener('click', () => toggleWeights());
    inspectorEl.querySelector('#btn-toggle-multihead')?.addEventListener('click', () => toggleMultiHead());
    inspectorEl.querySelector('#btn-multihead-help')?.addEventListener('click', () => showMultiHeadHelp());
    inspectorEl.querySelectorAll<HTMLElement>('.step-item').forEach((li) => {
      li.addEventListener('click', () => {
        stopLayerPlaying();
        setLocalCursor(parseInt(li.dataset.step ?? '0', 10));
      });
    });
    inspectorEl.querySelectorAll<HTMLElement>('.sym-chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        const weight = chip.dataset.weight;
        if (weight) {
          showGlossaryPopup(weight);
          return;
        }
        const sym = chip.dataset.sym;
        if (sym) selectNode(sym === selectedNode ? null : sym);
      });
    });
  }

  function renderAlgoInspector(): void {
    if (!selectedAlgo) return;
    const a = selectedAlgo;
    const paramsHtml = a.params
      .map(
        (p) => `
        <div class="slider-row">
          <label>${esc(p.label)}</label>
          <input type="range" data-algo-param="${esc(p.key)}" min="${p.min}" max="${p.max}" step="${p.step}" value="${algoParams[p.key]}" />
          <span class="val" data-algo-val="${esc(p.key)}">${Number(algoParams[p.key]).toFixed(p.step < 1 ? 2 : 0)}</span>
        </div>`,
      )
      .join('');
    const formulas = a.formulas.map((f) => `<div class="formula-line"><span class="f-var">${esc(f)}</span></div>`).join('');
    const glossary = a.glossary.map((g) => `<div class="glossary-item"><div class="glossary-term">${esc(g.term)}</div><div class="glossary-desc">${esc(g.desc)}</div></div>`).join('');
    inspectorEl.innerHTML = `
      <div class="inspect-title">${esc(a.name)}</div>
      <div class="layer-kind">${esc(a.en)} · ${esc(a.tag)}</div>
      <p class="inspect-desc">${esc(a.description)}</p>
      <div class="section-title">公式</div>
      <div class="step-detail"><div class="formulas">${formulas}</div></div>
      <div class="meaning-box"><b>💡 数学 / 信息论意义：</b>${esc(a.meaning)}</div>
      <div class="section-title">参数（拖动实时重绘 3D）</div>
      <div class="step-detail">${paramsHtml}</div>
      <details class="glossary-details" open>
        <summary>📖 符号解释</summary>
        <div class="glossary-list">${glossary}</div>
      </details>
    `;
    inspectorEl.querySelectorAll<HTMLInputElement>('input[data-algo-param]').forEach((inp) => {
      inp.addEventListener('input', () => {
        const key = inp.dataset.algoParam!;
        algoParams[key] = parseFloat(inp.value);
        const valEl = inspectorEl.querySelector(`[data-algo-val="${key}"]`);
        const p = a.params.find((x) => x.key === key);
        if (valEl && p) valEl.textContent = algoParams[key].toFixed(p.step < 1 ? 2 : 0);
        buildAlgoView();
      });
    });
  }

  // 测试/调试钩子
  (window as unknown as { __lab?: unknown }).__lab = {
    openLayer,
    backToOverview,
    debugStep,
    resetCursor,
    switchLayer,
    enterAlgo,
    pauseAutoplay,
    resumeAutoplay,
    openTensorModal,
    selectNode,
    jumpToStep: (n: number) => {
      stopAutoPlay(false);
      stopLayerPlaying();
      cursor = Math.max(0, Math.min(layout.total, n));
      pausedRun = false;
      jumpToCursor();
    },
    getState: () => ({
      preset: preset.id,
      mode,
      algo: selectedAlgo?.id ?? null,
      T,
      cursor,
      total: layout.total,
      samplingStart: layout.samplingStart,
      view,
      layerIndex,
      local: localDone(),
      selectedNode,
      graphSteps: currentGraph?.steps.length ?? 0,
      autoPlay,
      pausedRun,
      progress: layout.total ? cursor / layout.total : 0,
      showWeights,
      multiHead,
      textScale: getTextScale(),
      density: getDensity(),
    }),
    toggleWeights: () => toggleWeights(),
    toggleMultiHead: () => toggleMultiHead(),
    openMultiHeadHelp: () => showMultiHeadHelp(),
    getViewSettings: () => ({ textScale: getTextScale(), density: getDensity() }),
    getTextSpriteDebug: () => getTextSpriteDebug(),
    setTextScale: (v: number) => {
      const s = setTextScale(v);
      syncViewSliderUI();
      saveViewSettings();
      return s;
    },
    setDensity: (v: number) => {
      const s = setDensity(v);
      syncViewSliderUI();
      saveViewSettings();
      applyLayoutRebuild();
      return s;
    },
    getLayerInfo: () =>
      currentLayerGraphObj
        ? {
            weightCount: currentLayerGraphObj.getWeightCount(),
            weightsVisible: currentLayerGraphObj.isWeightsVisible(),
            multiHeadVisible: currentLayerGraphObj.isMultiHeadVisible(),
            multiHeadMeshCount: currentLayerGraphObj.getMultiHeadMeshCount(),
            multiHeadWeightMeshCount: currentLayerGraphObj.getMultiHeadWeightMeshCount(),
          }
        : null,
    getCamera: () => ({ pos: scene.camera.position.toArray(), target: scene.controls.target.toArray() }),
    getStages: () => (scene.getOverview()?.stages ?? []).map((s) => ({ id: s.id, z: s.z })),
    getTweening: () => Boolean((scene as unknown as { tween?: unknown }).tween),
    getSceneDbg: () => (scene as unknown as { dbg?: unknown }).dbg,
    getTweenInfo: () => {
      const tw = (scene as unknown as { tween?: { t: number; dur: number; fromPos: { toArray(): number[] }; toPos: { toArray(): number[] } } }).tween;
      return tw ? { t: tw.t, dur: tw.dur, from: tw.fromPos.toArray(), to: tw.toPos.toArray() } : null;
    },
  };

  // ---------------- boot ----------------
  syncLayerPanel();
  if (window.innerWidth <= 900) setLeftCollapsed(true); // 竖屏默认收起左侧控制台
  rebuildForModel();
  runFullPrefill();
  scene.overviewHome(false);
  renderInspector();
  updateCursorUI();
}
