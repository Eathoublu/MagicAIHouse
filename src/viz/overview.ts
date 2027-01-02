import * as THREE from 'three';
import type { LayerGraphSpec, ModelPreset } from '../model/architectures';
import type { RunResult } from '../model/types';
import { anchorTextSprite, disposeObject, drawBarChart, drawHeatmap, drawText, getDensity, makeCanvas, makeLabelSprite } from './textures';
import { Rng } from '../model/rng';

const SLAB_W = 24;
const SLAB_H = 8.4;
const HEAT_W = 512;
const HEAT_H = 320;
const Z_TOKENS = 12;
const Z_EMBED = -2;

export type LayerState = 'done' | 'active' | 'pending';

export interface OverviewCallbacks {
  onSelectLayer?: (layerIndex: number) => void;
  onSelectStage?: (stageId: string) => void;
}

interface Slab {
  id: string;
  kind: string;
  layerIndex?: number;
  stageId?: string;
  z: number;
  group: THREE.Group;
  panel: THREE.Mesh;
  canvas: HTMLCanvasElement;
  texture: THREE.CanvasTexture;
  panelMat: THREE.MeshBasicMaterial;
  borderMat: THREE.LineBasicMaterial;
  ring: THREE.LineSegments;
  ringMat: THREE.LineBasicMaterial;
  labelMat?: THREE.SpriteMaterial;
}

export interface OverviewStageInfo {
  id: string;
  label: string;
  z: number;
  layerIndex?: number;
}

export class Overview {
  readonly group = new THREE.Group();
  readonly pickTargets: THREE.Mesh[] = [];
  preset: ModelPreset;
  stages: OverviewStageInfo[] = [];
  zMin = 0;
  zMax = 0;
  private slabs: Slab[] = [];
  private tokenGroup = new THREE.Group();
  private linesGroup = new THREE.Group();
  private spineGroup = new THREE.Group();
  private particles: THREE.Mesh[] = [];
  private callbacks: OverviewCallbacks;
  private layerStates: LayerState[] = [];
  private readonly layerSpacing: number;
  private readonly layerLabelStep: number;

  constructor(preset: ModelPreset, callbacks: OverviewCallbacks = {}) {
    this.preset = preset;
    this.callbacks = callbacks;
    const n = preset.dims.nLayers;
    // 布局疏密：density 同时缩放层间距与标签采样间隔（疏 → 间距大、标签少；密 → 间距小、标签多）
    const density = getDensity();
    const baseSpacing = n <= 6 ? 10.5 : n <= 12 ? 6.4 : n <= 30 ? 4.1 : 2.5;
    const baseLabelStep = n <= 6 ? 1 : n <= 12 ? 2 : n <= 30 ? 4 : 10;
    this.layerSpacing = baseSpacing * density;
    this.layerLabelStep = Math.max(1, Math.round(baseLabelStep / density));
    this.group.add(this.tokenGroup);
    this.group.add(this.linesGroup);
    this.group.add(this.spineGroup);
    this.build();
  }

  private layerZ(i: number): number {
    const n = this.preset.dims.nLayers;
    return Z_EMBED - 11 - i * this.layerSpacing;
  }

  private build(): void {
    const preset = this.preset;
    const n = preset.dims.nLayers;
    const stages: OverviewStageInfo[] = [];
    stages.push({ id: 'tokenize', label: 'Tokens', z: Z_TOKENS });
    stages.push({ id: 'embed', label: 'Embedding', z: Z_EMBED });

    // embed slab
    this.addSlab('embed', 'embedding', Z_EMBED, undefined, 'embed', 'Embedding + 位置', `[ T × ${preset.dims.d} ]`);
    for (let i = 0; i < n; i++) {
      const kindInfo = preset.layerKindAt(i);
      const z = this.layerZ(i);
      const info = this.layerCardText(i, kindInfo.kind, kindInfo.label);
      this.addSlab(`layer:${i}`, kindInfo.kind.startsWith('moe') ? 'mlp' : 'attention', z, i, undefined, info.title, info.sub, info.bottom);
      stages.push({ id: `layer:${i}`, label: `Layer ${i}`, z, layerIndex: i });
    }
    const zLast = this.layerZ(n - 1);
    const density = getDensity();
    const zFinal = zLast - Math.max(8 * density, this.layerSpacing + 2.5 * density);
    const gap = 8.6 * density;
    const tailDefs: Array<{ id: string; kind: string; title: string; sub: string }> = [
      { id: 'final', kind: 'norm', title: 'Final RMSNorm', sub: `[ T × ${preset.dims.d} ]` },
      { id: 'logits', kind: 'logits', title: 'Logits = x · lm_headᵀ', sub: `[ T × vocab ${preset.dims.vocab} ]` },
      { id: 'temperature', kind: 'logits', title: 'Temperature 缩放 z / T', sub: `[ vocab ${preset.dims.vocab} ]` },
      { id: 'topk', kind: 'attention', title: 'Top-K 截断', sub: '其余候选置 −∞' },
      { id: 'softmax', kind: 'mlp', title: 'Softmax → 概率分布', sub: `p = softmax(z″)  sum=1` },
      { id: 'sample', kind: 'sample', title: 'Sample · 按概率采样', sub: 'i* ~ Multinomial(p)' },
      { id: 'lookup', kind: 'sample', title: 'Vocab Lookup · 查表', sub: 'token = vocab[i*]' },
    ];
    tailDefs.forEach((t, i) => {
      const z = zFinal - i * gap;
      this.addSlab(t.id, t.kind, z, undefined, t.id, t.title, t.sub);
      stages.push({ id: t.id, label: t.title, z });
    });
    const zTail = zFinal - (tailDefs.length - 1) * gap;
    this.stages = stages;
    this.zMax = Z_TOKENS;
    this.zMin = zTail;

    // 主干流动曲线
    const pts = stages.map((s) => new THREE.Vector3(0, -SLAB_H / 2 - 1.2, s.z));
    const curve = new THREE.CatmullRomCurve3(pts);
    const tube = new THREE.Mesh(
      new THREE.TubeGeometry(curve, 200, 0.05, 6, false),
      new THREE.MeshBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.25 }),
    );
    this.spineGroup.add(tube);
    for (let i = 0; i < 16; i++) {
      const p = new THREE.Mesh(
        new THREE.SphereGeometry(0.15, 10, 10),
        new THREE.MeshBasicMaterial({ color: i % 2 === 0 ? '#7dd3fc' : '#fbbf24' }),
      );
      p.userData = { curve, offset: i / 16 };
      this.particles.push(p);
      this.spineGroup.add(p);
    }
    this.layerStates = new Array(n).fill('pending');
    this.drawSyntheticTail();
  }

  /** 为大模型预设 / 未运行前绘制尾部各阶段的示意可视化（Toy 运行后会被真实数据覆盖） */
  drawSyntheticTail(): void {
    const rng = new Rng((this.preset.seed * 7919 + 17) >>> 0);
    const T = 16;
    const d = Math.min(this.preset.dims.d, 32);
    const cands = ['的', '模型', '原理', '学习', 'AI', '词', '层', '向量'].slice(0, 8);
    const logits = [2.6, 2.2, 1.8, 1.4, 1.0, 0.6, 0.3, 0.0];
    const max = Math.max(...logits);
    const exps = logits.map((z) => Math.exp(z - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sum);
    const sampleIdx = 0;
    for (const slab of this.slabs) {
      if (slab.layerIndex !== undefined) continue;
      if (slab.id === 'embed' || slab.stageId === 'final') {
        const data = new Float32Array(d * T);
        for (let i = 0; i < data.length; i++) data[i] = rng.normal() * 0.5;
        drawHeatmap(slab.canvas, d, T, data, 1.6);
        slab.texture.needsUpdate = true;
      } else if (slab.stageId === 'logits') {
        drawBarChart(slab.canvas, 'Logits（原始分数）', cands.map((c, i) => ({ label: c, value: Math.abs(logits[i]) / 2.6 })), '#60a5fa');
        slab.texture.needsUpdate = true;
      } else if (slab.stageId === 'temperature') {
        drawBarChart(slab.canvas, 'z / T（Temperature 缩放后）', cands.map((c, i) => ({ label: c, value: Math.max(0, logits[i]) / 2.6 })), '#fbbf24');
        slab.texture.needsUpdate = true;
      } else if (slab.stageId === 'topk') {
        drawBarChart(slab.canvas, 'Top-K 截断（保留前 6）', cands.slice(0, 6).map((c, i) => ({ label: c, value: probs[i] })), '#a78bfa');
        slab.texture.needsUpdate = true;
      } else if (slab.stageId === 'softmax') {
        drawBarChart(slab.canvas, 'Softmax 概率 Σp=1（示意）', cands.map((c, i) => ({ label: c, value: probs[i] })), '#f472b6');
        slab.texture.needsUpdate = true;
      } else if (slab.stageId === 'sample') {
        const ctx = slab.canvas.getContext('2d')!;
        ctx.clearRect(0, 0, HEAT_W, HEAT_H);
        ctx.fillStyle = '#070b14';
        ctx.fillRect(0, 0, HEAT_W, HEAT_H);
        ctx.fillStyle = '#f472b6';
        ctx.font = '700 30px ui-sans-serif, system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('Sample：按概率抽中的 id（示意）', HEAT_W / 2, 80);
        ctx.fillStyle = '#fdf2f8';
        ctx.font = '800 84px ui-sans-serif, system-ui, sans-serif';
        ctx.fillText(`id ${100 + sampleIdx}`, HEAT_W / 2, 190);
        ctx.fillStyle = 'rgba(148,163,184,0.9)';
        ctx.font = '500 24px ui-monospace, monospace';
        ctx.fillText('切到 Toy-64 可看真实采样数值', HEAT_W / 2, 276);
        slab.texture.needsUpdate = true;
      } else if (slab.stageId === 'lookup') {
        const ctx = slab.canvas.getContext('2d')!;
        ctx.clearRect(0, 0, HEAT_W, HEAT_H);
        ctx.fillStyle = '#070b14';
        ctx.fillRect(0, 0, HEAT_W, HEAT_H);
        ctx.fillStyle = '#f472b6';
        ctx.font = '700 30px ui-sans-serif, system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('Vocab Lookup · 下一个 Token（示意）', HEAT_W / 2, 80);
        ctx.fillStyle = '#fdf2f8';
        ctx.font = '800 92px ui-sans-serif, system-ui, sans-serif';
        ctx.fillText(cands[sampleIdx], HEAT_W / 2, 190);
        ctx.fillStyle = 'rgba(148,163,184,0.9)';
        ctx.font = '500 24px ui-monospace, monospace';
        ctx.fillText(`vocab[${100 + sampleIdx}] → 接入下一轮输入`, HEAT_W / 2, 276);
        slab.texture.needsUpdate = true;
      }
    }
  }

  private layerCardText(i: number, kind: string, label: string): { title: string; sub: string; bottom: string } {
    const d = this.preset.dims;
    const arch = this.preset.arch;
    let kindTag = label;
    if (kind.startsWith('moe')) kindTag = 'DeepSeekMoE';
    else if (arch.mlp.includes('SwiGLU') && kind === 'dense') kindTag = 'SwiGLU FFN';
    else if (arch.mlp.includes('GELU')) kindTag = 'GELU FFN';
    const attnTag = arch.attn.includes('MLA') ? (kind.includes('dsa') ? 'MLA+DSA' : 'MLA') : arch.attn.includes('GQA') ? 'GQA' : 'MHA';
    return {
      title: `Layer ${i + 1} · ${attnTag} + ${kindTag}`,
      sub: `${label} · d=${d.d} · h=${d.nHeads}${d.nKvHeads < d.nHeads ? `/${d.nKvHeads}` : ''}`,
      bottom: `[ T × ${d.d} → T × ${d.d} ]`,
    };
  }

  private addSlab(
    id: string,
    kind: string,
    z: number,
    layerIndex: number | undefined,
    stageId: string | undefined,
    title: string,
    subtitle: string,
    bottom?: string,
  ): void {
    const group = new THREE.Group();
    group.position.set(0, 0, z);
    const colorMap: Record<string, string> = {
      embedding: '#34d399',
      attention: '#a78bfa',
      mlp: '#fb7185',
      norm: '#22d3ee',
      logits: '#60a5fa',
      sample: '#f472b6',
    };
    const color = colorMap[kind] ?? '#a78bfa';

    const canvas = makeCanvas(HEAT_W, HEAT_H);
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#070b14';
    ctx.fillRect(0, 0, HEAT_W, HEAT_H);
    ctx.fillStyle = color;
    ctx.font = '700 34px ui-sans-serif, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(title, HEAT_W / 2, 110, HEAT_W - 40);
    ctx.fillStyle = 'rgba(148,163,184,0.95)';
    ctx.font = '500 24px ui-monospace, monospace';
    ctx.fillText(subtitle, HEAT_W / 2, 165, HEAT_W - 40);
    if (bottom) {
      ctx.fillStyle = 'rgba(125,211,252,0.95)';
      ctx.font = '600 26px ui-monospace, monospace';
      ctx.fillText(bottom, HEAT_W / 2, 222, HEAT_W - 40);
    }
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const panelMat = new THREE.MeshBasicMaterial({ map: texture, transparent: true, opacity: 1, side: THREE.DoubleSide });
    const panel = new THREE.Mesh(new THREE.PlaneGeometry(SLAB_W * 0.94, SLAB_H * 0.84), panelMat);
    panel.position.z = 0.28;
    panel.userData = { kind: layerIndex !== undefined ? 'layer' : 'stage', layerIndex, stageId: stageId ?? id };
    group.add(panel);
    this.pickTargets.push(panel);

    // 背板
    const backingMat = new THREE.MeshBasicMaterial({ color: '#07101f', transparent: true, opacity: 0.88 });
    const backing = new THREE.Mesh(new THREE.BoxGeometry(SLAB_W, SLAB_H, 0.45), backingMat);
    group.add(backing);

    const borderMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 });
    const border = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(SLAB_W + 0.1, SLAB_H + 0.1, 0.5)), borderMat);
    group.add(border);

    const ringMat = new THREE.LineBasicMaterial({ color: '#fde047', transparent: true, opacity: 0 });
    const ring = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(SLAB_W + 0.8, SLAB_H + 0.8, 0.6)), ringMat);
    ring.visible = false;
    group.add(ring);

    let labelMat: THREE.SpriteMaterial | undefined;
    if (layerIndex === undefined || layerIndex % this.layerLabelStep === 0 || layerIndex === this.preset.dims.nLayers - 1) {
      const labelText = layerIndex !== undefined ? `Layer ${layerIndex + 1}` : title;
      const lbl = makeLabelSprite(labelText, color, undefined, 1.05, { maxWidthPx: 420 });
      lbl.sprite.position.set(0, 0, 0.5);
      anchorTextSprite(lbl.sprite, SLAB_H / 2 + 0.25, 0.35, 1);
      group.add(lbl.sprite);
      labelMat = lbl.sprite.material as THREE.SpriteMaterial;
    }

    this.group.add(group);
    this.slabs.push({
      id,
      kind,
      layerIndex,
      stageId,
      z,
      group,
      panel,
      canvas,
      texture,
      panelMat,
      borderMat,
      ring,
      ringMat,
      labelMat,
    });
  }

  /** 设置 Token 芯片（文本/字节 token 的显示） */
  setTokens(tokens: { piece: string; id: number }[]): void {
    this.clearGroup(this.tokenGroup);
    this.clearGroup(this.linesGroup);
    const T = tokens.length;
    const chipW = Math.min(2.6, (SLAB_W - 1.5) / Math.max(T, 1));
    const chipH = Math.min(1.8, chipW * 1.05);
    const totalW = chipW * T;
    for (let t = 0; t < T; t++) {
      const tok = tokens[t];
      const canvas = makeCanvas(256, 128);
      const hue = (t * 47) % 360;
      drawText(canvas, tok.piece, {
        bg: `hsl(${hue} 55% 26%)`,
        color: '#f8fafc',
        border: `hsl(${hue} 80% 62%)`,
        font: '700 46px ui-sans-serif, system-ui, sans-serif',
        radius: 26,
      });
      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      const mesh = new THREE.Mesh(
        new THREE.PlaneGeometry(chipW * 0.92, chipH * 0.92),
        new THREE.MeshBasicMaterial({ map: tex, transparent: true, side: THREE.DoubleSide }),
      );
      const x = -totalW / 2 + chipW * (t + 0.5);
      mesh.position.set(x, 0, Z_TOKENS);
      mesh.userData = { kind: 'stage', stageId: 'tokenize' };
      this.tokenGroup.add(mesh);
      this.pickTargets.push(mesh);

      // token 流动线
      const pts: THREE.Vector3[] = [new THREE.Vector3(x, 0, Z_TOKENS)];
      for (const st of this.stages) {
        if (st.id === 'tokenize') continue;
        pts.push(new THREE.Vector3(x * 0.6, 0, st.z));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const lineMat = new THREE.LineBasicMaterial({
        color: new THREE.Color().setHSL(hue / 360, 0.75, 0.65),
        transparent: true,
        opacity: 0.2,
      });
      this.linesGroup.add(new THREE.Line(geo, lineMat));
    }
    const tokLabel = makeLabelSprite(`Tokens × ${T}`, '#e2e8f0', '输入文本 → 子词 / 字节 ID', 1.0, { maxWidthPx: 700 });
    tokLabel.sprite.position.set(0, 0, Z_TOKENS);
    anchorTextSprite(tokLabel.sprite, chipH / 2, 0.55, 1);
    this.tokenGroup.add(tokLabel.sprite);
  }

  /** 更新 Toy 模型各层热力图（真实前向数据） */
  setToyResult(result: RunResult): void {
    const T = result.T;
    const d = this.preset.dims.d;
    for (const slab of this.slabs) {
      if (slab.id === 'embed') {
        drawHeatmap(slab.canvas, d, T, transposeTD(result.embedding, T, d), maxAbs(result.embedding));
        slab.texture.needsUpdate = true;
      } else if (slab.layerIndex !== undefined) {
        const trace = result.layers[slab.layerIndex];
        if (trace) {
          drawHeatmap(slab.canvas, d, T, transposeTD(trace.output, T, d), maxAbs(trace.output));
          slab.texture.needsUpdate = true;
        }
      } else if (slab.stageId === 'final') {
        drawHeatmap(slab.canvas, d, T, transposeTD(result.finalNorm, T, d), maxAbs(result.finalNorm));
        slab.texture.needsUpdate = true;
      } else if (slab.stageId === 'logits') {
        const items = result.topK.slice(0, 8).map((t) => ({ label: t.piece, value: t.logit }));
        const maxAbs = Math.max(...items.map((i) => Math.abs(i.value)), 0.01);
        const scaled = items.map((i) => ({ label: i.label, value: Math.abs(i.value) / maxAbs }));
        drawBarChart(slab.canvas, 'Logits（原始分数，可正可负）', scaled, '#60a5fa');
        slab.texture.needsUpdate = true;
      } else if (slab.stageId === 'temperature') {
        const items = result.topK.slice(0, 8).map((t) => ({ label: t.piece, value: Math.max(0, t.logit) }));
        drawBarChart(slab.canvas, 'z / T  （Temperature 缩放后）', items, '#fbbf24');
        slab.texture.needsUpdate = true;
      } else if (slab.stageId === 'topk') {
        const items = result.topK.slice(0, 8).map((t) => ({ label: t.piece, value: t.prob }));
        drawBarChart(slab.canvas, `Top-K 截断（保留前 ${Math.min(8, result.topK.length)}）`, items, '#a78bfa');
        slab.texture.needsUpdate = true;
      } else if (slab.stageId === 'softmax') {
        const items = result.topK.slice(0, 8).map((t) => ({ label: t.piece, value: t.prob }));
        drawBarChart(slab.canvas, `Softmax 概率  Σp=1`, items, '#f472b6');
        slab.texture.needsUpdate = true;
      } else if (slab.stageId === 'sample') {
        const ctx = slab.canvas.getContext('2d')!;
        ctx.clearRect(0, 0, HEAT_W, HEAT_H);
        ctx.fillStyle = '#070b14';
        ctx.fillRect(0, 0, HEAT_W, HEAT_H);
        ctx.fillStyle = '#f472b6';
        ctx.font = '700 30px ui-sans-serif, system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('Sample：按概率抽中的 id', HEAT_W / 2, 70);
        ctx.fillStyle = '#fdf2f8';
        ctx.font = '800 92px ui-sans-serif, system-ui, sans-serif';
        ctx.fillText(result.sampledTokenId !== null ? `id ${result.sampledTokenId}` : '—', HEAT_W / 2, 190);
        ctx.fillStyle = 'rgba(148,163,184,0.9)';
        ctx.font = '500 24px ui-monospace, monospace';
        ctx.fillText(`${result.elapsedMs.toFixed(1)} ms`, HEAT_W / 2, 280);
        slab.texture.needsUpdate = true;
      } else if (slab.stageId === 'lookup') {
        const ctx = slab.canvas.getContext('2d')!;
        ctx.clearRect(0, 0, HEAT_W, HEAT_H);
        ctx.fillStyle = '#070b14';
        ctx.fillRect(0, 0, HEAT_W, HEAT_H);
        ctx.fillStyle = '#f472b6';
        ctx.font = '700 30px ui-sans-serif, system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('Vocab Lookup · 下一个 Token', HEAT_W / 2, 70);
        ctx.fillStyle = '#fdf2f8';
        ctx.font = '800 92px ui-sans-serif, system-ui, sans-serif';
        ctx.fillText(result.sampledPiece ? result.sampledPiece.slice(0, 12) : '—', HEAT_W / 2, 190);
        ctx.fillStyle = 'rgba(148,163,184,0.9)';
        ctx.font = '500 24px ui-monospace, monospace';
        ctx.fillText(`vocab[${result.sampledTokenId ?? '—'}] → 接入下一轮输入`, HEAT_W / 2, 280);
        slab.texture.needsUpdate = true;
      }
    }
  }

  /** 设置每层状态（时间切片）以及高亮 */
  setLayerStates(states: LayerState[]): void {
    this.layerStates = states;
    const stageTailIds = ['final', 'logits', 'temperature', 'topk', 'softmax', 'sample', 'lookup'];
    for (const slab of this.slabs) {
      let st: LayerState = 'done';
      if (slab.layerIndex !== undefined) st = states[slab.layerIndex] ?? 'pending';
      if (slab.layerIndex === undefined) {
        if (this.activeStage === slab.stageId) st = 'active';
        else if (slab.stageId === 'final' && (this.activeStage === 'logits' || this.activeStage === 'temperature' || this.activeStage === 'topk' || this.activeStage === 'softmax' || this.activeStage === 'sample' || this.activeStage === 'lookup')) st = 'done';
        else if (slab.stageId === 'logits' && this.activeStage && stageTailIds.indexOf(this.activeStage) > stageTailIds.indexOf('logits')) st = 'done';
        else if (this.activeStage && stageTailIds.indexOf(this.activeStage) > stageTailIds.indexOf(slab.stageId ?? '')) st = 'done';
        else if (this.activeStage) st = 'pending';
        else st = 'done';
      }
      const active = st === 'active';
      const pending = st === 'pending';
      const hiddenByFocus = this.focusStageId !== null && slab.stageId !== this.focusStageId;
      // 聚焦某阶段时直接隐藏其他 slab（而不是半透明），避免遮挡/发黑
      slab.group.visible = !hiddenByFocus;
      slab.panelMat.opacity = pending ? 0.3 : 1;
      slab.borderMat.opacity = pending ? 0.25 : 0.9;
      if (slab.labelMat) slab.labelMat.opacity = pending ? 0.3 : 1;
      slab.ring.visible = active && !hiddenByFocus;
      slab.ringMat.opacity = active && !hiddenByFocus ? 0.9 : 0;
    }
  }

  private activeStage: string | null = null;
  private focusStageId: string | null = null;

  setFocusStage(stageId: string | null): void {
    this.focusStageId = stageId;
    this.tokenGroup.visible = !stageId || stageId === 'tokenize';
    this.linesGroup.visible = !stageId;
    this.setLayerStates(this.layerStates);
  }
  setActiveStage(stageId: string | null): void {
    this.activeStage = stageId;
    this.setLayerStates(this.layerStates);
  }

  /** 高亮某层（悬停/选中/调试定位） */
  pulseActive(elapsed: number): void {
    const active = this.slabs.filter((s) => s.ring.visible);
    const o = 0.55 + 0.4 * Math.sin(elapsed * 5);
    for (const s of active) s.ringMat.opacity = o;
  }

  update(elapsed: number): void {
    for (const p of this.particles) {
      const curve = p.userData.curve as THREE.CatmullRomCurve3;
      const offset = p.userData.offset as number;
      const u = (elapsed * 0.04 + offset) % 1;
      const pt = curve.getPointAt(Math.max(0, Math.min(1, u)));
      p.position.copy(pt);
      const s = 0.7 + 0.6 * Math.sin(elapsed * 3 + offset * 20) ** 2;
      p.scale.setScalar(s);
    }
    this.pulseActive(elapsed);
  }

  stageZ(id: string): number {
    return this.stages.find((s) => s.id === id)?.z ?? 0;
  }

  layerZOf(index: number): number {
    return this.layerZ(Math.max(0, Math.min(this.preset.dims.nLayers - 1, index)));
  }

  /** 由层计算图 spec 生成概览层标签（供 UI 使用） */
  layerGraphSpec(layerIndex: number, T: number): LayerGraphSpec {
    const k = this.preset.layerKindAt(layerIndex);
    return this.preset.layerGraph(k.kind, T);
  }

  private clearGroup(g: THREE.Group): void {
    for (const child of [...g.children]) {
      g.remove(child);
      disposeObject(child);
    }
    // 清理 pickTargets 中已被移除的
    for (let i = this.pickTargets.length - 1; i >= 0; i--) {
      if (this.pickTargets[i].parent === null) this.pickTargets.splice(i, 1);
    }
  }

  dispose(): void {
    disposeObject(this.group);
  }
}

function transposeTD(data: Float32Array, T: number, rowsDim: number): Float32Array {
  const out = new Float32Array(rowsDim * T);
  for (let t = 0; t < T; t++) {
    for (let j = 0; j < rowsDim; j++) out[j * T + t] = data[t * rowsDim + j];
  }
  return out;
}

function maxAbs(data: Float32Array): number {
  let m = 0;
  for (let i = 0; i < data.length; i++) {
    const a = Math.abs(data[i]);
    if (a > m) m = a;
  }
  return m || 1;
}
