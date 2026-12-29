import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { ModelSpec, RunResult, LayerTrace } from '../model/types';
import { OP_COLORS } from '../model/spec';
import { divergingCss, divergingRgb, maxAbsOf } from './colors';

export interface StageInfo {
  id: string;
  label: string;
  kind: string;
  z: number;
  index?: number;
}

interface Slab {
  id: string;
  kind: string;
  label: string;
  z: number;
  index?: number;
  group: THREE.Group;
  backingMat: THREE.MeshStandardMaterial;
  edgeMat: THREE.LineBasicMaterial;
  heatMat: THREE.MeshBasicMaterial;
  heatMesh: THREE.Mesh;
  heatCanvas: HTMLCanvasElement;
  heatTexture: THREE.CanvasTexture;
  labelCanvas: HTMLCanvasElement;
  labelTexture: THREE.CanvasTexture;
  labelSprite: THREE.Sprite;
  ring: THREE.LineSegments;
  ringMat: THREE.LineBasicMaterial;
}

const SLAB_W = 24;
const SLAB_H = 9;
const HEAT_W = 512;
const HEAT_H = 320;
const Z_EMBED = -4;
const Z_BLOCK0 = -15;
const Z_GAP = 11;
const Z_TOKENS = 11;
const CAM_FOV = 45;

function makeCanvas(w: number, h: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

/** 把 rows×cols 矩阵画到 canvas 上（色块热力图） */
function drawHeatmap(canvas: HTMLCanvasElement, rows: number, cols: number, data: Float32Array, maxAbs: number): void {
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#070b14';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (rows <= 0 || cols <= 0) return;
  const small = makeCanvas(cols, rows);
  const sctx = small.getContext('2d')!;
  const img = sctx.createImageData(cols, rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = data[r * cols + c] / maxAbs;
      const [rr, gg, bb] = divergingRgb(v);
      const idx = (r * cols + c) * 4;
      img.data[idx] = rr;
      img.data[idx + 1] = gg;
      img.data[idx + 2] = bb;
      img.data[idx + 3] = 255;
    }
  }
  sctx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  const pad = 6;
  ctx.drawImage(small, pad, pad, canvas.width - pad * 2, canvas.height - pad * 2);
}

function drawText(
  canvas: HTMLCanvasElement,
  text: string,
  opts: { color?: string; bg?: string; font?: string; align?: CanvasTextAlign; radius?: number; border?: string; sub?: string } = {},
): void {
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (opts.bg) {
    const r = opts.radius ?? 18;
    ctx.fillStyle = opts.bg;
    ctx.beginPath();
    ctx.roundRect(2, 2, canvas.width - 4, canvas.height - 4, r);
    ctx.fill();
  }
  if (opts.border) {
    ctx.strokeStyle = opts.border;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.roundRect(3, 3, canvas.width - 6, canvas.height - 6, opts.radius ?? 18);
    ctx.stroke();
  }
  ctx.fillStyle = opts.color ?? '#e2e8f0';
  ctx.textAlign = opts.align ?? 'center';
  ctx.textBaseline = 'middle';
  const font = opts.font ?? `600 ${Math.floor(canvas.height * 0.42)}px ui-sans-serif, system-ui, sans-serif`;
  ctx.font = font;
  const cx = opts.align === 'left' ? 22 : canvas.width / 2;
  const cy = opts.sub ? canvas.height * 0.42 : canvas.height / 2;
  ctx.fillText(text, cx, cy, canvas.width - 24);
  if (opts.sub) {
    ctx.font = `500 ${Math.floor(canvas.height * 0.2)}px ui-monospace, monospace`;
    ctx.fillStyle = 'rgba(148,163,184,0.95)';
    ctx.fillText(opts.sub, cx, canvas.height * 0.76, canvas.width - 24);
  }
}

function makeLabelSprite(text: string, kind: string, sub?: string): { sprite: THREE.Sprite; canvas: HTMLCanvasElement; texture: THREE.CanvasTexture } {
  const canvas = makeCanvas(512, 112);
  const color = OP_COLORS[kind] ?? '#e2e8f0';
  drawText(canvas, text, { color, font: '700 40px ui-sans-serif, system-ui, sans-serif', sub });
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: texture, transparent: true, depthWrite: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(8.8, 1.92, 1);
  return { sprite, canvas, texture };
}

function drawBarChart(canvas: HTMLCanvasElement, title: string, items: { label: string; value: number }[], color: string): void {
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#070b14';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = color;
  ctx.font = '700 22px ui-sans-serif, system-ui, sans-serif';
  ctx.textBaseline = 'top';
  ctx.fillText(title, 16, 12);
  const max = Math.max(...items.map((i) => i.value), 1e-6);
  const top = 48;
  const rowH = (canvas.height - top - 12) / Math.max(items.length, 1);
  items.forEach((it, i) => {
    const y = top + i * rowH;
    const w = (canvas.width - 190) * (it.value / max);
    ctx.fillStyle = 'rgba(148,163,184,0.85)';
    ctx.font = '500 20px ui-monospace, monospace';
    ctx.fillText(it.label.slice(0, 10), 16, y + rowH * 0.5 - 10);
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.85;
    ctx.fillRect(140, y + rowH * 0.18, Math.max(w, 2), rowH * 0.64);
    ctx.globalAlpha = 1;
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '500 18px ui-monospace, monospace';
    ctx.fillText(it.value.toFixed(3), 140 + w + 8, y + rowH * 0.5 - 9);
  });
}

function meanAttention(trace: LayerTrace, T: number, H: number): Float32Array {
  const out = new Float32Array(T * T);
  if (!trace.attnWeights) return out;
  for (let h = 0; h < H; h++) {
    for (let i = 0; i < T * T; i++) out[i] += trace.attnWeights[h * T * T + i] / H;
  }
  return out;
}

export class Model3D {
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private spec: ModelSpec;
  private slabs: Slab[] = [];
  private stageList: StageInfo[] = [];
  private tokenGroup = new THREE.Group();
  private flowGroup = new THREE.Group();
  private explodedGroup = new THREE.Group();
  private spinePoints: THREE.Vector3[] = [];
  private particles: THREE.Mesh[] = [];
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private pointerDown: { x: number; y: number } | null = null;
  private onSelect?: (id: string) => void;
  private focusId: string | null = null;
  private openedLayer: number | null = null;
  private result: RunResult | null = null;
  private camGoal = new THREE.Vector3(0, 22, 40);
  private lookGoal = new THREE.Vector3(0, 0, -30);
  private raf = 0;
  private clock = new THREE.Clock();
  private resizeObserver: ResizeObserver;
  private disposed = false;

  constructor(container: HTMLElement, spec: ModelSpec, onSelect?: (id: string) => void) {
    this.container = container;
    this.spec = spec;
    this.onSelect = onSelect;

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(container.clientWidth || 800, container.clientHeight || 600);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#050810');
    this.scene.fog = new THREE.FogExp2('#050810', 0.006);

    this.camera = new THREE.PerspectiveCamera(CAM_FOV, (container.clientWidth || 800) / (container.clientHeight || 600), 0.1, 600);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.rotateSpeed = 0.6;
    this.controls.zoomSpeed = 0.8;
    this.controls.maxDistance = 160;
    this.controls.minDistance = 4;

    // 灯光
    this.scene.add(new THREE.AmbientLight('#93c5fd', 0.9));
    const key = new THREE.DirectionalLight('#ffffff', 1.6);
    key.position.set(12, 24, 20);
    this.scene.add(key);
    const rim = new THREE.PointLight('#38bdf8', 120, 120);
    rim.position.set(-18, 10, -20);
    this.scene.add(rim);
    const warm = new THREE.PointLight('#fb923c', 90, 120);
    warm.position.set(18, -8, -50);
    this.scene.add(warm);

    this.scene.add(this.tokenGroup);
    this.scene.add(this.flowGroup);
    this.scene.add(this.explodedGroup);

    this.buildSpecObjects();
    this.resetView();

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.renderer.domElement.addEventListener('pointerdown', this.onPointerDown);
    this.renderer.domElement.addEventListener('pointerup', this.onPointerUp);

    this.animate();
  }

  getStages(): StageInfo[] {
    return this.stageList;
  }

  private buildSpecObjects(): void {
    const spec = this.spec;
    const nLayers = spec.blocks.length;
    const stageList: StageInfo[] = [];
    stageList.push({ id: 'tokenize', label: 'Tokenize · 分词', kind: 'tokenize', z: Z_TOKENS });
    stageList.push({ id: 'embed', label: 'Embedding + Position', kind: 'embedding', z: Z_EMBED });
    for (let i = 0; i < nLayers; i++) {
      const z = Z_BLOCK0 - i * Z_GAP;
      stageList.push({
        id: `block:${i}`,
        label: `${spec.blocks[i].label} · ${spec.blocks[i].ops.map((o) => o.kind).join(' → ')}`,
        kind: 'attention',
        z,
        index: i,
      });
    }
    const zFinal = Z_BLOCK0 - nLayers * Z_GAP;
    stageList.push({ id: 'final', label: 'Final RMSNorm', kind: 'norm', z: zFinal });
    stageList.push({ id: 'logits', label: 'Logits · Softmax', kind: 'logits', z: zFinal - 10 });
    stageList.push({ id: 'sample', label: 'Sample · Next Token', kind: 'sample', z: zFinal - 19 });
    this.stageList = stageList;

    for (const st of stageList) {
      if (st.id === 'tokenize') continue;
      const color = OP_COLORS[st.kind] ?? '#94a3b8';
      const group = new THREE.Group();
      group.position.set(0, 0, st.z);
      group.userData = { stageId: st.id };

      const backingMat = new THREE.MeshStandardMaterial({
        color: '#0b1426',
        metalness: 0.35,
        roughness: 0.55,
        transparent: true,
        opacity: 0.86,
        emissive: new THREE.Color(color).multiplyScalar(0.06),
      });
      const backing = new THREE.Mesh(new THREE.BoxGeometry(SLAB_W, SLAB_H, 0.55), backingMat);
      backing.userData = { stageId: st.id };
      group.add(backing);

      const edgeMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 });
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(SLAB_W + 0.12, SLAB_H + 0.12, 0.62)), edgeMat);
      group.add(edges);

      const heatCanvas = makeCanvas(HEAT_W, HEAT_H);
      const heatTexture = new THREE.CanvasTexture(heatCanvas);
      heatTexture.colorSpace = THREE.SRGBColorSpace;
      const heatMat = new THREE.MeshBasicMaterial({ map: heatTexture, transparent: true, opacity: 0.96 });
      const heatMesh = new THREE.Mesh(new THREE.PlaneGeometry(SLAB_W * 0.92, SLAB_H * 0.8), heatMat);
      heatMesh.position.z = 0.3;
      heatMesh.userData = { stageId: st.id };
      group.add(heatMesh);

      const { sprite, canvas: labelCanvas, texture: labelTexture } = makeLabelSprite(
        st.label,
        st.kind,
        st.id === 'embed' ? 'Token ID → 向量' : st.id.startsWith('block') ? 'Q/K/V → Attention → MLP → 残差' : undefined,
      );
      sprite.position.set(0, SLAB_H / 2 + 1.2, 0.6);
      group.add(sprite);

      const ringMat = new THREE.LineBasicMaterial({ color: '#f8fafc', transparent: true, opacity: 0 });
      const ring = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(SLAB_W + 0.9, SLAB_H + 0.9, 0.8)), ringMat);
      group.add(ring);

      this.scene.add(group);
      this.slabs.push({
        id: st.id,
        kind: st.kind,
        label: st.label,
        z: st.z,
        index: st.index,
        group,
        backingMat,
        edgeMat,
        heatMat,
        heatMesh,
        heatCanvas,
        heatTexture,
        labelCanvas,
        labelTexture,
        labelSprite: sprite,
        ring,
        ringMat,
      });
    }

    // 主干流动曲线（粒子沿它运动，展示方向：输入 → 输出）
    this.spinePoints = stageList.map((s) => new THREE.Vector3(0, -SLAB_H / 2 - 1.4, s.z));
    if (this.spinePoints.length >= 2) {
      const curve = new THREE.CatmullRomCurve3(this.spinePoints);
      const tubeGeo = new THREE.TubeGeometry(curve, 160, 0.045, 6, false);
      const tubeMat = new THREE.MeshBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.28 });
      this.flowGroup.add(new THREE.Mesh(tubeGeo, tubeMat));
      for (let i = 0; i < 14; i++) {
        const p = new THREE.Mesh(
          new THREE.SphereGeometry(0.16, 10, 10),
          new THREE.MeshBasicMaterial({ color: i % 2 === 0 ? '#7dd3fc' : '#fbbf24' }),
        );
        p.userData = { curve, offset: i / 14 };
        this.particles.push(p);
        this.flowGroup.add(p);
      }
    }
  }

  resize(): void {
    const w = this.container.clientWidth || 800;
    const h = this.container.clientHeight || 600;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setResult(result: RunResult): void {
    this.result = result;
    const spec = this.spec;
    const T = result.T;
    const d = spec.dModel;
    const H = spec.nHeads;

    // ---------- token chips ----------
    this.clearGroup(this.tokenGroup);
    // 清理旧的连线（保留主干 tube/particles：它们也是 flowGroup 子节点，需区分）
    // 为避免误删主干，我们把连线单独放在一个子组里
    let linesGroup = this.flowGroup.getObjectByName('token-lines') as THREE.Group | undefined;
    if (!linesGroup) {
      linesGroup = new THREE.Group();
      linesGroup.name = 'token-lines';
      this.flowGroup.add(linesGroup);
    }
    this.clearGroup(linesGroup);

    const chipW = Math.min(2.6, (SLAB_W - 1.5) / Math.max(T, 1));
    const chipH = Math.min(1.8, chipW * 1.05);
    const totalW = chipW * T;
    for (let t = 0; t < T; t++) {
      const tok = result.tokens[t];
      const canvas = makeCanvas(256, 128);
      const hue = (t * 47) % 360;
      drawText(canvas, tok?.piece ?? `<${tok?.id}>`, {
        bg: `hsl(${hue} 55% 26%)`,
        color: '#f8fafc',
        border: `hsl(${hue} 80% 62%)`,
        font: '700 46px ui-sans-serif, system-ui, sans-serif',
        radius: 26,
      });
      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, side: THREE.DoubleSide });
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(chipW * 0.92, chipH * 0.92), mat);
      const x = -totalW / 2 + chipW * (t + 0.5);
      mesh.position.set(x, 0, Z_TOKENS);
      mesh.userData = { stageId: 'tokenize', tokenIndex: t };
      this.tokenGroup.add(mesh);

      // token 流动连线：从 token 芯片穿过每一层
      const xAt = (z: number) => x * Math.max(0.35, 1 - Math.abs(z) * 0.006);
      const pts: THREE.Vector3[] = [new THREE.Vector3(x, 0, Z_TOKENS), new THREE.Vector3(xAt(Z_EMBED), 0, Z_EMBED)];
      for (const slab of this.slabs) {
        if (slab.id === 'embed') continue;
        pts.push(new THREE.Vector3(xAt(slab.z), 0, slab.z));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const lineColor = new THREE.Color().setHSL(hue / 360, 0.75, 0.65);
      const lineMat = new THREE.LineBasicMaterial({ color: lineColor, transparent: true, opacity: 0.26 });
      linesGroup.add(new THREE.Line(geo, lineMat));
    }

    // token 标签
    const tokLabel = makeLabelSprite(`Tokens × ${T}`, 'tokenize', '输入文本 → 子词 / 字节 ID');
    tokLabel.sprite.scale.set(5.2, 1.14, 1);
    tokLabel.sprite.position.set(0, chipH + 1.9, Z_TOKENS);
    this.tokenGroup.add(tokLabel.sprite);

    // ---------- slabs ----------
    const slabMap = new Map(this.slabs.map((s) => [s.id, s]));

    const embedSlab = slabMap.get('embed');
    if (embedSlab) {
      drawHeatmap(embedSlab.heatCanvas, d, T, transposeToCols(result.embedding, T, d), maxAbsOf(result.embedding));
      embedSlab.heatTexture.needsUpdate = true;
    }

    for (const slab of this.slabs) {
      if (slab.id.startsWith('block:') && slab.index !== undefined) {
        const trace = result.layers[slab.index];
        if (trace) {
          drawHeatmap(slab.heatCanvas, d, T, transposeToCols(trace.output, T, d), maxAbsOf(trace.output));
          slab.heatTexture.needsUpdate = true;
        }
      }
    }

    const finalSlab = slabMap.get('final');
    if (finalSlab) {
      drawHeatmap(finalSlab.heatCanvas, d, T, transposeToCols(result.finalNorm, T, d), maxAbsOf(result.finalNorm));
      finalSlab.heatTexture.needsUpdate = true;
    }

    const logitsSlab = slabMap.get('logits');
    if (logitsSlab) {
      const items = result.topK.slice(0, 8).map((t) => ({ label: t.piece, value: t.prob }));
      drawBarChart(logitsSlab.heatCanvas, `P(next | context)  T=${result.T}`, items, '#60a5fa');
      logitsSlab.heatTexture.needsUpdate = true;
    }

    const sampleSlab = slabMap.get('sample');
    if (sampleSlab) {
      const ctx = sampleSlab.heatCanvas.getContext('2d')!;
      ctx.clearRect(0, 0, HEAT_W, HEAT_H);
      ctx.fillStyle = '#070b14';
      ctx.fillRect(0, 0, HEAT_W, HEAT_H);
      ctx.fillStyle = '#f472b6';
      ctx.font = '700 30px ui-sans-serif, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('采样结果 · 下一个 Token', HEAT_W / 2, 70);
      ctx.fillStyle = '#fdf2f8';
      ctx.font = '800 96px ui-sans-serif, system-ui, sans-serif';
      ctx.fillText(result.sampledPiece ? result.sampledPiece.slice(0, 12) : '—', HEAT_W / 2, 190);
      ctx.fillStyle = 'rgba(148,163,184,0.9)';
      ctx.font = '500 24px ui-monospace, monospace';
      ctx.fillText(`id=${result.sampledTokenId ?? '—'} · ${result.elapsedMs.toFixed(1)} ms`, HEAT_W / 2, 280);
      sampleSlab.heatTexture.needsUpdate = true;
    }

    // stage labels substitle 更新（采样结果）
    if (sampleSlab && result.sampledPiece) {
      sampleSlab.label = `Sample · → 「${result.sampledPiece.slice(0, 8)}」`;
      drawText(sampleSlab.labelCanvas, sampleSlab.label, { color: OP_COLORS.sample, font: '700 40px ui-sans-serif, system-ui, sans-serif' });
      sampleSlab.labelTexture.needsUpdate = true;
    }

    // 更新 token 标签
    // （简单的重新绘制：保持 sprite 贴图更新）

    if (this.openedLayer !== null) this.buildExploded(this.openedLayer);
    void H;
  }

  focusStage(id: string | null): void {
    this.focusId = id;
    if (id === null) {
      this.applyDim(null);
      this.resetView();
      return;
    }
    this.applyDim(id);
    const stage = this.stageList.find((s) => s.id === id);
    if (!stage) return;
    const z = stage.z;
    this.camGoal.set(0, 5.5, z + 25);
    this.lookGoal.set(0, 0, z);
    this.setRing(id);
  }

  openLayer(index: number | null): void {
    this.openedLayer = index;
    this.clearGroup(this.explodedGroup);
    if (index === null || !this.result) {
      this.applyDim(this.focusId);
      return;
    }
    this.buildExploded(index);
    const slab = this.slabs.find((s) => s.id === `block:${index}`);
    if (!slab) return;
    this.applyDim(`__exploded__:${index}`);
    this.focusId = `block:${index}`;
    this.camGoal.set(0, 7.5, slab.z + 39);
    this.lookGoal.set(0, 2.4, slab.z + 3);
    this.setRing(`block:${index}`);
  }

  private setRing(id: string | null): void {
    for (const slab of this.slabs) {
      slab.ringMat.opacity = slab.id === id ? 0.55 : 0;
      slab.ring.visible = slab.id === id;
    }
  }

  private applyDim(focusId: string | null): void {
    for (const slab of this.slabs) {
      let dim = false;
      if (focusId) {
        if (focusId.startsWith('__exploded__:')) {
          const idx = parseInt(focusId.split(':')[1], 10);
          dim = slab.index !== idx;
        } else {
          dim = slab.id !== focusId;
        }
      }
      slab.backingMat.opacity = dim ? 0.06 : 0.86;
      slab.edgeMat.opacity = dim ? 0.1 : 0.85;
      slab.heatMat.opacity = dim ? 0.08 : 0.96;
      (slab.labelSprite.material as THREE.SpriteMaterial).opacity = dim ? 0 : 1;
    }
    const showTokens = !focusId || focusId === 'tokenize';
    this.tokenGroup.visible = showTokens;
    const lines = this.flowGroup.getObjectByName('token-lines');
    if (lines) lines.visible = showTokens;
  }

  private buildExploded(index: number): void {
    this.clearGroup(this.explodedGroup);
    const result = this.result;
    if (!result) return;
    const trace = result.layers[index];
    if (!trace) return;
    const T = result.T;
    const d = this.spec.dModel;
    const H = this.spec.nHeads;
    const dMlp = this.spec.dMlp;
    const slab = this.slabs.find((s) => s.id === `block:${index}`);
    if (!slab) return;

    interface PanelData {
      title: string;
      rows: number;
      cols: number;
      data: Float32Array;
    }
    const panels: PanelData[] = [
      { title: 'Input Residual  [T×d]', rows: d, cols: T, data: transposeToCols(trace.input, T, d) },
      { title: 'Q  [T×d]', rows: d, cols: T, data: transposeToCols(trace.q ?? new Float32Array(T * d), T, d) },
      { title: 'K  [T×d]', rows: d, cols: T, data: transposeToCols(trace.k ?? new Float32Array(T * d), T, d) },
      { title: 'V  [T×d]', rows: d, cols: T, data: transposeToCols(trace.v ?? new Float32Array(T * d), T, d) },
      { title: 'Attention  [T×T] (head mean)', rows: T, cols: T, data: transposeToCols(meanAttention(trace, T, H), T, T) },
      { title: 'After Attention + Residual  [T×d]', rows: d, cols: T, data: transposeToCols(trace.afterAttn ?? trace.input, T, d) },
      { title: 'MLP Hidden (GELU)  [T×d_mlp]', rows: dMlp, cols: T, data: transposeToCols(trace.mlpHidden ?? new Float32Array(T * dMlp), T, dMlp) },
      { title: 'Output Residual  [T×d]', rows: d, cols: T, data: transposeToCols(trace.output, T, d) },
    ];

    const pw = 5.4;
    const ph = 3.1;
    const gx = 5.95;
    const colsN = 4;
    const baseZ = slab.z + 3.0;

    panels.forEach((p, i) => {
      const col = i % colsN;
      const row = Math.floor(i / colsN);
      const x = (col - (colsN - 1) / 2) * gx;
      const y = row === 0 ? 4.7 : -0.1;

      const group = new THREE.Group();
      group.position.set(x, y, baseZ);

      const canvas = makeCanvas(HEAT_W, HEAT_H);
      drawHeatmap(canvas, p.rows, p.cols, p.data, maxAbsOf(p.data));
      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;

      const border = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.PlaneGeometry(pw, ph)),
        new THREE.LineBasicMaterial({ color: OP_COLORS.attention, transparent: true, opacity: 0.8 }),
      );
      group.add(border);

      const mesh = new THREE.Mesh(
        new THREE.PlaneGeometry(pw * 0.96, ph * 0.9),
        new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 1 }),
      );
      group.add(mesh);

      const labelCanvas = makeCanvas(512, 72);
      drawText(labelCanvas, p.title, { color: '#e2e8f0', font: '600 30px ui-monospace, monospace' });
      const labelTex = new THREE.CanvasTexture(labelCanvas);
      labelTex.colorSpace = THREE.SRGBColorSpace;
      const label = new THREE.Sprite(new THREE.SpriteMaterial({ map: labelTex, transparent: true, depthWrite: false }));
      label.scale.set(5.2, 0.74, 1);
      label.position.set(0, ph / 2 + 0.62, 0);
      group.add(label);

      this.explodedGroup.add(group);
    });

    // 面板背后的暗色底板
    const plate = new THREE.Mesh(
      new THREE.PlaneGeometry(25.2, 12.6),
      new THREE.MeshBasicMaterial({ color: '#050a15', transparent: true, opacity: 0.78 }),
    );
    plate.position.set(0, 2.3, baseZ - 0.15);
    this.explodedGroup.add(plate);
  }

  resetView(): void {
    const zs = this.stageList.map((s) => s.z);
    const minZ = Math.min(...zs);
    const maxZ = Math.max(...zs);
    const midZ = (minZ + maxZ) / 2;
    const span = maxZ - minZ;
    const dist = span * 0.62 + 20;
    this.camGoal.set(7, 20, midZ + dist);
    this.lookGoal.set(0, 0, midZ);
    this.focusId = null;
    this.openedLayer = null;
    this.clearGroup(this.explodedGroup);
    this.applyDim(null);
    this.setRing(null);
  }

  private clearGroup(g: THREE.Group): void {
    const children = [...g.children];
    for (const child of children) {
      g.remove(child);
      child.traverse((o) => {
        const anyO = o as unknown as { geometry?: THREE.BufferGeometry; material?: THREE.Material | THREE.Material[] };
        if (anyO.geometry) anyO.geometry.dispose();
        const mats = Array.isArray(anyO.material) ? anyO.material : anyO.material ? [anyO.material] : [];
        for (const m of mats) {
          const mm = m as THREE.MeshBasicMaterial;
          if (mm.map) mm.map.dispose();
          m.dispose();
        }
      });
    }
  }

  private onPointerDown = (ev: PointerEvent): void => {
    this.pointerDown = { x: ev.clientX, y: ev.clientY };
  };

  private onPointerUp = (ev: PointerEvent): void => {
    if (!this.pointerDown) return;
    const dx = ev.clientX - this.pointerDown.x;
    const dy = ev.clientY - this.pointerDown.y;
    this.pointerDown = null;
    if (Math.hypot(dx, dy) > 6) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const targets: THREE.Object3D[] = [];
    for (const slab of this.slabs) targets.push(slab.heatMesh);
    for (const child of this.tokenGroup.children) if ((child as THREE.Mesh).isMesh) targets.push(child);
    const hits = this.raycaster.intersectObjects(targets, false);
    if (hits.length > 0) {
      const stageId = hits[0].object.userData?.stageId as string | undefined;
      if (stageId) this.onSelect?.(stageId);
    }
  };

  private animate = (): void => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.animate);
    const dt = this.clock.getDelta();
    const elapsed = this.clock.elapsedTime;

    // 相机平滑移动
    this.camera.position.lerp(this.camGoal, Math.min(1, dt * 3.6));
    this.controls.target.lerp(this.lookGoal, Math.min(1, dt * 3.6));

    // 粒子沿主干曲线流动
    for (const p of this.particles) {
      const curve = p.userData.curve as THREE.CatmullRomCurve3;
      const offset = p.userData.offset as number;
      const u = (elapsed * 0.045 + offset) % 1;
      const pt = curve.getPointAt(u);
      p.position.copy(pt);
      const s = 0.7 + 0.6 * Math.sin(elapsed * 3 + offset * 20) ** 2;
      p.scale.setScalar(s);
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.resizeObserver.disconnect();
    this.renderer.domElement.removeEventListener('pointerdown', this.onPointerDown);
    this.renderer.domElement.removeEventListener('pointerup', this.onPointerUp);
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}

/** 把 [T, d] 行主序转成 [d, T]（cols=T, rows=d）用于热力图：横轴=token，纵轴=特征维 */
function transposeToCols(data: Float32Array, T: number, rowsDim: number): Float32Array {
  const out = new Float32Array(rowsDim * T);
  for (let t = 0; t < T; t++) {
    for (let j = 0; j < rowsDim; j++) {
      out[j * T + t] = data[t * rowsDim + j];
    }
  }
  return out;
}

export { divergingCss };
