import * as THREE from 'three';
import type { AlgoSpec } from '../model/algos';
import { Rng } from '../model/rng';
import { divergingRgb } from './colors';
import { disposeObject, drawHeatmap, drawText, makeCanvas, makeLabelSprite } from './textures';

/** 独立算法的 3D 场景（可重建；参数变化时由 lab 重新 build） */
export class AlgoView {
  readonly group = new THREE.Group();
  readonly bounds = { width: 34, height: 20 };
  private spec: AlgoSpec;
  private params: Record<string, number>;

  constructor(spec: AlgoSpec, params: Record<string, number>) {
    this.spec = spec;
    this.params = { ...params };
    this.build();
  }

  private addLabel(text: string, color: string, x: number, y: number, scale = 5.2): void {
    const lbl = makeLabelSprite(text, color, undefined, scale);
    lbl.sprite.position.set(x, y, 0.6);
    this.group.add(lbl.sprite);
  }

  private addPanelImage(canvas: HTMLCanvasElement, w: number, h: number, x: number, y: number): void {
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ map: tex, transparent: true }));
    mesh.position.set(x, y, 0.2);
    const border = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.PlaneGeometry(w + 0.12, h + 0.12)),
      new THREE.LineBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.8 }),
    );
    border.position.set(x, y, 0.25);
    this.group.add(mesh);
    this.group.add(border);
  }

  private addBars(values: number[], x0: number, y0: number, spacing: number, heightScale: number, colorFn?: (i: number, v: number) => string): THREE.Mesh[] {
    const meshes: THREE.Mesh[] = [];
    values.forEach((v, i) => {
      const h = Math.max(0.06, Math.abs(v) * heightScale);
      const geo = new THREE.BoxGeometry(spacing * 0.72, h, 0.72);
      const color = colorFn ? colorFn(i, v) : v >= 0 ? '#fb923c' : '#38bdf8';
      const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color, roughness: 0.4, metalness: 0.25, emissive: new THREE.Color(color).multiplyScalar(0.18) }));
      mesh.position.set(x0 + i * spacing, y0 + h / 2, 0);
      this.group.add(mesh);
      meshes.push(mesh);
    });
    return meshes;
  }

  private build(): void {
    switch (this.spec.id) {
      case 'rmsnorm':
        this.buildRmsNorm();
        break;
      case 'softmax':
        this.buildSoftmax();
        break;
      case 'swiglu':
        this.buildSwiGLU();
        break;
      case 'positional':
        this.buildPositional();
        break;
      case 'sampling':
        this.buildSampling();
        break;
      case 'dropout':
        this.buildDropout();
        break;
    }
  }

  private buildRmsNorm(): void {
    const rng = new Rng((this.params.seed ?? 7) * 97 + 13);
    const n = 16;
    const xs: number[] = Array.from({ length: n }, () => rng.normal() * 2.2);
    const rms = Math.sqrt(xs.reduce((a, b) => a + b * b, 0) / n + 1e-5);
    const ys = xs.map((x) => x / rms);
    this.addLabel('输入 x（动态激活，长度 d）', '#7dd3fc', -10, 7.2, 6.2);
    this.addBars(xs, -15, -1, 0.95, 1.3);
    this.addLabel('RMSNorm(x) · γ（归一化后）', '#fbbf24', 10, 7.2, 6.2);
    this.addBars(ys, 5, -1, 0.95, 1.3, (_i, v) => (v >= 0 ? '#fbbf24' : '#34d399'));
    const c = makeCanvas(512, 120);
    drawText(c, `RMS = ${rms.toFixed(2)}  →  每个分量 ÷ RMS（保留方向，去除整体尺度）`, { color: '#cbd5e1', font: '600 26px ui-monospace, monospace' });
    const sprite = makeLabelSprite('', '#fff', undefined, 1);
    sprite.sprite.visible = false;
    this.addPanelImage(c, 16, 3.6, 0, -7.5);
  }

  private buildSoftmax(): void {
    const T = this.params.temperature ?? 1.0;
    const logits = [2.6, 2.1, 1.7, 1.2, 0.9, 0.4, 0.1, -0.3, -0.8, -1.4];
    const scaled = logits.map((z) => z / T);
    const max = Math.max(...scaled);
    const exps = scaled.map((z) => Math.exp(z - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sum);
    const entropy = -probs.reduce((a, p) => a + (p > 0 ? p * Math.log2(p) : 0), 0);

    this.addLabel('logits z（未归一化分数，可正可负）', '#93c5fd', -8.5, 7.6, 6.2);
    this.addBars(logits, -15, -2, 1.45, 1.6);
    this.addLabel(`softmax(z / T) ，T=${T.toFixed(2)}，H=${entropy.toFixed(2)} bit`, '#fcd34d', 8.5, 7.6, 6.2);
    this.addBars(probs, 0.6, -2, 1.45, 16, (_i, v) => (v > 0.08 ? '#f59e0b' : '#38bdf8'));
    const c = makeCanvas(512, 110);
    drawText(c, `熵 H(p) = ${entropy.toFixed(2)} bit  ${T < 1 ? '（T<1 → 更尖锐、更确定）' : T > 1 ? '（T>1 → 更平坦、更随机）' : '（T=1 → 原始 softmax）'}`, { color: '#e2e8f0', font: '600 24px ui-monospace, monospace' });
    this.addPanelImage(c, 16, 3.4, 0, -8.2);
  }

  private buildSwiGLU(): void {
    const limit = this.params.limit ?? 10;
    const nx = 48;
    const ny = 32;
    const xMin = -6, xMax = 6, yMin = -2.5, yMax = 2.5;
    const pos = new Float32Array(nx * ny * 3);
    const col = new Float32Array(nx * ny * 3);
    const zOf = (x: number, y: number) => {
      const xc = Math.max(-limit, Math.min(limit, x));
      const silu = xc / (1 + Math.exp(-xc));
      return (silu * y) / 3.2;
    };
    let maxAbs = 0.001;
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const x = xMin + ((xMax - xMin) * ix) / (nx - 1);
        const y = yMin + ((yMax - yMin) * iy) / (ny - 1);
        const z = zOf(x, y);
        if (Math.abs(z) > maxAbs) maxAbs = Math.abs(z);
        const idx = (iy * nx + ix) * 3;
        pos[idx] = x;
        pos[idx + 1] = z;
        pos[idx + 2] = y;
      }
    }
    for (let i = 0; i < nx * ny; i++) {
      const z = pos[i * 3 + 1] / maxAbs;
      const [r, g, b] = divergingRgb(z);
      col[i * 3] = r / 255;
      col[i * 3 + 1] = g / 255;
      col[i * 3 + 2] = b / 255;
    }
    const indices: number[] = [];
    for (let iy = 0; iy < ny - 1; iy++) {
      for (let ix = 0; ix < nx - 1; ix++) {
        const a = iy * nx + ix;
        const b = a + 1;
        const c = a + nx;
        const d = a + nx + 1;
        indices.push(a, c, b, b, c, d);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.45, metalness: 0.25 }));
    mesh.position.set(0, 2.2, 0);
    this.group.add(mesh);
    // 坐标轴
    const axes = new THREE.Group();
    const axMat = new THREE.LineBasicMaterial({ color: '#64748b' });
    const pts = [new THREE.Vector3(-7, 2.2, 0), new THREE.Vector3(7, 2.2, 0), new THREE.Vector3(0, 2.2, -4), new THREE.Vector3(0, 2.2, 4), new THREE.Vector3(0, 2.2, 0), new THREE.Vector3(0, 7, 0)];
    axes.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), axMat));
    this.group.add(axes);
    this.addLabel('SwiGLU 曲面：高 = SiLU(x·W_gate) ⊙ (y·W_up) ，钳制 limit=' + limit, '#fda4af', 0, 10.2, 7.5);
    this.addLabel('x（gate 输入）→', '#94a3b8', 6.6, 1.0, 4.2);
    this.addLabel('y（up 输入）→', '#94a3b8', 0.2, -3.6, 4.2);
  }

  private buildPositional(): void {
    const theta = (this.params.theta ?? 10) * 1000;
    const P = 32;
    const D = 64;
    const data = new Float32Array(P * D);
    for (let pos = 0; pos < P; pos++) {
      for (let j = 0; j < D; j++) {
        const pair = Math.floor(j / 2);
        const angle = pos / Math.pow(theta, (2 * pair) / D);
        data[pos * D + j] = j % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
      }
    }
    const canvas = makeCanvas(512, 300);
    drawHeatmap(canvas, P, D, data, 1);
    this.addPanelImage(canvas, 17, 11, 0, 2.4);
    this.addLabel(`正弦位置编码 PE(pos, dim)，θ = ${theta.toFixed(0)}，pos 0..${P - 1}，dim 0..${D - 1}`, '#7dd3fc', 0, 9.6, 7.4);
    const c = makeCanvas(512, 110);
    drawText(c, '不同维度 = 不同频率的 sin/cos 波 → 每个位置有唯一“相位指纹”；RoPE 用同样的旋转思想注入 Q/K', { color: '#e2e8f0', font: '600 22px ui-monospace, monospace' });
    this.addPanelImage(c, 18, 3.2, 0, -7.4);
  }

  private buildSampling(): void {
    const T = this.params.temperature ?? 1.0;
    const k = Math.max(1, Math.round(this.params.topk ?? 8));
    const pTopP = this.params.topp ?? 1.0;
    const logits = [2.6, 2.2, 1.8, 1.4, 1.0, 0.6, 0.3, 0.0, -0.4, -0.9];
    const labels = ['的', '模型', '原理', '学习', 'AI', '词', '层', '向量', '矩阵', '采样'];
    const scaled = logits.map((z) => z / T);
    const max = Math.max(...scaled);
    const exps = scaled.map((z) => Math.exp(z - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sum);
    const order = probs.map((p, i) => ({ p, i })).sort((a, b) => b.p - a.p);
    const kept = new Set<number>();
    let cum = 0;
    for (const { i, p } of order) {
      if (kept.size < k) {
        kept.add(i);
        cum += p;
        if (cum >= pTopP) break;
      }
    }
    // 重新归一化用于采样展示
    const keptSum = [...kept].reduce((a, i) => a + probs[i], 0) || 1;
    const rng = new Rng(20261230);
    let r = rng.uniform();
    let picked = [...kept][0];
    for (const { i } of order) {
      if (!kept.has(i)) continue;
      picked = i;
      r -= probs[i] / keptSum;
      if (r <= 0) break;
    }
    this.addLabel(`候选 token 概率（T=${T.toFixed(2)}，Top-K=${k}，Top-P=${pTopP.toFixed(2)}）`, '#93c5fd', -3, 8.2, 7);
    probs.forEach((p, i) => {
      const h = Math.max(0.12, p * 26);
      const isKept = kept.has(i);
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(1.15, h, 1.15),
        new THREE.MeshStandardMaterial({
          color: i === picked ? '#fde047' : isKept ? '#f59e0b' : '#334155',
          emissive: new THREE.Color(i === picked ? '#fde047' : isKept ? '#f59e0b' : '#0f172a').multiplyScalar(i === picked ? 0.5 : 0.1),
          roughness: 0.4,
          metalness: 0.2,
        }),
      );
      mesh.position.set(-14 + i * 3.1, -5 + h / 2, 0);
      this.group.add(mesh);
      const c = makeCanvas(160, 64);
      drawText(c, `${labels[i]} ${(p * 100).toFixed(1)}%`, { color: isKept ? '#fef3c7' : '#64748b', font: '600 24px ui-sans-serif, system-ui, sans-serif' });
      const tex = new THREE.CanvasTexture(c);
      tex.colorSpace = THREE.SRGBColorSpace;
      const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }));
      sp.scale.set(2.2, 0.88, 1);
      sp.position.set(-14 + i * 3.1, -6.2, 0.5);
      this.group.add(sp);
    });
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.42, 16, 16), new THREE.MeshBasicMaterial({ color: '#fde047' }));
    const pickedH = Math.max(0.12, probs[picked] * 26);
    ball.position.set(-14 + picked * 3.1, -5 + pickedH + 1.1, 0);
    this.group.add(ball);
    this.addLabel(`采样结果 →「${labels[picked]}」(id)`, '#fde047', 10.5, 5.6, 6);
  }

  private buildDropout(): void {
    const p = this.params.p ?? 0.3;
    const rng = new Rng((this.params.seed ?? 3) * 131 + 7);
    const cols = 14;
    const rows = 8;
    const scale = 1 / (1 - p);
    const c = makeCanvas(512, 110);
    drawText(c, `训练时 Dropout：E[y]=x（除以 1−p 保持期望）；推理时关闭（y=x）`, { color: '#e2e8f0', font: '600 24px ui-monospace, monospace' });
    this.addPanelImage(c, 20, 3.8, 0, -7.8);
    for (let r = 0; r < rows; r++) {
      for (let cidx = 0; cidx < cols; cidx++) {
        const keep = rng.uniform() >= p;
        const w = 1.5;
        const mesh = new THREE.Mesh(
          new THREE.BoxGeometry(w, w, keep ? 1.0 * scale * 0.8 : 0.12),
          new THREE.MeshStandardMaterial({
            color: keep ? '#38bdf8' : '#7f1d1d',
            transparent: true,
            opacity: keep ? 0.95 : 0.55,
            roughness: 0.4,
            metalness: 0.25,
          }),
        );
        mesh.position.set((cidx - (cols - 1) / 2) * 1.65, (r - (rows - 1) / 2) * 1.65 + 0.8, 0);
        this.group.add(mesh);
      }
    }
    this.addLabel(`Dropout 掩码（p=${p.toFixed(2)}）：蓝=保留并 ×${scale.toFixed(2)}，红=丢弃`, '#fda4af', 0, 9.4, 7);
  }

  dispose(): void {
    disposeObject(this.group);
  }
}
