import * as THREE from 'three';
import { divergingRgb } from './colors';

export function makeCanvas(w: number, h: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

/** 把 rows×cols 矩阵画成色块热力图 */
export function drawHeatmap(canvas: HTMLCanvasElement, rows: number, cols: number, data: Float32Array, maxAbs: number): void {
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#070b14';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (rows <= 0 || cols <= 0 || data.length === 0) return;
  const small = makeCanvas(cols, rows);
  const sctx = small.getContext('2d')!;
  const img = sctx.createImageData(cols, rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = (data[r * cols + c] ?? 0) / (maxAbs || 1);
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

export interface TextDrawOpts {
  color?: string;
  bg?: string;
  font?: string;
  align?: CanvasTextAlign;
  radius?: number;
  border?: string;
  sub?: string;
  subColor?: string;
  padX?: number;
}

export function drawText(canvas: HTMLCanvasElement, text: string, opts: TextDrawOpts = {}): void {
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
  ctx.font = opts.font ?? `600 ${Math.floor(canvas.height * 0.42)}px ui-sans-serif, system-ui, sans-serif`;
  const cx = opts.align === 'left' ? (opts.padX ?? 22) : canvas.width / 2;
  const cy = opts.sub ? canvas.height * 0.38 : canvas.height / 2;
  ctx.fillText(text, cx, cy, canvas.width - 24);
  if (opts.sub) {
    ctx.font = `500 ${Math.floor(canvas.height * 0.22)}px ui-monospace, monospace`;
    ctx.fillStyle = opts.subColor ?? 'rgba(148,163,184,0.95)';
    ctx.fillText(opts.sub, cx, canvas.height * 0.74, canvas.width - 24);
  }
}

export function drawBarChart(canvas: HTMLCanvasElement, title: string, items: { label: string; value: number }[], color: string): void {
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#070b14';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = color;
  ctx.font = '700 22px ui-sans-serif, system-ui, sans-serif';
  ctx.textBaseline = 'top';
  ctx.textAlign = 'left';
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

export interface LabelSprite {
  sprite: THREE.Sprite;
  canvas: HTMLCanvasElement;
  texture: THREE.CanvasTexture;
}

export function makeLabelSprite(text: string, color: string, sub?: string, scale = 4.4): LabelSprite {
  const canvas = makeCanvas(512, 112);
  drawText(canvas, text, { color, font: '700 40px ui-sans-serif, system-ui, sans-serif', sub });
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: texture, transparent: true, depthWrite: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(scale, scale * 0.22, 1);
  return { sprite, canvas, texture };
}

export function disposeObject(root: THREE.Object3D): void {
  root.traverse((o) => {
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
