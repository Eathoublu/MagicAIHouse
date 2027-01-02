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

// ---------------------------------------------------------------------------
// 3D 空间文字大小 / 布局疏密 全局设置（所有 3D 标签共用，可实时调节）
// ---------------------------------------------------------------------------

export const TEXT_SCALE_MIN = 0.6;
export const TEXT_SCALE_MAX = 2.0;
export const DENSITY_MIN = 0.75;
export const DENSITY_MAX = 1.35;
/** size=1 时 3D 世界里的字高（世界单位）；各标签用 size 做相对倍率 */
const BASE_FONT_WORLD = 0.46;

let textScale = 1;
let layoutDensity = 1;
const textSprites = new Set<THREE.Sprite>();

export function getTextScale(): number {
  return textScale;
}
export function setTextScale(v: number): number {
  const n = Number.isFinite(v) ? v : 1;
  textScale = Math.max(TEXT_SCALE_MIN, Math.min(TEXT_SCALE_MAX, Math.round(n * 100) / 100));
  for (const sp of textSprites) applySpriteScale(sp);
  return textScale;
}
export function getDensity(): number {
  return layoutDensity;
}
export function setDensity(v: number): number {
  const n = Number.isFinite(v) ? v : 1;
  layoutDensity = Math.max(DENSITY_MIN, Math.min(DENSITY_MAX, Math.round(n * 100) / 100));
  return layoutDensity;
}
export function getRegisteredTextSpriteCount(): number {
  return textSprites.size;
}
export function getTextSpriteDebug(): { count: number; sampleScale: [number, number] | null } {
  const first = textSprites.values().next().value as THREE.Sprite | undefined;
  return { count: textSprites.size, sampleScale: first ? [first.scale.x, first.scale.y] : null };
}

function applySpriteScale(sprite: THREE.Sprite): void {
  const base = sprite.userData?.textBase as { w: number; h: number } | undefined;
  if (!base) return;
  sprite.scale.set(base.w * textScale, base.h * textScale, 1);
  const anchor = sprite.userData?.textAnchor as { baseY: number; gap: number; dir: 1 | -1 } | undefined;
  if (anchor) sprite.position.y = anchor.baseY + anchor.dir * (anchor.gap + (base.h * textScale) / 2);
}

export function registerTextSprite(sprite: THREE.Sprite, baseW: number, baseH: number): void {
  sprite.userData = { ...(sprite.userData ?? {}), textBase: { w: baseW, h: baseH } };
  textSprites.add(sprite);
  applySpriteScale(sprite);
}

/** 给文字精灵设锚点：按当前字号自动把精灵贴在 anchor 的一侧，字号变化时不会压到物体上 */
export function anchorTextSprite(sprite: THREE.Sprite, baseY: number, gap: number, dir: 1 | -1): void {
  sprite.userData = { ...(sprite.userData ?? {}), textAnchor: { baseY, gap, dir } };
  applySpriteScale(sprite);
}

const SANS_STACK = 'ui-sans-serif, system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", "Noto Sans SC", sans-serif';
const MONO_STACK = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';

let measureCtx: CanvasRenderingContext2D | null = null;
function getMeasureCtx(): CanvasRenderingContext2D {
  if (!measureCtx) measureCtx = makeCanvas(8, 8).getContext('2d')!;
  return measureCtx;
}

function wrapText(ctx: CanvasRenderingContext2D, text: string, font: string, maxW: number): string[] {
  ctx.font = font;
  const out: string[] = [];
  for (const raw of text.split('\n')) {
    if (!raw) {
      out.push('');
      continue;
    }
    const tokens = raw.match(/[\u2e80-\u9fff\uff00-\uffef]|[^\s\u2e80-\u9fff\uff00-\uffef]+\s*|\s+/g) ?? [raw];
    let cur = '';
    for (const tk of tokens) {
      const test = cur + tk;
      if (cur && ctx.measureText(test).width > maxW) {
        out.push(cur.trimEnd());
        cur = tk.trimStart();
      } else {
        cur = test;
      }
    }
    if (cur.trim().length) out.push(cur.trimEnd());
  }
  return out.length ? out : [''];
}

export interface SpriteLine {
  text: string;
  color?: string;
  px?: number;
  mono?: boolean;
  weight?: number;
}

export interface MultiLineSpriteOpts {
  size?: number;
  maxWidthPx?: number;
  padX?: number;
  padY?: number;
  bg?: string;
  border?: string;
  radius?: number;
}

/** 多行文字精灵：按实测文字宽度生成画布（不拉伸），统一以「字号倍率 size」决定世界里字高 */
export function makeMultiLineSprite(lines: SpriteLine[], opts: MultiLineSpriteOpts = {}): LabelSprite {
  const size = opts.size ?? 1;
  const maxWidthPx = opts.maxWidthPx ?? 1400;
  const padX = opts.padX ?? 14;
  const padY = opts.padY ?? 8;
  const ctx = getMeasureCtx();
  const prepared = lines.map((l) => {
    const px = l.px ?? 48;
    const font = `${l.weight ?? 700} ${px}px ${l.mono ? MONO_STACK : SANS_STACK}`;
    ctx.font = font;
    const wrapped = wrapText(ctx, l.text, font, maxWidthPx);
    const widths = wrapped.map((t) => Math.ceil(ctx.measureText(t).width));
    return { color: l.color ?? '#e2e8f0', px, font, wrapped, widths, lineH: Math.ceil(px * 1.3) };
  });
  const maxW = Math.max(40, ...prepared.flatMap((p) => p.widths));
  const canvasW = Math.max(64, Math.min(2048, maxW + padX * 2));
  const totalH = prepared.reduce((a, p) => a + p.lineH * p.wrapped.length, 0);
  const canvasH = Math.max(48, Math.ceil(totalH + padY * 2));
  const canvas = makeCanvas(canvasW, canvasH);
  const c = canvas.getContext('2d')!;
  c.clearRect(0, 0, canvasW, canvasH);
  if (opts.bg || opts.border) {
    const r = opts.radius ?? 22;
    if (opts.bg) {
      c.fillStyle = opts.bg;
      c.beginPath();
      c.roundRect(2, 2, canvasW - 4, canvasH - 4, r);
      c.fill();
    }
    if (opts.border) {
      c.strokeStyle = opts.border;
      c.lineWidth = 3;
      c.beginPath();
      c.roundRect(3, 3, canvasW - 6, canvasH - 6, r);
      c.stroke();
    }
  }
  c.textAlign = 'center';
  c.textBaseline = 'middle';
  let y = padY;
  for (const p of prepared) {
    c.fillStyle = p.color;
    c.font = p.font;
    for (let i = 0; i < p.wrapped.length; i++) {
      c.fillText(p.wrapped[i], canvasW / 2, y + p.lineH * (i + 0.5), canvasW - padX * 2);
    }
    y += p.lineH * p.wrapped.length;
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: texture, transparent: true, depthWrite: false });
  const sprite = new THREE.Sprite(mat);
  const refPx = prepared[0]?.px ?? 48;
  const worldFontH = BASE_FONT_WORLD * size;
  const baseH = (worldFontH * canvasH) / refPx;
  const baseW = baseH * (canvasW / canvasH);
  registerTextSprite(sprite, baseW, baseH);
  return { sprite, canvas, texture };
}

export interface TextSpriteOpts {
  color?: string;
  sub?: string;
  subColor?: string;
  weight?: number;
  mono?: boolean;
  size?: number;
  maxWidthPx?: number;
  bg?: string;
  border?: string;
  radius?: number;
}

export function makeTextSprite(text: string, opts: TextSpriteOpts = {}): LabelSprite {
  const lines: SpriteLine[] = [{ text, color: opts.color ?? '#e2e8f0', px: 48, mono: opts.mono, weight: opts.weight ?? 700 }];
  if (opts.sub) lines.push({ text: opts.sub, color: opts.subColor ?? 'rgba(148,163,184,0.95)', px: 28, mono: true, weight: 500 });
  return makeMultiLineSprite(lines, { size: opts.size, maxWidthPx: opts.maxWidthPx, bg: opts.bg, border: opts.border, radius: opts.radius });
}

/** 兼容旧调用：size 现在是相对字号倍率（1 ≈ 0.46 世界单位的字高），不再直接是精灵宽度 */
export function makeLabelSprite(text: string, color: string, sub?: string, size = 1, opts: { maxWidthPx?: number } = {}): LabelSprite {
  return makeTextSprite(text, { color, sub, size, maxWidthPx: opts.maxWidthPx });
}

export function disposeObject(root: THREE.Object3D): void {
  root.traverse((o) => {
    if ((o as THREE.Sprite).isSprite) textSprites.delete(o as THREE.Sprite);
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
