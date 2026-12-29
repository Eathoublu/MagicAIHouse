// 发散色图：负值=蓝/青，零=深底，正值=橙/红。用于矩阵色块热力图。
export function divergingRgb(v: number): [number, number, number] {
  const x = Math.max(-1, Math.min(1, v));
  const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
  if (x < 0) {
    const t = -x;
    if (t < 0.5) {
      const k = t / 0.5;
      return [lerp(15, 29, k), lerp(23, 78, k), lerp(42, 216, k)];
    }
    const k = (t - 0.5) / 0.5;
    return [lerp(29, 56, k), lerp(78, 189, k), lerp(216, 248, k)];
  }
  if (x < 0.5) {
    const k = x / 0.5;
    return [lerp(15, 245, k), lerp(23, 158, k), lerp(42, 11, k)];
  }
  const k = (x - 0.5) / 0.5;
  return [lerp(245, 244, k), lerp(158, 63, k), lerp(11, 94, k)];
}

export function divergingCss(v: number, alpha = 1): string {
  const [r, g, b] = divergingRgb(v);
  return alpha >= 1 ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},${alpha})`;
}

export function maxAbsOf(data: Float32Array | number[]): number {
  let m = 0;
  for (let i = 0; i < data.length; i++) {
    const a = Math.abs(data[i]);
    if (a > m) m = a;
  }
  return m || 1;
}

export function matrixStats(data: Float32Array): { min: number; max: number; mean: number; maxAbs: number } {
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let maxAbs = 0;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    const a = Math.abs(v);
    if (a > maxAbs) maxAbs = a;
  }
  return { min, max, mean: sum / (data.length || 1), maxAbs: maxAbs || 1 };
}
