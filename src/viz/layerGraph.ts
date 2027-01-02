import * as THREE from 'three';
import type { GraphEdgeSpec, GraphNodeSpec, GraphStepSpec, LayerGraphSpec } from '../model/architectures';
import type { NodeValues } from '../model/values';
import type { SpriteLine } from './textures';
import {
  anchorTextSprite,
  disposeObject,
  drawHeatmap,
  getDensity,
  makeCanvas,
  makeLabelSprite,
  makeMultiLineSprite,
  makeTextSprite,
} from './textures';
import { Rng } from '../model/rng';
import { headBlocksForWeight } from '../model/multihead';

const NODE_W = 3.3;
const NODE_H = 2.05;

interface NodeDisp {
  spec: GraphNodeSpec;
  x: number;
  y: number;
  group: THREE.Group;
  panel: THREE.Mesh;
  panelMat: THREE.MeshBasicMaterial;
  canvas: HTMLCanvasElement;
  texture: THREE.CanvasTexture;
  borderMat: THREE.LineBasicMaterial;
  labelSprite: THREE.Sprite;
  labelMat: THREE.SpriteMaterial;
  shapeSprite: THREE.Sprite;
  shapeMat: THREE.SpriteMaterial;
  ring: THREE.LineSegments;
  ringMat: THREE.LineBasicMaterial;
  producedBy: number[];
}

interface EdgeDisp {
  spec: GraphEdgeSpec;
  stepIndex: number;
  curve: THREE.Curve<THREE.Vector3>;
  mat: THREE.MeshBasicMaterial;
  arrowMat: THREE.MeshBasicMaterial;
  particles: THREE.Mesh[];
  particleMats: THREE.MeshBasicMaterial[];
  labelMat?: THREE.SpriteMaterial;
  particlesVisible: boolean;
}

export interface LayerGraphCallbacks {
  onSelectNode?: (nodeId: string) => void;
}

export interface LayerGraphOptions {
  showWeights?: boolean;
  multiHead?: boolean;
  multiHeadCfg?: { nHeads: number; nKvHeads: number; dModel: number; dHead: number };
}

function hashStr(s: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

export class LayerGraph {
  readonly group = new THREE.Group();
  readonly spec: LayerGraphSpec;
  readonly pickTargets: THREE.Mesh[] = [];
  readonly bounds: { width: number; height: number };
  private weightGroup = new THREE.Group();
  private multiGroup = new THREE.Group();
  private showWeights = true;
  private multiHead = false;
  private mhCfg: { nHeads: number; nKvHeads: number; dModel: number; dHead: number };
  private baseBounds: { width: number; height: number };
  private nodes = new Map<string, NodeDisp>();
  private edges: EdgeDisp[] = [];
  private values: Record<string, NodeValues>;
  private localDone = 0;
  private selected: string | null = null;
  private activeEdges: EdgeDisp[] = [];
  private writingNodes = new Set<string>();
  private callbacks: LayerGraphCallbacks;
  private orbitRings: THREE.Mesh[] = [];
  private weightMinY = -14.5;
  private multiMinY = 0;
  private multiMaxY = 0;

  constructor(spec: LayerGraphSpec, values: Record<string, NodeValues>, callbacks: LayerGraphCallbacks = {}, opts: LayerGraphOptions = {}) {
    this.spec = spec;
    this.values = values;
    this.callbacks = callbacks;
    this.showWeights = opts.showWeights ?? true;
    this.multiHead = opts.multiHead ?? false;
    this.mhCfg = opts.multiHeadCfg ?? { nHeads: 1, nKvHeads: 1, dModel: 0, dHead: 0 };

    const producedBy = new Map<string, number[]>();
    spec.steps.forEach((st, si) => {
      for (const out of st.outputs) {
        if (!producedBy.has(out)) producedBy.set(out, []);
        producedBy.get(out)!.push(si);
      }
    });

    // ---- layout ----
    const colOf = new Map<string, number>();
    const rowNext = [1, 1];
    const inputNode = spec.nodes.find((n) => n.isInput);
    if (inputNode) {
      colOf.set(inputNode.id, 0);
      rowNext[inputNode.row] = 1;
    }
    for (const st of spec.steps) {
      const fresh = st.outputs.filter((id) => !colOf.has(id));
      if (fresh.length === 0) continue;
      const byRow = new Map<number, GraphNodeSpec[]>();
      for (const id of fresh) {
        const node = spec.nodes.find((n) => n.id === id);
        if (!node) continue;
        if (!byRow.has(node.row)) byRow.set(node.row, []);
        byRow.get(node.row)!.push(node);
      }
      for (const [row, list] of byRow.entries()) {
        let col = rowNext[row];
        for (const inp of st.inputs) {
          const inCol = colOf.get(inp);
          const inNode = spec.nodes.find((n) => n.id === inp);
          if (inCol !== undefined && inNode && inNode.row === row) col = Math.max(col, inCol + 1);
        }
        for (const n of list) colOf.set(n.id, col);
        rowNext[row] = Math.max(rowNext[row], col + 1);
      }
    }
    let maxCol = 0;
    for (const c of colOf.values()) maxCol = Math.max(maxCol, c);
    // 布局疏密：由全局设置 density 统一缩放（列距 / 行距 / 堆叠距）
    const density = getDensity();
    const COL_GAP = (maxCol >= 8 ? 4.15 : 4.7) * density;
    const STACK_GAP = 3.7 * density;
    const ROW_Y = [8.2 * density, -8.4 * density];
    const width = maxCol * COL_GAP + NODE_W + 6.5;
    const height = 28;

    // 同一 (row, col) 内多个节点垂直堆叠
    const groups = new Map<string, GraphNodeSpec[]>();
    for (const n of spec.nodes) {
      const c = colOf.get(n.id) ?? 0;
      const key = `${n.row}:${c}`;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key)!.push(n);
    }

    for (const node of spec.nodes) {
      const col = colOf.get(node.id) ?? 0;
      const key = `${node.row}:${col}`;
      const list = groups.get(key) ?? [node];
      const idx = list.indexOf(node);
      const x = (col - maxCol / 2) * COL_GAP;
      const y = ROW_Y[node.row] + (idx - (list.length - 1) / 2) * STACK_GAP;
      const disp = this.createNode(node, x, y, producedBy.get(node.id) ?? []);
      this.nodes.set(node.id, disp);
      this.group.add(disp.group);
    }

    for (const edge of spec.edges) this.createEdge(edge);

    this.bounds = { width, height };
    this.baseBounds = { width, height };
    // 固定权重矩阵图层（橙色）+ 多头注意力图层
    this.group.add(this.weightGroup);
    this.group.add(this.multiGroup);
    this.buildWeightLayer();
    this.buildMultiHeadLayer();
    this.applyLayerVisibility();
    // 选中/活动节点的动态环绕高亮（两条旋转轨道环）
    for (let i = 0; i < 2; i++) {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(NODE_W * 0.62, 0.045, 8, 64),
        new THREE.MeshBasicMaterial({ color: i === 0 ? '#22d3ee' : '#fde047', transparent: true, opacity: 0.95 }),
      );
      ring.visible = false;
      ring.position.z = 0.4;
      this.group.add(ring);
      this.orbitRings.push(ring);
    }
    this.setValues(values);
    this.setCursor(0);
  }

  private buildWeightLayer(): void {
    interface WItem { symbol: string; name: string; shape: string; note?: string; outputNodeId?: string }
    const seen = new Set<string>();
    const items: WItem[] = [];
    for (const st of this.spec.steps) {
      for (const w of st.weights ?? []) {
        const key = `${w.symbol}|${w.shape}`;
        if (seen.has(key)) continue;
        seen.add(key);
        items.push({ symbol: w.symbol, name: w.name, shape: w.shape, note: w.note, outputNodeId: st.outputs[0] });
      }
    }
    if (items.length === 0) return;
    const density = getDensity();
    const cols = Math.min(8, items.length);
    const rows = Math.ceil(items.length / cols);
    const effWidth = Math.max(24, this.baseBounds.width - 4);
    const spacing = Math.min(4.4 * density, effWidth / cols);
    const cardW = Math.min(3.0 * density, spacing * 0.78);
    const cardH = 1.85 * density;
    const rowGap = 4.3 * density;
    const startY = -16.2 * density;
    items.forEach((w, i) => {
      const col = i % cols;
      const row = Math.floor(i / cols);
      const x = (col - (cols - 1) / 2) * spacing;
      const y = startY - row * rowGap;
      const g = new THREE.Group();
      g.position.set(x, y, 0);
      const canvas = makeCanvas(256, 160);
      const rng = new Rng((hashStr(w.symbol) + 7919) >>> 0);
      const N = 12;
      const data = new Float32Array(N * N);
      for (let k = 0; k < data.length; k++) data[k] = rng.normal() * 0.5;
      drawHeatmap(canvas, N, N, data, 1.6);
      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      const panel = new THREE.Mesh(new THREE.PlaneGeometry(cardW, cardH), new THREE.MeshBasicMaterial({ map: tex, transparent: true, side: THREE.DoubleSide }));
      panel.userData = { weightSymbol: w.symbol };
      g.add(panel);
      this.pickTargets.push(panel);
      const border = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.PlaneGeometry(cardW + 0.08, cardH + 0.08)),
        new THREE.LineBasicMaterial({ color: '#f59e0b', transparent: true, opacity: 0.95 }),
      );
      border.position.z = 0.02;
      g.add(border);
      const lbl = makeLabelSprite(`${w.symbol} 🔒`, '#fbbf24', undefined, 0.95, { maxWidthPx: 260 });
      lbl.sprite.position.set(0, 0, 0.1);
      anchorTextSprite(lbl.sprite, cardH / 2, 0.2, 1);
      g.add(lbl.sprite);
      const ssp = makeTextSprite(`[ ${w.shape} ] · 固定权重`, { color: '#fcd34d', mono: true, weight: 600, size: 0.66, maxWidthPx: 380 });
      ssp.sprite.position.set(0, 0, 0.1);
      anchorTextSprite(ssp.sprite, -cardH / 2, 0.18, -1);
      g.add(ssp.sprite);
      // 连到对应算子输出节点（金色细管）
      const out = w.outputNodeId ? this.nodes.get(w.outputNodeId) : undefined;
      if (out) {
        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(x, y + cardH / 2 + 0.2, 0.1),
          new THREE.Vector3((x + out.x) / 2, (y + out.y) / 2 - 1.2 * density, 0.1),
          new THREE.Vector3(out.x, out.y - NODE_H / 2 - 1.25 * density, 0.1),
        );
        const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 16, 0.04, 6, false), new THREE.MeshBasicMaterial({ color: '#f59e0b', transparent: true, opacity: 0.45 }));
        this.weightGroup.add(tube);
      }
      this.weightGroup.add(g);
      this.weightMinY = Math.min(this.weightMinY, y - cardH / 2 - 2.0);
    });
    // 标题
    const title = makeLabelSprite(`🔒 固定权重矩阵（橙色，预训练后不再更新，共 ${items.length} 个）`, '#fbbf24', undefined, 1.05, { maxWidthPx: 900 });
    title.sprite.position.set(0, -14.5 * density, 0.4);
    this.weightGroup.add(title.sprite);
    this.weightMinY = Math.min(this.weightMinY, -14.5 * density - 0.6);
  }

  private buildMultiHeadLayer(): void {
    const cfg = this.mhCfg;
    if (!cfg || cfg.nHeads <= 1) return;
    const density = getDensity();
    const headColors = ['#38bdf8', '#a78bfa', '#f472b6', '#fbbf24', '#34d399', '#f97316', '#e879f9', '#2dd4bf'];
    const preferred = ['Qh', 'Kh', 'Vh', 'Oh', 'A'];
    const fallback = ['Q', 'K', 'V', 'Oin', 'A'];
    const attnIds = preferred.every((id) => this.nodes.has(id)) ? preferred : fallback;
    for (const id of attnIds) {
      const nd = this.nodes.get(id);
      if (!nd) continue;
      const isKV = id === 'K' || id === 'V' || id === 'Kh' || id === 'Vh';
      const count = isKV ? cfg.nKvHeads : cfg.nHeads;
      // 纵深堆叠：同 x/y，沿 -z 逐个排开，重合在节点后面；实际有多少个头就显示多少个
      const spacing = Math.min(0.14, 2.8 / Math.max(1, count));
      const geo = new THREE.PlaneGeometry(NODE_W * 0.86, NODE_H * 0.86);
      const edgeGeo = new THREE.EdgesGeometry(new THREE.PlaneGeometry(NODE_W * 0.88, NODE_H * 0.88));
      for (let i = 0; i < count; i++) {
        const mat = new THREE.MeshBasicMaterial({ map: nd.texture, transparent: true, opacity: 0.88, side: THREE.DoubleSide });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.set(nd.x, nd.y, 0.12 - spacing * (i + 1));
        mesh.userData = { mhOf: id, head: i };
        this.multiGroup.add(mesh);
        const border = new THREE.LineSegments(edgeGeo, new THREE.LineBasicMaterial({ color: headColors[i % headColors.length], transparent: true, opacity: 0.85 }));
        border.position.copy(mesh.position);
        border.position.z += 0.005;
        this.multiGroup.add(border);
      }
      if (id === 'A') {
        const lbl = makeLabelSprite(`A：${count} 个头的并行 [T × T] 注意力（纵深堆叠）`, '#7dd3fc', undefined, 0.9, { maxWidthPx: 900 });
        lbl.sprite.position.set(nd.x, 0, 0.7);
        anchorTextSprite(lbl.sprite, nd.y - NODE_H / 2 - 0.3, 0.18, -1);
        this.multiGroup.add(lbl.sprite);
      }
    }
    const H = cfg.nHeads;
    const Hkv = cfg.nKvHeads;
    const d = cfg.dModel;
    const dh = cfg.dHead;
    const qDim = H * dh;
    const kvDim = Hkv * dh;
    // 顶部说明：直接回答「H 怎么来」「为什么固定权重只有一个 W_Q」
    const captionLines: SpriteLine[] = [
      { text: `🎯 多头注意力：H=${H} 个头是怎么来的？为什么固定权重只有一个 W_Q？`, px: 48, color: '#fde047', weight: 800 },
      { text: `① H=${H} 来自模型配置 n_heads = ${H}（手动设定的超参数，不是算出来的）：本例 d=${d}、d_head = d/H = ${d}/${H} = ${dh}；Toy-64 取 4 头只是为了看得清（GPT-2=12 头、Qwen2.5=28 头、DeepSeek-V3=128 头）。`, px: 34, color: '#e2e8f0', weight: 600 },
      { text: `② 不是 ${H} 个头共用同一个矩阵！W_Q 是 1 个 [${d} × ${H * dh}] 大矩阵 = ${H} 个头子矩阵横向拼接：W_Q = [ W_Q⁰ | W_Q¹ | … | W_Q^${H - 1} ]，每块 [${d} × ${dh}] —— 第 h 个头只用第 h 个列块：Q_h = X · W_Q^h`, px: 34, color: '#7dd3fc', weight: 600 },
      { text: `③ 所以：${H} 个头共享的是同一个输入 X，不是权重；先算 Q = X·W_Q 再 reshape 成 [T × ${H} × ${dh}] 拆头，与逐头算 X·W_Q^h 完全等价（分块矩阵乘法）。`, px: 34, color: '#e2e8f0', weight: 600 },
      Hkv < H
        ? { text: `④ GQA：W_K/W_V 是 1 个 [${d} × ${kvDim}] 矩阵 = ${Hkv} 个 KV 头列块（每块 [${d} × ${dh}]）；每 ${H / Hkv} 个 Q 头共享 1 个 KV 头的列块（共享只发生在同一组内）。`, px: 34, color: '#fca5a5', weight: 600 }
        : { text: `④ K/V 同理：W_K、W_V 同样是 1 个矩阵横向切 ${H} 个列块（每块 [${d} × ${dh}]），每个头用自己那块。`, px: 34, color: '#e2e8f0', weight: 600 },
      { text: `⑤ W_O 相反是纵向堆叠：W_O = [ W_O⁰ ; … ; W_O^${H - 1} ] ∈ [${qDim} × ${d}]，每块 [${dh} × ${d}]；A_out = Σ_h O_h · W_O^h，把各头输出跨头混合回 d=${d} 维。`, px: 34, color: '#e2e8f0', weight: 600 },
    ];
    const caption = makeMultiLineSprite(captionLines, { size: 0.95, maxWidthPx: 1500, padX: 10, padY: 6 });
    caption.sprite.position.set(0, 0, 0.8);
    anchorTextSprite(caption.sprite, 12.8, 0.2, 1);
    this.multiGroup.add(caption.sprite);
    this.multiMaxY = Math.max(this.multiMaxY, 12.8 + caption.sprite.scale.y + 0.5);
    this.multiMinY = Math.min(this.multiMinY, 12.8);

    // 底部：把固定权重按头拆成彩色子块（仅标准 MHA/GQA 计算图；MLA 的压缩权重不按头直切）
    const isStandardAttn = this.nodes.has('Q') && this.nodes.has('K') && this.nodes.has('V');
    if (!isStandardAttn) return;
    const wanted = ['W_Q', 'W_K', 'W_V', 'W_O'];
    const found: { symbol: string; shape: string }[] = [];
    for (const st of this.spec.steps) {
      for (const w of st.weights ?? []) {
        if (wanted.includes(w.symbol) && !found.some((f) => f.symbol === w.symbol)) found.push({ symbol: w.symbol, shape: w.shape });
      }
    }
    if (found.length === 0) return;
    const secTop = Math.min(this.weightMinY, -14.5 * density) - 1.4;
    const secTitle = makeTextSprite(`🔬 固定权重按头拆开：1 个 W_Q / W_K / W_V 矩阵 = H 个头的列块横向拼接；W_O = H 个行块纵向堆叠`, {
      color: '#fbbf24',
      size: 0.95,
      weight: 700,
      maxWidthPx: 1400,
    });
    secTitle.sprite.position.set(0, secTop, 0.6);
    this.multiGroup.add(secTitle.sprite);
    this.multiMinY = Math.min(this.multiMinY, secTop - 0.6);
    let rowY = secTop - 1.5;
    const cardH = 1.3 * density;
    const maxIndividual = 12;
    for (const w of found) {
      const info = headBlocksForWeight(w.symbol, cfg);
      if (!info) continue;
      const blocks = info.blocks;
      if (blocks.length <= maxIndividual) {
        const cardW = Math.min(2.4 * density, 24 / blocks.length);
        const stepX = cardW + 0.45;
        const totalW = blocks.length * stepX - 0.45;
        const x0 = -(totalW - cardW) / 2;
        blocks.forEach((b, i) => {
          const x = x0 + i * stepX;
          const canvas = makeCanvas(128, 128);
          const rng = new Rng((hashStr(`${w.symbol}:${i}`) + 7919) >>> 0);
          const data = new Float32Array(64);
          for (let k = 0; k < data.length; k++) data[k] = rng.normal() * 0.5;
          drawHeatmap(canvas, 8, 8, data, 1.6);
          const tex = new THREE.CanvasTexture(canvas);
          tex.colorSpace = THREE.SRGBColorSpace;
          const mesh = new THREE.Mesh(new THREE.PlaneGeometry(cardW, cardH), new THREE.MeshBasicMaterial({ map: tex, transparent: true, side: THREE.DoubleSide }));
          mesh.position.set(x, rowY, 0.12);
          mesh.userData = { weightSymbol: w.symbol, mhWeightOf: w.symbol, head: i };
          this.multiGroup.add(mesh);
          this.pickTargets.push(mesh);
          const border = new THREE.LineSegments(
            new THREE.EdgesGeometry(new THREE.PlaneGeometry(cardW + 0.06, cardH + 0.06)),
            new THREE.LineBasicMaterial({ color: headColors[i % headColors.length], transparent: true, opacity: 0.95 }),
          );
          border.position.set(x, rowY, 0.145);
          this.multiGroup.add(border);
          const hl = makeLabelSprite(b.label, headColors[i % headColors.length], undefined, 0.78, { maxWidthPx: 240 });
          hl.sprite.position.set(x, 0, 0.4);
          anchorTextSprite(hl.sprite, rowY + cardH / 2, 0.12, 1);
          this.multiGroup.add(hl.sprite);
          const sl = makeTextSprite(`[ ${b.shape} ]`, { color: '#cbd5e1', mono: true, weight: 600, size: 0.58, maxWidthPx: 240 });
          sl.sprite.position.set(x, 0, 0.4);
          anchorTextSprite(sl.sprite, rowY - cardH / 2, 0.1, -1);
          this.multiGroup.add(sl.sprite);
        });
        const note = makeTextSprite(info.note, {
          color: (w.symbol === 'W_K' || w.symbol === 'W_V') && Hkv < H ? '#fca5a5' : '#cbd5e1',
          size: 0.6,
          weight: 500,
          maxWidthPx: 1300,
        });
        note.sprite.position.set(0, rowY - cardH / 2 - 1.15, 0.4);
        this.multiGroup.add(note.sprite);
        rowY -= 1.55 * density + (note.sprite.scale.y > 0.5 ? 0.3 : 0);
        this.multiMinY = Math.min(this.multiMinY, rowY + 0.4);
      } else {
        // 头数太多（28 / 64 / 128…）：一个矩阵卡片上用彩色竖/横带示意切分
        const canvas = makeCanvas(512, 128);
        const rng = new Rng((hashStr(w.symbol) + 7919) >>> 0);
        const data = new Float32Array(12 * 12);
        for (let k = 0; k < data.length; k++) data[k] = rng.normal() * 0.5;
        drawHeatmap(canvas, 12, 12, data, 1.6);
        const c = canvas.getContext('2d')!;
        const bands = Math.min(blocks.length, 32);
        for (let i = 1; i < bands; i++) {
          c.strokeStyle = headColors[i % headColors.length];
          c.lineWidth = 3;
          c.beginPath();
          if (info.axis === 'columns') {
            const x = 6 + ((canvas.width - 12) * i) / bands;
            c.moveTo(x, 6);
            c.lineTo(x, canvas.height - 6);
          } else {
            const y = 6 + ((canvas.height - 12) * i) / bands;
            c.moveTo(6, y);
            c.lineTo(canvas.width - 6, y);
          }
          c.stroke();
        }
        const tex = new THREE.CanvasTexture(canvas);
        tex.colorSpace = THREE.SRGBColorSpace;
        const cardW = 9.5 * density;
        const mesh = new THREE.Mesh(new THREE.PlaneGeometry(cardW, cardH), new THREE.MeshBasicMaterial({ map: tex, transparent: true, side: THREE.DoubleSide }));
        mesh.position.set(0, rowY, 0.12);
        mesh.userData = { weightSymbol: w.symbol, mhWeightOf: w.symbol, head: 0 };
        this.multiGroup.add(mesh);
        this.pickTargets.push(mesh);
        const border = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.PlaneGeometry(cardW + 0.06, cardH + 0.06)),
          new THREE.LineBasicMaterial({ color: '#f59e0b', transparent: true, opacity: 0.95 }),
        );
        border.position.set(0, rowY, 0.145);
        this.multiGroup.add(border);
        const lbl = makeLabelSprite(
          `${w.symbol} [${info.matrixShape}] = ${blocks.length} 个头的${info.axis === 'columns' ? '列' : '行'}块（每块 [${blocks[0]?.shape}]）`,
          '#fbbf24',
          undefined,
          0.75,
          { maxWidthPx: 900 },
        );
        lbl.sprite.position.set(0, 0, 0.4);
        anchorTextSprite(lbl.sprite, rowY + cardH / 2, 0.12, 1);
        this.multiGroup.add(lbl.sprite);
        const note = makeTextSprite(info.note, {
          color: (w.symbol === 'W_K' || w.symbol === 'W_V') && Hkv < H ? '#fca5a5' : '#cbd5e1',
          size: 0.6,
          weight: 500,
          maxWidthPx: 1300,
        });
        note.sprite.position.set(0, rowY - cardH / 2 - 1.15, 0.4);
        this.multiGroup.add(note.sprite);
        rowY -= 1.55 * density + (note.sprite.scale.y > 0.5 ? 0.3 : 0);
        this.multiMinY = Math.min(this.multiMinY, rowY + 0.4);
      }
    }
    const hint = makeTextSprite(`👉 点任意彩色块可看「固定权重」符号解释；旋转视角可看到多头节点的纵深堆叠`, { color: '#94a3b8', size: 0.62, weight: 500, maxWidthPx: 1200 });
    hint.sprite.position.set(0, rowY + 0.2, 0.5);
    this.multiGroup.add(hint.sprite);
    this.multiMinY = Math.min(this.multiMinY, rowY - 0.4);
  }

  private applyLayerVisibility(): void {
    this.weightGroup.visible = this.showWeights;
    this.multiGroup.visible = this.multiHead;
    let h = this.baseBounds.height;
    if (this.showWeights || this.multiHead) {
      const minY = Math.min(0, this.showWeights ? this.weightMinY : 0, this.multiHead ? this.multiMinY : 0);
      const maxY = Math.max(0, this.multiHead ? this.multiMaxY : 0);
      h = Math.max(h, 2 * Math.max(-minY, maxY) + 3);
    }
    this.bounds.height = h;
  }

  setShowWeights(on: boolean): void {
    this.showWeights = on;
    this.applyLayerVisibility();
  }

  getWeightCount(): number {
    let n = 0;
    this.weightGroup.traverse((o) => {
      if ((o as THREE.Mesh).isMesh && (o as THREE.Mesh).userData?.weightSymbol) n++;
    });
    return n;
  }

  isWeightsVisible(): boolean {
    return this.weightGroup.visible;
  }

  isMultiHeadVisible(): boolean {
    return this.multiGroup.visible;
  }

  getMultiHeadMeshCount(): number {
    let n = 0;
    this.multiGroup.traverse((o) => {
      if ((o as THREE.Mesh).isMesh && (o as THREE.Mesh).userData?.mhOf) n++;
    });
    return n;
  }

  getMultiHeadWeightMeshCount(): number {
    let n = 0;
    this.multiGroup.traverse((o) => {
      if ((o as THREE.Mesh).isMesh && (o as THREE.Mesh).userData?.mhWeightOf) n++;
    });
    return n;
  }

  setMultiHead(on: boolean): void {
    this.multiHead = on;
    this.applyLayerVisibility();
  }

  /** 写入各节点的热力图数值 */
  setValues(values: Record<string, NodeValues>): void {
    this.values = values;
    for (const [id, nd] of this.nodes) {
      const v = values[id];
      if (v) drawHeatmap(nd.canvas, v.rows, v.cols, v.data, v.maxAbs);
      nd.texture.needsUpdate = true;
    }
  }

  /** 当前层是否有真实计算数据（用于 UI 标注） */
  hasRealValues(): boolean {
    return Object.values(this.values).some((v) => v.real);
  }

  private createNode(node: GraphNodeSpec, x: number, y: number, producedBy: number[]): NodeDisp {
    const group = new THREE.Group();
    group.position.set(x, y, 0);
    group.userData = { nodeId: node.id };

    const laneColor = node.row === 0 ? '#38bdf8' : '#a78bfa';
    const color = node.isInput ? '#34d399' : node.isOutput ? '#f472b6' : laneColor;

    // 面板：热力图 canvas
    const canvas = makeCanvas(256, 160);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const panelMat = new THREE.MeshBasicMaterial({ map: texture, transparent: true, opacity: 1, side: THREE.DoubleSide });
    const panel = new THREE.Mesh(new THREE.PlaneGeometry(NODE_W, NODE_H), panelMat);
    panel.userData = { nodeId: node.id };
    group.add(panel);
    this.pickTargets.push(panel);

    const borderMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.9 });
    const border = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(NODE_W + 0.06, NODE_H + 0.06)), borderMat);
    border.position.z = 0.02;
    group.add(border);

    // 顶部标签：符号 + 名称（按实测文字宽度绘制，统一字高；用锚点贴合面板，字号变化不压到面板）
    const label = makeLabelSprite(`${node.symbol} · ${node.label}`, color, undefined, 1.05, { maxWidthPx: 460 });
    label.sprite.position.set(0, 0, 0.1);
    anchorTextSprite(label.sprite, NODE_H / 2, 0.22, 1);
    group.add(label.sprite);

    // 底部标签：明确形状 + 短公式
    const shapeLines: SpriteLine[] = [{ text: `[ ${node.shape} ]`, px: 46, mono: true, weight: 700, color: '#f8fafc' }];
    if (node.formula) shapeLines.push({ text: node.formula, px: 26, mono: true, weight: 500, color: 'rgba(125,211,252,0.95)' });
    const shape = makeMultiLineSprite(shapeLines, { size: 0.82, maxWidthPx: 460, padX: 10, padY: 6 });
    const shapeSprite = shape.sprite;
    const shapeMat = shapeSprite.material as THREE.SpriteMaterial;
    shapeSprite.position.set(0, 0, 0.1);
    anchorTextSprite(shapeSprite, -NODE_H / 2, 0.22, -1);
    group.add(shapeSprite);

    // 高亮环（active / selected）
    const ringMat = new THREE.LineBasicMaterial({ color: '#fde047', transparent: true, opacity: 0 });
    const ring = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(NODE_W + 0.36, NODE_H + 0.36)), ringMat);
    ring.position.z = 0.05;
    ring.visible = false;
    group.add(ring);

    return {
      spec: node,
      x,
      y,
      group,
      panel,
      panelMat,
      canvas,
      texture,
      borderMat,
      labelSprite: label.sprite,
      labelMat: label.sprite.material as THREE.SpriteMaterial,
      shapeSprite,
      shapeMat,
      ring,
      ringMat,
      producedBy,
    };
  }

  private posOf(id: string): THREE.Vector3 {
    const n = this.nodes.get(id);
    return new THREE.Vector3(n?.x ?? 0, n?.y ?? 0, 0);
  }

  private createEdge(edge: GraphEdgeSpec): void {
    const fromNode = this.spec.nodes.find((n) => n.id === edge.from);
    const toNode = this.spec.nodes.find((n) => n.id === edge.to);
    if (!fromNode || !toNode) return;

    // 找到产生该边的 step
    let stepIndex = -1;
    for (let i = 0; i < this.spec.steps.length; i++) {
      const st = this.spec.steps[i];
      if (!st.outputs.includes(edge.to)) continue;
      if (edge.kind === 'residual') {
        if (st.residual && st.residual.from === edge.from && st.residual.to === edge.to) {
          stepIndex = i;
          break;
        }
      } else if (st.inputs.includes(edge.from)) {
        stepIndex = i;
        break;
      }
    }
    if (stepIndex < 0) stepIndex = this.spec.steps.length - 1;

    const c1 = this.posOf(edge.from);
    const c2 = this.posOf(edge.to);

    const clip = (c: THREE.Vector3, other: THREE.Vector3, extra: number): THREE.Vector3 => {
      // 从面板中心沿方向退到面板边框外
      const dx = other.x - c.x;
      const dy = other.y - c.y;
      if (Math.abs(dx) < 1e-4 && Math.abs(dy) < 1e-4) return c.clone();
      const fx = dx !== 0 ? (NODE_W / 2 + extra) / Math.abs(dx) : Infinity;
      const fy = dy !== 0 ? (NODE_H / 2 + extra) / Math.abs(dy) : Infinity;
      const f = Math.min(fx, fy, 0.48);
      return new THREE.Vector3(c.x + dx * f, c.y + dy * f, 0);
    };

    if (edge.kind === 'residual') {
      const p1 = clip(c1, c2, 0.12);
      const p2 = clip(c2, c1, 0.12);
      const mid = new THREE.Vector3((p1.x + p2.x) / 2, (p1.y + p2.y) / 2, 0);
      let control: THREE.Vector3;
      if (fromNode.row === toNode.row) {
        // 同一行：向上（或向下）拱起
        const dir = fromNode.row === 0 ? 1 : -1;
        control = new THREE.Vector3(mid.x, Math.max(p1.y, p2.y) + dir * 5.2, 0.4);
      } else {
        // 跨行：从右侧绕过
        control = new THREE.Vector3(Math.max(p1.x, p2.x) + 2.4, mid.y, 0.6);
      }
      const curve = new THREE.QuadraticBezierCurve3(p1, control, p2);
      const mat = new THREE.MeshBasicMaterial({ color: '#fbbf24', transparent: true, opacity: 0.8 });
      const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 32, 0.115, 8, false), mat);
      this.group.add(tube);
      const arrowMat = new THREE.MeshBasicMaterial({ color: '#fbbf24', transparent: true, opacity: 0.95 });
      const arrow = this.makeArrow(curve, arrowMat);
      this.group.add(arrow);

      let labelMat: THREE.SpriteMaterial | undefined;
      if (edge.label) {
        const lbl = makeTextSprite(edge.label, { color: '#fde68a', bg: 'rgba(64,42,4,0.85)', border: 'rgba(251,191,36,0.8)', size: 0.7, maxWidthPx: 280, radius: 26 });
        labelMat = lbl.sprite.material as THREE.SpriteMaterial;
        const lp = curve.getPoint(0.5);
        lbl.sprite.position.set(lp.x, lp.y + 0.5, 0.4);
        this.group.add(lbl.sprite);
      }
      this.edges.push({ spec: edge, stepIndex, curve, mat, arrowMat, particles: [], particleMats: [], labelMat, particlesVisible: false });
      return;
    }

    // 普通 flow 边
    const p1 = clip(c1, c2, 0.05);
    const p2 = clip(c2, c1, 0.28);
    let curve: THREE.Curve<THREE.Vector3>;
    if (fromNode.row === toNode.row) {
      curve = new THREE.LineCurve3(p1, p2);
    } else {
      const mid = new THREE.Vector3((p1.x + p2.x) / 2 - 0.8, (p1.y + p2.y) / 2, 0.3);
      curve = new THREE.QuadraticBezierCurve3(p1, mid, p2);
    }
    const mat = new THREE.MeshBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.5 });
    const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 10, 0.085, 8, false), mat);
    this.group.add(tube);
    const arrowMat = new THREE.MeshBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.75 });
    const arrow = this.makeArrow(curve, arrowMat);
    this.group.add(arrow);

    const particles: THREE.Mesh[] = [];
    const particleMats: THREE.MeshBasicMaterial[] = [];
    for (let i = 0; i < 2; i++) {
      const pm = new THREE.MeshBasicMaterial({ color: '#fef08a', transparent: true, opacity: 0 });
      const p = new THREE.Mesh(new THREE.SphereGeometry(0.13, 8, 8), pm);
      p.visible = false;
      this.group.add(p);
      particles.push(p);
      particleMats.push(pm);
    }
    this.edges.push({ spec: edge, stepIndex, curve, mat, arrowMat, particles, particleMats, particlesVisible: false });
  }

  private makeArrow(curve: THREE.Curve<THREE.Vector3>, mat: THREE.Material): THREE.Mesh {
    const arrow = new THREE.Mesh(new THREE.ConeGeometry(0.23, 0.62, 12), mat);
    const pt = curve.getPoint(Math.min(0.985, 1));
    const tan = curve.getTangent(Math.min(0.985, 1)).normalize();
    arrow.position.copy(pt);
    arrow.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tan);
    return arrow;
  }

  /** 当前选中/高亮的符号（节点 id） */
  setSelected(nodeId: string | null): void {
    this.selected = nodeId;
    this.applyStates();
  }

  /** localDone = 0..steps.length：前 localDone 个步骤已完成；localDone 为当前“即将执行”的步骤（若 < steps.length） */
  setCursor(localDone: number): void {
    this.localDone = localDone;
    this.applyStates();
  }

  getCursor(): number {
    return this.localDone;
  }

  private applyStates(): void {
    const done = this.localDone;
    const activeStep = done < this.spec.steps.length ? done : -1;
    this.writingNodes.clear();

    for (const [, nd] of this.nodes) {
      const isDone = nd.spec.isInput ? true : nd.producedBy.some((si) => si < done);
      const isWriting = activeStep >= 0 && nd.producedBy.includes(activeStep);
      if (isWriting) this.writingNodes.add(nd.spec.id);
      const pending = !isDone && !isWriting;
      nd.panelMat.opacity = pending ? 0.16 : 1;
      nd.borderMat.opacity = pending ? 0.28 : 0.95;
      nd.labelMat.opacity = pending ? 0.35 : 1;
      nd.shapeMat.opacity = pending ? 0.42 : 1;
      const isSelected = this.selected === nd.spec.id;
      const showRing = isWriting || isSelected;
      nd.ring.visible = showRing;
      nd.ringMat.color.set(isSelected ? '#22d3ee' : '#fde047');
      nd.ringMat.opacity = showRing ? 0.95 : 0;
    }

    // 环绕高亮：优先围绕选中张量，否则围绕当前步骤写入的第一个输出张量
    const orbitTargets: string[] = [];
    if (this.selected && this.nodes.has(this.selected)) orbitTargets.push(this.selected);
    else if (this.writingNodes.size > 0) orbitTargets.push([...this.writingNodes][0]);
    this.orbitRings.forEach((ring, idx) => {
      const targetId = orbitTargets[Math.min(idx, orbitTargets.length - 1)];
      const nd = targetId ? this.nodes.get(targetId) : undefined;
      if (!nd || idx >= Math.max(1, orbitTargets.length)) {
        ring.visible = false;
        return;
      }
      ring.visible = true;
      ring.position.x = nd.x;
      ring.position.y = nd.y;
      ring.position.z = 0.45;
    });

    this.activeEdges = [];
    for (const e of this.edges) {
      const isDone = e.stepIndex < done;
      const isActive = e.stepIndex === activeStep;
      if (e.spec.kind === 'residual') {
        e.mat.opacity = isActive ? 1 : isDone ? 0.7 : 0.1;
        e.arrowMat.opacity = isActive ? 1 : isDone ? 0.75 : 0.1;
        e.mat.color.set(isActive ? '#fde047' : '#fbbf24');
        e.arrowMat.color.set(isActive ? '#fde047' : '#fbbf24');
        if (e.labelMat) e.labelMat.opacity = isActive ? 1 : isDone ? 0.8 : 0.15;
      } else {
        e.mat.opacity = isActive ? 0.95 : isDone ? 0.45 : 0.07;
        e.arrowMat.opacity = isActive ? 1 : isDone ? 0.55 : 0.08;
        e.mat.color.set(isActive ? '#7dd3fc' : '#38bdf8');
        e.arrowMat.color.set(isActive ? '#7dd3fc' : '#38bdf8');
      }
      e.particlesVisible = isActive;
      for (const p of e.particles) p.visible = isActive;
      for (const pm of e.particleMats) pm.opacity = isActive ? 1 : 0;
      if (isActive) this.activeEdges.push(e);
    }
  }

  /** 每帧动画：活动边上的流动粒子 + 写入节点的呼吸环 */
  update(elapsed: number): void {
    for (const e of this.activeEdges) {
      e.particles.forEach((p, i) => {
        const u = ((elapsed * 0.55 + i * 0.5) % 1);
        const pt = e.curve.getPoint(u);
        p.position.set(pt.x, pt.y, 0.35);
      });
    }
    const pulse = 0.45 + 0.45 * Math.sin(elapsed * 5.0);
    for (const id of this.writingNodes) {
      const nd = this.nodes.get(id);
      if (nd && nd.ring.visible && this.selected !== id) nd.ringMat.opacity = 0.35 + pulse * 0.65;
    }
    // 环绕环旋转（不同轴/速度，形成动态环绕感）
    this.orbitRings.forEach((ring, i) => {
      if (!ring.visible) return;
      const sp = i === 0 ? 1.6 : -2.1;
      ring.rotation.x = Math.PI / 2 + 0.5 + elapsed * sp;
      ring.rotation.y = elapsed * (i === 0 ? 1.3 : -1.1);
      ring.rotation.z = elapsed * (i === 0 ? 0.6 : 0.9);
      const sc = 1 + 0.05 * Math.sin(elapsed * 4 + i);
      ring.scale.set(sc, sc, sc);
    });
  }

  nodeScreenName(nodeId: string): string {
    const n = this.spec.nodes.find((x) => x.id === nodeId);
    return n ? `${n.symbol} · ${n.label}` : nodeId;
  }

  dispose(): void {
    disposeObject(this.group);
  }
}
