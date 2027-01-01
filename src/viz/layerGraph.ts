import * as THREE from 'three';
import type { GraphEdgeSpec, GraphNodeSpec, GraphStepSpec, LayerGraphSpec } from '../model/architectures';
import type { NodeValues } from '../model/values';
import { disposeObject, drawHeatmap, drawText, makeCanvas, makeLabelSprite } from './textures';
import { Rng } from '../model/rng';

const NODE_W = 3.3;
const NODE_H = 2.05;
const STACK_GAP = 3.1;
const ROW_Y = [7.2, -7.8];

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
    const COL_GAP = maxCol >= 9 ? 4.0 : 4.6;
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
    const cols = Math.min(8, items.length);
    const rows = Math.ceil(items.length / cols);
    const effWidth = Math.max(24, this.baseBounds.width - 4);
    const spacing = Math.min(4.4, effWidth / cols);
    const cardW = Math.min(3.0, spacing * 0.78);
    const cardH = 1.85;
    items.forEach((w, i) => {
      const col = i % cols;
      const row = Math.floor(i / cols);
      const x = (col - (cols - 1) / 2) * spacing;
      const y = -15.2 - row * 4.3;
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
      const lbl = makeLabelSprite(`${w.symbol} 🔒`, '#fbbf24', undefined, Math.min(3.4, cardW * 1.15));
      lbl.sprite.position.set(0, cardH / 2 + 0.52, 0.1);
      g.add(lbl.sprite);
      const sc = makeCanvas(512, 64);
      drawText(sc, `[ ${w.shape} ] · 固定权重`, { color: '#fcd34d', font: '600 30px ui-monospace, monospace' });
      const stex = new THREE.CanvasTexture(sc);
      stex.colorSpace = THREE.SRGBColorSpace;
      const ssp = new THREE.Sprite(new THREE.SpriteMaterial({ map: stex, transparent: true, depthWrite: false }));
      ssp.scale.set(cardW * 1.5, 0.48, 1);
      ssp.position.set(0, -cardH / 2 - 0.42, 0.1);
      g.add(ssp);
      // 连到对应算子输出节点（金色细管）
      const out = w.outputNodeId ? this.nodes.get(w.outputNodeId) : undefined;
      if (out) {
        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(x, y + cardH / 2 + 0.2, 0.1),
          new THREE.Vector3((x + out.x) / 2, (y + out.y) / 2 - 1.2, 0.1),
          new THREE.Vector3(out.x, out.y - NODE_H / 2 - 1.25, 0.1),
        );
        const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 16, 0.04, 6, false), new THREE.MeshBasicMaterial({ color: '#f59e0b', transparent: true, opacity: 0.45 }));
        this.weightGroup.add(tube);
      }
      this.weightGroup.add(g);
    });
    // 标题
    const title = makeLabelSprite(`🔒 固定权重矩阵（橙色，预训练后不再更新，共 ${items.length} 个）`, '#fbbf24', undefined, 9.5);
    title.sprite.position.set(0, -13.6, 0.4);
    this.weightGroup.add(title.sprite);
    void rows;
  }

  private buildMultiHeadLayer(): void {
    const cfg = this.mhCfg;
    if (!cfg || cfg.nHeads <= 1) return;
    const shownH = Math.min(cfg.nHeads, 4);
    const headColors = ['#38bdf8', '#a78bfa', '#f472b6', '#fbbf24'];
    const attnIds = ['Q', 'K', 'V', 'Oin'];
    for (const id of attnIds) {
      const nd = this.nodes.get(id);
      if (!nd) continue;
      const isKV = id === 'K' || id === 'V';
      const m = isKV ? Math.min(cfg.nKvHeads, 4) : shownH;
      for (let i = 0; i < m; i++) {
        const mesh = new THREE.Mesh(
          new THREE.PlaneGeometry(NODE_W * 0.8, NODE_H * 0.8),
          new THREE.MeshBasicMaterial({ map: nd.texture, transparent: true, opacity: 0.72, side: THREE.DoubleSide }),
        );
        mesh.position.set(nd.x + (i - (m - 1) / 2) * 1.05, nd.y + 0.42 - i * 0.28, -0.28 * (i + 1) + 0.12);
        this.multiGroup.add(mesh);
        const border = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.PlaneGeometry(NODE_W * 0.82, NODE_H * 0.82)),
          new THREE.LineBasicMaterial({ color: headColors[i % headColors.length], transparent: true, opacity: 0.9 }),
        );
        border.position.copy(mesh.position);
        border.position.z += 0.01;
        this.multiGroup.add(border);
      }
      const tag = isKV
        ? `K/V: ${cfg.nKvHeads} 个 KV 头${cfg.nKvHeads < cfg.nHeads ? `（${cfg.nHeads / cfg.nKvHeads} 个 Q 头共享一组）` : ''}，显示前 ${m} 个`
        : `展开为 ${cfg.nHeads} 个平行头（显示前 ${m} 个）`;
      const lbl = makeLabelSprite(tag, '#7dd3fc', undefined, 4.4);
      lbl.sprite.position.set(nd.x, nd.y - NODE_H / 2 - 2.35, 0.6);
      this.multiGroup.add(lbl.sprite);
    }
    // A 的多头：一行平行注意力矩阵
    const a = this.nodes.get('A');
    if (a) {
      const y = 13.0;
      for (let i = 0; i < shownH; i++) {
        const x = a.x + (i - (shownH - 1) / 2) * 3.0;
        const mesh = new THREE.Mesh(
          new THREE.PlaneGeometry(2.65, 1.85),
          new THREE.MeshBasicMaterial({ map: a.texture, transparent: true, opacity: 0.95, side: THREE.DoubleSide }),
        );
        mesh.position.set(x, y, 0.5);
        this.multiGroup.add(mesh);
        const border = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.PlaneGeometry(2.73, 1.93)),
          new THREE.LineBasicMaterial({ color: headColors[i % headColors.length], transparent: true, opacity: 0.95 }),
        );
        border.position.set(x, y, 0.52);
        this.multiGroup.add(border);
        const cap = makeCanvas(256, 64);
        drawText(cap, i < cfg.nHeads ? `head ${i}  [T × T]` : '', { color: headColors[i % headColors.length], font: '600 28px ui-monospace, monospace' });
        const ctex = new THREE.CanvasTexture(cap);
        ctex.colorSpace = THREE.SRGBColorSpace;
        const cs = new THREE.Sprite(new THREE.SpriteMaterial({ map: ctex, transparent: true, depthWrite: false }));
        cs.scale.set(2.9, 0.72, 1);
        cs.position.set(x, y - 1.28, 0.55);
        this.multiGroup.add(cs);
      }
      const caption = makeLabelSprite(
        `多头注意力：把 d=${cfg.dModel} 拆成 H=${cfg.nHeads} 个头（每头 d_head=${cfg.dHead}），各头独立做注意力后拼接`,
        '#fde047',
        cfg.nKvHeads < cfg.nHeads ? `GQA：K/V 只有 ${cfg.nKvHeads} 个头，被 ${cfg.nHeads} 个 Q 头分组共享` : undefined,
        13,
      );
      caption.sprite.position.set(0, y + 2.1, 0.5);
      this.multiGroup.add(caption.sprite);
    }
  }

  private applyLayerVisibility(): void {
    this.weightGroup.visible = this.showWeights;
    this.multiGroup.visible = this.multiHead;
    this.bounds.height = Math.max(this.baseBounds.height, this.showWeights || this.multiHead ? (this.multiHead ? 46 : 36) : 29);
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

    // 顶部标签：符号 + 名称
    const label = makeLabelSprite(`${node.symbol} · ${node.label}`, color, undefined, 3.6);
    label.sprite.position.set(0, NODE_H / 2 + 0.52, 0.1);
    group.add(label.sprite);

    // 底部标签：明确形状 + 短公式
    const shapeCanvas = makeCanvas(512, 150);
    const ctx = shapeCanvas.getContext('2d')!;
    ctx.clearRect(0, 0, 512, 150);
    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 44px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`[ ${node.shape} ]`, 256, 42, 490);
    ctx.fillStyle = 'rgba(125,211,252,0.95)';
    ctx.font = '500 26px ui-monospace, SFMono-Regular, Menlo, monospace';
    const formulaLine = node.formula ?? '';
    ctx.fillText(formulaLine, 256, 104, 490);
    const shapeTexture = new THREE.CanvasTexture(shapeCanvas);
    shapeTexture.colorSpace = THREE.SRGBColorSpace;
    const shapeMat = new THREE.SpriteMaterial({ map: shapeTexture, transparent: true, depthWrite: false });
    const shapeSprite = new THREE.Sprite(shapeMat);
    shapeSprite.scale.set(4.1, 1.08, 1);
    shapeSprite.position.set(0, -NODE_H / 2 - 0.68, 0.1);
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
        const canvas = makeCanvas(256, 80);
        drawText(canvas, edge.label, { color: '#fde68a', bg: 'rgba(64,42,4,0.85)', border: 'rgba(251,191,36,0.8)', font: '700 34px ui-sans-serif, system-ui, sans-serif', radius: 26 });
        const tex = new THREE.CanvasTexture(canvas);
        tex.colorSpace = THREE.SRGBColorSpace;
        labelMat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false });
        const sprite = new THREE.Sprite(labelMat);
        sprite.scale.set(1.65, 0.52, 1);
        const lp = curve.getPoint(0.5);
        sprite.position.set(lp.x, lp.y + 0.5, 0.4);
        this.group.add(sprite);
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
