import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { Overview } from './overview';
import type { LayerGraph } from './layerGraph';
import type { AlgoView } from './algoView';

export interface PickEvent {
  kind: 'layer' | 'stage' | 'node' | 'weight';
  layerIndex?: number;
  stageId?: string;
  nodeId?: string;
  symbol?: string;
}

export interface SceneCallbacks {
  onPick?: (ev: PickEvent) => void;
}

interface Tween {
  fromPos: THREE.Vector3;
  toPos: THREE.Vector3;
  fromLook: THREE.Vector3;
  toLook: THREE.Vector3;
  t: number;
  dur: number;
}

export class Stage3D {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  private container: HTMLElement;
  private overview: Overview | null = null;
  private layerGraph: LayerGraph | null = null;
  private mode: 'overview' | 'layer' | 'algo' = 'overview';
  private algoView: AlgoView | null = null;
  private callbacks: SceneCallbacks;
  private tween: Tween | null = null;
  private clock = new THREE.Clock();
  private raf = 0;
  private disposed = false;
  private pointerDown: { x: number; y: number } | null = null;
  private resizeObserver: ResizeObserver;
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private fog: THREE.FogExp2;

  constructor(container: HTMLElement, callbacks: SceneCallbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(container.clientWidth || 800, container.clientHeight || 600);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#050810');
    this.fog = new THREE.FogExp2('#050810', 0.004);
    this.scene.fog = this.fog;

    this.camera = new THREE.PerspectiveCamera(45, (container.clientWidth || 800) / (container.clientHeight || 600), 0.1, 4000);
    this.camera.position.set(8, 20, 42);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.2;
    this.controls.rotateSpeed = 0.65;
    this.controls.zoomSpeed = 0.9;
    this.controls.panSpeed = 0.8;
    this.controls.maxDistance = 700;
    this.controls.minDistance = 3;
    this.controls.target.set(0, 0, -20);

    this.scene.add(new THREE.AmbientLight('#93c5fd', 1.0));
    const key = new THREE.DirectionalLight('#ffffff', 1.5);
    key.position.set(14, 26, 22);
    this.scene.add(key);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);

    const dom = this.renderer.domElement;
    dom.addEventListener('pointerdown', this.onPointerDown);
    dom.addEventListener('pointerup', this.onPointerUp);
    dom.addEventListener('wheel', this.cancelTween, { passive: true });

    this.animate();
  }

  getMode(): 'overview' | 'layer' | 'algo' {
    return this.mode;
  }

  /** 显示独立算法 3D 场景（正对机位，隐藏模型总览） */
  showAlgo(view: AlgoView): void {
    this.hideAlgo();
    this.algoView = view;
    view.group.position.set(0, 0.4, 0);
    this.scene.add(view.group);
    if (this.overview) this.overview.group.visible = false;
    if (this.layerGraph) this.layerGraph.group.visible = false;
    this.mode = 'algo';
    const w = this.container.clientWidth || 1200;
    const h = this.container.clientHeight || 800;
    const aspect = w / h;
    const mobile = w <= 900;
    const rightPx = mobile ? 0 : 360;
    const leftPx = mobile ? 0 : 340;
    const visibleFraction = mobile ? 0.97 : Math.max(0.4, (w - rightPx - leftPx) / w);
    const halfH = Math.tan((45 * Math.PI) / 360);
    const dist = Math.max((view.bounds.width * (mobile ? 1.03 : 1.08)) / visibleFraction / (2 * halfH * aspect), (view.bounds.height * (mobile ? 1.05 : 1.12)) / (2 * halfH)) + (mobile ? 2 : 4);
    const centerShift = mobile ? 0 : ((rightPx - leftPx) / 2 / w) * (2 * dist * halfH * aspect) * 0.9;
    const lookX = -centerShift;
    this.tweenTo(new THREE.Vector3(lookX, 2.5, dist), new THREE.Vector3(lookX, 0.6, 0), 0.9);
  }

  hideAlgo(): void {
    if (this.algoView) {
      this.scene.remove(this.algoView.group);
      this.algoView.dispose();
      this.algoView = null;
    }
    if (this.mode === 'algo') {
      this.mode = 'overview';
      if (this.overview) this.overview.group.visible = true;
    }
  }

  setOverview(overview: Overview): void {
    if (this.overview) {
      this.scene.remove(this.overview.group);
      this.overview.dispose();
    }
    this.overview = overview;
    this.hideAlgo();
    this.scene.add(overview.group);
    if (this.layerGraph) {
      this.scene.remove(this.layerGraph.group);
      this.layerGraph.dispose();
      this.layerGraph = null;
    }
    this.mode = 'overview';
    overview.group.visible = true;
  }

  getOverview(): Overview | null {
    return this.overview;
  }

  getLayerGraph(): LayerGraph | null {
    return this.layerGraph;
  }

  /** 显示一层的计算图详情，并切到垂直机位 */
  showLayerGraph(lg: LayerGraph, worldZ: number): void {
    if (this.layerGraph) {
      this.scene.remove(this.layerGraph.group);
      this.layerGraph.dispose();
    }
    this.layerGraph = lg;
    lg.group.position.set(0, -0.4, worldZ);
    this.scene.add(lg.group);
    if (this.overview) this.overview.group.visible = false;
    this.mode = 'layer';
    this.focusLayerCamera(lg, worldZ);
  }

  /** 垂直正对当前层计算图 */
  focusLayerCamera(lg: LayerGraph, worldZ: number): void {
    const w = this.container.clientWidth || 1200;
    const h = this.container.clientHeight || 800;
    const aspect = w / h;
    const mobile = w <= 900;
    // 桌面：右侧 Inspector 覆盖约 360px、左控制台收起；手机竖屏：左右面板都是隐藏抽屉 → 用整屏居中
    const rightPx = mobile ? 0 : 360;
    const visibleFraction = mobile ? 0.97 : Math.max(0.45, (w - rightPx) / w);
    const fovRad = (45 * Math.PI) / 180;
    const halfH = Math.tan(fovRad / 2);
    const distW = (lg.bounds.width * (mobile ? 1.04 : 1.08)) / visibleFraction / (2 * halfH * aspect);
    const distH = (lg.bounds.height * (mobile ? 1.04 : 1.1)) / (2 * halfH);
    const dist = Math.max(distW, distH) + (mobile ? 2 : 4);
    // 让图形中心落在未被右侧面板遮挡的可见区域中心（手机端 = 屏幕正中）
    const lookX = mobile ? 0 : (rightPx / w) * dist * halfH * aspect;
    this.tweenTo(new THREE.Vector3(lookX, 0, worldZ + dist), new THREE.Vector3(lookX, -0.4, worldZ), 0.95);
  }

  /** 返回整模型视角（默认机位） */
  overviewHome(animate = true): void {
    this.hideAlgo();
    if (this.overview) {
      this.overview.group.visible = true;
      this.overview.setFocusStage(null);
    }
    if (this.layerGraph) this.layerGraph.group.visible = false;
    this.mode = 'overview';
    const ov = this.overview;
    if (!ov) return;
    const midZ = (ov.zMin + ov.zMax) / 2;
    const span = ov.zMax - ov.zMin;
    const dist = span * 0.62 + 18;
    this.fog.density = Math.min(0.006, 1.1 / dist);
    const pos = new THREE.Vector3(dist * 0.09, 16 + dist * 0.17, midZ + dist);
    const look = new THREE.Vector3(0, 0, midZ);
    if (animate) this.tweenTo(pos, look, 0.95);
    else {
      this.tween = null;
      this.camera.position.copy(pos);
      this.controls.target.copy(look);
      this.controls.update();
    }
  }

  /** 整模型视角下聚焦某个阶段/层（不进入层详情） */
  focusOverviewAt(z: number, stageId?: string): void {
    if (this.overview) {
      this.overview.group.visible = true;
      this.overview.setFocusStage(stageId ?? null);
    }
    if (this.layerGraph) this.layerGraph.group.visible = false;
    this.mode = 'overview';
    this.fog.density = 0.006;
    this.tweenTo(new THREE.Vector3(0, 3, z + 30), new THREE.Vector3(0, 0, z), 0.8);
  }

  /** 在层之间“从上空飞跃”：保持垂直/正对机位，平滑移动 */
  flyToLayerZ(worldZ: number): void {
    if (!this.layerGraph) return;
    const dist = this.camera.position.z - this.controls.target.z;
    this.tweenTo(new THREE.Vector3(0, 0, worldZ + dist), new THREE.Vector3(0, -0.4, worldZ), 0.7);
  }

  tweenTo(pos: THREE.Vector3, look: THREE.Vector3, dur = 0.8): void {
    this.tween = {
      fromPos: this.camera.position.clone(),
      toPos: pos.clone(),
      fromLook: this.controls.target.clone(),
      toLook: look.clone(),
      t: 0,
      dur,
    };
  }

  private cancelTween = (): void => {
    this.tween = null;
  };

  private resize(): void {
    const w = this.container.clientWidth || 800;
    const h = this.container.clientHeight || 600;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private onPointerDown = (ev: PointerEvent): void => {
    this.pointerDown = { x: ev.clientX, y: ev.clientY };
    this.cancelTween();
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
    if (this.mode === 'overview' && this.overview) {
      const hits = this.raycaster.intersectObjects(this.overview.pickTargets, false);
      if (hits.length > 0) {
        const data = hits[0].object.userData as { kind?: string; layerIndex?: number; stageId?: string };
        if (data.kind === 'layer' && data.layerIndex !== undefined) {
          this.callbacks.onPick?.({ kind: 'layer', layerIndex: data.layerIndex });
        } else if (data.stageId) {
          this.callbacks.onPick?.({ kind: 'stage', stageId: data.stageId });
        }
      }
    } else if (this.mode === 'layer' && this.layerGraph) {
      const hits = this.raycaster.intersectObjects(this.layerGraph.pickTargets, false);
      if (hits.length > 0) {
        const data = hits[0].object.userData as { nodeId?: string; weightSymbol?: string };
        if (data.nodeId) this.callbacks.onPick?.({ kind: 'node', nodeId: data.nodeId });
        else if (data.weightSymbol) this.callbacks.onPick?.({ kind: 'weight', symbol: data.weightSymbol });
      }
    }
  };

  private animate = (): void => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.animate);
    const rawDt = this.clock.getDelta();
    const dt = Math.min(0.05, rawDt);
    const elapsed = this.clock.elapsedTime;
    (this as unknown as { dbg?: unknown }).dbg = { frames: (((this as unknown as { dbg?: { frames: number } }).dbg?.frames) ?? 0) + 1, rawDt, dt, elapsed };

    if (this.tween) {
      const tw = this.tween;
      tw.t += dt / tw.dur;
      const k = Math.min(1, tw.t);
      const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2; // easeInOutCubic
      this.camera.position.lerpVectors(tw.fromPos, tw.toPos, e);
      this.controls.target.lerpVectors(tw.fromLook, tw.toLook, e);
      if (k >= 1) this.tween = null;
    }

    if (this.overview && this.overview.group.visible) this.overview.update(elapsed);
    if (this.layerGraph) this.layerGraph.update(elapsed);

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.resizeObserver.disconnect();
    const dom = this.renderer.domElement;
    dom.removeEventListener('pointerdown', this.onPointerDown);
    dom.removeEventListener('pointerup', this.onPointerUp);
    dom.removeEventListener('wheel', this.cancelTween);
    this.controls.dispose();
    this.renderer.dispose();
    dom.remove();
  }
}
