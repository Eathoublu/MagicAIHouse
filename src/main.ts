import './style.css';
import { initLab } from './ui/lab';
import { initBlog } from './ui/blog';

function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
void esc;

const labRoot = document.getElementById('tab-lab')!;
const blogRoot = document.getElementById('tab-blog')!;
const tabs = Array.from(document.querySelectorAll<HTMLAnchorElement>('.tab'));

let labInited = false;

function route(): void {
  const hash = location.hash || '#/lab';
  const isBlog = hash.startsWith('#/blog');
  const active = isBlog ? 'blog' : 'lab';

  tabs.forEach((t) => t.classList.toggle('active', t.dataset.tab === active));
  document.getElementById('tab-lab')!.classList.toggle('active', active === 'lab');
  document.getElementById('tab-blog')!.classList.toggle('active', active === 'blog');

  if (active === 'lab' && !labInited) {
    labInited = true;
    initLab(labRoot);
  }
  if (active === 'blog') {
    if (!(blogRoot as HTMLElement & { __inited?: boolean }).__inited) {
      (blogRoot as HTMLElement & { __inited?: boolean }).__inited = true;
      initBlog(blogRoot);
      window.dispatchEvent(new HashChangeEvent('hashchange'));
    }
  }
}

// 字体大小调节（缩放整体 UI，持久化到 localStorage）
const FONT_KEY = 'magicaihouse.uiZoom';
function getZoom(): number {
  const raw = localStorage.getItem(FONT_KEY);
  const z = raw ? parseFloat(raw) : 1;
  return Number.isFinite(z) ? Math.max(0.8, Math.min(1.6, z)) : 1;
}
function applyZoom(z: number): void {
  const zoom = Math.max(0.8, Math.min(1.6, Math.round(z * 100) / 100));
  document.documentElement.style.setProperty('--ui-zoom', String(zoom));
  const lbl = document.getElementById('font-size-label');
  if (lbl) lbl.textContent = `${Math.round(zoom * 100)}%`;
  try {
    localStorage.setItem(FONT_KEY, String(zoom));
  } catch {
    /* ignore */
  }
  window.dispatchEvent(new Event('resize'));
}
document.getElementById('btn-font-dec')?.addEventListener('click', () => applyZoom(getZoom() - 0.1));
document.getElementById('btn-font-inc')?.addEventListener('click', () => applyZoom(getZoom() + 0.1));
applyZoom(getZoom());

window.addEventListener('hashchange', route);
if (!location.hash) location.hash = '#/lab';
route();
