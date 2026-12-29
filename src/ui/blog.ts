import { marked } from 'marked';
import hljs from 'highlight.js';

export interface BlogPost {
  slug: string;
  title: string;
  date: string;
  column: string;
  tags: string[];
  summary: string;
  body: string;
}

function parseScalar(raw: string): string {
  let v = raw.trim();
  if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) v = v.slice(1, -1);
  return v;
}

function parseFrontmatter(raw: string): { meta: Record<string, string>; body: string } {
  const m = /^---\s*\n([\s\S]*?)\n---\s*\n?/.exec(raw);
  if (!m) return { meta: {}, body: raw };
  const meta: Record<string, string> = {};
  for (const line of m[1].split('\n')) {
    const idx = line.indexOf(':');
    if (idx === -1) continue;
    const key = line.slice(0, idx).trim();
    meta[key] = parseScalar(line.slice(idx + 1));
  }
  return { meta, body: raw.slice(m[0].length) };
}

function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

const rawPosts = import.meta.glob('../blog/posts/*.md', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;

function loadPosts(): BlogPost[] {
  const posts: BlogPost[] = [];
  for (const [path, raw] of Object.entries(rawPosts)) {
    const slug = path.split('/').pop()!.replace(/\.md$/, '');
    const { meta, body } = parseFrontmatter(raw);
    const tags = (meta.tags ?? '')
      .replace(/^\[|\]$/g, '')
      .split(',')
      .map((t) => t.trim())
      .filter(Boolean);
    posts.push({
      slug,
      title: meta.title ?? slug,
      date: meta.date ?? '',
      column: meta.column ?? '未分类',
      tags,
      summary: meta.summary ?? '',
      body,
    });
  }
  posts.sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : 0));
  return posts;
}

export function initBlog(root: HTMLElement): void {
  const posts = loadPosts();
  const columns = new Map<string, BlogPost[]>();
  for (const p of posts) {
    if (!columns.has(p.column)) columns.set(p.column, []);
    columns.get(p.column)!.push(p);
  }

  root.innerHTML = `
    <div class="blog">
      <aside class="blog-sidebar">
        <h2>专栏与文章</h2>
        <div id="blog-nav"></div>
      </aside>
      <div class="blog-content" id="blog-content"></div>
    </div>
  `;
  const navEl = root.querySelector('#blog-nav') as HTMLElement;
  const contentEl = root.querySelector('#blog-content') as HTMLElement;

  function renderNav(activeSlug: string | null): void {
    let html = '';
    for (const [col, list] of columns.entries()) {
      html += `<div class="blog-col"><div class="blog-col-name">${esc(col)} <span style="color:#64748b;font-weight:500;font-size:11px">· ${list.length} 篇</span></div>`;
      for (const p of list) {
        html += `<a class="blog-post-link${activeSlug === p.slug ? ' active' : ''}" href="#/blog/${encodeURIComponent(p.slug)}">${esc(p.title)}<span class="date">${esc(p.date)}</span></a>`;
      }
      html += `</div>`;
    }
    navEl.innerHTML = html;
  }

  function highlight(rootEl: HTMLElement): void {
    rootEl.querySelectorAll('pre code').forEach((block) => {
      hljs.highlightElement(block as HTMLElement);
    });
  }

  function renderHome(): void {
    renderNav(null);
    contentEl.classList.add('home');
    const cards = posts
      .map(
        (p) => `
        <a class="blog-card" href="#/blog/${encodeURIComponent(p.slug)}">
          <div class="col">${esc(p.column)}</div>
          <h3>${esc(p.title)}</h3>
          <p>${esc(p.summary)}</p>
          <span class="date">${esc(p.date)} · ${esc(p.tags.join(' / '))}</span>
        </a>`,
      )
      .join('');
    contentEl.innerHTML = `
      <div class="home-hero">
        <h1>📚 MagicAIHouse 博客</h1>
        <p>这里是 AI 学习笔记与原理讲解：按<strong>专栏</strong>体系化组织文章，全部使用 Markdown 编写，支持代码高亮、公式排版与图片。配合<strong>实验室</strong>的三维可视化一起阅读，效果更佳。</p>
      </div>
      <div class="blog-home-grid">${cards}</div>
    `;
  }

  function renderPost(slug: string): void {
    const post = posts.find((p) => p.slug === slug);
    if (!post) {
      renderNav(null);
      contentEl.classList.remove('home');
      contentEl.innerHTML = `<div class="article-header"><h1 class="article-title">文章不存在</h1></div><p>链接可能已失效，<a href="#/blog">返回博客首页</a>。</p>`;
      return;
    }
    renderNav(slug);
    contentEl.classList.remove('home');
    const html = marked.parse(post.body) as string;
    contentEl.innerHTML = `
      <article>
        <header class="article-header">
          <div class="article-column">📁 ${esc(post.column)}</div>
          <h1 class="article-title">${esc(post.title)}</h1>
          <div class="article-meta">
            <span>📅 ${esc(post.date)}</span>
            ${post.tags.length ? `<span>🏷 ${esc(post.tags.join(' · '))}</span>` : ''}
            <span>📝 Markdown</span>
          </div>
        </header>
        <div class="article-body">${html}</div>
      </article>
    `;
    highlight(contentEl);
    contentEl.scrollTop = 0;
  }

  function render(): void {
    const hash = location.hash || '#/lab';
    if (!hash.startsWith('#/blog')) return;
    const rest = hash.slice('#/blog'.length).replace(/^\//, '');
    if (!rest) {
      renderHome();
    } else {
      renderPost(decodeURIComponent(rest.split('?')[0]));
    }
  }

  window.addEventListener('hashchange', render);
  render();
}
