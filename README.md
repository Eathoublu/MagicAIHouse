# MagicAIHouse · AI Learn & Use

一个运行在 GitHub Pages 上的 AI 学习博客 + 大模型内部原理三维交互实验室。

- 🌐 站点：https://eathoublu.github.io/MagicAIHouse/
- 🧪 **实验室 Lab**：three.js 三维可视化，展示大模型从输入到输出的完整推理流程：
  文本 → Tokenize → Embedding → N 层 Transformer（RMSNorm / 因果自注意力 Q·K·V / 残差 / MLP）→ Final RMSNorm → Logits · Softmax → 采样下一个词。
  - 整模型视角 ↔ 单层聚焦 ↔ 层内展开（Q/K/V、注意力矩阵、MLP 隐层等 8 个中间张量）
  - 输入任意文本，用矩阵色块（热力图）实时显示真实前向计算的激活值；Token 流动连线 + 流动粒子
  - 采样：Temperature / Top-K，可连续“采样下一个词”演示自回归生成
  - 权重为确定性随机种子生成的参数（可一键换种子），但所有数值来自真实前向计算
  - 架构由 `src/model/spec.ts` 数据驱动，便于扩展新架构/新算子
- 📚 **博客 Blog**：Markdown 文章，按「专栏」组织，支持代码高亮、表格、图片与引用样式。

## 开发

```bash
npm install
npm run dev        # 本地开发
npm run build      # 构建到 dist/
npm run typecheck  # TypeScript 检查
```

## 目录结构

```
src/
  model/        前向计算引擎（rng / tokenizer / spec / transformer）
  viz/          three.js 三维渲染（model3d / colors）
  ui/           实验室控制与检视器（lab.ts）、博客（blog.ts）
  blog/posts/   Markdown 文章（frontmatter: title/date/column/tags/summary）
public/blog/img/ 文章图片（SVG/PNG 等）
.github/workflows/deploy.yml  推送 main 自动构建并发布到 gh-pages
```

## 写文章

在 `src/blog/posts/` 新增 `*.md`，开头加 frontmatter：

```markdown
---
title: "文章标题"
date: "2026-12-30"
column: "专栏名称"
tags: ["标签1", "标签2"]
summary: "一句话摘要"
---
正文……
```

图片放在 `public/blog/img/`，在 Markdown 中用 `![说明](blog/img/xxx.svg)` 引用。

## 部署

推送到 `main` 后，GitHub Actions（`.github/workflows/deploy.yml`）会 `npm ci && npm run build`，
并用 `peaceiris/actions-gh-pages` 将 `dist/` 发布到 `gh-pages` 分支，GitHub Pages 从该分支提供服务。
