# MagicAIHouse · AI Learn & Use

一个运行在 GitHub Pages 上的 AI 学习博客 + 大模型内部原理三维交互实验室。

- 🌐 站点：https://eathoublu.github.io/MagicAIHouse/
- 🧪 **实验室 Lab**：three.js 三维可视化，展示大模型从输入到输出的完整推理流程：
  - **多模型预设**（可切换，按需渲染）：`Toy-64`（浏览器内真实前向计算）、`GPT-2 124M`、`Qwen2.5-7B`（GQA+RoPE+SwiGLU）、`DeepSeek-V3`（MLA+DeepSeekMoE）、`DeepSeek-V3.2-Exp`（MLA+DSA 稀疏注意力 + MoE）；架构参数来自官方论文/配置（见各预设来源链接）
  - **整模型视角**：Token → Embedding → 每层 slab（已更新/即将更新/未更新 时间切片状态）→ Final Norm → Logits → Sample
  - **层内计算图**（点击任意层进入，垂直正对机位）：输入/输出张量、Q/K/V、Attention [H×T×T]、MLP/MoE、Router 等中间矩阵按 3D 计算图排布，粗连线 + 箭头 + 残差弧形连接；每个张量明确标注形状 `[ T × d ]`；每个算子有公式与说明，公式里的符号可点击高亮对应 3D 张量（反之点击节点也能看到形状/数值/公式）
  - **层内放映动画**：播放/暂停/上一步/下一步/点击任意步骤；活动边上粒子流动、写入节点呼吸高亮；残差连接高亮显示
  - **层间飞跃**：上一层的箭头在相邻层之间平滑切换（上层/下层悬浮按钮 + 检查器内按钮）
  - **Debug 单步**：类似 Prefill/采样按钮，但按算子逐步执行（全局时间切片：已完成 / 即将更新 / 未更新），自动跳转到当前正在流转的层与步骤
  - **相机自由**：拖拽旋转 / 滚轮缩放 / 右键平移不会被回弹；悬浮「回到默认视角」按钮随时复位
  - 采样：Temperature / Top-K，可连续“采样下一个词”演示自回归生成；Toy 模型可一键换随机种子
- 📐 **原理 / 算法 独立 3D 演示**（下拉框第二组）：RMSNorm、Softmax 与温度、SwiGLU、位置编码、采样（T/K/P）、Dropout 正则化；不涉及 Token，左侧 Token 区自动置灰。
- 🔍 **张量弹窗**：选中任意张量可弹出完整元素矩阵（色块 + 数值），Toy 为真实计算全量数据。
- 💡 **计算意义 + 符号表**：每一步公式旁给出数学/信息论解释；公式与形状中的所有符号（d_head、mask、γ…）都有符号表解释；形状来源显示推导公式。
- 🎨 **固定权重 vs 动态激活**：金色符号 = 预训练固定权重（点击看解释）；蓝紫/绿/粉 = 动态张量（输入/激活/输出）；选中节点有动态环绕高亮。
- 🔶 **固定权重矩阵图层（橙色，可开关）**：层内 3D 图下方独立图层展示每个 `W_Q/W_K/W_V/W_O/W₁/W₂/γ…` 的橙色矩阵卡片与形状，连线指向其作用的算子输出；检查器可一键隐藏/显示。
- 🎯 **多头模式（悬浮球）**：点右下角「图层」悬浮球，把 Q/K/V/O 展开为多个平行的头矩阵，并在图顶用一行平行 `[T×T]` 注意力矩阵展示每个 head；同时把固定权重 `W_Q/W_K/W_V/W_O` **按头拆成彩色子块**（W_Q/K/V 是列块、W_O 是行块），并直接说明：H = 配置里的超参数 `n_heads`（Toy=4），一个 `W_Q` 是 H 个头子矩阵横向拼接、每头用自己的列块（参数不共享、输入 X 共享）；检查器有「❓ 为什么 W_Q 只有一个？」按钮 + 博客文章《多头注意力：4 个头是怎么来的？》。
- 🎬 **Prefill 逐层逐步点亮**：点击「运行推理 Prefill」自动从第 1 步开始逐算子播放（可调速、红色 ⏸ 暂停/▶ 继续、随时停在某处），并显示单次前向传播总进度条。
- 📱 **竖屏适配 + 字号调节**：手机竖屏右侧详情改为从右滑出的抽屉，顶栏保留 `by lanyixiao`；桌面顶栏 A−/A+ 可调界面字号并记忆。
- 🔤 **3D 文字大小与疏密可调（悬浮球 → 图层面板）**：`字号` 滑块统一缩放 3D 空间所有文字（节点名/形状/公式/权重/说明，按实测文字宽度排版不拉伸、不压面板）；`疏密` 滑块调整节点列距/行距/堆叠距，以及总览层间距与层标签数量（松↔紧）；设置自动保存在 localStorage。
- 📚 **博客 Blog**：Markdown 文章，按「专栏」组织，支持代码高亮、表格、图片与引用样式。
- 🧩 **新模型 Playbook**：`docs/MODEL_PLAYBOOK.md` —— 三层解耦 + 三条复用路径 + 六步 checklist，低成本平行加入新模型。

## 测试

```bash
npm test             # Vitest 单元测试（分词器 / 前向计算 / 5 个模型预设 / 计算图结构 / 节点值）
python3 tests/e2e.py # Playwright 端到端（本地 dist；可用 BASE_URL 指向线上地址）
```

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
  model/        前向引擎 + 架构预设 + 补全（rng / tokenizer / spec / architectures / v41 / enrich / sampling / algos / values / transformer）
  viz/          three.js 三维渲染（scene / overview / layerGraph / algoView / textures / colors）
  ui/           实验室控制与检视器（lab.ts）、博客（blog.ts）
tests/          vitest 单元测试（unit.test.ts）+ Playwright 端到端（e2e.py）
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

推送到 `main` 后，GitHub Actions（`.github/workflows/deploy.yml`）会 `npm ci && npm test && npm run build`，
并用 `peaceiris/actions-gh-pages` 将 `dist/` 发布到 `gh-pages` 分支，GitHub Pages 从该分支提供服务。
（首次启用 Pages 经验：用用户 SSH 直接 push 一个 `gh-pages` 分支即可触发自动启用，见 edward/knowledge/explorations/github-pages-auto-enable.md）
