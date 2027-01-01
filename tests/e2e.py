#!/usr/bin/env python3
"""MagicAIHouse 端到端验收测试（Playwright + headless Chromium/WebGL swiftshader）。

用法：
  python3 tests/e2e.py                 # 自动起本地静态服务器（dist/）
  BASE_URL=https://eathoublu.github.io/MagicAIHouse/ python3 tests/e2e.py   # 测线上
"""
import http.server
import os
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # noqa: D401
        pass


def start_server():
    handler = lambda *a, **k: QuietHandler(*a, directory=str(DIST), **k)
    srv = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def check(cond, msg):
    if not cond:
        print(f"  ❌ FAIL: {msg}")
        raise AssertionError(msg)
    print(f"  ✓ {msg}")


def main():
    base = os.environ.get("BASE_URL")
    srv = None
    if not base:
        srv, port = start_server()
        base = f"http://127.0.0.1:{port}/"
    print("BASE_URL =", base)

    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
        )
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("pageerror", lambda e: errors.append(("pageerror", str(e))))
        page.on("console", lambda m: errors.append(("console", m.text)) if m.type == "error" else None)

        page.goto(base, wait_until="networkidle")
        page.wait_for_timeout(2500)

        print("[1] 顶栏与基础渲染")
        check("by lanyixiao" in page.inner_text(".byline").lower(), "顶栏包含 by lanyixiao")
        st = page.evaluate("window.__lab.getState()")
        check(st["preset"] == "toy" and st["T"] > 0 and st["total"] > 20, f"默认 Toy 模型就绪 {st}")
        check(st["view"] == "overview", "默认整模型视角")

        print("[2] 相机控制：拖拽后不回弹、滚轮缩放有效、悬浮重置按钮")
        cam0 = page.evaluate("window.__lab.getCamera()")
        box = page.locator("#canvas-wrap canvas").bounding_box()
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(cx, cy)
        page.mouse.down()
        page.mouse.move(cx + 180, cy + 60, steps=8)
        page.mouse.up()
        page.wait_for_timeout(2200)
        cam1 = page.evaluate("window.__lab.getCamera()")
        moved = sum(abs(cam1["pos"][i] - cam0["pos"][i]) for i in range(3)) + sum(abs(cam1["target"][i] - cam0["target"][i]) for i in range(3))
        check(moved > 1.0, f"拖拽改变机位（Δ={moved:.1f}）")
        page.wait_for_timeout(1200)
        cam2 = page.evaluate("window.__lab.getCamera()")
        drift = sum(abs(cam2["pos"][i] - cam1["pos"][i]) for i in range(3))
        distance_from_home = sum(abs(cam2["pos"][i] - cam0["pos"][i]) for i in range(3))
        check(drift < 0.1 and distance_from_home > 1.0, f"松手后机位保持，不自动回到正面（drift={drift:.3f}, Δhome={distance_from_home:.1f}）")

        dist_before = abs(cam2["pos"][2] - cam2["target"][2])
        page.mouse.move(cx, cy)
        page.mouse.wheel(0, -600)
        page.wait_for_timeout(800)
        cam3 = page.evaluate("window.__lab.getCamera()")
        dist_after = abs(cam3["pos"][2] - cam3["target"][2])
        check(abs(dist_after - dist_before) > 0.5, f"滚轮缩放生效（{dist_before:.1f} → {dist_after:.1f}）")
        page.click("#btn-home")
        page.wait_for_timeout(1500)
        cam_home = page.evaluate("window.__lab.getCamera()")
        check(abs(cam_home["pos"][0]) < 25 and cam_home["pos"][1] > 15, "悬浮「回到默认视角」按钮恢复默认机位")

        print("[3] Debug 单步时间切片")
        page.click("#btn-debug")
        page.wait_for_timeout(500)
        st = page.evaluate("window.__lab.getState()")
        check(st["cursor"] == 1, f"Debug 从结尾重新开始，已更新 1 步（cursor={st['cursor']}）")
        check("时间切片" in page.inner_text("#status-line") and "即将执行" in page.inner_text("#status-line"), "状态栏显示当前时间切片位置")
        # 继续 debug 直到进入 Layer 1（embed 是 step1，layer0 从 step2 开始）
        page.click("#btn-debug-fab")
        page.wait_for_timeout(400)
        page.click("#btn-debug-fab")
        page.wait_for_timeout(1400)
        st = page.evaluate("window.__lab.getState()")
        check(st["view"] == "layer" and st["layerIndex"] == 0, f"Debug 自动跳转到正在流转的层内步骤 {st}")
        check(st["local"] == 1, "进入 Layer 1 后 local=1（Norm₁ 已更新，QKV 即将更新）")

        print("[4] 层内计算图：公式、形状、符号映射、动画、残差")
        check("Layer 1" in page.inner_text("#layer-title"), "层详情标题显示 Layer 1 / 4")
        layer_text = page.inner_text("#inspector")
        check("×" in layer_text and ("18 × 64" in layer_text or "18 × 128" in layer_text), "显示明确矩阵形状 A × B")
        check("上传" not in layer_text and "输入" in layer_text and "输出" in layer_text, "显示输入/输出标识")
        chips = page.query_selector_all("#inspector .sym-chip")
        check(len(chips) >= 3, f"公式里有可点击符号（{len(chips)} 个）")
        chips[0].click()
        page.wait_for_timeout(500)
        check("选中张量" in page.inner_text("#inspector"), "点击公式符号 -> 高亮并显示选中张量详情")
        st_sel = page.evaluate("window.__lab.getState()")
        check(st_sel["selectedNode"] is not None, f"selectedNode={st_sel['selectedNode']}")
        # 当前活跃步骤应为 Q/K/V 投影
        check("Q / K / V" in page.inner_text("#formula-panel"), "当前步骤显示 Q/K/V 投影公式")
        page.click("#btn-next-step")
        page.wait_for_timeout(500)
        fp = page.inner_text("#formula-panel")
        check("拆分为多头" in fp and "d_head" in fp, "下一步讲解：拆分为多头（H 头 × d_head，reshape/转置）")
        check("H=4" in fp or "4 个头" in fp or "n_heads" in fp, "拆分步骤明确头数 H 的来源（n_heads=4）")
        page.click("#btn-next-step")
        page.wait_for_timeout(500)
        check("softmax" in page.inner_text("#formula-panel").lower(), "再下一步显示逐头 Attention softmax 公式（H × T × T）")
        # 前进到残差步骤（attn_values → merge_heads → o_proj → residual1）
        for _ in range(4):
            page.click("#btn-next-step")
            page.wait_for_timeout(250)
        check("残差" in page.inner_text("#formula-panel"), "残差连接步骤公式与说明可见")
        # 合并多头步骤文字
        page.click(".step-item[data-step='5']")
        page.wait_for_timeout(500)
        mt = page.inner_text("#formula-panel")
        check("合并多头" in mt and ("Concat" in mt or "拼接" in mt), "合并多头步骤说明 H 个头如何拼回一个矩阵")
        check("W_O" in mt or "A_out" in mt or "4×16" in mt or "64" in mt, "合并后经 W_O 融合回 d 维")
        # 播放
        page.click("#btn-play")
        page.wait_for_timeout(2300)
        st_play = page.evaluate("window.__lab.getState()")
        check(st_play["local"] >= 7, f"播放本层动画推进步骤（local={st_play['local']}）")
        page.click("#btn-play")
        page.wait_for_timeout(300)

        print("[5] 层间前后飞跃")
        page.click("#btn-next-layer")
        page.wait_for_timeout(1200)
        st = page.evaluate("window.__lab.getState()")
        check(st["layerIndex"] == 1, f"下一层箭头切到 Layer 2（layerIndex={st['layerIndex']}）")
        page.click("#btn-prev-layer")
        page.wait_for_timeout(1000)
        st = page.evaluate("window.__lab.getState()")
        check(st["layerIndex"] == 0, "上一层箭头回到 Layer 1")
        page.click("#btn-back-overview")
        page.wait_for_timeout(1200)
        check(page.evaluate("window.__lab.getState()")["view"] == "overview", "返回整模型视角")

        print("[6] 多模型切换")
        expected = {
            "gpt2": ("GPT-2", 12),
            "qwen25": ("Qwen2.5", 28),
            "deepseek-v3": ("DeepSeek-V3", 61),
            "deepseek-v32": ("DeepSeek-V3.2", 61),
        }
        for mid, (name, layers) in expected.items():
            page.select_option("#model-select", mid)
            page.wait_for_timeout(1800)
            st = page.evaluate("window.__lab.getState()")
            insp = page.inner_text("#inspector")
            check(st["preset"] == mid and name in insp, f"切换到 {mid} 渲染成功")
            check(f"{layers}" in page.inner_text("#model-info"), f"{mid} 层数={layers}")
        # DeepSeek-V3.2 DSA + MoE 层详情
        page.evaluate("window.__lab.openLayer(5)")
        page.wait_for_timeout(2000)
        insp = page.inner_text("#inspector")
        check("Lightning Indexer" in insp or "lightning" in page.inner_text("#step-list").lower(), "DeepSeek-V3.2 层内包含 Lightning Indexer 稀疏注意力步骤")
        check("7168" in insp, "层内显示真实维度形状（× 7168）")
        page.click("#btn-back-overview")
        page.wait_for_timeout(800)

        print("[7] 博客 tab")
        page.click("a.tab[data-tab=blog]")
        page.wait_for_timeout(1000)
        check("MagicAIHouse 博客" in page.inner_text("#tab-blog"), "博客首页渲染")
        page.click("text=从词到 Token：模型看到的不是文字")
        page.wait_for_timeout(1000)
        imgs = page.eval_on_selector_all(".article-body img", "els => els.map(e => ({src: e.getAttribute('src'), w: e.naturalWidth}))")
        check(len(imgs) >= 1 and imgs[0]["w"] > 0, f"文章图片加载成功 {imgs}")
        check(page.eval_on_selector_all("pre code.hljs", "e => e.length") >= 1, "代码块高亮生效")

        print("[9] 张量弹窗（查看全部元素）")
        page.click("a.tab[data-tab=lab]")
        page.wait_for_timeout(800)
        page.select_option("#model-select", "toy")
        page.wait_for_timeout(1500)
        page.evaluate("window.__lab.openLayer(0)")
        page.wait_for_timeout(1200)
        chips2 = page.query_selector_all("#inspector .sym-chip")
        check(len(chips2) > 0, "层内存在可点击的公式符号")
        # 点击一个输出/节点符号选中张量
        page.evaluate("window.__lab.selectNode('Y')")
        page.wait_for_timeout(400)
        check(page.query_selector("#btn-open-tensor") is not None, "选中张量后出现「查看全部元素」按钮")
        page.click("#btn-open-tensor")
        page.wait_for_timeout(500)
        check("open" in (page.get_attribute("#modal-backdrop", "class") or ""), "矩阵弹窗打开")
        cells = page.eval_on_selector_all(".tensor-table td", "e => e.length")
        check(cells >= 500, f"弹窗展示全部元素（{cells} 个格子）")
        check("64" in page.inner_text(".modal-title") or "18" in page.inner_text(".modal-title"), "弹窗标题显示形状")
        page.click("#btn-close-modal")
        page.wait_for_timeout(300)
        check("open" not in (page.get_attribute("#modal-backdrop", "class") or ""), "矩阵弹窗可关闭")

        print("[10] 计算意义、符号解释、固定权重 vs 动态激活")
        page.click(".step-item[data-step='1']")
        page.wait_for_timeout(700)
        panel_text = page.inner_text("#formula-panel")
        check("计算意义" in panel_text and ("数学" in panel_text or "信息" in panel_text), "公式旁显示数学/信息论意义")
        weights = page.query_selector_all("#inspector .sym-chip.weight")
        check(len(weights) >= 1, f"固定权重用金色符号标记（{len(weights)} 个）")
        weights[0].click()
        page.wait_for_timeout(400)
        check("符号解释" in page.inner_text(".modal-title"), "点击金色权重符号弹出符号解释")
        page.click("#btn-close-modal")
        page.wait_for_timeout(200)
        page.evaluate("document.getElementById('glossary-details').open = true")
        gl_text = page.inner_text("#glossary-details")
        check("d_head" in gl_text and "mask" in gl_text and "W_*" in gl_text, "符号表解释 d_head / mask / 权重符号")
        # 取消选中后检查节点详情中的形状来源
        page.evaluate("window.__lab.selectNode('Q')")
        page.wait_for_timeout(400)
        check("形状来源" in page.inner_text("#inspector"), "节点详情显示形状来源推导")
        legend = page.inner_text("#inspector")
        check("固定权重" in legend and "动态激活" in legend, "图例区分动态激活与固定权重")

        print("[11] 字体大小可调")
        page.evaluate("window.__lab.backToOverview()")
        page.wait_for_timeout(800)
        check(page.inner_text("#font-size-label") == "100%", "默认字号 100%")
        page.click("#btn-font-inc")
        page.wait_for_timeout(300)
        check(page.inner_text("#font-size-label") == "110%", "A+ 增大字号到 110%")
        zoom_val = page.evaluate("getComputedStyle(document.getElementById('app-shell')).zoom")
        check(float(zoom_val) > 1.0, f"界面实际缩放生效（zoom={zoom_val}）")
        page.click("#btn-font-dec")
        page.wait_for_timeout(200)
        check(page.inner_text("#font-size-label") == "100%", "A− 恢复 100%")

        print("[12] DeepSeek-V4.1-Flash（最新）")
        page.select_option("#model-select", "deepseek-v41-flash")
        page.wait_for_timeout(2000)
        st = page.evaluate("window.__lab.getState()")
        check(st["preset"] == "deepseek-v41-flash", "切换到 deepseek-v41-flash")
        info = page.inner_text("#model-info") + page.inner_text("#inspector")
        check("DeepSeek-V4.1" in info and "40" in page.inner_text("#model-info") and "5120" in page.inner_text("#model-info"), "显示 V4.1 配置（40 层 / d=5120）")
        page.evaluate("window.__lab.openLayer(1)")
        page.wait_for_timeout(2000)
        insp = page.inner_text("#inspector")
        steps_text = page.inner_text("#step-list")
        check("Engram" in steps_text or "Engram" in insp, "第 2 层包含 Engram 记忆步骤")
        check("Hyper-Connections" in steps_text or "Hyper" in insp, "包含 Hyper-Connections 步骤")
        check("5120" in insp or "512" in insp, "层内显示 V4.1 真实维度")
        page.evaluate("window.__lab.backToOverview()")
        page.wait_for_timeout(600)

        print("[13] 采样阶段步骤（直到词表查表）")
        page.select_option("#model-select", "toy")
        page.wait_for_timeout(1500)
        st = page.evaluate("window.__lab.getState()")
        total = st["total"]
        sstart = st["samplingStart"]
        check(total - sstart == 7, f"采样阶段共 7 步（total={total}, samplingStart={sstart}）")
        page.evaluate(f"window.__lab.jumpToStep({sstart + 2})")
        page.wait_for_timeout(900)
        insp = page.inner_text("#inspector")
        check("采样阶段" in insp and "Temperature" in insp, "Debug 进入 Temperature 采样步骤")
        check("数学" in insp or "信息" in insp, "采样步骤也解释计算意义")
        page.evaluate(f"window.__lab.jumpToStep({total - 1})")
        page.wait_for_timeout(900)
        insp = page.inner_text("#inspector")
        check("lookup" in page.inner_text("#inspector").lower() or "词表" in insp, "最后一步到词表查表")
        check("vocab[" in insp or "词表" in insp, "查表展示 id → Token")
        page.click("#btn-next-global")
        page.wait_for_timeout(600)
        check(page.evaluate("window.__lab.getState()")["cursor"] == total, "下一步可到达全流程末尾")

        print("[14] Prefill 逐步点亮 + 速度 + 暂停/继续 + 总进度")
        page.select_option("#model-select", "toy")
        page.wait_for_timeout(1500)
        page.eval_on_selector("#speed", "(el) => { el.value = '90'; el.dispatchEvent(new Event('input')); }")
        page.click("#btn-run")
        page.wait_for_timeout(600)
        st = page.evaluate("window.__lab.getState()")
        check(st["autoPlay"] is True and st["cursor"] > 0, f"运行 Prefill 后自动逐步执行（cursor={st['cursor']}）")
        check("单次前向进度" in page.inner_text("#progress-text"), "显示单次前向传播总体进度")
        page.click("#btn-pause-run")
        page.wait_for_timeout(500)
        st1 = page.evaluate("window.__lab.getState()")
        check(st1["autoPlay"] is False and st1["pausedRun"] is True, "红色暂停按钮可随时暂停")
        page.wait_for_timeout(600)
        st2 = page.evaluate("window.__lab.getState()")
        check(st2["cursor"] == st1["cursor"], "暂停后光标不再前进")
        page.click("#btn-resume-run")
        page.wait_for_timeout(600)
        st3 = page.evaluate("window.__lab.getState()")
        check(st3["cursor"] > st1["cursor"], "继续按钮恢复自动执行")
        page.click("#btn-pause-run")
        page.wait_for_timeout(300)

        print("[15] 原理/算法独立 3D 演示")
        page.select_option("#model-select", "algo:softmax")
        page.wait_for_timeout(1500)
        st = page.evaluate("window.__lab.getState()")
        check(st["mode"] == "algo" and st["algo"] == "softmax", "切换到算法 softmax 模式")
        check("algo-mode" in (page.get_attribute("#lab-root", "class") or ""), "Token 相关区域置灰（algo-mode）")
        pe = page.evaluate("getComputedStyle(document.getElementById('token-zone')).pointerEvents")
        check(pe == "none", "算法模式下 token 输入不可操作")
        insp = page.inner_text("#inspector")
        check("Softmax" in insp and "数学 / 信息论意义" in insp, "算法模式显示公式与数学/信息意义")
        # 调参数
        page.eval_on_selector("input[data-algo-param=temperature]", "(el) => { el.value = '0.5'; el.dispatchEvent(new Event('input')); }")
        page.wait_for_timeout(800)
        check("0.50" in page.inner_text("#inspector"), "算法参数可调并重绘")
        page.select_option("#model-select", "algo:swiglu")
        page.wait_for_timeout(1200)
        check("SwiGLU" in page.inner_text("#inspector"), "切换到 SwiGLU 算法演示")
        page.select_option("#model-select", "algo:positional")
        page.wait_for_timeout(1200)
        check("位置" in page.inner_text("#inspector"), "切换到位置编码算法演示")
        page.select_option("#model-select", "algo:sampling")
        page.wait_for_timeout(1200)
        check("Top-P" in page.inner_text("#inspector") or "采样" in page.inner_text("#inspector"), "切换到采样算法演示")
        page.select_option("#model-select", "algo:dropout")
        page.wait_for_timeout(1200)
        check("Dropout" in page.inner_text("#inspector"), "切换到正则化/Dropout 算法演示")
        page.select_option("#model-select", "toy")
        page.wait_for_timeout(1500)
        st = page.evaluate("window.__lab.getState()")
        check(st["mode"] == "model" and st["preset"] == "toy", "可从算法模式切回模型")

        print("[17] 尾部阶段（Final Norm 起）可视化 & 聚焦不遮挡")
        page.select_option("#model-select", "toy")
        page.wait_for_timeout(1500)
        st = page.evaluate("window.__lab.getState()")
        page.evaluate(f"window.__lab.jumpToStep({st['samplingStart']})")
        page.wait_for_timeout(1200)
        check(page.evaluate("window.__lab.getState()")["cursor"] == st["samplingStart"], "跳到 Final Norm 步骤")
        check(page.evaluate("window.__lab.getStages()").__len__() == 13, "总览包含 13 个阶段 slab（含采样 7 步）")
        page.evaluate(f"window.__lab.jumpToStep({st['total'] - 1})")
        page.wait_for_timeout(1000)
        insp = page.inner_text("#inspector")
        check("词表" in insp or "lookup" in insp.lower(), "最后一步（词表查表）可展示")
        # 大模型预设尾部也有示意可视化（非纯黑）
        page.select_option("#model-select", "gpt2")
        page.wait_for_timeout(1800)
        stg = page.evaluate("window.__lab.getState()")
        page.evaluate(f"window.__lab.jumpToStep({stg['total'] - 3})")
        page.wait_for_timeout(1200)
        check("采样阶段" in page.inner_text("#inspector"), "大模型预设可进入 Softmax 采样阶段")
        check(page.evaluate("window.__lab.getState()")["preset"] == "gpt2", "gpt2 尾部阶段聚焦正常")

        print("[18] 固定权重矩阵图层（橙色，可开关）")
        page.select_option("#model-select", "toy")
        page.wait_for_timeout(1500)
        page.evaluate("window.__lab.openLayer(0)")
        page.wait_for_timeout(1800)
        li = page.evaluate("window.__lab.getLayerInfo()")
        check(li["weightCount"] >= 5, f"层内生成橙色固定权重矩阵节点（{li['weightCount']} 个）")
        check(li["weightsVisible"] is True, "默认显示固定权重图层")
        check("显示中" in page.inner_text("#btn-toggle-weights"), "检查器显示权重图层开关状态")
        page.click("#btn-toggle-weights")
        page.wait_for_timeout(600)
        li2 = page.evaluate("window.__lab.getLayerInfo()")
        check(li2["weightsVisible"] is False and "已隐藏" in page.inner_text("#btn-toggle-weights"), "可隐藏固定权重图层")
        page.click("#btn-toggle-weights")
        page.wait_for_timeout(600)
        check(page.evaluate("window.__lab.getLayerInfo()")["weightsVisible"] is True, "可重新显示固定权重图层")

        print("[19] 图层控制悬浮球（可拖动）+ 多头模式 + 固定权重开关")
        ball = page.locator("#btn-layers-ball")
        check(ball.is_visible(), "悬浮球「图层」按钮可见")
        # 拖动测试
        bb = ball.bounding_box()
        page.mouse.move(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
        page.mouse.down()
        page.mouse.move(bb["x"] + bb["width"] / 2 - 130, bb["y"] + bb["height"] / 2 - 80, steps=8)
        page.mouse.up()
        page.wait_for_timeout(400)
        bb2 = ball.bounding_box()
        check(abs(bb2["x"] - bb["x"]) > 40 and abs(bb2["y"] - bb["y"]) > 20, f"悬浮球可拖动（Δx={bb2['x']-bb['x']:.0f}, Δy={bb2['y']-bb['y']:.0f}）")
        # 点击展开图层面板
        ball.click()
        page.wait_for_timeout(400)
        check("open" in (page.get_attribute("#layer-popover", "class") or ""), "点击悬浮球展开图层控制面板")
        check(page.locator("#chk-multihead").is_visible() and page.locator("#chk-weights").is_visible(), "面板包含 多头模式 / 固定权重矩阵 两个开关")
        check(page.is_checked("#chk-weights") is True, "固定权重矩阵默认勾选")
        page.wait_for_function("window.__lab.getTweenInfo() === null", timeout=12000)
        page.wait_for_timeout(300)
        cam_before = page.evaluate("window.__lab.getCamera()")
        page.click("#chk-multihead")
        page.wait_for_timeout(900)
        check(page.evaluate("window.__lab.getTweenInfo()") is None, "切换多头不会启动任何相机过渡（不重置视角）")
        st = page.evaluate("window.__lab.getState()")
        check(st["multiHead"] is True, "勾选多头模式生效")
        li3 = page.evaluate("window.__lab.getLayerInfo()")
        check(li3["multiHeadVisible"] is True, "3D 场景中多头图层可见")
        check(li3["multiHeadMeshCount"] == 20, f"实际头数全部渲染（{li3['multiHeadMeshCount']} 张，4 头×5 节点=20）")
        cam_after = page.evaluate("window.__lab.getCamera()")
        cam_diff = sum(abs(cam_after["pos"][i] - cam_before["pos"][i]) for i in range(3)) + sum(abs(cam_after["target"][i] - cam_before["target"][i]) for i in range(3))
        check(cam_diff < 0.2, f"切换多头后机位保持（变化={cam_diff:.3f}）")
        check("多头模式：开" in page.inner_text("#inspector"), "检查器显示多头模式状态")
        # 固定权重开关（面板）
        page.click("#chk-weights")
        page.wait_for_timeout(500)
        check(page.evaluate("window.__lab.getLayerInfo()")["weightsVisible"] is False, "面板可关闭固定权重矩阵图层")
        page.click("#chk-weights")
        page.wait_for_timeout(500)
        check(page.evaluate("window.__lab.getLayerInfo()")["weightsVisible"] is True, "面板可重新打开固定权重矩阵")
        page.click("#chk-multihead")
        page.wait_for_timeout(600)
        check(page.evaluate("window.__lab.getState()")["multiHead"] is False, "可取消多头模式")
        # 关闭面板
        ball.click()
        page.wait_for_timeout(300)
        check("open" not in (page.get_attribute("#layer-popover", "class") or ""), "再次点击悬浮球收起面板")
        page.evaluate("window.__lab.backToOverview()")
        page.wait_for_timeout(800)

        print("[8] 控制台无报错")
        check(len(errors) == 0, f"无 console error / pageerror（{errors[:3]}）")

        print("[16] 手机竖屏适配")
        ctx = browser.new_context(viewport={"width": 390, "height": 844})
        mp = ctx.new_page()
        merrors = []
        mp.on("pageerror", lambda e: merrors.append(str(e)))
        mp.on("console", lambda m: merrors.append(m.text) if m.type == "error" else None)
        mp.goto(base, wait_until="networkidle")
        mp.wait_for_timeout(2200)
        by = mp.locator(".byline")
        check(by.is_visible(), "竖屏模式显示 by lanyixiao")
        check(by.bounding_box()["x"] >= 0 and by.bounding_box()["x"] < 390, "by lanyixiao 在视口内")
        # 右侧详情：默认隐藏在屏幕右侧外
        prect = mp.evaluate("(() => { const r = document.getElementById('lab-right').getBoundingClientRect(); return {left: r.left, right: r.right}; })()")
        check(prect["left"] >= 330, f"右侧栏默认隐藏在屏外（left={prect['left']:.0f}）")
        check(mp.locator("#btn-toggle-right").is_visible(), "显示右侧抽屉开关按钮")
        mp.click("#btn-toggle-right")
        mp.wait_for_timeout(300)
        check("right-open" in (mp.get_attribute("#lab-root", "class") or ""), "点击后右侧详情抽屉滑出")
        mp.wait_for_function("document.getElementById('lab-right').getBoundingClientRect().left < 100", timeout=5000)
        orect = mp.evaluate("(() => { const r = document.getElementById('lab-right').getBoundingClientRect(); return {left: r.left, width: r.width}; })()")
        check(orect["left"] < 390 and orect["width"] > 250, f"抽屉在竖屏内可读（left={orect['left']:.0f}, width={orect['width']:.0f}）")
        mp.click("#btn-close-right")
        mp.wait_for_timeout(400)
        check("right-open" not in (mp.get_attribute("#lab-root", "class") or ""), "抽屉可关闭")
        mp.click("#btn-toggle-left")
        mp.wait_for_timeout(500)
        check("left-collapsed" not in (mp.get_attribute("#lab-root", "class") or ""), "左侧控制台可在竖屏滑出")
        check(mp.locator("#btn-close-left").is_visible(), "左侧抽屉有可见关闭按钮")
        mp.click("#btn-close-left")
        mp.wait_for_timeout(500)
        check("left-collapsed" in (mp.get_attribute("#lab-root", "class") or ""), "左侧抽屉可通过关闭按钮收起")
        # 再次打开后点击画布也会自动收起
        mp.click("#btn-toggle-left")
        mp.wait_for_timeout(500)
        mp.mouse.click(380, 460)
        mp.wait_for_timeout(400)
        check("left-collapsed" in (mp.get_attribute("#lab-root", "class") or ""), "点击 3D 画布可收起左侧抽屉")
        print("[16b] 手机端层详情居中（不偏移）")
        mp.evaluate("window.__lab.openLayer(0)")
        mp.wait_for_timeout(400)
        tw = mp.evaluate("window.__lab.getTweenInfo()")
        cam_m = mp.evaluate("window.__lab.getCamera()")
        if tw:
            check(abs(tw["to"][0]) < 0.01, f"手机端层详情相机目标居中（to.x={tw['to'][0]:.2f}）")
        else:
            check(abs(cam_m["pos"][0]) < 0.5 and abs(cam_m["target"][0]) < 0.5, f"手机端层详情机位居中（pos.x={cam_m['pos'][0]:.2f}）")
        check(len(merrors) == 0, f"移动端无 console error / pageerror（{merrors[:2]}）")
        ctx.close()
        browser.close()

    if srv:
        srv.shutdown()
    print("\nALL E2E CHECKS PASSED ✅")


if __name__ == "__main__":
    try:
        main()
    except AssertionError:
        sys.exit(1)
