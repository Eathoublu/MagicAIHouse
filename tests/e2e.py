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
        check("softmax" in page.inner_text("#formula-panel").lower(), "下一步显示 Attention softmax 公式")
        # 前进到残差步骤（attn_values → o_proj → residual1）
        for _ in range(3):
            page.click("#btn-next-step")
            page.wait_for_timeout(250)
        check("残差" in page.inner_text("#formula-panel"), "残差连接步骤公式与说明可见")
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

        print("[8] 控制台无报错")
        check(len(errors) == 0, f"无 console error / pageerror（{errors[:3]}）")
        browser.close()

    if srv:
        srv.shutdown()
    print("\nALL E2E CHECKS PASSED ✅")


if __name__ == "__main__":
    try:
        main()
    except AssertionError:
        sys.exit(1)
