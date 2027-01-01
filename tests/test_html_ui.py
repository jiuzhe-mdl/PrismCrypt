"""离线 HTML 纯黑盒真机交互回归测试（基于 Playwright，不依赖任何内部调试钩子）。

复现并验证：
1. 种子输入框不被 WASD/空格/H/P 污染；主动点击种子框自动暂停，按 Esc 恢复游戏且还原原种子，按 Enter 应用新种子并失焦回画布；
2. 开局静置时不计时（HUD 显示“待起步”），首次移动后才正式开始计时；
3. 真实操作进入战斗房并按住鼠标左键清完怪物触发强化界面时：
   - 强化弹窗停靠画布底部，既避开屏幕中心准星、又绝不遮挡下方地形图例栏；
   - 0.8s 锁定期内及按住左键未松开时持续锁定，拖到选项上松开鼠标绝不误选；
   - 松开鼠标且锁定结束后，完整点击选项生效并恢复游戏；
4. 生产 HTML 不暴露 window.__prismApp 调试接口，全程控制台 0 报错。
"""

from __future__ import annotations
import math
import unittest
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright

    HAS_PLAYWRIGHT = True
except ImportError:
    HAS_PLAYWRIGHT = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HTML_URL = (PROJECT_ROOT / "web" / "prism_crypt.html").as_uri()


def _launch_browser(p):
    try:
        return p.chromium.launch(channel="msedge", headless=True)
    except Exception:
        return p.chromium.launch(headless=True)


@unittest.skipUnless(HAS_PLAYWRIGHT, "未安装 playwright，跳过浏览器真机回归测试")
class TestHtmlInteractiveRegression(unittest.TestCase):
    def test_seed_focus_esc_resume_no_debug_hook_and_timer_start(self) -> None:
        with sync_playwright() as p:
            browser = _launch_browser(p)
            page = browser.new_page(viewport={"width": 1380, "height": 860})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

            page.goto(HTML_URL, wait_until="domcontentloaded")
            page.wait_for_timeout(300)

            # 0. 断言不暴露调试接口 window.__prismApp
            self.assertTrue(page.evaluate("() => typeof window.__prismApp === 'undefined'"))

            # 1. 开局静置不计时（HUD 显示“待起步”）
            self.assertIn("待起步", page.locator("#hudTimeHits").inner_text())

            # 2. 点击种子框 -> 自动暂停 -> 输入临时文本后按 Esc -> 必须还原原种子并恢复游戏（弹窗关闭）
            page.click("#playSeed")
            page.wait_for_timeout(120)
            self.assertTrue(page.locator("#playModal").is_visible(), "编辑种子时应自动暂停")
            page.fill("#playSeed", "999999")
            page.keyboard.press("Escape")
            page.wait_for_timeout(150)
            self.assertFalse(page.locator("#playModal").is_visible(), "编辑种子后按 Esc 应恢复游戏并关闭暂停弹窗")
            self.assertEqual(page.input_value("#playSeed"), "2026201", "按 Esc 应还原当前局种子")
            self.assertEqual(page.evaluate("() => document.activeElement && document.activeElement.id"), "playCanvas")

            # 2b. 非法种子回车报错后按 Esc 也必须还原原种子、清空报错并恢复游戏（不停在暂停）
            page.click("#playSeed")
            page.wait_for_timeout(80)
            page.fill("#playSeed", "abc_invalid")
            page.keyboard.press("Enter")
            page.wait_for_timeout(120)
            self.assertTrue(page.locator("#playError").is_visible(), "非法种子应显示中文错误提示")
            page.keyboard.press("Escape")
            page.wait_for_timeout(150)
            self.assertFalse(page.locator("#playModal").is_visible(), "非法种子报错后按 Esc 应恢复游戏")
            self.assertFalse(page.locator("#playError").is_visible(), "按 Esc 取消后应清空参数报错")
            self.assertEqual(page.input_value("#playSeed"), "2026201")

            # 2c. 非法种子点开始报错后点“继续探险”同样须还原种子并清空报错，切页签返回须聚焦回画布
            page.click("#playSeed")
            page.fill("#playSeed", "bad_seed")
            page.click("#btnPlayStart")
            page.wait_for_timeout(120)
            self.assertTrue(page.locator("#playError").is_visible())
            page.click("#mResume")
            page.wait_for_timeout(120)
            self.assertFalse(page.locator("#playError").is_visible(), "点继续探险应清空非法种子报错")
            self.assertEqual(page.input_value("#playSeed"), "2026201")
            page.click('button.tab-btn[data-tab="lab"]')
            page.wait_for_timeout(120)
            page.click('button.tab-btn[data-tab="play"]')
            page.wait_for_timeout(120)
            self.assertEqual(page.evaluate("() => document.activeElement && document.activeElement.id"), "playCanvas")

            # 3. 主动编辑并按回车生效，之后连续按 WASD/空格/H/P 绝不污染种子框
            page.click("#playSeed")
            page.wait_for_timeout(80)
            page.fill("#playSeed", "1005")
            page.keyboard.press("Enter")
            page.wait_for_timeout(150)
            self.assertFalse(page.locator("#playModal").is_visible())
            self.assertEqual(page.evaluate("() => document.activeElement && document.activeElement.id"), "playCanvas")

            for key in ("d", "w", "a", "s", " ", "h", "p", "p", "j", "d", "a"):
                page.keyboard.down(key)
                page.wait_for_timeout(45)
                page.keyboard.up(key)

            self.assertEqual(page.input_value("#playSeed"), "1005")
            self.assertFalse(page.locator("#playError").is_visible())
            self.assertNotIn("待起步", page.locator("#hudTimeHits").inner_text())
            self.assertEqual(errors, [])
            browser.close()

    def test_real_combat_upgrade_lockout_and_no_legend_overlap(self) -> None:
        with sync_playwright() as p:
            browser = _launch_browser(p)
            page = browser.new_page(viewport={"width": 1380, "height": 860})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

            page.goto(HTML_URL, wait_until="domcontentloaded")
            page.wait_for_timeout(250)

            # 切到简单难度 + 种子 2012（起点正北 7 格即为紧凑战斗房，纯黑盒真实战斗清房）
            page.select_option("#playDiff", "easy")
            page.click("#playSeed")
            page.fill("#playSeed", "2012")
            page.keyboard.press("Enter")
            page.wait_for_timeout(150)

            canvas_box = page.locator("#playCanvas").bounding_box()
            legend_box = page.locator("#playTerrainBar").bounding_box()
            assert canvas_box is not None and legend_box is not None
            cx = canvas_box["x"] + canvas_box["width"] * 0.5
            cy = canvas_box["y"] + canvas_box["height"] * 0.5

            # 向北直走至战斗房 6 北侧（y≈2.3），此时两波怪均位于正西侧直线视野内
            page.keyboard.down("w")
            page.wait_for_timeout(1650)
            page.keyboard.up("w")

            # 按住鼠标左键持续向西小幅上下微扫清光两波小怪（全程保持左键按住不松开，直至强化弹窗出现！）
            page.mouse.move(cx - 160, cy + 6)
            page.mouse.down()
            upgrade_shown = False
            for step_i in range(60):
                dy = math.sin(step_i * 0.35) * 45
                page.mouse.move(cx - 160, cy + 6 + dy)
                page.wait_for_timeout(75)
                if page.locator("#mUpg1").count() > 0:
                    upgrade_shown = True
                    break

            self.assertTrue(upgrade_shown, "真实黑盒清房后应弹出强化选择面板")

            # 1. 强化面板刚弹出且鼠标仍按住：必须锁定，且停靠画布底部（避开中心准星且绝不压住下方地形图例栏！）
            self.assertEqual(page.get_attribute("#mUpg1", "aria-disabled"), "true")
            modal_box = page.locator("#playModalContent").bounding_box()
            assert modal_box is not None
            self.assertGreater(modal_box["y"], cy - 20, "强化面板应避开屏幕中心瞄准点")
            self.assertLessEqual(
                modal_box["y"] + modal_box["height"],
                legend_box["y"] + 1.0,
                "强化面板底部不得遮挡下方地形图例栏",
            )

            # 2. 持续按住左键超过 0.8s 仍须保持锁定（等待松开鼠标），此时按键盘 1 也不得提前误选
            page.wait_for_timeout(850)
            self.assertEqual(page.get_attribute("#mUpg1", "aria-disabled"), "true")
            page.keyboard.press("1")
            page.wait_for_timeout(80)
            self.assertTrue(page.locator("#playModal").is_visible(), "鼠标仍按住时按键盘 1 亦不应误选，与文案保持一致")

            # 3. 将按住的鼠标移到按钮一上方再松开：绝不能误触发选择
            btn1_box = page.locator("#mUpg1").bounding_box()
            assert btn1_box is not None
            page.mouse.move(btn1_box["x"] + btn1_box["width"] / 2, btn1_box["y"] + btn1_box["height"] / 2)
            page.mouse.up()
            page.wait_for_timeout(120)
            self.assertTrue(page.locator("#playModal").is_visible(), "松开按住的攻击键不应误选强化")

            # 4. 松开后按钮解锁，再完整点击一次生效并恢复游戏
            self.assertEqual(page.get_attribute("#mUpg1", "aria-disabled"), "false")
            page.click("#mUpg1")
            page.wait_for_timeout(150)
            self.assertFalse(page.locator("#playModal").is_visible(), "完整点击强化选项后应关闭弹窗恢复游戏")
            self.assertEqual(errors, [])
            browser.close()

    def test_right_click_contextmenu_and_blur_prevent_stuck_keys(self) -> None:
        def get_minimap_player_y(page) -> float:
            # 纯黑盒读取小地图画布上玩家蓝点 (#38bdf8 = rgb(56,189,248)) 的纵坐标质心
            y = page.evaluate("""() => {
                const c = document.getElementById("minimapCanvas");
                const ctx = c.getContext("2d");
                const data = ctx.getImageData(0, 0, c.width, c.height).data;
                let sumY = 0, cnt = 0;
                for (let py = 0; py < c.height; py++) {
                    for (let px = 0; px < c.width; px++) {
                        const idx = (py * c.width + px) * 4;
                        if (data[idx] < 90 && data[idx + 1] > 160 && data[idx + 2] > 220) {
                            sumY += py;
                            cnt++;
                        }
                    }
                }
                return cnt > 0 ? sumY / cnt : -1;
            }""")
            return float(y)

        with sync_playwright() as p:
            browser = _launch_browser(p)
            page = browser.new_page(viewport={"width": 1380, "height": 860})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

            page.goto(HTML_URL, wait_until="domcontentloaded")
            page.wait_for_timeout(300)

            box = page.locator("#playCanvas").bounding_box()
            assert box is not None
            cx = box["x"] + box["width"] * 0.5
            cy = box["y"] + box["height"] * 0.5

            # 1. 验证画布 contextmenu 事件已被 preventDefault 拦截
            prevented = page.evaluate("""() => {
                const c = document.getElementById("playCanvas");
                const ev = new MouseEvent("contextmenu", { bubbles: true, cancelable: true, button: 2 });
                return !c.dispatchEvent(ev);
            }""")
            self.assertTrue(prevented, "画布应拦截右键 contextmenu 默认菜单")

            # 2. 按住 S 往下移动中途触发鼠标右键，再松开 S：断言停止下移且按 W 能正常上移
            y0 = get_minimap_player_y(page)
            self.assertGreater(y0, 0)
            page.keyboard.down("s")
            page.wait_for_timeout(240)
            page.mouse.click(cx, cy, button="right")
            page.wait_for_timeout(120)
            page.keyboard.up("s")
            page.wait_for_timeout(120)
            y1 = get_minimap_player_y(page)
            self.assertGreater(y1, y0 + 1.0, "按住 S 时应正常向下移动")

            # 松开 S 后静置 350ms，人物必须完全停止下移（无残留 s 卡键）
            page.wait_for_timeout(350)
            y2 = get_minimap_player_y(page)
            self.assertAlmostEqual(y2, y1, delta=0.6, msg="松开 S 后不应继续下移")

            # 按住 W 必须能正常向上移动（不被残留 S 抵消）
            page.keyboard.down("w")
            page.wait_for_timeout(420)
            page.keyboard.up("w")
            page.wait_for_timeout(120)
            y3 = get_minimap_player_y(page)
            self.assertLess(y3, y2 - 1.5, "按 W 后应能正常向上移动")

            # 3. 窗口失焦 (window blur) 时按住 S 应自动清空按键状态并暂停游戏，恢复后不自行漂移
            page.keyboard.down("s")
            page.wait_for_timeout(120)
            page.evaluate("() => window.dispatchEvent(new Event('blur'))")
            page.wait_for_timeout(150)
            self.assertTrue(page.locator("#playModal").is_visible(), "窗口失焦时游戏应自动暂停")
            y_paused = get_minimap_player_y(page)
            # 模拟 keyup 被系统吞掉（不发 keyboard.up("s")），直接按 P 恢复游戏
            page.keyboard.press("p")
            page.wait_for_timeout(320)
            self.assertFalse(page.locator("#playModal").is_visible(), "按 P 应恢复游戏")
            y_after = get_minimap_player_y(page)
            self.assertAlmostEqual(y_after, y_paused, delta=0.6, msg="失焦清键恢复后人物不得自行移动")
            page.keyboard.up("s")

            self.assertEqual(errors, [])
            browser.close()


if __name__ == "__main__":
    unittest.main()
