"""Python 与离线 HTML 内嵌 JavaScript 跨端一致性抽查测试。

从 web/prism_crypt.html 直接提取 <script id="prism-core"> 真实源码并在 Node.js 中执行，验证：
1. 10 条种子 × 多组尺寸/参数下，两端生成的地图 grid 逐格 100% 一致，房间、MST/加环边、BSP 遍历、寻路与状态图最优路线一致；
2. 固定输入指令序列连续推进 600 个 tick（20 秒实时动作，含移动、瞄准、射击、闪避、进房战斗、共享距离场追击、受伤/击杀），
   两端关键状态（位置、生命、攻击、星晶、击杀、受伤、存活怪数、胜负、距离场重算次数）完全一致。
"""

from __future__ import annotations
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from src.dungeon import (
    generate_dungeon,
    bfs_shortest_path,
    dijkstra_shortest_path,
    solve_crystal_collection_bfs,
)
from src.game import DEFAULT_SEED, GameEngine, InputState

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = PROJECT_ROOT / "web" / "prism_crypt.html"


def _extract_core_js() -> str:
    html = HTML_PATH.read_text(encoding="utf-8")
    m = re.search(r'<script id="prism-core">([\s\S]*?)</script>', html)
    if not m:
        raise RuntimeError("未在 web/prism_crypt.html 中找到 <script id='prism-core'>")
    return m.group(1)


def _run_node_json(js_driver: str) -> dict:
    core_js = _extract_core_js()
    with tempfile.TemporaryDirectory() as tmp:
        core_file = Path(tmp) / "core.js"
        driver_file = Path(tmp) / "driver.js"
        core_file.write_text(core_js, encoding="utf-8")
        driver_file.write_text(js_driver.replace("__CORE_PATH__", str(core_file).replace("\\", "/")), encoding="utf-8")
        proc = subprocess.run(
            ["node", str(driver_file)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return json.loads(proc.stdout)


class TestCrossPlatformConsistency(unittest.TestCase):
    def test_map_generation_and_pathfinding_tile_for_tile_identical(self) -> None:
        cases = [
            (2026201, 45, 33, 5, 0.20),
            (1001, 31, 23, 5, 0.20),
            (1005, 35, 25, 5, 0.25),
            (1010, 45, 33, 5, 0.20),
            (1015, 55, 41, 5, 0.15),
            (1020, 61, 45, 5, 0.20),
            (2001, 35, 25, 4, 0.00),
            (2008, 45, 33, 6, 0.35),
            (42, 25, 19, 4, 0.10),
            (99999, 45, 33, 5, 0.50),
        ]
        driver = f"""
const Core = require("__CORE_PATH__");
const cases = {json.dumps(cases)};
const out = [];
for (const [seed, w, h, mr, lr] of cases) {{
  const d = Core.generateDungeon(seed, w, h, mr, lr);
  const b = Core.bfsShortestPath(d.grid, d.width, d.height, d.startPos, d.exitPos);
  const dj = Core.dijkstraShortestPath(d.grid, d.width, d.height, d.startPos, d.exitPos);
  const col = Core.solveCrystalCollectionBfs(d.grid, d.width, d.height, d.startPos, d.crystalPositions, d.exitPos);
  out.push({{
    seed,
    grid: d.grid,
    rooms: d.rooms.length,
    mst: d.mstEdges.length,
    loops: d.loopEdges.length,
    startPos: d.startPos,
    exitPos: d.exitPos,
    crystals: d.crystalPositions,
    preorder: d.bspTraversals.preorder,
    bfsSteps: b.steps,
    bfsCost: b.totalCost,
    dijSteps: dj.steps,
    dijCost: dj.totalCost,
    colSteps: col.steps,
  }});
}}
console.log(JSON.stringify({{ results: out }}));
"""
        js_data = _run_node_json(driver)["results"]
        for idx, (seed, w, h, mr, lr) in enumerate(cases):
            py_d = generate_dungeon(seed=seed, width=w, height=h, min_room_size=mr, loop_ratio=lr)
            py_b = bfs_shortest_path(py_d.grid, py_d.width, py_d.height, py_d.start_pos, py_d.exit_pos)
            py_dj = dijkstra_shortest_path(py_d.grid, py_d.width, py_d.height, py_d.start_pos, py_d.exit_pos)
            py_col = solve_crystal_collection_bfs(
                py_d.grid, py_d.width, py_d.height, py_d.start_pos, py_d.crystal_positions, py_d.exit_pos
            )
            js_r = js_data[idx]

            self.assertEqual(py_d.grid, js_r["grid"], f"种子 {seed} 地图网格存在逐格差异")
            self.assertEqual(len(py_d.rooms), js_r["rooms"])
            self.assertEqual(len(py_d.mst_edges), js_r["mst"])
            self.assertEqual(len(py_d.loop_edges), js_r["loops"])
            self.assertEqual(list(py_d.start_pos), js_r["startPos"])
            self.assertEqual(list(py_d.exit_pos), js_r["exitPos"])
            self.assertEqual([list(p) for p in py_d.crystal_positions], js_r["crystals"])
            self.assertEqual(py_d.bsp_traversals["preorder"], js_r["preorder"])
            self.assertEqual(py_b.steps, js_r["bfsSteps"])
            self.assertEqual(py_b.total_cost, js_r["bfsCost"])
            self.assertEqual(py_dj.steps, js_r["dijSteps"])
            self.assertEqual(py_dj.total_cost, js_r["dijCost"])
            self.assertEqual(py_col.steps, js_r["colSteps"])

    def test_fixed_tick_gameplay_simulation_identical(self) -> None:
        # 构造一段 600 tick 的固定确定性输入序列（移动向第一颗星晶房 + 瞄准射击 + 定期闪避 + 遇强化选 1）
        py_eng = GameEngine(seed=DEFAULT_SEED, difficulty="normal")
        target_x, target_y = py_eng.dungeon.crystal_positions[0]
        # 按路径生成确定性移动向量序列，直接喂给 Python 和 Node 两端
        path_res = bfs_shortest_path(
            py_eng.dungeon.grid, py_eng.dungeon.width, py_eng.dungeon.height, py_eng.dungeon.start_pos, (target_x, target_y)
        )
        # 构造确定性脚本输入：沿着路径逐段推进 + 发射攻击 + 间歇闪避
        script_inputs: list[dict] = []
        path_pts = path_res.path
        seg_idx = 0
        for t in range(600):
            # 动态按当前位置选择方向，先在 Python 记录精确输入，再把同一份输入原样喂给 JS
            if py_eng.status == "upgrade":
                inp_dict = {"moveX": 0.0, "moveY": 0.0, "aimX": 0.0, "aimY": 0.0, "hasAim": False, "attack": False, "dash": False, "chooseUpgrade": 1}
            else:
                while seg_idx + 1 < len(path_pts):
                    wx, wy = path_pts[seg_idx][0] + 0.5, path_pts[seg_idx][1] + 0.5
                    if (wx - py_eng.px) ** 2 + (wy - py_eng.py) ** 2 < 0.30:
                        seg_idx += 1
                    else:
                        break
                gx, gy = path_pts[min(seg_idx, len(path_pts) - 1)]
                dx = gx + 0.5 - py_eng.px
                dy = gy + 0.5 - py_eng.py
                mx = 1.0 if dx > 0.15 else (-1.0 if dx < -0.15 else 0.0)
                my = 1.0 if dy > 0.15 else (-1.0 if dy < -0.15 else 0.0)
                aim_x = py_eng.monsters[0].x if py_eng.monsters else gx + 0.5
                aim_y = py_eng.monsters[0].y if py_eng.monsters else gy + 0.5
                inp_dict = {
                    "moveX": mx,
                    "moveY": my,
                    "aimX": round(aim_x, 4),
                    "aimY": round(aim_y, 4),
                    "hasAim": True,
                    "attack": (t % 3 == 0),
                    "dash": (t % 70 == 25),
                    "chooseUpgrade": 0,
                }
            script_inputs.append(inp_dict)
            py_eng.step(
                InputState(
                    move_x=inp_dict["moveX"],
                    move_y=inp_dict["moveY"],
                    aim_x=inp_dict["aimX"],
                    aim_y=inp_dict["aimY"],
                    has_aim=inp_dict["hasAim"],
                    attack=inp_dict["attack"],
                    dash=inp_dict["dash"],
                    choose_upgrade=inp_dict["chooseUpgrade"],
                )
            )

        py_digest = py_eng.get_state_digest()

        driver = f"""
const Core = require("__CORE_PATH__");
const eng = new Core.GameEngine({DEFAULT_SEED}, "normal");
const inputs = {json.dumps(script_inputs)};
for (const inp of inputs) {{
  eng.step(inp);
}}
console.log(JSON.stringify(eng.getStateDigest()));
"""
        js_digest = _run_node_json(driver)
        self.assertEqual(py_digest["tick"], js_digest["tick"])
        self.assertAlmostEqual(py_digest["px"], js_digest["px"], places=5)
        self.assertAlmostEqual(py_digest["py"], js_digest["py"], places=5)
        self.assertEqual(py_digest["hp"], js_digest["hp"])
        self.assertEqual(py_digest["atk"], js_digest["atk"])
        self.assertEqual(py_digest["crystals"], js_digest["crystals"])
        self.assertEqual(py_digest["kills"], js_digest["kills"])
        self.assertEqual(py_digest["hits_taken"], js_digest["hits_taken"])
        self.assertEqual(py_digest["alive_monsters"], js_digest["alive_monsters"])
        self.assertEqual(py_digest["status"], js_digest["status"])
        self.assertEqual(py_digest["df_recomputes"], js_digest["df_recomputes"])


if __name__ == "__main__":
    unittest.main()
