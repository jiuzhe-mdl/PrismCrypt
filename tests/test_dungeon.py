"""地牢生成、全图连通性、星晶/出口可达性、边界尺寸与非法参数单元测试。"""

from __future__ import annotations
import subprocess
import sys
import unittest
from src.dungeon import (
    TILE_WALL,
    generate_dungeon,
    validate_generation_params,
    compute_distance_field,
)


class TestDungeonGeneration(unittest.TestCase):
    def test_multi_seed_full_connectivity_and_reachability(self) -> None:
        for seed in range(1001, 1021):
            d = generate_dungeon(seed=seed, width=45, height=33, min_room_size=5, loop_ratio=0.20)
            self.assertGreaterEqual(len(d.rooms), 5)
            self.assertEqual(len(d.crystal_positions), 3)
            self.assertEqual(len(d.mst_edges), len(d.rooms) - 1)

            # 全图所有可行走格必须 100% 从起点连通
            df = compute_distance_field(d.grid, d.width, d.height, d.start_pos)
            for y in range(d.height):
                for x in range(d.width):
                    if d.grid[y][x] != TILE_WALL:
                        self.assertGreaterEqual(df[y][x], 0, f"种子 {seed} 存在孤立可行走格 ({x},{y})")

            # 星晶与出口必可达
            for cx, cy in d.crystal_positions:
                self.assertGreater(df[cy][cx], 0)
            ex, ey = d.exit_pos
            self.assertGreater(df[ey][ex], 0)

            # 封锁首领房门道时，3 颗星晶仍全部从起点可达
            boss_doors = set(d.rooms[d.boss_room_id].doorways)
            df_sealed = compute_distance_field(d.grid, d.width, d.height, d.start_pos, locked_doors=boss_doors)
            for cx, cy in d.crystal_positions:
                self.assertGreater(df_sealed[cy][cx], 0, f"种子 {seed} 封锁首领房后星晶不可达")

    def test_seed_determinism_and_uniqueness(self) -> None:
        d1 = generate_dungeon(seed=2026201, width=45, height=33, min_room_size=5, loop_ratio=0.20)
        d2 = generate_dungeon(seed=2026201, width=45, height=33, min_room_size=5, loop_ratio=0.20)
        d3 = generate_dungeon(seed=2026202, width=45, height=33, min_room_size=5, loop_ratio=0.20)
        self.assertEqual(d1.grid, d2.grid)
        self.assertEqual(d1.crystal_positions, d2.crystal_positions)
        self.assertEqual(d1.exit_pos, d2.exit_pos)
        self.assertEqual(d1.bsp_traversals, d2.bsp_traversals)
        self.assertNotEqual(d1.grid, d3.grid)

    def test_bsp_traversals_consistent_node_count(self) -> None:
        d = generate_dungeon(seed=2026201, width=45, height=33)
        expected_nodes = 2 * len(d.rooms) - 1
        tr = d.bsp_traversals
        for key in ("preorder", "inorder", "postorder", "levelorder"):
            self.assertEqual(len(tr[key]), expected_nodes)
        self.assertEqual(set(tr["preorder"]), set(tr["inorder"]))
        self.assertEqual(set(tr["preorder"]), set(tr["postorder"]))
        self.assertEqual(set(tr["preorder"]), set(tr["levelorder"]))

    def test_boundary_dimensions_and_pure_mst(self) -> None:
        d_min = generate_dungeon(seed=7, width=25, height=19, min_room_size=4, loop_ratio=0.0)
        self.assertEqual(len(d_min.loop_edges), 0)
        self.assertGreaterEqual(len(d_min.rooms), 5)

        d_max = generate_dungeon(seed=9, width=81, height=61, min_room_size=6, loop_ratio=0.6)
        self.assertGreater(len(d_max.loop_edges), 0)
        df = compute_distance_field(d_max.grid, d_max.width, d_max.height, d_max.start_pos)
        self.assertGreater(df[d_max.exit_pos[1]][d_max.exit_pos[0]], 0)

    def test_invalid_parameters_raise_chinese_errors(self) -> None:
        bad_cases = [
            ("abc", 45, 33, 5, 0.2),
            (2026201, 0, 33, 5, 0.2),
            (2026201, -10, 33, 5, 0.2),
            (2026201, 45, 100, 5, 0.2),
            (2026201, 25, 19, 8, 0.2),
            (2026201, 45, 33, 5, -0.1),
            (2026201, 45, 33, 5, 0.9),
            (2026201, 45, 33, 5, "not_num"),
            (True, 45, 33, 5, 0.2),
        ]
        for args in bad_cases:
            with self.assertRaises(ValueError) as ctx:
                validate_generation_params(*args)
            msg = str(ctx.exception)
            self.assertTrue(any("\u4e00" <= ch <= "\u9fff" for ch in msg), f"报错缺少中文：{msg}")

    def test_cli_invalid_params_no_traceback(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "src.cli", "generate", "--seed", "abc", "--width", "-5"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertIn("参数错误", proc.stderr)


if __name__ == "__main__":
    unittest.main()
