"""寻路算法与状态图搜索对照单元测试（独立朴素实现与穷举全排列校验）。"""

from __future__ import annotations
import itertools
import unittest
from collections import deque
from src.dungeon import (
    TILE_WALL,
    TILE_COST,
    generate_dungeon,
    bfs_shortest_path,
    dijkstra_shortest_path,
    compute_distance_field,
    solve_crystal_collection_bfs,
)


def _reference_bfs_steps(grid: list[list[int]], start: tuple[int, int], goal: tuple[int, int]) -> int:
    """独立标准库 deque 参考 BFS，用于核对自实现循环队列 BFS 的步数正确性。"""
    h, w = len(grid), len(grid[0])
    dist = {start: 0}
    q = deque([start])
    while q:
        x, y = q.popleft()
        if (x, y) == goal:
            return dist[(x, y)]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and grid[ny][nx] != TILE_WALL and (nx, ny) not in dist:
                dist[(nx, ny)] = dist[(x, y)] + 1
                q.append((nx, ny))
    return -1


def _reference_naive_dijkstra_cost(grid: list[list[int]], start: tuple[int, int], goal: tuple[int, int]) -> int:
    """独立 O(V^2) 朴素数组扫描版 Dijkstra（不使用堆），用于核对自实现最小堆 Dijkstra 的总代价正确性。"""
    h, w = len(grid), len(grid[0])
    inf = 10**9
    dist = [[inf] * w for _ in range(h)]
    used = [[False] * w for _ in range(h)]
    sx, sy = start
    gx, gy = goal
    dist[sy][sx] = 0
    while True:
        best = inf
        bx = by = -1
        for y in range(h):
            for x in range(w):
                if not used[y][x] and dist[y][x] < best:
                    best = dist[y][x]
                    bx, by = x, y
        if bx == -1 or (bx == gx and by == gy):
            break
        used[by][bx] = True
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = bx + dx, by + dy
            if 0 <= nx < w and 0 <= ny < h and not used[ny][nx] and grid[ny][nx] != TILE_WALL:
                nd = best + TILE_COST.get(grid[ny][nx], 1)
                if nd < dist[ny][nx]:
                    dist[ny][nx] = nd
    return dist[gy][gx]


def _reference_bruteforce_collection_steps(
    grid: list[list[int]],
    start: tuple[int, int],
    crystals: list[tuple[int, int]],
    goal: tuple[int, int],
) -> int:
    """独立全排列穷举 3! = 6 种收集顺序 + 两点参考 BFS，核对状态图 (x, y, mask) BFS 最优性。"""
    best = 10**9
    for perm in itertools.permutations(crystals):
        pts = [start, *perm, goal]
        total = 0
        ok = True
        for i in range(len(pts) - 1):
            d = _reference_bfs_steps(grid, pts[i], pts[i + 1])
            if d < 0:
                ok = False
                break
            total += d
        if ok and total < best:
            best = total
    return best


class TestPathfinding(unittest.TestCase):
    def test_bfs_and_dijkstra_match_independent_oracles(self) -> None:
        any_cost_saved = False
        for seed in range(1001, 1016):
            d = generate_dungeon(seed=seed, width=35, height=25, min_room_size=5, loop_ratio=0.25)
            bfs_res = bfs_shortest_path(d.grid, d.width, d.height, d.start_pos, d.exit_pos)
            dij_res = dijkstra_shortest_path(d.grid, d.width, d.height, d.start_pos, d.exit_pos)

            ref_steps = _reference_bfs_steps(d.grid, d.start_pos, d.exit_pos)
            ref_cost = _reference_naive_dijkstra_cost(d.grid, d.start_pos, d.exit_pos)

            self.assertTrue(bfs_res.found)
            self.assertTrue(dij_res.found)
            self.assertEqual(bfs_res.steps, ref_steps)
            self.assertEqual(dij_res.total_cost, ref_cost)
            self.assertLessEqual(bfs_res.steps, dij_res.steps)
            self.assertLessEqual(dij_res.total_cost, bfs_res.total_cost)
            if dij_res.total_cost < bfs_res.total_cost:
                any_cost_saved = True

            # 验证路径每一步合法且相邻
            for path in (bfs_res.path, dij_res.path):
                self.assertEqual(path[0], d.start_pos)
                self.assertEqual(path[-1], d.exit_pos)
                for i in range(len(path) - 1):
                    x1, y1 = path[i]
                    x2, y2 = path[i + 1]
                    self.assertEqual(abs(x1 - x2) + abs(y1 - y2), 1)
                    self.assertNotEqual(d.grid[y2][x2], TILE_WALL)

        self.assertTrue(any_cost_saved, "带权地形下至少应有部分种子由 Dijkstra 节省代价")

    def test_state_graph_collection_bfs_matches_bruteforce_permutations(self) -> None:
        for seed in range(1001, 1016):
            d = generate_dungeon(seed=seed, width=35, height=25, min_room_size=5, loop_ratio=0.20)
            res = solve_crystal_collection_bfs(
                d.grid, d.width, d.height, d.start_pos, d.crystal_positions, d.exit_pos
            )
            oracle_steps = _reference_bruteforce_collection_steps(
                d.grid, d.start_pos, d.crystal_positions, d.exit_pos
            )
            self.assertTrue(res.found)
            self.assertEqual(res.steps, oracle_steps)
            self.assertEqual(len(res.crystal_order), 3)
            self.assertEqual(set(res.crystal_order), {0, 1, 2})
            self.assertIn("不计怪物与战斗", res.note)

    def test_shared_distance_field_matches_individual_bfs(self) -> None:
        d = generate_dungeon(seed=2026201, width=45, height=33)
        df = compute_distance_field(d.grid, d.width, d.height, d.start_pos)
        for room in d.rooms:
            pos = (room.cx, room.cy)
            self.assertEqual(df[pos[1]][pos[0]], _reference_bfs_steps(d.grid, pos, d.start_pos))


if __name__ == "__main__":
    unittest.main()
