"""《星晶地窟（PrismCrypt）》批量实验与性能对比基准模块。

所有耗时指标均使用 time.perf_counter() 多次重复测量后，通过手工快速排序取中位数（毫秒），
并记录测试环境信息，导出 CSV 与文档表格严格同源。
"""

from __future__ import annotations
import csv
import os
import platform
import time
from pathlib import Path
from typing import Any

from ..structures.prng import Mulberry32
from ..structures.quicksort import quicksort
from ..structures.spatial_hash import SpatialHashGrid, naive_find_colliding_pairs
from ..dungeon.generator import TILE_WALL, generate_dungeon
from ..dungeon.pathfinding import (
    DIRS_4,
    bfs_shortest_path,
    dijkstra_shortest_path,
    compute_distance_field,
    solve_crystal_collection_bfs,
)
from ..game.config import DEFAULT_SEED
from ..game.bot import run_autoplay


def _median_ms(samples_ms: list[float]) -> float:
    """使用手工快速排序求中位数（毫秒）。"""
    arr = list(samples_ms)
    quicksort(arr)
    n = len(arr)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return arr[n // 2]
    return (arr[n // 2 - 1] + arr[n // 2]) * 0.5


def get_machine_info() -> dict[str, str]:
    """收集当前实测机器与 Python 运行环境摘要。"""
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "processor": platform.processor() or "Unknown CPU",
        "python": platform.python_version(),
        "cpu_count": str(os.cpu_count() or 1),
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_pathfinding_benchmark(
    output_csv: Path,
    seeds: list[int] | None = None,
    repeats: int = 5,
) -> list[dict[str, Any]]:
    """实验 1：3 种地图尺寸 × 20 条种子，BFS vs Dijkstra 批量寻路对比。"""
    if seeds is None:
        seeds = list(range(1001, 1021))
    sizes = [
        ("small", 31, 23),
        ("medium", 45, 33),
        ("large", 61, 45),
    ]
    rows: list[dict[str, Any]] = []
    for label, w, h in sizes:
        for seed in seeds:
            t_gen0 = time.perf_counter()
            d = generate_dungeon(seed=seed, width=w, height=h, min_room_size=5, loop_ratio=0.20)
            gen_ms = (time.perf_counter() - t_gen0) * 1000.0

            bfs_times: list[float] = []
            bfs_res = None
            for _ in range(repeats):
                t0 = time.perf_counter()
                bfs_res = bfs_shortest_path(d.grid, d.width, d.height, d.start_pos, d.exit_pos)
                bfs_times.append((time.perf_counter() - t0) * 1000.0)

            dij_times: list[float] = []
            dij_res = None
            for _ in range(repeats):
                t0 = time.perf_counter()
                dij_res = dijkstra_shortest_path(d.grid, d.width, d.height, d.start_pos, d.exit_pos)
                dij_times.append((time.perf_counter() - t0) * 1000.0)

            col_res = solve_crystal_collection_bfs(
                d.grid, d.width, d.height, d.start_pos, d.crystal_positions, d.exit_pos
            )

            assert bfs_res is not None and dij_res is not None
            rows.append(
                {
                    "size_label": label,
                    "width": w,
                    "height": h,
                    "seed": seed,
                    "rooms": len(d.rooms),
                    "corridor_tiles": d.corridor_tile_count,
                    "mud_tiles": d.mud_tile_count,
                    "trap_tiles": d.trap_tile_count,
                    "gen_ms": round(gen_ms, 3),
                    "bfs_explored": bfs_res.explored_count,
                    "bfs_steps": bfs_res.steps,
                    "bfs_cost": bfs_res.total_cost,
                    "bfs_ms": round(_median_ms(bfs_times), 4),
                    "dijkstra_explored": dij_res.explored_count,
                    "dijkstra_steps": dij_res.steps,
                    "dijkstra_cost": dij_res.total_cost,
                    "dijkstra_ms": round(_median_ms(dij_times), 4),
                    "cost_saved": bfs_res.total_cost - dij_res.total_cost,
                    "step_diff": dij_res.steps - bfs_res.steps,
                    "collection_steps": col_res.steps,
                    "collection_states": col_res.explored_states,
                }
            )

    fieldnames = list(rows[0].keys()) if rows else []
    _write_csv(output_csv, fieldnames, rows)
    return rows


def run_flowfield_benchmark(
    output_csv: Path,
    seed: int = DEFAULT_SEED,
    monster_counts: list[int] | None = None,
    repeats: int = 15,
) -> list[dict[str, Any]]:
    """实验 2：逐怪独立 BFS vs 全图共享 BFS 距离场 性能对比。"""
    if monster_counts is None:
        monster_counts = [10, 25, 50, 100]
    d = generate_dungeon(seed=seed, width=45, height=33, min_room_size=5, loop_ratio=0.20)
    walkable: list[tuple[int, int]] = [
        (x, y)
        for y in range(d.height)
        for x in range(d.width)
        if d.grid[y][x] != TILE_WALL and (x, y) != d.start_pos
    ]
    rng = Mulberry32(seed + 777)
    rows: list[dict[str, Any]] = []

    for m_cnt in monster_counts:
        positions = [walkable[rng.randint(0, len(walkable) - 1)] for _ in range(m_cnt)]

        per_monster_times: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for mp in positions:
                bfs_shortest_path(d.grid, d.width, d.height, mp, d.start_pos)
            per_monster_times.append((time.perf_counter() - t0) * 1000.0)

        shared_times: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            df = compute_distance_field(d.grid, d.width, d.height, d.start_pos)
            # 模拟每只怪物 O(1) 查表选四邻域最小距离方向
            for mx, my in positions:
                best_d = df[my][mx]
                for dx, dy in DIRS_4:
                    nx, ny = mx + dx, my + dy
                    if 0 <= nx < d.width and 0 <= ny < d.height:
                        nd = df[ny][nx]
                        if 0 <= nd < best_d:
                            best_d = nd
            shared_times.append((time.perf_counter() - t0) * 1000.0)

        med_per = _median_ms(per_monster_times)
        med_shared = _median_ms(shared_times)
        speedup = med_per / med_shared if med_shared > 1e-9 else 0.0
        rows.append(
            {
                "seed": seed,
                "map_size": f"{d.width}x{d.height}",
                "monster_count": m_cnt,
                "repeats": repeats,
                "per_monster_bfs_ms": round(med_per, 4),
                "shared_field_ms": round(med_shared, 4),
                "speedup": round(speedup, 2),
            }
        )

    _write_csv(output_csv, list(rows[0].keys()), rows)
    return rows


def run_spatial_hash_benchmark(
    output_csv: Path,
    entity_counts: list[int] | None = None,
    repeats: int = 30,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """实验 3：朴素两两碰撞检测 O(N^2) vs 手工哈希表空间哈希网格 性能与正确性对比。"""
    if entity_counts is None:
        entity_counts = [50, 100, 200]
    rng = Mulberry32(seed + 999)
    grid = SpatialHashGrid(cell_size=2.0, initial_capacity=256)
    rows: list[dict[str, Any]] = []

    for n in entity_counts:
        circles: list[tuple[float, float, float]] = [
            (1.0 + rng.next_float() * 43.0, 1.0 + rng.next_float() * 31.0, 0.35)
            for _ in range(n)
        ]

        naive_pairs = naive_find_colliding_pairs(circles)
        hash_pairs = grid.find_colliding_pairs(circles)
        exact_match = sorted(naive_pairs) == sorted(hash_pairs)
        if not exact_match:
            raise AssertionError(f"空间哈希与朴素两两检测结果不一致（N={n}）")

        naive_times: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            naive_find_colliding_pairs(circles)
            naive_times.append((time.perf_counter() - t0) * 1000.0)

        hash_times: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            grid.find_colliding_pairs(circles)
            hash_times.append((time.perf_counter() - t0) * 1000.0)

        med_naive = _median_ms(naive_times)
        med_hash = _median_ms(hash_times)
        speedup = med_naive / med_hash if med_hash > 1e-9 else 0.0
        rows.append(
            {
                "entity_count": n,
                "cell_size": 2.0,
                "repeats": repeats,
                "colliding_pairs": len(naive_pairs),
                "results_identical": exact_match,
                "naive_ms": round(med_naive, 4),
                "spatial_hash_ms": round(med_hash, 4),
                "speedup": round(speedup, 2),
            }
        )

    _write_csv(output_csv, list(rows[0].keys()), rows)
    return rows


def run_playability_benchmark(output_csv: Path) -> list[dict[str, Any]]:
    """实验 4：默认种子与简单/普通各 20 条、困难 10 条种子的确定性自动策略可通关性与星级实测。"""
    tasks: list[tuple[str, int, str]] = [
        ("normal", DEFAULT_SEED, "balanced"),
        ("normal", DEFAULT_SEED, "aggressive"),
    ]
    for s in range(2001, 2021):
        tasks.append(("easy", s, "balanced"))
    for s in range(1001, 1021):
        tasks.append(("normal", s, "balanced"))
    for s in range(1001, 1021):
        tasks.append(("normal", s, "aggressive"))
    for s in range(3001, 3011):
        tasks.append(("hard", s, "balanced"))

    rows: list[dict[str, Any]] = []
    for diff, seed, style in tasks:
        res = run_autoplay(seed=seed, difficulty=diff, max_seconds=180.0, playstyle=style)
        rows.append(res)

    _write_csv(output_csv, list(rows[0].keys()), rows)
    return rows


def run_all_benchmarks(docs_dir: Path) -> dict[str, Any]:
    """运行全部 4 组实验并导出 CSV 至 docs_dir。"""
    info = get_machine_info()
    pf = run_pathfinding_benchmark(docs_dir / "exp_pathfinding.csv")
    ff = run_flowfield_benchmark(docs_dir / "exp_flowfield.csv")
    sh = run_spatial_hash_benchmark(docs_dir / "exp_spatial_hash.csv")
    pl = run_playability_benchmark(docs_dir / "exp_playability.csv")
    return {
        "machine": info,
        "pathfinding_rows": len(pf),
        "flowfield_rows": len(ff),
        "spatial_hash_rows": len(sh),
        "playability_rows": len(pl),
    }
