"""地牢程序化生成器：BSP 房间 + 手工快排 + 并查集 Kruskal MST + 按比例加环 + 地形与角色分配。"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from ..structures.prng import Mulberry32
from ..structures.quicksort import quicksort
from ..structures.union_find import UnionFind
from ..structures.circular_queue import CircularQueue
from .bsp import BSPNode, Room, build_bsp_tree, traverse_bsp

# 地图格类型编码（Python 与 JS 完全一致）
TILE_WALL = 0
TILE_FLOOR = 1
TILE_CORRIDOR = 2
TILE_MUD = 3
TILE_TRAP = 4

# 带权寻路进入代价表（仅对可行走地形生效）
TILE_COST: dict[int, int] = {
    TILE_FLOOR: 1,
    TILE_CORRIDOR: 1,
    TILE_MUD: 3,
    TILE_TRAP: 5,
}


@dataclass(frozen=True)
class CorridorEdge:
    """房间图走廊连接边。"""

    u: int
    v: int
    weight: int
    is_mst: bool


@dataclass
class DungeonData:
    """一次确定性生成的完整地牢数据结构。"""

    seed: int
    width: int
    height: int
    min_room_size: int
    loop_ratio: float
    grid: list[list[int]]
    bsp_root: BSPNode
    bsp_traversals: dict[str, list[str]]
    rooms: list[Room]
    mst_edges: list[CorridorEdge]
    loop_edges: list[CorridorEdge]
    start_room_id: int
    boss_room_id: int
    crystal_room_ids: list[int]
    combat_room_ids: list[int]
    start_pos: tuple[int, int]
    exit_pos: tuple[int, int]
    crystal_positions: list[tuple[int, int]]
    corridor_tile_count: int
    mud_tile_count: int
    trap_tile_count: int
    build_steps: list[dict[str, Any]] = field(default_factory=list)


def validate_generation_params(
    seed: Any,
    width: Any,
    height: Any,
    min_room_size: Any = 5,
    loop_ratio: Any = 0.20,
) -> tuple[int, int, int, int, float]:
    """严格校验地牢生成参数，非法输入抛出带清晰中文说明的 ValueError（绝不静默崩溃）。"""
    # 校验 seed
    if isinstance(seed, bool):
        raise ValueError("种子参数非法：不能为布尔值，请输入整数（例如 2026201）。")
    try:
        if isinstance(seed, float) and not seed.is_integer():
            raise ValueError("种子参数非法：请输入整数而非小数。")
        seed_int = int(str(seed).strip())
    except ValueError as exc:
        if "小数" in str(exc):
            raise
        raise ValueError(f"种子参数非法：'{seed}' 不是有效整数，请输入如 2026201 的整数。") from exc

    # 校验 width / height
    def parse_int_param(val: Any, name: str, lo: int, hi: int) -> int:
        if isinstance(val, bool):
            raise ValueError(f"{name}参数非法：不能为布尔值。")
        try:
            if isinstance(val, float) and not val.is_integer():
                raise ValueError(f"{name}参数非法：必须为整数。")
            iv = int(str(val).strip())
        except ValueError as exc:
            if "必须为整数" in str(exc):
                raise
            raise ValueError(f"{name}参数非法：'{val}' 不是有效整数。") from exc
        if iv < lo or iv > hi:
            raise ValueError(f"{name}越界：{iv}，合法范围为 [{lo}, {hi}]。")
        return iv

    w = parse_int_param(width, "地图宽度", 25, 81)
    h = parse_int_param(height, "地图高度", 19, 61)
    mr = parse_int_param(min_room_size, "最小房间尺寸", 4, 8)

    # 校验最小房间尺寸与地图尺寸的匹配关系（确保至少能切出 5 个房间）
    if (w - 2) < (mr + 2) * 2 or (h - 2) < (mr + 2) * 2:
        raise ValueError(
            f"最小房间尺寸({mr})相对地图尺寸({w}x{h})过大，无法切分出足够房间；"
            f"请增大地图尺寸或减小最小房间尺寸。"
        )

    # 校验加环比例
    if isinstance(loop_ratio, bool):
        raise ValueError("加环比例参数非法：不能为布尔值。")
    try:
        lr = float(str(loop_ratio).strip())
    except ValueError as exc:
        raise ValueError(f"加环比例参数非法：'{loop_ratio}' 不是有效数值。") from exc
    if lr != lr or lr < 0.0 or lr > 0.60:
        raise ValueError(f"加环比例越界：{lr}，合法范围为 [0.0, 0.6]。")

    return seed_int, w, h, mr, lr


def _carve_corridor_tile(grid: list[list[int]], x: int, y: int, width: int, height: int) -> None:
    if 1 <= x < width - 1 and 1 <= y < height - 1:
        if grid[y][x] == TILE_WALL:
            grid[y][x] = TILE_CORRIDOR


def _carve_l_corridor(
    grid: list[list[int]],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    horizontal_first: bool,
    width: int,
    height: int,
) -> list[tuple[int, int]]:
    """雕刻 2 格宽 L 型走廊（确保实时动作走位流畅不卡角），返回走廊中心线坐标供动画回放。"""
    path_cells: list[tuple[int, int]] = []

    def carve_brush(cx: int, cy: int) -> None:
        _carve_corridor_tile(grid, cx, cy, width, height)
        # 统一向右下扩 1 格形成 2 格宽通道（受地图安全边界约束）
        if cx + 1 < width - 1:
            _carve_corridor_tile(grid, cx + 1, cy, width, height)
        if cy + 1 < height - 1:
            _carve_corridor_tile(grid, cx, cy + 1, width, height)
        path_cells.append((cx, cy))

    if horizontal_first:
        step_x = 1 if x2 >= x1 else -1
        for x in range(x1, x2 + step_x, step_x):
            carve_brush(x, y1)
        step_y = 1 if y2 >= y1 else -1
        for y in range(y1, y2 + step_y, step_y):
            carve_brush(x2, y)
    else:
        step_y = 1 if y2 >= y1 else -1
        for y in range(y1, y2 + step_y, step_y):
            carve_brush(x1, y)
        step_x = 1 if x2 >= x1 else -1
        for x in range(x1, x2 + step_x, step_x):
            carve_brush(x, y2)

    return path_cells


def _room_graph_bfs_distances(num_rooms: int, adj: list[list[int]], src: int) -> list[int]:
    """在房间拓扑图上用循环队列 BFS 求从 src 到各房间的跳数距离。"""
    dist = [-1] * num_rooms
    dist[src] = 0
    q: CircularQueue[int] = CircularQueue(initial_capacity=max(8, num_rooms))
    q.enqueue(src)
    while not q.is_empty():
        u = q.dequeue()
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.enqueue(v)
    return dist


def generate_dungeon(
    seed: int = 2026201,
    width: int = 45,
    height: int = 33,
    min_room_size: int = 5,
    loop_ratio: float = 0.20,
) -> DungeonData:
    """确定性生成完整地牢（与离线 HTML JavaScript 实现逐格一致）。"""
    seed_int, w, h, mr, lr = validate_generation_params(seed, width, height, min_room_size, loop_ratio)
    # 独立地图生成随机流（与游戏运行时随机流严格隔离）
    gen_rng = Mulberry32(seed_int)

    # 1. BSP 二叉树切分与房间生成
    bsp_root, rooms, build_steps = build_bsp_tree(w, h, mr, gen_rng, max_depth=5)
    traversals = traverse_bsp(bsp_root)

    grid: list[list[int]] = [[TILE_WALL for _ in range(w)] for _ in range(h)]
    for room in rooms:
        for ry in range(room.y, room.y + room.h):
            for rx in range(room.x, room.x + room.w):
                grid[ry][rx] = TILE_FLOOR

    # 2. 构造房间完全图候选边，用手工快速排序按 (曼哈顿距离, u, v) 确定性升序排序
    n_rooms = len(rooms)
    all_edges: list[tuple[int, int, int]] = []
    for i in range(n_rooms):
        for j in range(i + 1, n_rooms):
            dist = abs(rooms[i].cx - rooms[j].cx) + abs(rooms[i].cy - rooms[j].cy)
            all_edges.append((dist, i, j))
    quicksort(all_edges)

    # 3. 并查集 Kruskal 最小生成树，保证所有房间 100% 连通
    uf = UnionFind(n_rooms)
    mst_edges: list[CorridorEdge] = []
    extra_candidates: list[tuple[int, int, int]] = []
    for dist, u, v in all_edges:
        if uf.union(u, v):
            mst_edges.append(CorridorEdge(u=u, v=v, weight=dist, is_mst=True))
        else:
            extra_candidates.append((dist, u, v))

    # 4. 按 loop_ratio 从较短的非树边中加环，提供绕行空间
    target_loops = int(len(mst_edges) * lr + 0.5)
    loop_edges: list[CorridorEdge] = []
    if target_loops > 0 and extra_candidates:
        pool_limit = min(len(extra_candidates), max(target_loops * 2, 4))
        pool = list(extra_candidates[:pool_limit])
        gen_rng.shuffle_in_place(pool)
        chosen = pool[: min(target_loops, len(pool))]
        # 确定性按 (u, v) 排序后再雕刻走廊，确保跨端一致
        quicksort(chosen)
        for dist, u, v in chosen:
            loop_edges.append(CorridorEdge(u=u, v=v, weight=dist, is_mst=False))

    # 5. 雕刻所有 MST 走廊与环路走廊，并构建房间邻接表
    adj: list[list[int]] = [[] for _ in range(n_rooms)]
    for edge in mst_edges + loop_edges:
        r1 = rooms[edge.u]
        r2 = rooms[edge.v]
        horiz_first = gen_rng.next_float() < 0.5
        cells = _carve_l_corridor(grid, r1.cx, r1.cy, r2.cx, r2.cy, horiz_first, w, h)
        adj[edge.u].append(edge.v)
        adj[edge.v].append(edge.u)
        build_steps.append(
            {
                "type": "corridor",
                "u": edge.u,
                "v": edge.v,
                "is_mst": edge.is_mst,
                "cells": cells,
            }
        )

    # 6. 计算每个房间的门道格（房间外接 1 格边界上的可行走格）
    for room in rooms:
        doors: list[tuple[int, int]] = []
        # 上下边
        for dx in range(room.x, room.x + room.w):
            if room.y - 1 >= 1 and grid[room.y - 1][dx] != TILE_WALL:
                doors.append((dx, room.y - 1))
            if room.y + room.h < h - 1 and grid[room.y + room.h][dx] != TILE_WALL:
                doors.append((dx, room.y + room.h))
        # 左右边
        for dy in range(room.y, room.y + room.h):
            if room.x - 1 >= 1 and grid[dy][room.x - 1] != TILE_WALL:
                doors.append((room.x - 1, dy))
            if room.x + room.w < w - 1 and grid[dy][room.x + room.w] != TILE_WALL:
                doors.append((room.x + room.w, dy))
        room.doorways = doors

    # 7. 房间角色分配：通过双次 BFS 求房间图直径两端作为起点房与 Boss/出口房
    d0 = _room_graph_bfs_distances(n_rooms, adj, 0)
    start_room_id = 0
    for i in range(n_rooms):
        if d0[i] > d0[start_room_id]:
            start_room_id = i
    d_from_start = _room_graph_bfs_distances(n_rooms, adj, start_room_id)
    boss_room_id = start_room_id
    best_boss_score = -1
    for i in range(n_rooms):
        if i == start_room_id:
            continue
        # 优先房间图跳数最远，跳数相同时按中心曼哈顿距离更远
        md = abs(rooms[i].cx - rooms[start_room_id].cx) + abs(rooms[i].cy - rooms[start_room_id].cy)
        score = d_from_start[i] * 10000 + md
        if score > best_boss_score:
            best_boss_score = score
            boss_room_id = i

    rooms[start_room_id].role = "start"
    rooms[boss_room_id].role = "boss"

    # 挑选 3 个星晶房（贪心最大最小间距，分散布局）
    crystal_room_ids: list[int] = []
    chosen_special = {start_room_id, boss_room_id}
    for _ in range(3):
        best_rid = -1
        best_min_dist = -1
        for rid in range(n_rooms):
            if rid in chosen_special:
                continue
            min_d = 10**9
            for sid in chosen_special:
                md = abs(rooms[rid].cx - rooms[sid].cx) + abs(rooms[rid].cy - rooms[sid].cy)
                if md < min_d:
                    min_d = md
            if min_d > best_min_dist:
                best_min_dist = min_d
                best_rid = rid
        if best_rid != -1:
            rooms[best_rid].role = "crystal"
            crystal_room_ids.append(best_rid)
            chosen_special.add(best_rid)

    # 其余房间中分配战斗房（保证每张地图有适量战斗房且节奏不过于冗长）
    combat_room_ids: list[int] = []
    for rid in range(n_rooms):
        if rooms[rid].role == "normal":
            if len(combat_room_ids) < 4:
                rooms[rid].role = "combat"
                combat_room_ids.append(rid)

    # 8. 布置特殊地形（泥沼 TILE_MUD 代价 3，荆棘陷阱 TILE_TRAP 代价 5）
    # 保护关键点（起点、星晶、出口、所有门道格及其相邻格）避免出生即踩陷阱
    protected: set[tuple[int, int]] = set()
    start_pos = (rooms[start_room_id].cx, rooms[start_room_id].cy)
    exit_pos = (rooms[boss_room_id].cx, rooms[boss_room_id].cy)
    crystal_positions = [(rooms[rid].cx, rooms[rid].cy) for rid in crystal_room_ids]
    for px, py in [start_pos, exit_pos] + crystal_positions:
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                protected.add((px + ox, py + oy))
    for room in rooms:
        for dx, dy in room.doorways:
            protected.add((dx, dy))

    corridor_tile_count = 0
    mud_tile_count = 0
    trap_tile_count = 0
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            t = grid[y][x]
            if t == TILE_CORRIDOR:
                corridor_tile_count += 1
            if t in (TILE_FLOOR, TILE_CORRIDOR) and (x, y) not in protected:
                # 起点房内不放陷阱，只允许少量装饰性石地
                if rooms[start_room_id].contains_tile(x, y):
                    continue
                r = gen_rng.next_float()
                if t == TILE_CORRIDOR:
                    if r < 0.14:
                        grid[y][x] = TILE_MUD
                        mud_tile_count += 1
                    elif r < 0.21:
                        grid[y][x] = TILE_TRAP
                        trap_tile_count += 1
                else:
                    if r < 0.08:
                        grid[y][x] = TILE_MUD
                        mud_tile_count += 1
                    elif r < 0.12:
                        grid[y][x] = TILE_TRAP
                        trap_tile_count += 1

    build_steps.append(
        {
            "type": "decorate",
            "start_room": start_room_id,
            "boss_room": boss_room_id,
            "crystal_rooms": list(crystal_room_ids),
            "mud_count": mud_tile_count,
            "trap_count": trap_tile_count,
        }
    )

    return DungeonData(
        seed=seed_int,
        width=w,
        height=h,
        min_room_size=mr,
        loop_ratio=lr,
        grid=grid,
        bsp_root=bsp_root,
        bsp_traversals=traversals,
        rooms=rooms,
        mst_edges=mst_edges,
        loop_edges=loop_edges,
        start_room_id=start_room_id,
        boss_room_id=boss_room_id,
        crystal_room_ids=crystal_room_ids,
        combat_room_ids=combat_room_ids,
        start_pos=start_pos,
        exit_pos=exit_pos,
        crystal_positions=crystal_positions,
        corridor_tile_count=corridor_tile_count,
        mud_tile_count=mud_tile_count,
        trap_tile_count=trap_tile_count,
        build_steps=build_steps,
    )
