"""寻路与图搜索模块：循环队列 BFS、手工最小堆 Dijkstra、共享距离场、状态图 (x, y, mask) BFS。"""

from __future__ import annotations
from dataclasses import dataclass
from ..structures.circular_queue import CircularQueue
from ..structures.min_heap import MinHeap
from ..structures.hash_table import HashTable
from .generator import TILE_WALL, TILE_COST

# 固定四邻域方向顺序（右、下、左、上），Python 与 JS 保持完全一致
DIRS_4: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))
INF_DIST = 10**9


@dataclass
class PathResult:
    """单次寻路结果与量化指标。"""

    found: bool
    path: list[tuple[int, int]]
    visited_order: list[tuple[int, int]]
    explored_count: int
    steps: int
    total_cost: int


@dataclass
class CollectionRouteResult:
    """状态图 BFS 理论最短收集路线结果（明确标注：不计怪物与战斗）。"""

    found: bool
    path: list[tuple[int, int]]
    steps: int
    total_cost: int
    explored_states: int
    crystal_order: list[int]
    note: str = "理论最短收集路线（不计怪物与战斗）"


def _tile_cost(grid: list[list[int]], x: int, y: int) -> int:
    return TILE_COST.get(grid[y][x], 1)


def bfs_shortest_path(
    grid: list[list[int]],
    width: int,
    height: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    blocked_tiles: set[tuple[int, int]] | None = None,
) -> PathResult:
    """循环队列 BFS 无权最短路（对应 CH03 循环队列 + CH07 广度优先周游）。

    时间复杂度 O(V + E) = O(W*H)，空间复杂度 O(W*H)（V 为可行走格数，E <= 4V）。
    """
    sx, sy = start
    gx, gy = goal
    if grid[sy][sx] == TILE_WALL or grid[gy][gx] == TILE_WALL:
        return PathResult(False, [], [], 0, 0, 0)
    if blocked_tiles and ((sx, sy) in blocked_tiles or (gx, gy) in blocked_tiles):
        return PathResult(False, [], [], 0, 0, 0)

    visited = [[False] * width for _ in range(height)]
    parent_x = [[-1] * width for _ in range(height)]
    parent_y = [[-1] * width for _ in range(height)]
    visited_order: list[tuple[int, int]] = []

    q: CircularQueue[tuple[int, int]] = CircularQueue(initial_capacity=64)
    visited[sy][sx] = True
    q.enqueue((sx, sy))

    found = False
    while not q.is_empty():
        cx, cy = q.dequeue()
        visited_order.append((cx, cy))
        if cx == gx and cy == gy:
            found = True
            break
        for dx, dy in DIRS_4:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < width and 0 <= ny < height and not visited[ny][nx] and grid[ny][nx] != TILE_WALL:
                if blocked_tiles and (nx, ny) in blocked_tiles:
                    continue
                visited[ny][nx] = True
                parent_x[ny][nx] = cx
                parent_y[ny][nx] = cy
                q.enqueue((nx, ny))

    if not found:
        return PathResult(False, [], visited_order, len(visited_order), 0, 0)

    path: list[tuple[int, int]] = []
    cx, cy = gx, gy
    while cx != -1 and cy != -1:
        path.append((cx, cy))
        if cx == sx and cy == sy:
            break
        px, py = parent_x[cy][cx], parent_y[cy][cx]
        cx, cy = px, py
    path.reverse()

    # 计算该无权路径在真实带权地形上的总进入代价（不含起点格）
    total_cost = sum(_tile_cost(grid, px, py) for px, py in path[1:])
    return PathResult(
        found=True,
        path=path,
        visited_order=visited_order,
        explored_count=len(visited_order),
        steps=len(path) - 1,
        total_cost=total_cost,
    )


def dijkstra_shortest_path(
    grid: list[list[int]],
    width: int,
    height: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    blocked_tiles: set[tuple[int, int]] | None = None,
) -> PathResult:
    """手工最小堆 Dijkstra 带权最短路（对应 CH01/CH05 最小堆 + CH07 Dijkstra）。

    边权为进入目标格的地形代价（普通石地/走廊=1，泥沼=3，荆棘陷阱=5）。
    时间复杂度 O((V + E) log V)，空间复杂度 O(V)（V 为可行走格数，E <= 4V）。
    """
    sx, sy = start
    gx, gy = goal
    if grid[sy][sx] == TILE_WALL or grid[gy][gx] == TILE_WALL:
        return PathResult(False, [], [], 0, 0, 0)
    if blocked_tiles and ((sx, sy) in blocked_tiles or (gx, gy) in blocked_tiles):
        return PathResult(False, [], [], 0, 0, 0)

    dist = [[INF_DIST] * width for _ in range(height)]
    settled = [[False] * width for _ in range(height)]
    parent_x = [[-1] * width for _ in range(height)]
    parent_y = [[-1] * width for _ in range(height)]
    visited_order: list[tuple[int, int]] = []

    heap: MinHeap[tuple[int, int, int, int]] = MinHeap()
    dist[sy][sx] = 0
    seq = 0
    heap.push((0, seq, sx, sy))
    seq += 1

    found = False
    while not heap.is_empty():
        d, _, cx, cy = heap.pop()
        if settled[cy][cx]:
            continue
        settled[cy][cx] = True
        visited_order.append((cx, cy))
        if cx == gx and cy == gy:
            found = True
            break
        for dx, dy in DIRS_4:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < width and 0 <= ny < height and not settled[ny][nx] and grid[ny][nx] != TILE_WALL:
                if blocked_tiles and (nx, ny) in blocked_tiles:
                    continue
                nd = d + _tile_cost(grid, nx, ny)
                if nd < dist[ny][nx]:
                    dist[ny][nx] = nd
                    parent_x[ny][nx] = cx
                    parent_y[ny][nx] = cy
                    heap.push((nd, seq, nx, ny))
                    seq += 1

    if not found:
        return PathResult(False, [], visited_order, len(visited_order), 0, 0)

    path: list[tuple[int, int]] = []
    cx, cy = gx, gy
    while cx != -1 and cy != -1:
        path.append((cx, cy))
        if cx == sx and cy == sy:
            break
        px, py = parent_x[cy][cx], parent_y[cy][cx]
        cx, cy = px, py
    path.reverse()

    return PathResult(
        found=True,
        path=path,
        visited_order=visited_order,
        explored_count=len(visited_order),
        steps=len(path) - 1,
        total_cost=dist[gy][gx],
    )


def compute_distance_field(
    grid: list[list[int]],
    width: int,
    height: int,
    target: tuple[int, int],
    locked_doors: set[tuple[int, int]] | None = None,
) -> list[list[int]]:
    """循环队列 BFS 全图共享距离场（CH03 循环队列 + CH07 BFS 拓展应用）。

    以玩家所在格 target 为源点执行一次 BFS，得到全图任意可行走格到玩家的最短无权步数；
    所有怪物共享该距离表并沿距离严格递减的邻格追击，无需每只怪每帧单独寻路。
    单次重算时间复杂度 O(V + E) = O(W*H)，单只怪查询方向 O(1)。
    """
    dist = [[-1] * width for _ in range(height)]
    tx, ty = target
    if not (0 <= tx < width and 0 <= ty < height) or grid[ty][tx] == TILE_WALL:
        return dist
    if locked_doors and (tx, ty) in locked_doors:
        return dist

    q: CircularQueue[tuple[int, int]] = CircularQueue(initial_capacity=128)
    dist[ty][tx] = 0
    q.enqueue((tx, ty))
    while not q.is_empty():
        cx, cy = q.dequeue()
        nd = dist[cy][cx] + 1
        for dx, dy in DIRS_4:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < width and 0 <= ny < height and dist[ny][nx] == -1 and grid[ny][nx] != TILE_WALL:
                if locked_doors and (nx, ny) in locked_doors:
                    continue
                dist[ny][nx] = nd
                q.enqueue((nx, ny))
    return dist


def solve_crystal_collection_bfs(
    grid: list[list[int]],
    width: int,
    height: int,
    start: tuple[int, int],
    crystals: list[tuple[int, int]],
    goal: tuple[int, int],
) -> CollectionRouteResult:
    """状态图 BFS 求理论最短收集路线（步数最少，明确标注：不计怪物与战斗）。

    状态定义为 (x, y, mask)，其中 mask 为 K 位收集掩码（K = len(crystals) = 3，共 2^K = 8 态）。
    使用手工循环队列做无权状态图 BFS，使用手工链地址法哈希表进行状态判重与前驱记录。
    时间复杂度 O(2^K * (V + E))，空间复杂度 O(2^K * V)（V 为可行走格数，K = 3）。
    """
    sx, sy = start
    gx, gy = goal
    k = len(crystals)
    full_mask = (1 << k) - 1

    # 将星晶坐标映射到对应位掩码（手工哈希表）
    crystal_bit: HashTable[int, int] = HashTable(initial_capacity=16)
    for idx, (cx, cy) in enumerate(crystals):
        key = cy * width + cx
        old_bit = crystal_bit.get(key, 0) or 0
        crystal_bit.put(key, old_bit | (1 << idx))

    def pack_state(x: int, y: int, mask: int) -> int:
        return ((y * width + x) << k) | mask

    init_mask = crystal_bit.get(sy * width + sx, 0) or 0
    start_state = pack_state(sx, sy, init_mask)

    # 手工哈希表记录已访问状态及其前驱状态（-1 表示起点）
    parent_map: HashTable[int, int] = HashTable(initial_capacity=max(256, width * height))
    parent_map.put(start_state, -1)

    q: CircularQueue[tuple[int, int, int]] = CircularQueue(initial_capacity=256)
    q.enqueue((sx, sy, init_mask))

    explored = 0
    end_state = -1
    while not q.is_empty():
        cx, cy, mask = q.dequeue()
        explored += 1
        if cx == gx and cy == gy and mask == full_mask:
            end_state = pack_state(cx, cy, mask)
            break
        cur_state = pack_state(cx, cy, mask)
        for dx, dy in DIRS_4:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < width and 0 <= ny < height and grid[ny][nx] != TILE_WALL:
                bit = crystal_bit.get(ny * width + nx, 0) or 0
                nmask = mask | bit
                nstate = pack_state(nx, ny, nmask)
                if not parent_map.contains(nstate):
                    parent_map.put(nstate, cur_state)
                    q.enqueue((nx, ny, nmask))

    if end_state == -1:
        return CollectionRouteResult(
            found=False,
            path=[],
            steps=0,
            total_cost=0,
            explored_states=explored,
            crystal_order=[],
        )

    # 回溯路径并记录星晶收集先后顺序
    rev_states: list[tuple[int, int, int]] = []
    cur = end_state
    mask_bits = (1 << k) - 1
    while cur != -1:
        m = cur & mask_bits
        pos_idx = cur >> k
        py, px = divmod(pos_idx, width)
        rev_states.append((px, py, m))
        nxt = parent_map.get(cur, -1)
        cur = -1 if nxt is None else nxt
    rev_states.reverse()

    path = [(px, py) for px, py, _ in rev_states]
    crystal_order: list[int] = []
    prev_m = 0
    for _, _, m in rev_states:
        diff = m & (~prev_m)
        if diff:
            for bit_idx in range(k):
                if diff & (1 << bit_idx):
                    crystal_order.append(bit_idx)
        prev_m = m

    total_cost = sum(_tile_cost(grid, px, py) for px, py in path[1:])
    return CollectionRouteResult(
        found=True,
        path=path,
        steps=len(path) - 1,
        total_cost=total_cost,
        explored_states=explored,
        crystal_order=crystal_order,
    )
