"""基于手工哈希表的二维空间哈希网格（CH10 散列表的拓展应用）。"""

from __future__ import annotations
import math
from .hash_table import HashTable


class SpatialHashGrid:
    """二维均匀网格空间哈希，用于实时动作引擎的碰撞查询。

    将连续坐标 (x, y) 按固定单元边长 cell_size 映射到网格桶 (cx, cy)，
    查询半径 r 内的潜在碰撞实体时仅需检查相交的少数网格桶，避免 O(N^2) 全量两两检测。

    复杂度（设实体数为 N，每个实体跨越常数个网格桶，单桶平均实体数为 k）：
    - 重建/全量插入：O(N)
    - 单次局部范围查询：O(k)
    - 全量碰撞对查询：期望 O(N * k)（稀疏均匀分布下近似 O(N)），最坏 O(N^2)（全部聚于同一格）。
    """

    def __init__(self, cell_size: float = 2.0, initial_capacity: int = 128) -> None:
        if cell_size <= 0:
            raise ValueError("空间哈希单元边长必须大于 0")
        self.cell_size: float = float(cell_size)
        self._inv_cell: float = 1.0 / self.cell_size
        self._table: HashTable[int, list[int]] = HashTable(initial_capacity=initial_capacity)
        self._used_keys: list[int] = []

    @staticmethod
    def _pack_cell(cx: int, cy: int) -> int:
        return ((cx + 32768) << 16) | ((cy + 32768) & 0xFFFF)

    def clear(self) -> None:
        """清空本帧网格索引，时间复杂度 O(B_used)。"""
        for key in self._used_keys:
            bucket = self._table.get(key)
            if bucket is not None:
                bucket.clear()
        self._used_keys.clear()

    def insert(self, entity_idx: int, x: float, y: float, radius: float) -> None:
        """将实体按其外接包围盒插入对应网格桶。"""
        min_cx = math.floor((x - radius) * self._inv_cell)
        max_cx = math.floor((x + radius) * self._inv_cell)
        min_cy = math.floor((y - radius) * self._inv_cell)
        max_cy = math.floor((y + radius) * self._inv_cell)
        for cy in range(min_cy, max_cy + 1):
            for cx in range(min_cx, max_cx + 1):
                key = self._pack_cell(cx, cy)
                bucket = self._table.get(key)
                if bucket is None:
                    bucket = [entity_idx]
                    self._table.put(key, bucket)
                    self._used_keys.append(key)
                else:
                    if not bucket:
                        self._used_keys.append(key)
                    bucket.append(entity_idx)

    def query(self, x: float, y: float, radius: float) -> list[int]:
        """查询可能与圆 (x, y, radius) 相交的候选实体下标列表（去重）。"""
        min_cx = math.floor((x - radius) * self._inv_cell)
        max_cx = math.floor((x + radius) * self._inv_cell)
        min_cy = math.floor((y - radius) * self._inv_cell)
        max_cy = math.floor((y + radius) * self._inv_cell)
        result: list[int] = []
        seen: HashTable[int, bool] = HashTable(initial_capacity=16)
        for cy in range(min_cy, max_cy + 1):
            for cx in range(min_cx, max_cx + 1):
                bucket = self._table.get(self._pack_cell(cx, cy))
                if not bucket:
                    continue
                for idx in bucket:
                    if not seen.contains(idx):
                        seen.put(idx, True)
                        result.append(idx)
        return result

    def find_colliding_pairs(self, circles: list[tuple[float, float, float]]) -> list[tuple[int, int]]:
        """批量检测一组圆形实体 (x, y, r) 中的所有相交实体对 (i, j) (i < j)。

        用于实时碰撞检测与实验基准对比（对照朴素两两检测）。
        """
        self.clear()
        for i, (x, y, r) in enumerate(circles):
            self.insert(i, x, y, r)

        pairs: list[tuple[int, int]] = []
        checked: HashTable[int, bool] = HashTable(initial_capacity=max(32, len(circles) * 2))
        n = len(circles)
        for key in self._used_keys:
            bucket = self._table.get(key)
            if not bucket or len(bucket) < 2:
                continue
            m = len(bucket)
            for a in range(m):
                i = bucket[a]
                xi, yi, ri = circles[i]
                for b in range(a + 1, m):
                    j = bucket[b]
                    lo, hi = (i, j) if i < j else (j, i)
                    pair_key = lo * n + hi
                    if checked.contains(pair_key):
                        continue
                    checked.put(pair_key, True)
                    xj, yj, rj = circles[j]
                    dx = xi - xj
                    dy = yi - yj
                    rr = ri + rj
                    if dx * dx + dy * dy <= rr * rr:
                        pairs.append((lo, hi))
        return pairs


def naive_find_colliding_pairs(circles: list[tuple[float, float, float]]) -> list[tuple[int, int]]:
    """独立朴素两两碰撞检测（O(N^2)），用于正确性对照与性能基准对比。"""
    pairs: list[tuple[int, int]] = []
    n = len(circles)
    for i in range(n):
        xi, yi, ri = circles[i]
        for j in range(i + 1, n):
            xj, yj, rj = circles[j]
            dx = xi - xj
            dy = yi - yj
            rr = ri + rj
            if dx * dx + dy * dy <= rr * rr:
                pairs.append((i, j))
    return pairs
