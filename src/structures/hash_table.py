"""手工链地址法哈希表实现（对应课程 CH10：202609_DSA_10_Search.pptx 及每日选作散列表专题）。"""

from __future__ import annotations
from typing import Generic, Iterator, TypeVar

K = TypeVar("K")
V = TypeVar("V")


def _hash_key(key: object) -> int:
    """手工确定性散列函数，支持整数与整数元组（避免直接依赖内置 dict）。"""
    if isinstance(key, int):
        # 整数混合散列（SplitMix 风格位混合）
        h = (key ^ (key >> 16)) * 0x45D9F3B
        h = (h ^ (h >> 16)) * 0x45D9F3B
        return (h ^ (h >> 16)) & 0x7FFFFFFF
    if isinstance(key, tuple):
        h = 2166136261
        for part in key:
            p = _hash_key(part)
            h = ((h ^ p) * 16777619) & 0x7FFFFFFF
        return h
    if isinstance(key, str):
        h = 2166136261
        for ch in key:
            h = ((h ^ ord(ch)) * 16777619) & 0x7FFFFFFF
        return h
    return hash(key) & 0x7FFFFFFF


class HashTable(Generic[K, V]):
    """基于链地址法（Separate Chaining）的手工哈希表。

    用途：
    1. 状态图 BFS 搜索中记录 (x, y, mask) 访问状态与前驱；
    2. 空间哈希网格（SpatialHashGrid）中将网格单元 (cx, cy) 映射到实体列表。

    复杂度（在均匀散列与负载因子 <= 0.75 假设下）：
    查找/插入/删除均摊时间复杂度 O(1)，最坏 O(N)；空间复杂度 O(N + B)（B 为桶数）。
    """

    def __init__(self, initial_capacity: int = 32, load_factor: float = 0.75) -> None:
        cap = 16
        while cap < initial_capacity:
            cap <<= 1
        self._capacity: int = cap
        self._mask: int = cap - 1
        self._load_factor: float = load_factor
        self._buckets: list[list[tuple[K, V]]] = [[] for _ in range(cap)]
        self._size: int = 0

    def _rehash(self, new_capacity: int) -> None:
        old_buckets = self._buckets
        self._capacity = new_capacity
        self._mask = new_capacity - 1
        self._buckets = [[] for _ in range(new_capacity)]
        for bucket in old_buckets:
            for k, v in bucket:
                idx = _hash_key(k) & self._mask
                self._buckets[idx].append((k, v))

    def put(self, key: K, value: V) -> None:
        """插入或更新键值对，均摊时间复杂度 O(1)。"""
        if (self._size + 1) > self._capacity * self._load_factor:
            self._rehash(self._capacity << 1)
        idx = _hash_key(key) & self._mask
        bucket = self._buckets[idx]
        for i, (k, _) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self._size += 1

    def get(self, key: K, default: V | None = None) -> V | None:
        """按键查找值，未命中返回 default，均摊时间复杂度 O(1)。"""
        idx = _hash_key(key) & self._mask
        for k, v in self._buckets[idx]:
            if k == key:
                return v
        return default

    def contains(self, key: K) -> bool:
        """判断键是否存在，均摊时间复杂度 O(1)。"""
        idx = _hash_key(key) & self._mask
        for k, _ in self._buckets[idx]:
            if k == key:
                return True
        return False

    def delete(self, key: K) -> bool:
        """删除键；若存在并删除则返回 True，否则返回 False。"""
        idx = _hash_key(key) & self._mask
        bucket = self._buckets[idx]
        for i, (k, _) in enumerate(bucket):
            if k == key:
                bucket.pop(i)
                self._size -= 1
                return True
        return False

    def clear(self) -> None:
        """清空所有桶（保留当前桶数组容量以减少频繁分配）。"""
        for bucket in self._buckets:
            if bucket:
                bucket.clear()
        self._size = 0

    def items(self) -> Iterator[tuple[K, V]]:
        for bucket in self._buckets:
            for item in bucket:
                yield item

    def keys(self) -> Iterator[K]:
        for bucket in self._buckets:
            for k, _ in bucket:
                yield k

    def __contains__(self, key: K) -> bool:
        return self.contains(key)

    def __len__(self) -> int:
        return self._size
