"""手工二叉最小堆实现（对应课程 CH05：202609_DSA_05_Binary_Tree.md 第 5 节）。"""

from __future__ import annotations
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class MinHeap(Generic[T]):
    """基于完全二叉树顺序存储的手工最小堆。

    用途：
    1. Dijkstra 带权最短路径的优先队列；
    2. 实时动作引擎中的最小堆事件调度器（刷怪波次、技能冷却、Boss 阶段触发）。

    复杂度：push O(log N)、pop O(log N)、peek O(1)、build_from O(N)（筛选法自底向上建堆）。
    """

    def __init__(self, key: Callable[[T], object] | None = None) -> None:
        self._items: list[T] = []
        self._key = key

    def _less(self, a: T, b: T) -> bool:
        if self._key is None:
            return a < b  # type: ignore[operator]
        return self._key(a) < self._key(b)  # type: ignore[operator]

    def _sift_up(self, idx: int) -> None:
        items = self._items
        while idx > 0:
            parent = (idx - 1) >> 1
            if self._less(items[idx], items[parent]):
                items[idx], items[parent] = items[parent], items[idx]
                idx = parent
            else:
                break

    def _sift_down(self, idx: int) -> None:
        items = self._items
        n = len(items)
        while True:
            left = (idx << 1) + 1
            if left >= n:
                break
            right = left + 1
            smallest = left
            if right < n and self._less(items[right], items[left]):
                smallest = right
            if self._less(items[smallest], items[idx]):
                items[idx], items[smallest] = items[smallest], items[idx]
                idx = smallest
            else:
                break

    def push(self, item: T) -> None:
        """插入元素并上滤，时间复杂度 O(log N)。"""
        self._items.append(item)
        self._sift_up(len(self._items) - 1)

    def pop(self) -> T:
        """弹出最小元素并下滤，时间复杂度 O(log N)。"""
        if not self._items:
            raise IndexError("最小堆为空，无法弹出元素")
        top = self._items[0]
        last = self._items.pop()
        if self._items:
            self._items[0] = last
            self._sift_down(0)
        return top

    def peek(self) -> T:
        """查看堆顶最小元素，时间复杂度 O(1)。"""
        if not self._items:
            raise IndexError("最小堆为空，无法查看堆顶")
        return self._items[0]

    def build_from(self, iterable: list[T]) -> None:
        """Floyd 筛选法原地建堆，时间复杂度 O(N)。"""
        self._items = list(iterable)
        n = len(self._items)
        for i in range((n >> 1) - 1, -1, -1):
            self._sift_down(i)

    def is_empty(self) -> bool:
        return len(self._items) == 0

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)
