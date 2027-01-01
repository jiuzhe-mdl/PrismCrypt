"""手工顺序循环队列实现（对应课程 CH03：202609_DSA_03_Stack_Queue.md）。"""

from __future__ import annotations
from typing import Generic, TypeVar

T = TypeVar("T")


class CircularQueue(Generic[T]):
    """可动态扩容的顺序循环队列。

    用于 BFS 无权最短路、全图共享距离场重算、以及战斗房怪物波次出场队列。
    入队均摊 O(1)，出队 O(1)，空间复杂度 O(N)（N 为队内峰值元素数）。
    """

    def __init__(self, initial_capacity: int = 32) -> None:
        if initial_capacity < 2:
            raise ValueError("循环队列初始容量必须不小于 2")
        self._capacity: int = initial_capacity
        self._data: list[T | None] = [None] * self._capacity
        self._front: int = 0
        self._rear: int = 0
        self._size: int = 0

    def _grow(self) -> None:
        new_cap = self._capacity * 2
        new_data: list[T | None] = [None] * new_cap
        for i in range(self._size):
            new_data[i] = self._data[(self._front + i) % self._capacity]
        self._data = new_data
        self._capacity = new_cap
        self._front = 0
        self._rear = self._size

    def enqueue(self, item: T) -> None:
        """队尾入队，均摊时间复杂度 O(1)。"""
        if self._size == self._capacity:
            self._grow()
        self._data[self._rear] = item
        self._rear = (self._rear + 1) % self._capacity
        self._size += 1

    def dequeue(self) -> T:
        """队首出队，时间复杂度 O(1)。"""
        if self._size == 0:
            raise IndexError("循环队列为空，无法执行出队操作")
        item = self._data[self._front]
        self._data[self._front] = None
        self._front = (self._front + 1) % self._capacity
        self._size -= 1
        return item  # type: ignore[return-value]

    def peek(self) -> T:
        """查看队首元素，时间复杂度 O(1)。"""
        if self._size == 0:
            raise IndexError("循环队列为空，无法查看队首元素")
        return self._data[self._front]  # type: ignore[return-value]

    def is_empty(self) -> bool:
        return self._size == 0

    def clear(self) -> None:
        for i in range(self._size):
            self._data[(self._front + i) % self._capacity] = None
        self._front = 0
        self._rear = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size
