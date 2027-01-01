"""手工顺序栈实现（对应课程 CH03：202609_DSA_03_Stack_Queue.md）。"""

from __future__ import annotations
from typing import Generic, TypeVar

T = TypeVar("T")


class ArrayStack(Generic[T]):
    """基于动态容量数组的顺序栈。

    支持均摊 O(1) 入栈与 O(1) 出栈；用于非递归树遍历与状态记录。
    """

    def __init__(self, initial_capacity: int = 16) -> None:
        if initial_capacity < 1:
            raise ValueError("栈初始容量必须为正整数")
        self._capacity: int = initial_capacity
        self._data: list[T | None] = [None] * self._capacity
        self._top: int = 0

    def _grow(self) -> None:
        new_cap = self._capacity * 2
        new_data: list[T | None] = [None] * new_cap
        for i in range(self._top):
            new_data[i] = self._data[i]
        self._data = new_data
        self._capacity = new_cap

    def push(self, item: T) -> None:
        """压入栈顶，均摊时间复杂度 O(1)。"""
        if self._top == self._capacity:
            self._grow()
        self._data[self._top] = item
        self._top += 1

    def pop(self) -> T:
        """弹出栈顶元素，时间复杂度 O(1)。"""
        if self._top == 0:
            raise IndexError("顺序栈为空，无法执行出栈操作")
        self._top -= 1
        item = self._data[self._top]
        self._data[self._top] = None
        return item  # type: ignore[return-value]

    def peek(self) -> T:
        """查看栈顶元素，时间复杂度 O(1)。"""
        if self._top == 0:
            raise IndexError("顺序栈为空，无法查看栈顶元素")
        return self._data[self._top - 1]  # type: ignore[return-value]

    def is_empty(self) -> bool:
        return self._top == 0

    def clear(self) -> None:
        for i in range(self._top):
            self._data[i] = None
        self._top = 0

    def __len__(self) -> int:
        return self._top
