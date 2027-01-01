"""手工快速排序实现（对应课程 CH08：202611_DSA_08_sorting_algorithms.md 第 5 节）。"""

from __future__ import annotations
from typing import Callable, TypeVar

T = TypeVar("T")


def _insertion_sort(arr: list[T], lo: int, hi: int, key: Callable[[T], object]) -> None:
    """小区间插入排序优化（当子区间长度 <= 16 时降低递归开销）。"""
    for i in range(lo + 1, hi + 1):
        cur = arr[i]
        cur_k = key(cur)
        j = i - 1
        while j >= lo and key(arr[j]) > cur_k:  # type: ignore[operator]
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = cur


def _median_of_three_index(arr: list[T], lo: int, hi: int, key: Callable[[T], object]) -> int:
    """三数取中选取基准，避免有序或逆序输入退化至 O(n^2)，且保持完全确定性。"""
    mid = (lo + hi) >> 1
    k_lo, k_mid, k_hi = key(arr[lo]), key(arr[mid]), key(arr[hi])
    if (k_lo <= k_mid <= k_hi) or (k_hi <= k_mid <= k_lo):  # type: ignore[operator]
        return mid
    if (k_mid <= k_lo <= k_hi) or (k_hi <= k_lo <= k_mid):  # type: ignore[operator]
        return lo
    return hi


def quicksort(arr: list[T], key: Callable[[T], object] | None = None) -> list[T]:
    """原地三路划分快速排序（Dutch National Flag）+ 短侧优先栈迭代 + 小区间插入排序。

    用途：
    1. Kruskal 最小生成树中对房间候选边按边权升序排序；
    2. 批量实验统计中对运行耗时排序取中位数。

    复杂度：平均 O(n log n)，最坏 O(n^2)（三数取中与三路划分极大降低退化概率）；
    显式栈空间 O(log n)（短侧后压栈先处理，确保栈深度不超过 log2(n)）。
    """
    n = len(arr)
    if n <= 1:
        return arr

    key_fn: Callable[[T], object] = key if key is not None else (lambda x: x)
    # 显式区间栈，避免 Python 递归深度限制
    stack: list[tuple[int, int]] = [(0, n - 1)]

    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 16:
            _insertion_sort(arr, lo, hi, key_fn)
            continue

        pivot_idx = _median_of_three_index(arr, lo, hi, key_fn)
        arr[lo], arr[pivot_idx] = arr[pivot_idx], arr[lo]
        pivot_k = key_fn(arr[lo])

        # 三路划分：[lo..lt-1] < pivot, [lt..gt] == pivot, [gt+1..hi] > pivot
        lt = lo
        i = lo + 1
        gt = hi
        while i <= gt:
            ki = key_fn(arr[i])
            if ki < pivot_k:  # type: ignore[operator]
                arr[lt], arr[i] = arr[i], arr[lt]
                lt += 1
                i += 1
            elif ki > pivot_k:  # type: ignore[operator]
                arr[i], arr[gt] = arr[gt], arr[i]
                gt -= 1
            else:
                i += 1

        left_len = lt - lo
        right_len = hi - gt
        # 长区间先压栈、短区间后压栈（先处理），保证栈深 O(log n)
        if left_len > right_len:
            if left_len > 1:
                stack.append((lo, lt - 1))
            if right_len > 1:
                stack.append((gt + 1, hi))
        else:
            if right_len > 1:
                stack.append((gt + 1, hi))
            if left_len > 1:
                stack.append((lo, lt - 1))

    return arr
