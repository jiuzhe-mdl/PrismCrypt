"""确定性 32 位伪随机数发生器 Mulberry32。

Python 端与离线 HTML (JavaScript) 端共享完全相同的位运算公式与调用顺序，
确保同一种子与参数生成逐格相同的地图，并在固定时间步长模拟中保持行为一致。
"""

from __future__ import annotations

MASK32 = 0xFFFFFFFF


def _imul32(a: int, b: int) -> int:
    """模拟 JavaScript Math.imul 的 32 位有符号整数截断乘法（返回无符号 32 位表示）。"""
    return ((a & MASK32) * (b & MASK32)) & MASK32


class Mulberry32:
    """Mulberry32 确定性 PRNG。

    时间复杂度：每次生成 O(1)；空间复杂度：O(1)。
    """

    def __init__(self, seed: int) -> None:
        self._state: int = int(seed) & MASK32

    @property
    def state(self) -> int:
        """返回当前内部 32 位状态值（用于调试与快照）。"""
        return self._state

    def next_uint32(self) -> int:
        """生成下一个无符号 32 位整数 [0, 2^32 - 1]。"""
        self._state = (self._state + 0x6D2B79F5) & MASK32
        t = self._state
        t = _imul32(t ^ (t >> 15), t | 1)
        t = (t ^ ((t + _imul32(t ^ (t >> 7), t | 61)) & MASK32)) & MASK32
        return (t ^ (t >> 14)) & MASK32

    def next_float(self) -> float:
        """生成 [0.0, 1.0) 区间的均匀浮点数。"""
        return self.next_uint32() / 4294967296.0

    def randint(self, low: int, high: int) -> int:
        """生成闭区间 [low, high] 内的随机整数。"""
        if low > high:
            raise ValueError(f"随机区间非法：下界 {low} 大于上界 {high}")
        span = high - low + 1
        return low + int(self.next_float() * span)

    def choice(self, items: list):
        """从非空序列中等概率选择一个元素。"""
        if not items:
            raise ValueError("不能从空列表随机选择元素")
        return items[self.randint(0, len(items) - 1)]

    def shuffle_in_place(self, items: list) -> None:
        """Fisher-Yates 原地洗牌，时间复杂度 O(n)。"""
        for i in range(len(items) - 1, 0, -1):
            j = self.randint(0, i)
            items[i], items[j] = items[j], items[i]
