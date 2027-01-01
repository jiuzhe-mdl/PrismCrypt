"""手工并查集实现（对应课程 CH06：202609_DSA_06_Tree.md 第 2.5 节父指针表示法与并查集）。"""

from __future__ import annotations


class UnionFind:
    """支持路径压缩与按秩合并的并查集（Disjoint Set Union）。

    用于 Kruskal 最小生成树连接 BSP 房间，保证全图连通并识别环路边。
    单次 find/union 均摊时间复杂度 O(α(V))，空间复杂度 O(V)。
    """

    def __init__(self, n: int) -> None:
        if n < 0:
            raise ValueError("并查集元素数量不能为负数")
        self._parent: list[int] = list(range(n))
        self._rank: list[int] = [0] * n
        self._components: int = n

    @property
    def components(self) -> int:
        """当前连通分量个数。"""
        return self._components

    def find(self, x: int) -> int:
        """查找代表元，采用迭代路径压缩避免极端深度递归栈溢出。"""
        if x < 0 or x >= len(self._parent):
            raise IndexError(f"并查集下标越界：{x}")
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:
            nxt = self._parent[x]
            self._parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> bool:
        """按秩合并两个集合；若原本不连通并成功合并则返回 True，否则返回 False。"""
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self._rank[ra] < self._rank[rb]:
            self._parent[ra] = rb
        elif self._rank[ra] > self._rank[rb]:
            self._parent[rb] = ra
        else:
            self._parent[rb] = ra
            self._rank[ra] += 1
        self._components -= 1
        return True

    def connected(self, a: int, b: int) -> bool:
        """判断两个元素是否属于同一连通分量。"""
        return self.find(a) == self.find(b)
