"""BSP 二叉树空间切分与四种周游实现（对应课程 CH05：202609_DSA_05_Binary_Tree.md 拓展应用）。"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from ..structures.prng import Mulberry32
from ..structures.circular_queue import CircularQueue
from ..structures.array_stack import ArrayStack


@dataclass
class Room:
    """地牢房间实体。"""

    room_id: int
    x: int
    y: int
    w: int
    h: int
    role: str = "normal"  # start | crystal | boss | combat | normal
    doorways: list[tuple[int, int]] = field(default_factory=list)

    @property
    def cx(self) -> int:
        return self.x + self.w // 2

    @property
    def cy(self) -> int:
        return self.y + self.h // 2

    def contains_tile(self, tx: int, ty: int) -> bool:
        return self.x <= tx < self.x + self.w and self.y <= ty < self.y + self.h


@dataclass
class BSPNode:
    """BSP 二叉树结点。"""

    node_id: int
    x: int
    y: int
    w: int
    h: int
    depth: int
    split_axis: str | None = None  # 'H' (水平切分 y) | 'V' (垂直切分 x) | None
    split_pos: int | None = None
    left: BSPNode | None = None
    right: BSPNode | None = None
    room: Room | None = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


def build_bsp_tree(
    width: int,
    height: int,
    min_room_size: int,
    rng: Mulberry32,
    max_depth: int = 5,
) -> tuple[BSPNode, list[Room], list[dict[str, Any]]]:
    """构建 BSP 二叉树并在所有叶结点中生成无重叠房间。

    复杂度：设最终生成 R 个叶结点房间，总结点数为 2R - 1；
    建树过程每个结点做 O(1) 切分判断，时间复杂度 O(R)，递归栈深 O(depth)（<= max_depth）。
    若按地图切分层数至多 O(log(W*H))，建树与房间生成整体为 O(R)。
    """
    # 每个叶分区在四边留 1 格墙体边距，确保相邻房间内部至少间隔 2 格墙体，门道绝不重叠
    min_leaf = min_room_size + 2
    next_node_id = 0
    rooms: list[Room] = []
    steps: list[dict[str, Any]] = []

    def alloc_node(x: int, y: int, w: int, h: int, depth: int) -> BSPNode:
        nonlocal next_node_id
        node = BSPNode(node_id=next_node_id, x=x, y=y, w=w, h=h, depth=depth)
        next_node_id += 1
        return node

    # 留出最外圈 1 格不可破坏边界墙：有效切分区域 [1..width-2] x [1..height-2]
    root = alloc_node(1, 1, width - 2, height - 2, 0)

    def split_node(node: BSPNode) -> None:
        if node.depth >= max_depth:
            return
        can_v = node.w >= min_leaf * 2
        can_h = node.h >= min_leaf * 2
        if not can_v and not can_h:
            return

        # 若宽高比明显失衡，优先沿长边切分，否则由确定性 PRNG 决定
        if can_v and can_h:
            if node.w > node.h * 1.25:
                axis = "V"
            elif node.h > node.w * 1.25:
                axis = "H"
            else:
                axis = "V" if rng.next_float() < 0.5 else "H"
        elif can_v:
            axis = "V"
        else:
            axis = "H"

        if axis == "V":
            lo = min_leaf
            hi = node.w - min_leaf
            cut = rng.randint(lo, hi)
            node.split_axis = "V"
            node.split_pos = node.x + cut
            node.left = alloc_node(node.x, node.y, cut, node.h, node.depth + 1)
            node.right = alloc_node(node.x + cut, node.y, node.w - cut, node.h, node.depth + 1)
        else:
            lo = min_leaf
            hi = node.h - min_leaf
            cut = rng.randint(lo, hi)
            node.split_axis = "H"
            node.split_pos = node.y + cut
            node.left = alloc_node(node.x, node.y, node.w, cut, node.depth + 1)
            node.right = alloc_node(node.x, node.y + cut, node.w, node.h - cut, node.depth + 1)

        steps.append(
            {
                "type": "split",
                "node_id": node.node_id,
                "axis": node.split_axis,
                "pos": node.split_pos,
                "rect": [node.x, node.y, node.w, node.h],
                "depth": node.depth,
            }
        )
        split_node(node.left)
        split_node(node.right)

    split_node(root)

    # 保证至少有 5 个房间（起点 + 3 颗星晶 + Boss/出口），若较小地图因随机切分深度不够则继续切分最大叶结点
    def collect_leaves(n: BSPNode, out: list[BSPNode]) -> None:
        if n.is_leaf:
            out.append(n)
            return
        if n.left is not None:
            collect_leaves(n.left, out)
        if n.right is not None:
            collect_leaves(n.right, out)

    while True:
        leaves: list[BSPNode] = []
        collect_leaves(root, leaves)
        if len(leaves) >= 5:
            break
        # 寻找面积最大且还能切分的叶结点强制对半切分
        best_leaf: BSPNode | None = None
        best_area = -1
        for lf in leaves:
            if lf.w >= min_leaf * 2 or lf.h >= min_leaf * 2:
                area = lf.w * lf.h
                if area > best_area:
                    best_area = area
                    best_leaf = lf
        if best_leaf is None:
            break
        if best_leaf.w >= min_leaf * 2 and (best_leaf.w >= best_leaf.h or best_leaf.h < min_leaf * 2):
            cut = best_leaf.w // 2
            best_leaf.split_axis = "V"
            best_leaf.split_pos = best_leaf.x + cut
            best_leaf.left = alloc_node(best_leaf.x, best_leaf.y, cut, best_leaf.h, best_leaf.depth + 1)
            best_leaf.right = alloc_node(
                best_leaf.x + cut, best_leaf.y, best_leaf.w - cut, best_leaf.h, best_leaf.depth + 1
            )
        else:
            cut = best_leaf.h // 2
            best_leaf.split_axis = "H"
            best_leaf.split_pos = best_leaf.y + cut
            best_leaf.left = alloc_node(best_leaf.x, best_leaf.y, best_leaf.w, cut, best_leaf.depth + 1)
            best_leaf.right = alloc_node(
                best_leaf.x, best_leaf.y + cut, best_leaf.w, best_leaf.h - cut, best_leaf.depth + 1
            )
        steps.append(
            {
                "type": "split",
                "node_id": best_leaf.node_id,
                "axis": best_leaf.split_axis,
                "pos": best_leaf.split_pos,
                "rect": [best_leaf.x, best_leaf.y, best_leaf.w, best_leaf.h],
                "depth": best_leaf.depth,
            }
        )

    # 按先序在每个叶结点中生成一个独立房间
    leaves = []
    collect_leaves(root, leaves)
    for idx, lf in enumerate(leaves):
        max_rw = lf.w - 2
        max_rh = lf.h - 2
        # 控制房间尺寸不过于扁长，留出一定走廊余量
        rw_lo = min(min_room_size, max_rw)
        rh_lo = min(min_room_size, max_rh)
        rw_hi = max(rw_lo, min(max_rw, min_room_size + 5))
        rh_hi = max(rh_lo, min(max_rh, min_room_size + 4))
        rw = rng.randint(rw_lo, rw_hi)
        rh = rng.randint(rh_lo, rh_hi)
        rx = lf.x + 1 + rng.randint(0, max(0, max_rw - rw))
        ry = lf.y + 1 + rng.randint(0, max(0, max_rh - rh))
        room = Room(room_id=idx, x=rx, y=ry, w=rw, h=rh)
        lf.room = room
        rooms.append(room)
        steps.append(
            {
                "type": "room",
                "room_id": idx,
                "node_id": lf.node_id,
                "rect": [rx, ry, rw, rh],
            }
        )

    return root, rooms, steps


def traverse_bsp(root: BSPNode) -> dict[str, list[str]]:
    """返回 BSP 二叉树的前序、中序、后序（手工顺序栈/递归）与层序（手工循环队列）周游序列。

    每个结点标签格式：内部结点为 `N{id}({axis})` ，叶结点为 `N{id}(R{room_id})`。
    时间复杂度 O(N_tree)，空间复杂度 O(N_tree)。
    """

    def label(n: BSPNode) -> str:
        if n.room is not None:
            return f"N{n.node_id}(R{n.room.room_id})"
        return f"N{n.node_id}({n.split_axis or '?'})"

    # 1. 前序（手工顺序栈迭代实现）
    preorder: list[str] = []
    st: ArrayStack[BSPNode] = ArrayStack()
    st.push(root)
    while not st.is_empty():
        cur = st.pop()
        preorder.append(label(cur))
        if cur.right is not None:
            st.push(cur.right)
        if cur.left is not None:
            st.push(cur.left)

    # 2. 中序（手工顺序栈迭代实现）
    inorder: list[str] = []
    st2: ArrayStack[BSPNode] = ArrayStack()
    curr: BSPNode | None = root
    while curr is not None or not st2.is_empty():
        while curr is not None:
            st2.push(curr)
            curr = curr.left
        curr = st2.pop()
        inorder.append(label(curr))
        curr = curr.right

    # 3. 后序（双栈/状态栈迭代实现）
    postorder: list[str] = []
    st3: ArrayStack[tuple[BSPNode, bool]] = ArrayStack()
    st3.push((root, False))
    while not st3.is_empty():
        node, visited = st3.pop()
        if visited:
            postorder.append(label(node))
        else:
            st3.push((node, True))
            if node.right is not None:
                st3.push((node.right, False))
            if node.left is not None:
                st3.push((node.left, False))

    # 4. 层序（手工循环队列实现）
    levelorder: list[str] = []
    q: CircularQueue[BSPNode] = CircularQueue()
    q.enqueue(root)
    while not q.is_empty():
        cur = q.dequeue()
        levelorder.append(label(cur))
        if cur.left is not None:
            q.enqueue(cur.left)
        if cur.right is not None:
            q.enqueue(cur.right)

    return {
        "preorder": preorder,
        "inorder": inorder,
        "postorder": postorder,
        "levelorder": levelorder,
    }
