"""核心手工数据结构单元测试。"""

from __future__ import annotations
import unittest
from src.structures import (
    Mulberry32,
    ArrayStack,
    CircularQueue,
    MinHeap,
    UnionFind,
    quicksort,
    HashTable,
    SpatialHashGrid,
    EventScheduler,
)
from src.structures.spatial_hash import naive_find_colliding_pairs


class TestStructures(unittest.TestCase):
    def test_mulberry32_determinism(self) -> None:
        r1 = Mulberry32(2026201)
        r2 = Mulberry32(2026201)
        seq1 = [r1.next_uint32() for _ in range(50)]
        seq2 = [r2.next_uint32() for _ in range(50)]
        self.assertEqual(seq1, seq2)
        for v in seq1:
            self.assertGreaterEqual(v, 0)
            self.assertLessEqual(v, 0xFFFFFFFF)

    def test_array_stack_lifo_and_growth(self) -> None:
        st: ArrayStack[int] = ArrayStack(initial_capacity=2)
        self.assertTrue(st.is_empty())
        with self.assertRaises(IndexError):
            st.pop()
        for i in range(40):
            st.push(i)
        self.assertEqual(len(st), 40)
        self.assertEqual(st.peek(), 39)
        popped = [st.pop() for _ in range(40)]
        self.assertEqual(popped, list(range(39, -1, -1)))
        self.assertTrue(st.is_empty())

    def test_circular_queue_wraparound_and_growth(self) -> None:
        q: CircularQueue[int] = CircularQueue(initial_capacity=4)
        self.assertTrue(q.is_empty())
        with self.assertRaises(IndexError):
            q.dequeue()
        # 触发环形回绕后再扩容
        for i in range(3):
            q.enqueue(i)
        self.assertEqual(q.dequeue(), 0)
        self.assertEqual(q.dequeue(), 1)
        for i in range(3, 25):
            q.enqueue(i)
        out = [q.dequeue() for _ in range(len(q))]
        self.assertEqual(out, list(range(2, 25)))
        self.assertTrue(q.is_empty())

    def test_min_heap_push_pop_and_build_from(self) -> None:
        h: MinHeap[int] = MinHeap()
        with self.assertRaises(IndexError):
            h.pop()
        rng = Mulberry32(42)
        vals = [rng.randint(-500, 500) for _ in range(120)]
        for v in vals:
            h.push(v)
        out = [h.pop() for _ in range(len(vals))]
        self.assertEqual(out, sorted(vals))

        # Floyd O(N) 筛选建堆测试
        h2: MinHeap[tuple[int, str]] = MinHeap(key=lambda x: x[0])
        pairs = [(v, f"k{i}") for i, v in enumerate(vals)]
        h2.build_from(pairs)
        keys_out = [h2.pop()[0] for _ in range(len(pairs))]
        self.assertEqual(keys_out, sorted(vals))

    def test_union_find_connectivity_and_errors(self) -> None:
        uf = UnionFind(10)
        self.assertEqual(uf.components, 10)
        self.assertTrue(uf.union(0, 1))
        self.assertTrue(uf.union(1, 2))
        self.assertFalse(uf.union(0, 2))
        self.assertTrue(uf.connected(0, 2))
        self.assertFalse(uf.connected(0, 3))
        self.assertEqual(uf.components, 8)
        with self.assertRaises(IndexError):
            uf.find(99)
        with self.assertRaises(ValueError):
            UnionFind(-1)

    def test_quicksort_variants(self) -> None:
        rng = Mulberry32(12345)
        cases = [
            [],
            [7],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            list(range(60)),
            list(range(60, 0, -1)),
            [rng.randint(-100, 100) for _ in range(250)],
        ]
        for data in cases:
            arr = list(data)
            quicksort(arr)
            self.assertEqual(arr, sorted(data))

        tuples = [(rng.randint(0, 10), i, rng.randint(0, 5)) for i in range(100)]
        t_copy = list(tuples)
        quicksort(t_copy)
        self.assertEqual(t_copy, sorted(tuples))

    def test_hash_table_crud_and_rehash(self) -> None:
        ht: HashTable[tuple[int, int], int] = HashTable(initial_capacity=16)
        for i in range(200):
            ht.put((i, i * 2), i * 10)
        self.assertEqual(len(ht), 200)
        for i in range(200):
            self.assertTrue(ht.contains((i, i * 2)))
            self.assertEqual(ht.get((i, i * 2)), i * 10)
        # 更新与删除
        ht.put((5, 10), 9999)
        self.assertEqual(ht.get((5, 10)), 9999)
        self.assertTrue(ht.delete((5, 10)))
        self.assertFalse(ht.contains((5, 10)))
        self.assertFalse(ht.delete((5, 10)))
        self.assertEqual(len(ht), 199)

    def test_spatial_hash_matches_naive_exactly(self) -> None:
        rng = Mulberry32(8888)
        grid = SpatialHashGrid(cell_size=2.0)
        for n in (0, 1, 20, 80, 150):
            circles = [(rng.next_float() * 25.0, rng.next_float() * 20.0, 0.35 + rng.next_float() * 0.25) for _ in range(n)]
            expected = sorted(naive_find_colliding_pairs(circles))
            actual = sorted(grid.find_colliding_pairs(circles))
            self.assertEqual(actual, expected)

    def test_event_scheduler_chronological_and_fifo(self) -> None:
        sch = EventScheduler()
        sch.schedule(2.0, "late", "L")
        sch.schedule(1.0, "first_at_1", "A")
        sch.schedule(1.0, "second_at_1", "B")
        sch.schedule(0.5, "earliest", "E")
        ready1 = sch.pop_ready(1.0)
        self.assertEqual([e.kind for e in ready1], ["earliest", "first_at_1", "second_at_1"])
        self.assertEqual(len(sch), 1)
        ready2 = sch.pop_ready(2.5)
        self.assertEqual([e.kind for e in ready2], ["late"])
        self.assertEqual(len(sch), 0)


if __name__ == "__main__":
    unittest.main()
