"""手工实现的核心数据结构模块（不依赖标准库 heapq/deque/dict 替代核心结构）。"""

from .prng import Mulberry32
from .array_stack import ArrayStack
from .circular_queue import CircularQueue
from .min_heap import MinHeap
from .union_find import UnionFind
from .quicksort import quicksort
from .hash_table import HashTable
from .spatial_hash import SpatialHashGrid
from .event_scheduler import EventScheduler, ScheduledEvent

__all__ = [
    "Mulberry32",
    "ArrayStack",
    "CircularQueue",
    "MinHeap",
    "UnionFind",
    "quicksort",
    "HashTable",
    "SpatialHashGrid",
    "EventScheduler",
    "ScheduledEvent",
]
