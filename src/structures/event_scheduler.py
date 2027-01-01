"""基于手工最小堆的离散时间事件调度器（CH05 最小堆与优先队列的拓展应用）。"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from .min_heap import MinHeap


@dataclass(frozen=True)
class ScheduledEvent:
    """定时事件条目，按 (trigger_time, seq) 确定性升序调度。"""

    trigger_time: float
    seq: int
    kind: str
    payload: Any = None


class EventScheduler:
    """最小堆时间事件调度器。

    管理实时游戏中的定时事件：
    - 战斗房怪物波次出场（配合循环队列）；
    - 远程怪物与 Boss 的技能/射击冷却事件；
    - Boss 二阶段狂暴与召唤事件；
    - 陷阱/无敌帧到期事件。

    复杂度：schedule O(log M)，pop_ready 每次弹出 O(log M)，peek O(1)（M 为待触发事件数）。
    """

    def __init__(self) -> None:
        self._heap: MinHeap[ScheduledEvent] = MinHeap(key=lambda e: (e.trigger_time, e.seq))
        self._next_seq: int = 0

    def schedule(self, trigger_time: float, kind: str, payload: Any = None) -> ScheduledEvent:
        """预约一个在 trigger_time 触发的事件，时间复杂度 O(log M)。"""
        ev = ScheduledEvent(
            trigger_time=float(trigger_time),
            seq=self._next_seq,
            kind=kind,
            payload=payload,
        )
        self._next_seq += 1
        self._heap.push(ev)
        return ev

    def pop_ready(self, current_time: float) -> list[ScheduledEvent]:
        """弹出所有 trigger_time <= current_time 的到期事件，按时间与序号严格有序。"""
        ready: list[ScheduledEvent] = []
        eps = 1e-9
        while not self._heap.is_empty() and self._heap.peek().trigger_time <= current_time + eps:
            ready.append(self._heap.pop())
        return ready

    def peek_time(self) -> float | None:
        if self._heap.is_empty():
            return None
        return self._heap.peek().trigger_time

    def clear(self) -> None:
        self._heap.clear()
        self._next_seq = 0

    def __len__(self) -> int:
        return len(self._heap)
