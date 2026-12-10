"""Concurrency plumbing: a priority queue of finished-agent events and the set of running tasks."""
import asyncio
import itertools
from typing import Awaitable, List, Optional, Set

from .models import Event


class Scheduler:
    def __init__(self) -> None:
        self._queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._tasks: Set[asyncio.Future] = set()
        self._seq = itertools.count()  # tie-breaker so events are never compared
        self.fatal: Optional[BaseException] = None  # first unexpected error in any task

    def spawn(self, coro: Awaitable) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Future) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None and self.fatal is None:
            self.fatal = task.exception()

    def push(self, ev: Event) -> None:
        # Failures first; an event that was sent back to the queue ages towards the front.
        self._queue.put_nowait(((0 if ev.kind == "error" else 1) - ev.requeues, next(self._seq), ev))

    async def next_batch(self, wait: float, debounce: float) -> List[Event]:
        """Wait up to `wait` seconds for an event. After the first one, pause `debounce` seconds
        so events that arrive together are returned together. Empty list on timeout."""
        try:
            first = await asyncio.wait_for(self._queue.get(), timeout=wait)
        except asyncio.TimeoutError:
            return []
        await asyncio.sleep(debounce)
        batch = [first[2]]
        while not self._queue.empty():
            batch.append(self._queue.get_nowait()[2])
        return batch

    def idle(self) -> bool:
        return self._queue.empty() and not self._tasks

    async def cancel_all(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
