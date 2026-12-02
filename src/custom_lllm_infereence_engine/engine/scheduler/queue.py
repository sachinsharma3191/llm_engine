"""Bounded FIFO of requests waiting for admission. Preempted requests resume first."""

from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")


class QueueFullError(RuntimeError):
    """The waiting queue is at capacity; the request was not accepted."""


class WaitingQueue(Generic[T]):

    def __init__(self, max_size: int) -> None:
        if type(max_size) is not int or max_size < 1:
            raise ValueError("max_size must be a positive integer")
        self._max_size = max_size
        self._items: deque[T] = deque()

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    @property
    def max_size(self) -> int:
        return self._max_size

    def push(self, item: T) -> None:
        if len(self._items) >= self._max_size:
            raise QueueFullError(f"Waiting queue is full ({self._max_size})")
        self._items.append(item)

    def push_front(self, item: T) -> None:
        """Requeue an item that already waited (a preempted request). Ignores the bound."""
        self._items.appendleft(item)

    def pop(self) -> T:
        return self._items.popleft()

    def remove(self, predicate) -> T | None:
        for index, item in enumerate(self._items):
            if predicate(item):
                del self._items[index]
                return item
        return None
