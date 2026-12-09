"""A mailbox for one message between two threads: the newest one wins.

A normal queue keeps every message in order. For real-time control that is
wrong: if a stage is slow, old frames pile up in its queue and the game
reacts to where the hand was a second ago. A LatestSlot holds at most one
message; a new message replaces the old one even if nobody read it yet.
Delay can never build up, a slow reader just skips frames.

Thread safety: put() and get() may be called from different threads at the
same time. A Condition (a lock plus "wait until someone tells me") makes
sure a reader never sees a half-written slot and can sleep until a new
message arrives instead of checking in a busy loop.
"""

import threading
from typing import Generic, TypeVar

T = TypeVar("T")


class LatestSlot(Generic[T]):
    def __init__(self, name: str) -> None:
        self.name = name
        self._cond = threading.Condition()
        self._item: T | None = None
        self._fresh = False   # True: the item was put and not taken by get() yet
        self.dropped = 0      # messages replaced before anyone read them

    def put(self, item: T) -> None:
        """Store the message, replacing the previous one, and wake the reader."""
        with self._cond:  # take the lock; released at the end of the block
            if self._fresh:
                self.dropped += 1  # the reader was too slow for the last one
            self._item = item
            self._fresh = True
            self._cond.notify_all()

    def get(self, timeout: float | None = None) -> T | None:
        """Wait for a message that this reader has not taken yet and take it.

        Returns None if nothing new arrived within `timeout` seconds. Agents
        use a short timeout so they regularly check whether they must stop.
        Meant for one reader per slot: taking a message marks it as read.
        """
        with self._cond:
            # wait_for releases the lock while sleeping, so put() can run.
            if not self._cond.wait_for(lambda: self._fresh, timeout):
                return None
            self._fresh = False
            return self._item

    def peek(self) -> T | None:
        """The newest message, read or not, without waiting. For readers that
        run on their own clock (the 60 Hz output) and reuse the last value."""
        with self._cond:
            return self._item
