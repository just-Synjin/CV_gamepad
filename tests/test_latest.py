"""LatestSlot: newest message wins, readers can wait, drops are counted."""

import threading
import time

from gamepad.latest import LatestSlot


def test_get_returns_newest_and_counts_dropped():
    slot = LatestSlot("t")
    slot.put(1)
    slot.put(2)  # 1 was never read: dropped
    slot.put(3)  # 2 was never read: dropped
    assert slot.get(timeout=0) == 3
    assert slot.dropped == 2


def test_get_does_not_return_the_same_message_twice():
    slot = LatestSlot("t")
    slot.put("a")
    assert slot.get(timeout=0) == "a"
    assert slot.get(timeout=0.01) is None  # nothing new


def test_read_message_is_not_counted_as_dropped():
    slot = LatestSlot("t")
    slot.put(1)
    slot.get(timeout=0)
    slot.put(2)
    assert slot.dropped == 0


def test_peek_returns_last_value_without_taking_it():
    slot = LatestSlot("t")
    assert slot.peek() is None
    slot.put(5)
    assert slot.peek() == 5
    assert slot.peek() == 5
    assert slot.get(timeout=0) == 5  # peek did not mark it as read


def test_waiting_reader_is_woken_by_another_thread():
    slot = LatestSlot("t")
    result = []
    reader = threading.Thread(target=lambda: result.append(slot.get(timeout=2.0)))
    reader.start()
    time.sleep(0.05)  # the reader is now asleep inside get()
    start = time.perf_counter()
    slot.put("hello")
    reader.join()
    assert result == ["hello"]
    assert time.perf_counter() - start < 0.5  # woken at once, not after the timeout
