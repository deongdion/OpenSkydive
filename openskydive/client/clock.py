"""One monotonic clock for capture times, user activity and command results."""

import time


def now_us() -> int:
    return time.perf_counter_ns() // 1_000
