"""Private data structures used by replay sampling."""

from __future__ import annotations

import numpy as np


class _SumTree:
    """Fixed-order float64 reduction with O(log N) updates and draws.

    Recompute parents from children instead of accumulating deltas. A large
    priority can decay to epsilon without erasing the other leaves' mass,
    and rebuilding from checkpoint yields exactly the same partial sums.
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self._start = 1 << (size - 1).bit_length()
        self._values = np.zeros(2 * self._start, dtype=np.float64)
        self.leaves = self._values[self._start : self._start + size]

    def set(self, index: int, value: float) -> None:
        if self.leaves[index] == value:
            return
        self.leaves[index] = value
        node = (self._start + index) // 2
        while node:
            self._values[node] = self._values[2 * node] + self._values[2 * node + 1]
            node //= 2

    @property
    def total(self) -> float:
        return float(self._values[1])

    def find(self, target: float) -> int:
        """Return the leaf containing a target, clamping roundoff at the upper edge."""
        node = 1
        while node < self._start:
            node *= 2
            left = float(self._values[node])
            if target >= left and self._values[node + 1] > 0.0:
                target -= left
                node += 1
        return node - self._start
