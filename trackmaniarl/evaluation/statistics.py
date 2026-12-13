"""Descriptive statistics shared by the CLI and study reports."""

import math


def wilson_interval(successes: int, count: int) -> list[float]:
    """Descriptive 95% binomial interval within one checkpoint, not training uncertainty."""
    if count < 1 or not 0 <= successes <= count:
        raise ValueError("invalid Wilson interval counts")
    z = 1.959963984540054
    rate, correction = successes / count, z * z / count
    center = (rate + correction / 2) / (1 + correction)
    radius = z * math.sqrt(rate * (1 - rate) / count + z * z / (4 * count**2))
    radius /= 1 + correction
    return [max(0.0, min(rate, center - radius)), min(1.0, max(rate, center + radius))]
