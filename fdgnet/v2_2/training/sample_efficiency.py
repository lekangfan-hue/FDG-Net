"""Phase 3b: Sample efficiency helpers separating training anchor count N and MC sample count M."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


def min_n_reaching_threshold(
    n_values: Sequence[int],
    scores: Sequence[float],
    threshold: float,
) -> Optional[int]:
    """Return smallest training sample count N whose mean score reaches >= threshold, else None."""
    for n_val, sc in sorted(zip(n_values, scores), key=lambda x: x[0]):
        if np.isfinite(sc) and sc >= threshold:
            return int(n_val)
    return None
