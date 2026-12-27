"""The transmission rate over time and its running integral, in single fp32 operations."""

from __future__ import annotations

import math

import numpy as np
import torch

from ..models.policies import Schedule

# Segments of a repeating schedule that are written out, enough for 157 years of weeks with
# two different parts.
_MAX_DEPTH = 14


class Transmission:
    """The rate ``beta``, a number or a :class:`~flashspread.Schedule`.

    Doses of a source are differences of the integral of ``beta`` over time. The kernels
    evaluate it in the same way (``_transmission``), so all devices get the same bits.

    ``table`` holds ``3 * 2**depth`` numbers for the kernels: when each segment starts, its
    rate, and the integral up to its start. Unused places start at infinity.
    """

    def __init__(self, beta, device: torch.device):
        self.beta, self.depth, self.end = 0.0, 0, math.inf
        self.table = torch.zeros(3, dtype=torch.float32, device=device)
        if not isinstance(beta, Schedule):
            self.beta = self.largest = float(np.float32(beta))
            return
        starts, rates, self.end = beta.segments(1 << _MAX_DEPTH)
        rates = rates.astype(np.float32)
        self.largest = float(rates.max())
        totals = np.zeros_like(rates)
        for i, step in enumerate(np.diff(starts)):
            totals[i + 1] = totals[i] + rates[i] * step
        self.depth = max(1, math.ceil(math.log2(starts.size)))
        table = np.zeros((3, 1 << self.depth), dtype=np.float32)
        table[0] = np.inf
        table[:, : starts.size] = starts, rates, totals
        self.table = torch.from_numpy(table.reshape(-1)).to(device)
        self._parts = [torch.from_numpy(part).to(device) for part in (starts, rates, totals)]

    def _segment(self, when: torch.Tensor) -> torch.Tensor:
        """The last segment that starts before ``when``."""
        return (torch.searchsorted(self._parts[0], when) - 1).clamp_min_(0)

    def integral(self, when):
        """Integral of the rate from time zero to ``when``, a tensor or a number."""
        if not isinstance(when, torch.Tensor):
            if not self.depth:
                return float(np.float32(self.beta * when))
            when = torch.tensor([when], dtype=torch.float32, device=self.table.device)
            return float(self.integral(when))
        if not self.depth:
            return self.beta * when
        segment = self._segment(when)
        starts, rates, totals = self._parts
        return totals[segment] + rates[segment] * (when - starts[segment])

    def rate(self, when: torch.Tensor):
        """The rate just before ``when``."""
        return self._parts[1][self._segment(when)] if self.depth else self.beta
