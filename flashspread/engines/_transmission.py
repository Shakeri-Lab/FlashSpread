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
    """The rate ``beta``, a number or a :class:`~flashspread.Schedule`, for each layer.

    Doses of a source are differences of the integral of ``beta`` over time. The kernels
    evaluate it in the same way (``_transmission``), so all devices get the same bits.

    ``table`` holds ``3 * 2**depth`` numbers per layer for the kernels: when each segment
    starts, its rate, and the integral up to its start. Unused places start at infinity.
    ``depth`` is zero, and there is no table, for a single layer with a constant rate.
    """

    def __init__(self, betas: list, device: torch.device):
        self.beta, self.depth, self.end, self.layers = 0.0, 0, math.inf, len(betas)
        self.table = torch.zeros(3, dtype=torch.float32, device=device)
        if self.layers == 1 and not isinstance(betas[0], Schedule):
            self.beta = self.largest = float(np.float32(betas[0]))
            return
        parts = []
        for beta in betas:
            if not isinstance(beta, Schedule):
                beta = Schedule([0.0], [beta])
            starts, rates, end = beta.segments(1 << _MAX_DEPTH)
            rates = rates.astype(np.float32)
            totals = np.zeros_like(rates)
            for i, step in enumerate(np.diff(starts)):
                totals[i + 1] = totals[i] + rates[i] * step
            parts.append((starts, rates, totals))
            self.end = min(self.end, end)
        self.largest = max(float(rates.max()) for _, rates, _ in parts)
        self.depth = max(1, math.ceil(math.log2(max(starts.size for starts, _, _ in parts))))
        table = np.zeros((self.layers, 3, 1 << self.depth), dtype=np.float32)
        table[:, 0] = np.inf
        for layer, part in enumerate(parts):
            table[layer, :, : part[0].size] = part
        self.table = torch.from_numpy(table.reshape(-1)).to(device)
        self._parts = [[torch.from_numpy(array).to(device) for array in part] for part in parts]

    def _of_layer(self, when: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        starts, rates, totals = self._parts[layer]
        # The last segment that starts before.
        segment = (torch.searchsorted(starts, when) - 1).clamp_min_(0)
        rate = rates[segment]
        return totals[segment] + rate * (when - starts[segment]), rate

    def __call__(self, when: torch.Tensor):
        """Integral of the rate from time zero to ``when``, and the rate just before.

        With layers, both have one more dimension for them at the end.
        """
        if not self.depth:
            return self.beta * when, self.beta
        if self.layers == 1:
            return self._of_layer(when, 0)
        pairs = [self._of_layer(when, layer) for layer in range(self.layers)]
        return tuple(torch.stack(values, dim=-1) for values in zip(*pairs))
