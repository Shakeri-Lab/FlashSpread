"""Triton kernels for fixed-step SEIR.

One step launches two kernels:

1. ``_fixed_step_dose_kernel`` writes the infectious dose each node has put out by four
   times: the start of the step, one and two thirds of the way through, and the end.
2. ``_fixed_step_expose_kernel`` sums those doses over the incoming edges of susceptible
   nodes and writes the event times of the nodes whose threshold is reached.

Neither draws random numbers, and no program reads what another program of the same
launch writes, so the result does not depend on the order in which programs run.
"""

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - depends on the optional GPU stack
    triton = None
    tl = None
    _HAS_TRITON = False

from .flash_renewal_kernel import _erfcx_approx


if _HAS_TRITON:

    @triton.jit
    def _step_bounds(first_step_ptr, step_offset, time_step):
        """Start and end of a step. Adjacent steps agree on the shared bound."""
        step = tl.load(first_step_ptr) + step_offset
        start = step.to(tl.float32) * time_step
        stop = (step + 1).to(tl.float32) * time_step
        return start, stop

    @triton.jit
    def _lognormal_cumulative_hazard(age, mu, sigma):
        """``-log(P(T > age))`` for a log-normal holding time ``T``, in fp32."""
        sqrt_2: tl.constexpr = 1.4142135623730951
        log_2: tl.constexpr = 0.6931471805599453
        z = (tl.log(tl.maximum(age, 1e-30)) - mu) / (sigma * sqrt_2)
        # Past the median, 1 - erf(z) cancels, so use erfc(z) = exp(-z^2) * erfcx(z).
        late = log_2 + z * z - tl.log(_erfcx_approx(z))
        early = -tl.log(0.5 * (1.0 - tl.math.erf(z)))
        return tl.where(age > 0.0, tl.where(z > 0.0, late, early), 0.0)

    @triton.jit(do_not_specialize=("step_offset",))
    def _fixed_step_dose_kernel(
        infectious_at_ptr,
        recovered_at_ptr,
        dose_ptr,
        first_step_ptr,
        step_offset,
        time_step,
        beta,
        mu,
        sigma,
        N,
        AGE_DEPENDENT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Dose put out by each node by the four bounds of the step, as ``[N, 4]``."""
        node = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = node < N
        bound = tl.arange(0, 4)
        start, stop = _step_bounds(first_step_ptr, step_offset, time_step)
        when = tl.where(bound < 3, start + bound * (time_step / 3.0), stop)

        begin = tl.load(infectious_at_ptr + node, mask=mask, other=0.0)
        end = tl.load(recovered_at_ptr + node, mask=mask, other=0.0)
        dose = tl.minimum(end[:, None], when[None, :]) - begin[:, None]
        dose = tl.maximum(dose, 0.0)
        if AGE_DEPENDENT:
            dose = _lognormal_cumulative_hazard(dose, mu, sigma)
        offset = node.to(tl.int64)[:, None] * 4 + bound[None, :]
        tl.store(dose_ptr + offset, beta * dose, mask=mask[:, None])

    @triton.jit(do_not_specialize=("step_offset",))
    def _fixed_step_expose_kernel(
        row_ptr_ptr,
        col_ind_ptr,
        weights_ptr,
        dose_ptr,
        threshold_ptr,
        latent_ptr,
        infectious_ptr,
        infected_at_ptr,
        infectious_at_ptr,
        recovered_at_ptr,
        first_step_ptr,
        step_offset,
        time_step,
        N,
        HAS_WEIGHTS: tl.constexpr,
        NODES_PER_BLOCK: tl.constexpr,
        LANES_PER_NODE: tl.constexpr,
    ):
        """Infect the susceptible nodes whose received dose reaches their threshold."""
        node = tl.program_id(0) * NODES_PER_BLOCK + tl.arange(0, NODES_PER_BLOCK)
        lane = tl.arange(0, LANES_PER_NODE)
        bound = tl.arange(0, 4)
        mask = node < N
        infected_at = tl.load(infected_at_ptr + node, mask=mask, other=0.0)
        susceptible = mask & (infected_at == float("inf"))

        # Sum the four doses of each in-neighbor, LANES_PER_NODE edges at a time.
        edge = tl.load(row_ptr_ptr + node, mask=susceptible, other=0)
        left = tl.load(row_ptr_ptr + node + 1, mask=susceptible, other=0) - edge
        received = tl.zeros([NODES_PER_BLOCK, 4], dtype=tl.float32)
        most_left = tl.max(left, axis=0)
        while most_left > 0:
            active = lane[None, :] < left[:, None]
            position = edge[:, None] + lane[None, :]
            source = tl.load(col_ind_ptr + position, mask=active, other=0)
            dose = tl.load(
                dose_ptr + source.to(tl.int64)[:, :, None] * 4 + bound[None, None, :],
                mask=active[:, :, None],
                other=0.0,
            )
            if HAS_WEIGHTS:
                weight = tl.load(weights_ptr + position, mask=active, other=0.0)
                dose = dose * weight.to(tl.float32)[:, :, None]
            received += tl.sum(dose, axis=1)
            edge += LANES_PER_NODE
            left -= LANES_PER_NODE
            most_left = tl.max(left, axis=0)

        # Received doses do not decrease from one bound to the next. Interpolate between
        # the two around the threshold; see RenewalEngineFixedStep._interpolate.
        threshold = tl.load(threshold_ptr + node, mask=susceptible, other=float("inf"))
        below = received < threshold[:, None]
        passed = tl.sum(below.to(tl.int32), axis=1)
        infected = passed < 4
        lower = tl.max(tl.where(below, received, 0.0), axis=1)
        upper = tl.min(tl.where(below, float("inf"), received), axis=1)
        thirds = passed - 1 + (threshold - lower) / (upper - lower)
        start, stop = _step_bounds(first_step_ptr, step_offset, time_step)
        earliest = start + tl.maximum(time_step * 2.0**-12, start * 2.0**-22)
        moment = start + (time_step / 3.0) * thirds
        moment = tl.minimum(tl.maximum(moment, earliest), stop)

        onset = moment + tl.load(latent_ptr + node, mask=infected, other=0.0)
        recovery = onset + tl.load(infectious_ptr + node, mask=infected, other=0.0)
        tl.store(infected_at_ptr + node, moment, mask=infected)
        tl.store(infectious_at_ptr + node, onset, mask=infected)
        tl.store(recovered_at_ptr + node, recovery, mask=infected)
