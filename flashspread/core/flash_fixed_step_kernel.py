"""Triton kernels for fixed-step SEIR.

A run starts with two kernels, which do all the drawing:

- ``_fixed_step_draw_kernel`` makes everyone susceptible and draws each node's threshold,
  latent period, and infectious period.
- ``_fixed_step_seed_kernel`` moves random nodes into another compartment.

One step launches two more:

1. ``_fixed_step_dose_kernel`` writes the infectious dose each node has put out by four
   times: the start of the step, one and two thirds of the way through, and the end.
2. ``_fixed_step_expose_kernel`` sums those doses over the incoming edges of susceptible
   nodes and writes the event times of the nodes whose threshold is reached.

These draw no random numbers, and no program reads what another program of the same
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
from .host_rng import FEISTEL_HALF_ROUNDS

_E2 = 0.13533528323661269189  # exp(-2)

#: Coefficients of ``_ndtri``. Kernels read them from memory, because Triton may round a
#: literal to fp32.
NDTRI_TABLE = (
    1.0 - _E2, 2.50662827463100050242, _E2,
    # |p - 1/2| < 0.36
    -5.99633501014107895267e1, 9.80010754185999661536e1, -5.66762857469070293439e1,
    1.39312609387279679503e1, -1.23916583867381258016e0,
    1.0, 1.95448858338141759834e0, 4.67627912898881538453e0, 8.63602421390890590575e1,
    -2.25462687854119370527e2, 2.00260212380060660359e2, -8.20372256168333339912e1,
    1.59056225126211695515e1, -1.18331621121330003142e0,
    # sqrt(-2 log p) < 8
    4.05544892305962419923e0, 3.15251094599893866154e1, 5.71628192246421288162e1,
    4.40805073893200834700e1, 1.46849561928858024014e1, 2.18663306850790267539e0,
    -1.40256079171354495875e-1, -3.50424626827848203418e-2, -8.57456785154685413611e-4,
    1.0, 1.57799883256466749731e1, 4.53907635128879210584e1, 4.13172038254672030440e1,
    1.50425385692907503408e1, 2.50464946208309415979e0, -1.42182922854787788574e-1,
    -3.80806407691578277194e-2, -9.33259480895457427372e-4,
    # the rest
    3.23774891776946035970e0, 6.91522889068984211695e0, 3.93881025292474443415e0,
    1.33303460815807542389e0, 2.01485389549179081538e-1, 1.23716634817820021358e-2,
    3.01581553508235416007e-4, 2.65806974686737550832e-6, 6.23974539184983293730e-9,
    1.0, 6.02427039364742014255e0, 3.67983563856160859403e0, 1.37702099489081330271e0,
    2.16236993594496635890e-1, 1.34204006088543189037e-2, 3.28014464682127739104e-4,
    2.89247864745380683936e-6, 6.79019408009981274425e-9,
)


if _HAS_TRITON:

    # Kernels can only see global numbers that are Triton constants.
    _HALF_ROUNDS = tl.constexpr(FEISTEL_HALF_ROUNDS)

    # The random numbers are those of ``host_rng``: every device draws the same ones.
    @triton.jit
    def _mix64(word):
        """The SplitMix64 output function on uint64 words."""
        word = (word ^ (word >> 30)) * 0xBF58476D1CE4E5B9
        word = (word ^ (word >> 27)) * 0x94D049BB133111EB
        return word ^ (word >> 31)

    @triton.jit
    def _uniform(word):
        """52-bit midpoint uniform in the open unit interval."""
        return ((_mix64(word) >> 12).to(tl.float64) + 0.5) * 2.0**-52

    @triton.jit
    def _polynomial4(x, c):
        y = ((tl.load(c) * x + tl.load(c + 1)) * x + tl.load(c + 2)) * x + tl.load(c + 3)
        return y * x + tl.load(c + 4)

    @triton.jit
    def _polynomial8(x, c):
        y = ((tl.load(c) * x + tl.load(c + 1)) * x + tl.load(c + 2)) * x + tl.load(c + 3)
        y = ((y * x + tl.load(c + 4)) * x + tl.load(c + 5)) * x + tl.load(c + 6)
        return (y * x + tl.load(c + 7)) * x + tl.load(c + 8)

    @triton.jit
    def _ndtri(p, table):
        """Inverse normal distribution in fp64, as in ``torch.special.ndtri`` (Cephes)."""
        upper = p > tl.load(table)
        y = tl.where(upper, 1.0 - p, p)
        middle = y - 0.5
        square = middle * middle
        ratio = square * _polynomial4(square, table + 3) / _polynomial8(square, table + 8)
        middle = (middle + middle * ratio) * tl.load(table + 1)
        x = tl.sqrt(-2.0 * tl.log(y))
        z = 1.0 / x
        near = z * _polynomial8(z, table + 17) / _polynomial8(z, table + 26)
        far = z * _polynomial8(z, table + 35) / _polynomial8(z, table + 44)
        tail = (x - tl.log(x) / x) - tl.where(x < 8.0, near, far)
        return tl.where(y > tl.load(table + 2), middle, tl.where(upper, tail, -tail))

    @triton.jit
    def _fixed_step_draw_kernel(
        threshold_ptr,
        latent_ptr,
        infectious_ptr,
        infected_at_ptr,
        infectious_at_ptr,
        recovered_at_ptr,
        key_ptr,
        laws_ptr,
        ndtri_table_ptr,
        N,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Make everyone susceptible, with new random numbers."""
        node = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = node < N
        step: tl.constexpr = 0x9E3779B97F4A7C15
        word = node.to(tl.uint64) * 0xD1B54A32D192ED03 + tl.load(key_ptr).to(tl.uint64)

        word += step
        threshold = -tl.log(_uniform(word))
        tl.store(threshold_ptr + node, threshold.to(tl.float32), mask=mask)
        word += step
        normal = _ndtri(_uniform(word), ndtri_table_ptr)
        latent = tl.exp(tl.load(laws_ptr) - tl.load(laws_ptr + 1) * normal)
        tl.store(latent_ptr + node, latent.to(tl.float32), mask=mask)
        word += step
        normal = _ndtri(_uniform(word), ndtri_table_ptr)
        infectious = tl.exp(tl.load(laws_ptr + 2) - tl.load(laws_ptr + 3) * normal)
        tl.store(infectious_ptr + node, infectious.to(tl.float32), mask=mask)

        tl.store(infected_at_ptr + node, float("inf"), mask=mask)
        tl.store(infectious_at_ptr + node, float("inf"), mask=mask)
        tl.store(recovered_at_ptr + node, float("inf"), mask=mask)

    @triton.jit
    def _random_node(position, active, key, num_nodes, low_bits, high_bits):
        """Entry ``position`` of the random node order; see ``host_rng.random_nodes``."""
        increment: tl.constexpr = 0x9E3779B97F4A7C15
        one = tl.full([1], 1, tl.uint64)
        low_mask = (one << low_bits.to(tl.uint64)) - 1
        high_mask = (one << high_bits.to(tl.uint64)) - 1
        node = position.to(tl.uint64)
        outside = active
        while tl.max(outside.to(tl.int32), axis=0) > 0:
            low = node & low_mask
            high = node >> low_bits.to(tl.uint64)
            word = key
            for _ in range(_HALF_ROUNDS // 2):
                word += increment
                high ^= _mix64(low + word) & high_mask
                word += increment
                low ^= _mix64(high + word) & low_mask
            node = tl.where(outside, (high << low_bits.to(tl.uint64)) | low, node)
            outside = outside & (node >= num_nodes.to(tl.uint64))
        return node.to(tl.int32)

    @triton.jit(
        do_not_specialize=("first", "count", "state", "num_nodes", "low_bits", "high_bits")
    )
    def _fixed_step_seed_kernel(
        latent_ptr,
        infectious_ptr,
        infected_at_ptr,
        infectious_at_ptr,
        recovered_at_ptr,
        order_key_ptr,
        first,
        count,
        state,
        num_nodes,
        low_bits,
        high_bits,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Move ``count`` random nodes into ``state`` at time zero."""
        position = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = position < count
        key = tl.load(order_key_ptr).to(tl.uint64)
        node = _random_node(first + position, mask, key, num_nodes, low_bits, high_bits)
        never = tl.full([BLOCK_SIZE], float("inf"), tl.float32)
        latent = tl.load(latent_ptr + node, mask=mask, other=0.0)
        infectious = tl.load(infectious_ptr + node, mask=mask, other=0.0)
        onset = tl.where(state == 1, latent, 0.0)
        recovery = tl.where(state <= 2, onset + infectious, 0.0)
        tl.store(infected_at_ptr + node, tl.where(state > 0, 0.0, never), mask=mask)
        tl.store(infectious_at_ptr + node, tl.where(state > 0, onset, never), mask=mask)
        tl.store(recovered_at_ptr + node, tl.where(state > 0, recovery, never), mask=mask)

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
