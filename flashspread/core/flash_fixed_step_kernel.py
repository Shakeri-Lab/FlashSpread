"""Triton kernels for fixed-step SEIR, one run or many side by side.

``engines/renewal_fixed_step.py`` describes the scheme. Arrays hold one entry per node and
run, ``node * num_runs + run``. A run starts with two kernels, which do all the drawing:

- ``_fixed_step_draw_kernel`` makes everyone susceptible and draws each node's threshold,
  latent period, and infectious period.
- ``_fixed_step_seed_kernel`` moves random nodes into another compartment.

Every step launches the next two, and large problems the third:

- ``_fixed_step_commit_kernel`` updates when each source is infectious and writes the dose it
  has put out by the end of the step.
- ``_fixed_step_screen_kernel`` adds up the doses along the edges of each susceptible node and
  finds the nodes that reach their threshold. It then either solves for their infection times
  or puts the nodes on a list.
- ``_fixed_step_solve_kernel`` works through that list.

If the transmission rate changes over time, windows and doses are values of its running
integral. The kernels look them up in a table of ``3 * 2**DEPTH`` fp32 numbers: when each segment
of the schedule starts, its rate, and the integral up to its start. ``DEPTH`` is zero for a
constant rate.

With several layers of contacts, a source has a window and a dose for each, one after the other,
and the table is repeated for each layer. The source of an edge is given as
``source * LAYERS + layer``, so adding up doses takes no more work than with one layer.

Without a latent period, steps are repeated until no infection time changes. After each pass,
``_fixed_step_settle_kernel`` moves on to the next step if that is so.

If immunity wanes, ``_fixed_step_renew_kernel`` begins every step. It makes nodes susceptible
again and draws the random numbers of their next infection. The screen kernel then works out
the dose that they had received by the time their immunity ended, and counts from there.

``_fixed_step_count_kernel`` counts the nodes past each transition at any number of times.

No program reads what another program of the same launch writes, so the order in which
programs run does not matter. These kernels must be compiled without fused multiply-add
(``enable_fp_fusion=False``) and divide with ``div_rn``: then every operation on fp32 numbers
gives the bits that the PyTorch engine gives.
"""

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - depends on the optional GPU stack
    triton = None
    tl = None
    _HAS_TRITON = False

from .flash_renewal_kernel import _erfcx_approx, _lognormal_hazard_triton
from .host_rng import FEISTEL_HALF_ROUNDS
from ..models.holding_times import CELLS_PER_UNIT, NUM_CELLS, TABLE_END

#: Integer steps per unit of dose, and the most that one edge can count for.
DOSE_UNITS = 2.0**22
MAX_DOSE = 256.0
#: Rounds of Newton's method and bisection, more than any solution takes.
MAX_ROUNDS = 24
#: Most passes over a step that is repeated.
MAX_PASSES = 64
#: Most layers of contacts.
MAX_LAYERS = 8
#: Threshold of nodes that cannot be infected.
NEVER = 2**31 - 1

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
    _DOSE_UNITS = tl.constexpr(DOSE_UNITS)
    _DOSE_UNIT = tl.constexpr(1.0 / DOSE_UNITS)
    _MAX_DOSE = tl.constexpr(MAX_DOSE)
    _MAX_ROUNDS = tl.constexpr(MAX_ROUNDS)
    _MAX_PASSES = tl.constexpr(MAX_PASSES)
    _NEVER = tl.constexpr(NEVER)
    _TABLE_END = tl.constexpr(TABLE_END)
    _CELLS_PER_UNIT = tl.constexpr(CELLS_PER_UNIT)
    _LAST_CELL = tl.constexpr(NUM_CELLS - 1)
    _FP32_MAX = tl.constexpr(3.4028234663852886e38)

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
    def _holding_time(normal, law_ptr, table_ptr, TABLE: tl.constexpr):
        """Holding times that belong to these normal deviates; see ``models.holding_times``."""
        if TABLE:
            place = (normal + _TABLE_END) * _CELLS_PER_UNIT
            cell = tl.minimum(tl.maximum(tl.floor(place), 0.0), _LAST_CELL)
            rest = tl.minimum(tl.maximum(place - cell, 0.0), 1.0)
            table_ptr += cell.to(tl.int32) * 4
            logarithm = tl.load(table_ptr + 3) * rest + tl.load(table_ptr + 2)
            logarithm = (logarithm * rest + tl.load(table_ptr + 1)) * rest + tl.load(table_ptr)
        else:
            logarithm = tl.load(law_ptr) - tl.load(law_ptr + 1) * normal
        return tl.exp(logarithm).to(tl.float32)

    @triton.jit
    def _fixed_step_draw_kernel(
        threshold_ptr,
        latent_ptr,
        infectious_ptr,
        infected_at_ptr,
        step_ptr,
        origin_ptr,
        key_ptr,
        laws_ptr,
        latent_table_ptr,
        infectious_table_ptr,
        ndtri_table_ptr,
        numbers_ptr,
        num_entries,
        num_runs,
        LATENT_TABLE: tl.constexpr,
        INFECTIOUS_TABLE: tl.constexpr,
        REORDERED: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Return to time zero, with everyone susceptible and new random numbers.

        The random numbers belong to a node's number, wherever the node is stored.
        """
        entry = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = entry < num_entries
        node = entry // num_runs
        key = tl.load(key_ptr + (entry - node * num_runs), mask=mask, other=0)
        if REORDERED:
            node = tl.load(numbers_ptr + node, mask=mask, other=0)
        step: tl.constexpr = 0x9E3779B97F4A7C15
        word = node.to(tl.uint64) * 0xD1B54A32D192ED03 + key.to(tl.uint64)

        word += step
        threshold = tl.ceil(-tl.log(_uniform(word)) * _DOSE_UNITS)
        tl.store(threshold_ptr + entry, threshold.to(tl.int32), mask=mask)
        word += step
        normal = _ndtri(_uniform(word), ndtri_table_ptr)
        latent = _holding_time(normal, laws_ptr, latent_table_ptr, LATENT_TABLE)
        tl.store(latent_ptr + entry, latent, mask=mask)
        word += step
        normal = _ndtri(_uniform(word), ndtri_table_ptr)
        infectious = _holding_time(
            normal, laws_ptr + 2, infectious_table_ptr, INFECTIOUS_TABLE
        )
        tl.store(infectious_ptr + entry, infectious, mask=mask)
        tl.store(infected_at_ptr + entry, float("inf"), mask=mask)
        if tl.program_id(0) == 0:
            tl.store(step_ptr, 0)
            tl.store(origin_ptr, 0.0)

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
        threshold_ptr,
        latent_ptr,
        infectious_ptr,
        infected_at_ptr,
        order_key_ptr,
        places_ptr,
        first,
        count,
        state,
        num_nodes,
        num_runs,
        low_bits,
        high_bits,
        REORDERED: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Move ``count`` random nodes of every run into ``state`` at time zero."""
        run = tl.program_id(1)
        position = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = position < count
        key = tl.load(order_key_ptr + run).to(tl.uint64)
        node = _random_node(first + position, mask, key, num_nodes, low_bits, high_bits)
        if REORDERED:
            node = tl.load(places_ptr + node, mask=mask, other=0)
        entry = node * num_runs + run
        infected = tl.where(state >= 1, mask, False)
        tl.store(infected_at_ptr + entry, 0.0, mask=infected)
        tl.store(threshold_ptr + entry, 0, mask=infected)
        # A node placed in I or R has spent no time in the compartments before.
        tl.store(latent_ptr + entry, 0.0, mask=tl.where(state >= 2, mask, False))
        tl.store(infectious_ptr + entry, 0.0, mask=tl.where(state >= 3, mask, False))

    @triton.jit
    def _earliest(time_step, back):
        """The first time after ``back`` that events can have."""
        return back + tl.maximum(time_step * 2.0**-12, back * 2.0**-22)

    @triton.jit
    def _tolerance(time_step, stop):
        """How accurate infection times are in a step that ends at ``stop``."""
        return tl.maximum(time_step * 2.0**-13, stop * 2.0**-22)

    @triton.jit
    def _settled(moment, before, time_step, stop, REPEATS: tl.constexpr):
        """New infection times, or the ones before if the solver cannot tell them apart."""
        if REPEATS:
            close = tl.abs(moment - before) <= 2.0 * _tolerance(time_step, stop)
            moment = tl.where(close, before, moment)
        return moment

    @triton.jit
    def _bound(step, origin, time_step):
        """Start of a step. Adjacent steps agree on the bound they share."""
        return origin + step.to(tl.float32) * time_step

    @triton.jit
    def _transmission(when, beta, schedule_ptr, DEPTH: tl.constexpr):
        """Integral of the transmission rate up to ``when``, and the rate just before it."""
        if DEPTH == 0:
            total = beta * when
            rate = tl.zeros(when.shape, dtype=tl.float32) + beta
        else:
            size: tl.constexpr = 1 << DEPTH
            segment = tl.zeros(when.shape, dtype=tl.int32)
            half = size // 2
            for _ in range(DEPTH):  # the last segment that starts before
                starts = tl.load(schedule_ptr + segment + half)
                segment = tl.where(starts < when, segment + half, segment)
                half = half // 2
            rate = tl.load(schedule_ptr + size + segment)
            total = tl.load(schedule_ptr + 2 * size + segment)
            total = total + rate * (when - tl.load(schedule_ptr + segment))
        return total, rate

    @triton.jit
    def _to_units(dose):
        """Round doses to integers."""
        dose = tl.minimum(tl.maximum(dose, 0.0), _MAX_DOSE)
        return tl.floor(dose * _DOSE_UNITS + 0.5).to(tl.int32)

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

    @triton.jit
    def _emitted(begin, end, already, when, beta, mu, sigma, AGE_DEPENDENT: tl.constexpr,
                 WANING: tl.constexpr):
        """Dose put out by time ``when`` by sources with these windows.

        ``already`` is a dose to leave out, or if immunity wanes, one to add.
        """
        lasted = tl.minimum(end, when) - begin
        if AGE_DEPENDENT:
            lasted = beta * _lognormal_cumulative_hazard(lasted, mu, sigma) - already
        dose = tl.maximum(lasted, 0.0)
        if WANING:
            dose = already + dose
        return dose

    @triton.jit(do_not_specialize=("step_offset",))
    def _fixed_step_commit_kernel(
        infected_at_ptr,
        latent_ptr,
        infectious_ptr,
        isolated_ptr,
        window_ptr,
        dose_ptr,
        counter_ptr,
        step_ptr,
        origin_ptr,
        schedule_ptr,
        step_offset,
        time_step,
        beta,
        mu,
        sigma,
        until,
        isolation_start,
        num_entries,
        num_runs,
        HAS_WEIGHTS: tl.constexpr,
        AGE_DEPENDENT: tl.constexpr,
        WANING: tl.constexpr,
        DEPTH: tl.constexpr,
        LAYERS: tl.constexpr,
        ISOLATING: tl.constexpr,
        UNTIL: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """When each source is infectious, and its dose by the end of the step.

        With ``UNTIL``, the dose is that up to "a time" given by ``until``, or in "the end".
        ``ISOLATING`` has a bit for each layer in which isolation ends transmission.

        A source whose dose before the step has changed is marked: its dose is stored with
        inverted bits as an integer, or with a minus sign as a floating-point number.
        """
        entry = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = entry < num_entries
        step = tl.load(step_ptr) + step_offset
        origin = tl.load(origin_ptr)
        start = _bound(step, origin, time_step)
        when = _bound(step + 1, origin, time_step)

        # Only infection times of the last two steps can have changed.
        infected_at = tl.load(infected_at_ptr + entry, mask=mask, other=float("inf"))
        before = _bound(tl.maximum(step - 2, 0), origin, time_step)
        recent = tl.where(step == 0, True, infected_at >= before)
        known = mask & recent & (infected_at < float("inf"))
        turns = infected_at + tl.load(latent_ptr + entry, mask=known, other=0.0)
        recovers = turns + tl.load(infectious_ptr + entry, mask=known, other=0.0)
        isolates = recovers
        if ISOLATING != 0:
            isolates = turns + tl.load(isolated_ptr + entry, mask=known, other=0.0)
            isolates = tl.minimum(recovers, tl.maximum(isolates, isolation_start))
        all_entries = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        start = all_entries + start
        when = all_entries + when
        if UNTIL == "a time":
            when = all_entries + until

        size: tl.constexpr = 3 if AGE_DEPENDENT or WANING else 2
        for layer in tl.static_range(LAYERS):
            place = entry
            if LAYERS > 1:
                node = entry // num_runs
                place = (node * LAYERS + layer) * num_runs + (entry - node * num_runs)
            window = window_ptr + place * size
            old_begin = tl.load(window, mask=mask, other=float("inf"))
            old_end = tl.load(window + 1, mask=mask, other=float("inf"))
            begin = turns
            end = recovers
            if (ISOLATING >> layer) % 2 == 1:
                end = isolates
            already = all_entries
            first = start
            last = when
            if AGE_DEPENDENT:
                age = tl.minimum(end, origin) - begin
                already = beta * _lognormal_cumulative_hazard(age, mu, sigma)
                already = tl.where(known, already, 0.0)
                old = tl.load(window + 2, mask=mask, other=0.0)
                already = tl.where(recent, already, old)
                tl.store(window + 2, already, mask=mask & recent)
            else:
                table = schedule_ptr + layer * 3 * (1 << DEPTH)
                begin, _ = _transmission(tl.maximum(begin, origin), beta, table, DEPTH)
                end, _ = _transmission(tl.maximum(end, origin), beta, table, DEPTH)
                first, _ = _transmission(first, beta, table, DEPTH)
                last, _ = _transmission(last, beta, table, DEPTH)
            if WANING:  # the dose of earlier infections
                already = tl.load(window + 2, mask=mask, other=0.0)
            begin = tl.where(recent, tl.where(known, begin, float("inf")), old_begin)
            end = tl.where(recent, tl.where(known, end, float("inf")), old_end)
            moved = mask & ((begin != old_begin) | (end != old_end))
            tl.store(window, begin, mask=moved)
            tl.store(window + 1, end, mask=moved)

            if UNTIL == "the end":  # The largest number: susceptible nodes give nothing.
                last = all_entries + _FP32_MAX
            dose = _emitted(begin, end, already, last, beta, mu, sigma, AGE_DEPENDENT, WANING)
            marked = (begin != old_begin) & (tl.minimum(begin, old_begin) < first)
            if HAS_WEIGHTS:
                tl.store(dose_ptr + place, tl.where(marked, -dose, dose), mask=mask)
            else:
                units = _to_units(dose)
                tl.store(dose_ptr + place, tl.where(marked, ~units, units), mask=mask)
        if tl.program_id(0) == 0:
            tl.store(counter_ptr, 0)
            tl.store(counter_ptr + 1, 0)

    @triton.jit
    def _load_sources(
        position,
        left,
        run,
        num_runs,
        source_ptr,
        weight_ptr,
        window_ptr,
        HAS_WEIGHTS: tl.constexpr,
        AGE_DEPENDENT: tl.constexpr,
        WANING: tl.constexpr,
        LAYERS: tl.constexpr,
        NODES: tl.constexpr,
        EDGES: tl.constexpr,
        RUNS: tl.constexpr,
    ):
        """Weights and windows of the next sources of each node, as ``[node, edge, run]``.

        And the layers of these edges, as ``[node, edge]``.
        """
        lane = tl.arange(0, EDGES)
        here = lane[None, :] < left[:, None]
        position = position[:, None] + lane[None, :]
        source = tl.load(source_ptr + position, mask=here, other=0)
        weight = tl.full([NODES, EDGES], 1.0, tl.float32)
        if HAS_WEIGHTS:
            weight = tl.load(weight_ptr + position, mask=here, other=0.0).to(tl.float32)
        size: tl.constexpr = 3 if AGE_DEPENDENT or WANING else 2
        window_ptr += (source[:, :, None] * num_runs + run) * size
        here = here[:, :, None]
        begin = tl.load(window_ptr, mask=here, other=float("inf"))
        end = tl.load(window_ptr + 1, mask=here, other=float("inf"))
        already = tl.zeros([NODES, EDGES, RUNS], dtype=tl.float32)
        if AGE_DEPENDENT or WANING:
            already = tl.load(window_ptr + 2, mask=here, other=0.0)
        return weight[:, :, None], begin, end, already, source % LAYERS

    @triton.jit
    def _received(
        moment,
        scaled,
        present,
        weight,
        begin,
        end,
        already,
        layer,
        beta,
        mu,
        sigma,
        rate_scale,
        HAS_WEIGHTS: tl.constexpr,
        AGE_DEPENDENT: tl.constexpr,
        WANING: tl.constexpr,
        LAYERS: tl.constexpr,
    ):
        """Dose received from these sources by ``moment``, and the rate just before it.

        ``scaled`` and ``present`` are what :func:`_transmission` gives for ``moment``, with
        one more dimension in the middle if there are layers.
        """
        when = moment[:, None, :]
        if LAYERS == 1:
            scaled = when if AGE_DEPENDENT else scaled[:, None, :]
            rate = present[:, None, :]
        else:  # Pick each edge's layer.
            slots: tl.constexpr = 2 if LAYERS <= 2 else 4 if LAYERS <= 4 else 8
            here = layer[:, :, None, None] == tl.arange(0, slots)[None, None, :, None]
            scaled = tl.sum(tl.where(here, scaled[:, None, :, :], 0.0), axis=2)
            rate = tl.sum(tl.where(here, present[:, None, :, :], 0.0), axis=2)
        dose = _emitted(begin, end, already, scaled, beta, mu, sigma, AGE_DEPENDENT, WANING)
        acting = (begin < scaled) & (end >= scaled)
        if (HAS_WEIGHTS or AGE_DEPENDENT) or LAYERS > 1:
            if AGE_DEPENDENT:
                rate = beta * _lognormal_hazard_triton(when - begin, mu, sigma)
            if HAS_WEIGHTS:
                dose = weight * dose
                rate = weight * rate
            share = tl.minimum(rate * rate_scale, 1.0)
            count = tl.where(acting, tl.floor(share * 2.0**30 + 0.5).to(tl.int32), 0)
        else:
            count = acting.to(tl.int32)
        received = tl.sum(_to_units(dose).to(tl.int64), axis=1)
        return received, tl.sum(count.to(tl.int64), axis=1)

    @triton.jit
    def _received_by(
        moment,
        first,
        left,
        run,
        num_runs,
        source_ptr,
        weight_ptr,
        window_ptr,
        schedule_ptr,
        beta,
        mu,
        sigma,
        rate_scale,
        HAS_WEIGHTS: tl.constexpr,
        AGE_DEPENDENT: tl.constexpr,
        WANING: tl.constexpr,
        DEPTH: tl.constexpr,
        LAYERS: tl.constexpr,
        NODES: tl.constexpr,
        EDGES: tl.constexpr,
        RUNS: tl.constexpr,
    ):
        """Dose received by each node by its own ``moment``, from its ``left`` sources."""
        if LAYERS == 1:
            scaled, present = _transmission(moment, beta, schedule_ptr, DEPTH)
        else:
            slots: tl.constexpr = 2 if LAYERS <= 2 else 4 if LAYERS <= 4 else 8
            each = moment[:, None, :] + tl.zeros([NODES, slots, RUNS], dtype=tl.float32)
            table = tl.minimum(tl.arange(0, slots), LAYERS - 1) * (3 * (1 << DEPTH))
            table = schedule_ptr + table[None, :, None]
            scaled, present = _transmission(each, beta, table, DEPTH)
        total = tl.zeros([NODES, RUNS], dtype=tl.int64)
        position = first
        most = tl.max(left, axis=0)
        while most > 0:
            weight, begin, end, already, layer = _load_sources(
                position, left, run, num_runs, source_ptr, weight_ptr, window_ptr,
                HAS_WEIGHTS, AGE_DEPENDENT, WANING, LAYERS, NODES, EDGES, RUNS,
            )
            received, _ = _received(
                moment, scaled, present, weight, begin, end, already, layer, beta, mu, sigma,
                rate_scale, HAS_WEIGHTS, AGE_DEPENDENT, WANING, LAYERS,
            )
            total += received
            position += EDGES
            left -= EDGES
            most -= EDGES
        return total

    @triton.jit
    def _solve_times(
        first,
        degree,
        run,
        unsolved,
        threshold,
        back,
        stop,
        num_runs,
        source_ptr,
        weight_ptr,
        window_ptr,
        schedule_ptr,
        time_step,
        beta,
        mu,
        sigma,
        rate_unit,
        rate_scale,
        HAS_WEIGHTS: tl.constexpr,
        AGE_DEPENDENT: tl.constexpr,
        WANING: tl.constexpr,
        DEPTH: tl.constexpr,
        LAYERS: tl.constexpr,
        NODES: tl.constexpr,
        EDGES: tl.constexpr,
        RUNS: tl.constexpr,
    ):
        """When the dose received reaches the threshold, a time after ``back`` up to ``stop``.

        ``RenewalEngineFixedStep._solve`` does the same. The first ``EDGES`` sources of a
        node stay in registers between rounds.
        """
        # Tiles need a power of two.
        slots: tl.constexpr = 2 if LAYERS <= 2 else 4 if LAYERS <= 4 else 8
        tolerance = _tolerance(time_step, stop)
        earliest = _earliest(time_step, back)
        wanted = tl.max(unsolved.to(tl.int32), axis=1) > 0
        left = tl.where(wanted, degree, 0)
        most = tl.max(left, axis=0)
        weight, begin, end, already, layer = _load_sources(
            first, left, run, num_runs, source_ptr, weight_ptr, window_ptr,
            HAS_WEIGHTS, AGE_DEPENDENT, WANING, LAYERS, NODES, EDGES, RUNS,
        )
        moment = tl.zeros([NODES, RUNS], dtype=tl.float32) + stop
        low = tl.zeros([NODES, RUNS], dtype=tl.float32) + back
        high = moment
        rounds = 0
        busy = tl.max(wanted.to(tl.int32), axis=0)
        while (busy > 0) & (rounds < _MAX_ROUNDS):
            if LAYERS == 1:
                scaled, present = _transmission(moment, beta, schedule_ptr, DEPTH)
            else:
                each = moment[:, None, :] + tl.zeros([NODES, slots, RUNS], dtype=tl.float32)
                table = tl.minimum(tl.arange(0, slots), LAYERS - 1) * (3 * (1 << DEPTH))
                table = schedule_ptr + table[None, :, None]
                scaled, present = _transmission(each, beta, table, DEPTH)
            received, count = _received(
                moment, scaled, present, weight, begin, end, already, layer, beta, mu, sigma,
                rate_scale, HAS_WEIGHTS, AGE_DEPENDENT, WANING, LAYERS,
            )
            position = first + EDGES
            rest = left - EDGES
            more = most - EDGES
            while more > 0:
                next_weight, next_begin, next_end, next_already, next_layer = _load_sources(
                    position, rest, run, num_runs, source_ptr, weight_ptr, window_ptr,
                    HAS_WEIGHTS, AGE_DEPENDENT, WANING, LAYERS, NODES, EDGES, RUNS,
                )
                next_received, next_count = _received(
                    moment, scaled, present, next_weight, next_begin, next_end, next_already,
                    next_layer, beta, mu, sigma, rate_scale, HAS_WEIGHTS, AGE_DEPENDENT, WANING, LAYERS,
                )
                received += next_received
                count += next_count
                position += EDGES
                rest -= EDGES
                more -= EDGES

            gap = (threshold.to(tl.int64) - received).to(tl.float32) * _DOSE_UNIT
            if (HAS_WEIGHTS or AGE_DEPENDENT) or LAYERS > 1:
                rate = rate_unit * (count.to(tl.float32) * 2.0**-30)
            else:
                rate = present * count.to(tl.float32)
            low = tl.where(gap > 0.0, moment, low)
            high = tl.where(gap > 0.0, high, moment)
            guess = moment + tl.math.div_rn(gap, rate)
            close = (rate > 0.0) & (tl.abs(gap) <= tl.maximum(tolerance * rate, _DOSE_UNIT))
            inside = (rate > 0.0) & (guess > low + tolerance) & (guess < high - tolerance)
            guess = tl.where(
                close,
                tl.minimum(tl.maximum(guess, low), high),
                tl.where(inside, guess, 0.5 * (low + high)),
            )
            moment = tl.where(unsolved, guess, moment)
            unsolved = unsolved & ~close & (high - low > tolerance)
            busy = tl.max(tl.max(unsolved.to(tl.int32), axis=1), axis=0)
            rounds += 1
        return tl.minimum(tl.maximum(moment, earliest), stop)

    @triton.jit(do_not_specialize=("step_offset", "first_node"))
    def _fixed_step_screen_kernel(
        row_ptr,
        source_ptr,
        weight_ptr,
        dose_ptr,
        window_ptr,
        threshold_ptr,
        since_ptr,
        base_ptr,
        infected_at_ptr,
        list_ptr,
        counter_ptr,
        step_ptr,
        origin_ptr,
        schedule_ptr,
        step_offset,
        time_step,
        beta,
        mu,
        sigma,
        rate_unit,
        rate_scale,
        until,
        first_node,
        num_nodes,
        num_runs,
        HAS_WEIGHTS: tl.constexpr,
        AGE_DEPENDENT: tl.constexpr,
        WANING: tl.constexpr,
        DEPTH: tl.constexpr,
        LAYERS: tl.constexpr,
        REPEATS: tl.constexpr,
        THEN: tl.constexpr,
        NODES: tl.constexpr,
        EDGES: tl.constexpr,
        RUNS: tl.constexpr,
    ):
        """Find the nodes that reach their threshold by the end of the step.

        ``THEN`` says what to do with them: "solve" for their infection times, "list" them,
        or only "count" them. With "remain", store what is left of each threshold. A program reads ``EDGES`` edges at a time of ``NODES`` nodes,
        starting from ``first_node``, for ``RUNS`` runs.
        """
        offset = tl.program_id(0) * NODES + tl.arange(0, NODES)
        node = first_node + offset
        run = tl.program_id(1) * RUNS + tl.arange(0, RUNS)
        mask = (offset < num_nodes)[:, None] & (run < num_runs)[None, :]
        entry = node[:, None] * num_runs + run[None, :]
        step = tl.load(step_ptr) + step_offset
        origin = tl.load(origin_ptr)
        back = _bound(tl.maximum(step - 1, 0), origin, time_step)
        start = _bound(step, origin, time_step)
        stop = _bound(step + 1, origin, time_step)

        # Nodes infected in the previous step matter only if a source has changed since.
        infected_at = tl.load(infected_at_ptr + entry, mask=mask, other=0.0)
        susceptible = mask & (infected_at > start)
        wanted = susceptible
        if THEN == "remain":
            wanted = mask & (infected_at == float("inf"))
        elif THEN != "count":
            wanted = mask & (infected_at > back)
        since = infected_at
        if WANING:
            since = tl.load(since_ptr + entry, mask=mask, other=0.0)
            if THEN != "remain":  # Others are immune beyond this step.
                susceptible = susceptible & (since < stop)
                wanted = wanted & (since < stop)
        needed = tl.max(wanted.to(tl.int32), axis=1) > 0
        first = tl.load(row_ptr + node, mask=needed, other=0)
        degree = tl.load(row_ptr + node + 1, mask=needed, other=0) - first

        lane = tl.arange(0, EDGES)
        received = tl.zeros([NODES, RUNS], dtype=tl.int64)
        marks = tl.zeros([NODES, RUNS], dtype=tl.int32)
        position = first
        left = degree
        most = tl.max(left, axis=0)
        while most > 0:
            here = lane[None, :] < left[:, None]
            edge = position[:, None] + lane[None, :]
            source = tl.load(source_ptr + edge, mask=here, other=0)
            dose = tl.load(
                dose_ptr + source[:, :, None] * num_runs + run[None, None, :],
                mask=here[:, :, None] & wanted[:, None, :],
                other=0,
            )
            if HAS_WEIGHTS:
                weight = tl.load(weight_ptr + edge, mask=here, other=0.0).to(tl.float32)
                marked = dose.to(tl.int32, bitcast=True) < 0
                units = _to_units(weight[:, :, None] * tl.abs(dose))
            else:
                marked = dose < 0
                units = dose ^ (dose >> 31)
            received += tl.sum(units.to(tl.int64), axis=1)
            marks += tl.sum(marked.to(tl.int32), axis=1)
            position += EDGES
            left -= EDGES
            most -= EDGES

        threshold = tl.load(threshold_ptr + entry, mask=wanted, other=0)
        dose_needed = threshold.to(tl.int64)
        if WANING:
            base = tl.load(base_ptr + entry, mask=wanted, other=0)
            if THEN == "remain":  # Those who are immune until later begin to count then.
                received = tl.where(since > until, 0, received - base)
            else:
                fresh = wanted & (since > back)
                any_fresh = tl.max(fresh.to(tl.int32), axis=1) > 0
                if tl.max(any_fresh.to(tl.int32), axis=0) > 0:
                    began = _received_by(
                        since, first, tl.where(any_fresh, degree, 0), run[None, None, :],
                        num_runs, source_ptr, weight_ptr, window_ptr, schedule_ptr, beta, mu,
                        sigma, rate_scale, HAS_WEIGHTS, AGE_DEPENDENT, WANING, DEPTH, LAYERS,
                        NODES, EDGES, RUNS,
                    )
                    base = tl.where(fresh, began, base)
                    tl.store(base_ptr + entry, base, mask=fresh)
                dose_needed = dose_needed + base
        reached = (received >= dose_needed) & (threshold < _NEVER)
        if THEN == "remain":
            left_over = tl.maximum(threshold.to(tl.int64) - received, 1).to(tl.int32)
            left_over = tl.where(threshold < _NEVER, left_over, threshold)
            tl.store(threshold_ptr + entry, tl.where(wanted, left_over, 0), mask=mask)
        elif THEN == "count":
            found = tl.sum(tl.sum((susceptible & reached).to(tl.int32), axis=1), axis=0)
            if found > 0:
                tl.atomic_add(counter_ptr, found)
        else:
            again = wanted & ~susceptible & (marks > 0) & (threshold > 0)
            # What looked like an infection may no longer reach the threshold. Those of this
            # step come from an earlier pass over it.
            earlier = susceptible & (infected_at < float("inf"))
            withdrawn = (again | earlier) & ~reached
            tl.store(infected_at_ptr + entry, float("inf"), mask=withdrawn)
            number = tl.sum(tl.sum(withdrawn.to(tl.int32), axis=1), axis=0)
            if number > 0:
                tl.atomic_add(counter_ptr + 1, number)

            solve = (susceptible | again) & reached
            flag = tl.reshape(solve.to(tl.int32), [NODES * RUNS])
            number = tl.sum(flag, axis=0)
            if number > 0:
                if THEN == "solve":
                    moment = _solve_times(
                        first, degree, run[None, None, :], solve, dose_needed, back, stop,
                        num_runs, source_ptr, weight_ptr, window_ptr, schedule_ptr, time_step,
                        beta, mu, sigma, rate_unit, rate_scale, HAS_WEIGHTS, AGE_DEPENDENT, WANING,
                        DEPTH, LAYERS, NODES, EDGES, RUNS,
                    )
                    moment = _settled(moment, infected_at, time_step, stop, REPEATS)
                    tl.store(infected_at_ptr + entry, moment, mask=solve)
                    changed = solve & (moment != infected_at)
                    number = tl.sum(tl.sum(changed.to(tl.int32), axis=1), axis=0)
                    tl.atomic_add(counter_ptr + 1, number)
                else:
                    slot = tl.atomic_add(counter_ptr, number)
                    slot = slot + tl.cumsum(flag, axis=0) - flag
                    entries = tl.reshape(entry, [NODES * RUNS])
                    tl.store(list_ptr + slot, entries, mask=flag > 0)

    @triton.jit(do_not_specialize=("step_offset",))
    def _fixed_step_solve_kernel(
        row_ptr,
        source_ptr,
        weight_ptr,
        window_ptr,
        threshold_ptr,
        since_ptr,
        base_ptr,
        infected_at_ptr,
        list_ptr,
        counter_ptr,
        step_ptr,
        origin_ptr,
        schedule_ptr,
        step_offset,
        time_step,
        beta,
        mu,
        sigma,
        rate_unit,
        rate_scale,
        num_runs,
        HAS_WEIGHTS: tl.constexpr,
        AGE_DEPENDENT: tl.constexpr,
        WANING: tl.constexpr,
        DEPTH: tl.constexpr,
        LAYERS: tl.constexpr,
        REPEATS: tl.constexpr,
        ENTRIES: tl.constexpr,
        EDGES: tl.constexpr,
    ):
        """Solve for the infection times of the listed entries.

        The grid is fixed. A program takes every n-th block of the list, where n is the
        number of programs, and stops at the end of the list.
        """
        listed = tl.load(counter_ptr)
        step = tl.load(step_ptr) + step_offset
        origin = tl.load(origin_ptr)
        back = _bound(tl.maximum(step - 1, 0), origin, time_step)
        stop = _bound(step + 1, origin, time_step)
        block = tl.program_id(0)
        while block * ENTRIES < listed:
            place = block * ENTRIES + tl.arange(0, ENTRIES)
            mask = place < listed
            entry = tl.load(list_ptr + place, mask=mask, other=0)
            node = entry // num_runs
            run = entry - node * num_runs
            first = tl.load(row_ptr + node, mask=mask, other=0)
            degree = tl.load(row_ptr + node + 1, mask=mask, other=0) - first
            threshold = tl.load(threshold_ptr + entry, mask=mask, other=0).to(tl.int64)
            if WANING:
                threshold += tl.load(base_ptr + entry, mask=mask, other=0)
            moment = _solve_times(
                first, degree, run[:, None, None], mask[:, None], threshold[:, None], back,
                stop, num_runs, source_ptr, weight_ptr, window_ptr, schedule_ptr, time_step,
                beta, mu, sigma, rate_unit, rate_scale, HAS_WEIGHTS, AGE_DEPENDENT, WANING, DEPTH,
                LAYERS, ENTRIES, EDGES, 1,
            )
            moment = tl.reshape(moment, [ENTRIES])
            before = tl.load(infected_at_ptr + entry, mask=mask, other=0.0)
            moment = _settled(moment, before, time_step, stop, REPEATS)
            tl.store(infected_at_ptr + entry, moment, mask=mask)
            changed = mask & (moment != before)
            tl.atomic_add(counter_ptr + 1, tl.sum(changed.to(tl.int32), axis=0))
            block += tl.num_programs(0)

    @triton.jit(do_not_specialize=("step_offset",))
    def _fixed_step_renew_kernel(
        threshold_ptr,
        latent_ptr,
        infectious_ptr,
        immune_ptr,
        infected_at_ptr,
        since_ptr,
        renewals_ptr,
        window_ptr,
        key_ptr,
        laws_ptr,
        latent_table_ptr,
        infectious_table_ptr,
        immunity_table_ptr,
        ndtri_table_ptr,
        numbers_ptr,
        step_ptr,
        origin_ptr,
        step_offset,
        time_step,
        num_entries,
        num_runs,
        LATENT_TABLE: tl.constexpr,
        INFECTIOUS_TABLE: tl.constexpr,
        IMMUNITY_TABLE: tl.constexpr,
        REORDERED: tl.constexpr,
        LAYERS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Make nodes susceptible again whose immunity ends in this step.

        ``RenewalEngineFixedStep._renew`` does the same.
        """
        entry = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = entry < num_entries
        step = tl.load(step_ptr) + step_offset
        origin = tl.load(origin_ptr)
        back = _bound(tl.maximum(step - 1, 0), origin, time_step)
        stop = _bound(step + 1, origin, time_step)
        recovered = tl.load(infected_at_ptr + entry, mask=mask, other=float("inf"))
        recovered = recovered + tl.load(latent_ptr + entry, mask=mask, other=0.0)
        recovered = recovered + tl.load(infectious_ptr + entry, mask=mask, other=0.0)
        ends = recovered + tl.load(immune_ptr + entry, mask=mask, other=0.0)
        renewed = mask & (ends <= stop) & (recovered <= back)
        if tl.max(renewed.to(tl.int32), axis=0) > 0:
            # Strictly after ``back``, because the screen kernel counts from there.
            earliest = _earliest(time_step, back)
            tl.store(since_ptr + entry, tl.maximum(ends, earliest), mask=renewed)
            tl.store(infected_at_ptr + entry, float("inf"), mask=renewed)
            node = entry // num_runs
            run = entry - node * num_runs
            for layer in tl.static_range(LAYERS):
                window = window_ptr + ((node * LAYERS + layer) * num_runs + run) * 3
                begin = tl.load(window, mask=renewed, other=0.0)
                end = tl.load(window + 1, mask=renewed, other=0.0)
                past = tl.load(window + 2, mask=renewed, other=0.0)
                tl.store(window + 2, past + (end - begin), mask=renewed)
                tl.store(window, float("inf"), mask=renewed)
                tl.store(window + 1, float("inf"), mask=renewed)

            number = tl.load(renewals_ptr + entry, mask=renewed, other=0) + 1
            tl.store(renewals_ptr + entry, number, mask=renewed)
            key = tl.load(key_ptr + run, mask=renewed, other=0).to(tl.uint64)
            if REORDERED:
                node = tl.load(numbers_ptr + node, mask=renewed, other=0)
            step_word: tl.constexpr = 0x9E3779B97F4A7C15
            key = _mix64(key + number.to(tl.uint64) * step_word)
            word = node.to(tl.uint64) * 0xD1B54A32D192ED03 + key
            normal = _ndtri(_uniform(word), ndtri_table_ptr)
            lasts = _holding_time(normal, laws_ptr + 4, immunity_table_ptr, IMMUNITY_TABLE)
            tl.store(immune_ptr + entry, lasts, mask=renewed)
            word += step_word
            threshold = tl.ceil(-tl.log(_uniform(word)) * _DOSE_UNITS)
            tl.store(threshold_ptr + entry, threshold.to(tl.int32), mask=renewed)
            word += step_word
            normal = _ndtri(_uniform(word), ndtri_table_ptr)
            lasts = _holding_time(normal, laws_ptr, latent_table_ptr, LATENT_TABLE)
            tl.store(latent_ptr + entry, lasts, mask=renewed)
            word += step_word
            normal = _ndtri(_uniform(word), ndtri_table_ptr)
            lasts = _holding_time(normal, laws_ptr + 2, infectious_table_ptr, INFECTIOUS_TABLE)
            tl.store(infectious_ptr + entry, lasts, mask=renewed)

    @triton.jit
    def _fixed_step_settle_kernel(counter_ptr, step_ptr):
        """Go to the next step if the last pass has changed no infection time."""
        passes = tl.load(counter_ptr + 2) + 1
        settled = (tl.load(counter_ptr + 1) == 0) | (passes >= _MAX_PASSES)
        tl.store(step_ptr, tl.load(step_ptr) + settled.to(tl.int32))
        tl.store(counter_ptr + 2, tl.where(settled, 0, passes))

    @triton.jit(do_not_specialize=("num_times",))
    def _fixed_step_count_kernel(
        infected_at_ptr,
        latent_ptr,
        infectious_ptr,
        since_ptr,
        times_ptr,
        reached_ptr,
        num_nodes,
        num_runs,
        num_times,
        WANING: tl.constexpr,
        NODES: tl.constexpr,
        RUNS: tl.constexpr,
        TIMES: tl.constexpr,
    ):
        """Add up the nodes that have entered E, I, and R by each time: ``[run, time, 3]``."""
        run = tl.program_id(1) * RUNS + tl.arange(0, RUNS)
        place = tl.program_id(2) * TIMES + tl.arange(0, TIMES)
        times = tl.load(times_ptr + place, mask=place < num_times, other=-float("inf"))
        infected = tl.zeros([RUNS, TIMES], dtype=tl.int32)
        infectious = tl.zeros([RUNS, TIMES], dtype=tl.int32)
        recovered = tl.zeros([RUNS, TIMES], dtype=tl.int32)
        block = tl.program_id(0)
        while block * NODES < num_nodes:
            node = block * NODES + tl.arange(0, NODES)
            mask = (node < num_nodes)[:, None] & (run < num_runs)[None, :]
            entry = node[:, None] * num_runs + run[None, :]
            when = tl.load(infected_at_ptr + entry, mask=mask, other=float("inf"))
            infected += tl.sum((when[:, :, None] <= times[None, None, :]).to(tl.int32), axis=0)
            when = when + tl.load(latent_ptr + entry, mask=mask, other=0.0)
            infectious += tl.sum((when[:, :, None] <= times[None, None, :]).to(tl.int32), axis=0)
            when = when + tl.load(infectious_ptr + entry, mask=mask, other=0.0)
            recovered += tl.sum((when[:, :, None] <= times[None, None, :]).to(tl.int32), axis=0)
            if WANING:  # Until then, a node is recovered from the infection before.
                since = tl.load(since_ptr + entry, mask=mask, other=0.0)
                before = tl.sum((since[:, :, None] > times[None, None, :]).to(tl.int32), axis=0)
                infected += before
                infectious += before
                recovered += before
            block += tl.num_programs(0)

        reached_ptr += (run[:, None] * num_times + place[None, :]) * 3
        mask = (run < num_runs)[:, None] & (place < num_times)[None, :]
        tl.atomic_add(reached_ptr, infected, mask=mask)
        tl.atomic_add(reached_ptr + 1, infectious, mask=mask)
        tl.atomic_add(reached_ptr + 2, recovered, mask=mask)
