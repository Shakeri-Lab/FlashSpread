"""Compile kernels down to GPU binaries, on a machine without a GPU.

The Triton interpreter runs kernels as Python. It accepts code that the compiler rejects,
such as a reference to a global variable. Triton brings its own compiler for NVIDIA GPUs, so
that can be tested anywhere.
"""

import inspect
import itertools

import pytest

pytest.importorskip("triton", reason="compiling kernels needs Triton")

from flashspread.core import flash_fixed_step_kernel as kernels  # noqa: E402
from flashspread.core import flash_markovian as markovian  # noqa: E402

POINTERS = {
    "*fp32": "latent infectious infected_at origin window weight times "
             "influence rates total_rate max_rate leap weights "
             "input_sum input_max output_sum output_max schedule isolated",
    "*fp64": "laws latent_table infectious_table ndtri_table elapsed",
    "*i64": "key order_key rng_seed step_id event_count",
    "*i32": "threshold step counter row source list reached numbers places "
            "state infected input_infected output_infected row_ptr col_ind",
}
TYPES = {f"{name}_ptr": kind for kind, names in POINTERS.items() for name in names.split()}
TYPES.update(dict.fromkeys(
    "time_step beta mu sigma rate_unit rate_scale recovery_rate events_per_step "
    "events_per_infected probability_scale tau_min tau_max until isolation_start".split(), "fp32"
))


def _variants():
    for reordered in (False, True):
        constants = dict(REORDERED=reordered, BLOCK_SIZE=1024)
        yield f"seed, {reordered}", kernels._fixed_step_seed_kernel, constants, False
        constants = dict(constants, LATENT_TABLE=reordered, INFECTIOUS_TABLE=reordered)
        yield f"draw, {reordered}", kernels._fixed_step_draw_kernel, constants, True
    yield "settle", kernels._fixed_step_settle_kernel, {}, False
    yield "count", kernels._fixed_step_count_kernel, dict(NODES=128, RUNS=1, TIMES=128), False
    yield "count, 8 runs", kernels._fixed_step_count_kernel, dict(NODES=16, RUNS=8, TIMES=32), False
    modes = [(False, False, 0, 1), (True, False, 0, 1), (False, True, 0, 1), (True, True, 0, 1),
             (False, False, 3, 1), (True, False, 14, 1), (False, False, 4, 3), (True, False, 1, 2)]
    for weights, age, depth, layers in modes:
        mode = dict(HAS_WEIGHTS=weights, AGE_DEPENDENT=age, DEPTH=depth, LAYERS=layers)
        name = f"{'weights' if weights else 'unit weights'}{', age-dependent' if age else ''}"
        name += f", depth {depth}, {layers} layers" if depth else ""
        for end in ("", "a time", "the end"):
            isolating = {0: 0, 1: 1, 3: 1, 4: 5, 14: 0}[depth]
            constants = dict(mode, UNTIL=end, ISOLATING=isolating, BLOCK_SIZE=1024)
            yield f"commit, {name}, {end}", kernels._fixed_step_commit_kernel, constants, False
        shapes = ((128, 1, 1), (1, 512, 1), (32, 1, 32), (1, 16, 32))
        if weights or age or depth:
            shapes = shapes[::3]
        actions = ("solve", "list", "count", "remain")
        for then, (nodes, edges, runs) in itertools.product(actions, shapes):
            shape = dict(NODES=nodes, EDGES=edges, RUNS=runs, REPEATS=depth > 0)
            yield (f"screen, {name}, {then}, {nodes}x{edges}x{runs}",
                   kernels._fixed_step_screen_kernel, dict(mode, THEN=then, **shape), False)
        constants = dict(mode, ENTRIES=128, EDGES=8, REPEATS=depth > 0)
        yield f"solve, {name}", kernels._fixed_step_solve_kernel, constants, False
    block = dict(STATE_S=0, STATE_I=1, BLOCK_SIZE=128)
    yield "Markovian rates", markovian._markov_rate_reduce_kernel, block, True
    constants = dict(BLOCK_SIZE=1024)
    yield ("Markovian reduction", markovian._markov_reduce_rate_partials_kernel,
           constants, True)
    for flag in (0, 1):
        yield (f"Markovian leap, {flag}", markovian._markov_finalize_tau_kernel,
               dict(ACCUMULATE_TIME=flag), True)
        constants = dict(block, STATE_R=0 if flag else 2, MODEL_SIS=flag, HAS_WEIGHTS=bool(flag),
                         ACCUMULATE_EVENTS=flag, PROPAGATE_INFLUENCE=1)
        yield (f"Markovian transitions, {flag}", markovian._markov_transition_frontier_kernel,
               constants, True)


@pytest.mark.parametrize(
    "group", ["draw", "seed", "settle", "count", "commit", "screen", "solve", "Markovian"]
)
def test_kernels_compile_for_a_gpu(group):
    compiler = pytest.importorskip("triton.compiler")
    target = pytest.importorskip("triton.backends.compiler").GPUTarget("cuda", 80, 32)
    # The interface is internal to Triton and has changed: some versions want the types of
    # constants in the signature, and older ones call the constants by another name.
    options = inspect.signature(compiler.ASTSource.__init__).parameters
    keyword = "constexprs" if "constexprs" in options else "constants"
    tried = [variant for variant in _variants() if variant[0].startswith(group)]
    assert tried
    for name, kernel, constants, fusion in tried:
        weighted = constants.get("HAS_WEIGHTS", False)
        types = {**TYPES, "dose_ptr": "*fp32" if weighted else "*i32"}
        signature = {
            argument: types.get(argument, "i32")
            for argument in kernel.arg_names
            if argument not in constants
        }
        all_arguments = {
            argument: signature.get(argument, "constexpr") for argument in kernel.arg_names
        }
        for attempt in (signature, all_arguments):
            source = compiler.ASTSource(kernel, attempt, **{keyword: constants})
            try:
                compiled = compiler.compile(
                    source, target=target, options={"enable_fp_fusion": fusion}
                )
                break
            except Exception as exc:  # noqa: BLE001 - reported below
                error = exc
        else:
            pytest.fail(f"{name}: {error}")
        ptx = compiled.asm["ptx"]
        # Constant transmission promises the bits of the CPU engine: IEEE operations only.
        if not fusion and not constants.get("AGE_DEPENDENT", False):
            assert "fma" not in ptx and "div.full" not in ptx and "div.approx" not in ptx, name
