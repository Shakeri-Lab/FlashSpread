#!/bin/bash
#SBATCH -A cdt_computing
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -C a100_80gb
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH -J fs_blocksize
#SBATCH -o logs/blocksize-%j.out
#SBATCH -e logs/blocksize-%j.err
#
# Sensitivity of the fused renewal engine to the thread-block size B: how the
# measured throughput changes when a thread block does not hold 128 nodes.
#
# Runs experiments/bench_block_size.py: B in {32, 64, 128, 256, 512} on the
# degree-8 circulant and on the Barabasi-Albert graph (m = 4, thread traversal),
# with B/32 warps (one node per thread) and with the default four warps.
# The package is not modified; see the docstring of the script.
#
# Submit with:
#   sbatch --export=ALL,FLASHSPREAD_PY=<python>,FLASHSPREAD_TRITON=<triton_dir> \
#     slurm/run_block_size_sweep.sbatch
#
# Output: results/block_size_sweep/*.json and block_size_sweep.csv; the table is
# also printed at the end of the job log.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs results/block_size_sweep

PY="${FLASHSPREAD_PY:-python}"
export PYTHONPATH="$(pwd)${FLASHSPREAD_TRITON:+:$FLASHSPREAD_TRITON}:${PYTHONPATH:-}"

echo "=== block-size sweep @ $(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"${PY}" - <<'PYEOF'
import torch, triton
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__)
print("device", torch.cuda.get_device_name(0))
PYEOF

# CPU-side check that the block-size substitution still matches the engine source.
"${PY}" experiments/bench_block_size.py --check

"${PY}" experiments/bench_block_size.py --sweep both --outdir results/block_size_sweep
