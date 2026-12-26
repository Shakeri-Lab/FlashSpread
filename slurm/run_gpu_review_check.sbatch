#!/bin/bash
#SBATCH -A cdt_computing
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH -J fs_gpu_review
#SBATCH -o gpu_review-%j.log
#
# GPU checks behind the December 2026 code review, then the gpu-marked test suite.
# Runs on x86 nodes (A100, H100, ...) and on ARM nodes (GH200).
#
# To use a GH200, look up its partition and gres names and fill them in:
#   sinfo -o "%P %G %f %D" | grep -iE "gh200|grace|hopper"
#   sbatch -p PARTITION --gres=GRES slurm/run_gpu_review_check.sbatch
#
# A GH200 has an ARM CPU, so an x86 environment cannot run there. By default the
# job builds its own environment once per architecture in .venv/<arch> (git-ignored,
# several GB, needs internet access on the node) and picks the PyTorch build that
# suits the node's driver. Optional, with sbatch --export=ALL,NAME=value:
#   FLASHSPREAD_PY    use this Python instead (PyTorch, Triton and pytest installed)
#   UV_TORCH_BACKEND  force a PyTorch build, e.g. cu126
#
# The log goes to the submission directory: Slurm opens it before this script runs,
# and logs/ does not exist in a fresh clone.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# Slurm passes on the login shell's PATH. A conda environment active there would hide the
# system's curl, tar and git, and an x86 one does not run on an ARM node.
export PATH="/usr/bin:/bin:${PATH}"

ARCH="$(uname -m)"
echo "=== node: $(hostname) ${ARCH} ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

PY="${FLASHSPREAD_PY:-}"
if [ -z "${PY}" ]; then
    VENV="$(pwd)/.venv/${ARCH}"
    PY="${VENV}/bin/python"
    if [ ! -f "${VENV}/.ready" ]; then
        echo "=== building ${VENV} ==="
        TOOLS="$(pwd)/.venv/uv-${ARCH}"
        mkdir -p "${TOOLS}"
        curl -LsSf "https://github.com/astral-sh/uv/releases/latest/download/uv-${ARCH}-unknown-linux-gnu.tar.gz" \
            | tar -xz -C "${TOOLS}" --strip-components=1
        # Keep the interpreter in .venv/ too, and leave no cache in the home directory.
        export UV_PYTHON_INSTALL_DIR="$(pwd)/.venv/pythons" UV_NO_CACHE=1 UV_LINK_MODE=copy
        export UV_TORCH_BACKEND="${UV_TORCH_BACKEND:-auto}"
        "${TOOLS}/uv" venv --quiet --clear --managed-python --python 3.12 "${VENV}"
        "${TOOLS}/uv" pip install --quiet --python "${PY}" \
            torch "triton>=3.2" numpy networkx scipy pytest
        touch "${VENV}/.ready"
    fi
fi
# Only the checkout: a PYTHONPATH inherited from an x86 login shell breaks ARM imports.
export PYTHONPATH="$(pwd)"

"${PY}" - <<'PYEOF'
import torch, triton
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__)
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot use this GPU: check --gres, or delete .venv/ and resubmit "
                     "with an older build, e.g. --export=ALL,UV_TORCH_BACKEND=cu126")
PYEOF

STATUS=0
"${PY}" experiments/gpu_review_check.py || STATUS=$?

echo ""
echo "=== gpu-marked test suite ==="
"${PY}" -m pytest -q -m gpu --strict-markers || STATUS=$?

exit "${STATUS}"
