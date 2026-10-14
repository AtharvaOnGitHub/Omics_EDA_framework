#!/bin/bash
#SBATCH --qos=bbgpu
# a100_80, not a100: the bare `a100` constraint resolves to a 40 GB card.
#SBATCH --gres=gpu:a100_80:1
#SBATCH --time=00:30:00
#SBATCH --account=acharjea-multi-omics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=omics_extract
#SBATCH --output=logs/extract_%j.log

# Batched LLM metadata extraction over hypertension_datasets.xlsx.
#
#   sbatch 007_hpc_extraction.sh              # all 914 rows, reusing checkpoint
#   sbatch 007_hpc_extraction.sh --redo-all   # re-extract all 914 (recommended)
#   LIMIT=20 sbatch 007_hpc_extraction.sh     # smoke test first
#
# RUN THE SMOKE TEST FIRST. It confirms the venv, the weights and the guided
# decoding path before you spend a full queue slot.
#
# WALLTIME: 30 minutes, sized from a measured run. Job 57380100 took 6m07s
# end to end -- 2m12s imports, 1m09s weight load, 1m31s CUDA graph capture,
# 1m09s generation. Reasoning at medium rather than low lengthens only the
# generation part, so expect roughly 9-12 min.
#
# NOT 10 MINUTES, THOUGH. This script sends all 914 prompts as a single
# llm.chat() and checkpoints after it returns, so SIGKILL at the walltime
# loses the whole run rather than part of it. 30 min is ~3x the expectation:
# still small enough to backfill into gaps the 2-day training jobs leave,
# but with enough slack that a slow node or 'high' reasoning cannot truncate
# the run. Do not trim this to the measured time.
#
# 8 CORES / 32 G. The a100_80 nodes are 4 GPUs over 72 cores and 512 GB, so
# one GPU's share is 18 cores and 128 GB -- this asks well under it, which is
# what lets the scheduler slot the job alongside three other single-GPU jobs.
# Was 16/64G, which was arbitrary: vLLM is GPU-bound here, the cores only
# matter for tokenisation and weight load, and the checkpoint is 12.82 GiB
# against 32 G of host memory.
#
# ONE-TIME SETUP, ON A LOGIN NODE (compute nodes have no outbound network):
# see the SETUP block below. Both the venv and the weights must exist before
# the first sbatch, or the job dies at import.

set -euo pipefail

VENV=/rds/projects/a/acharjea-multi-omics/Atharva/envs/vllm
MODEL_DIR=/rds/projects/a/acharjea-multi-omics/Atharva/models/gpt-oss-20b

# ---------------------------------------------------------------------------
# SETUP (run these by hand on a login node, once):
#
#   module purge && module load bear-apps/2024a
#   module load Python/3.12.3-GCCcore-13.3.0
#   export PIP_CACHE_DIR=/rds/projects/a/acharjea-multi-omics/Atharva/.cache/pip
#   export TMPDIR=/rds/projects/a/acharjea-multi-omics/Atharva/tmp
#   mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
#
#   python -m venv /rds/projects/a/acharjea-multi-omics/Atharva/envs/vllm
#   source /rds/projects/a/acharjea-multi-omics/Atharva/envs/vllm/bin/activate
#   pip install --upgrade pip
#   pip install vllm pandas openpyxl        # pulls its own torch; see below
#
#   export HF_HOME=/rds/projects/a/acharjea-multi-omics/Atharva/hf-cache
#   huggingface-cli download openai/gpt-oss-20b \
#       --local-dir /rds/projects/a/acharjea-multi-omics/Atharva/models/gpt-oss-20b
#
# WHY NOT THE PyTorch MODULE. Tried, and it cannot work. vLLM ships
# precompiled CUDA extensions (_C, _moe_C) linked against the PyPI torch
# wheel. BlueBEAR's PyTorch/2.7.1-foss-2024a-CUDA-12.6.0 is the same version
# number but built from source by EasyBuild with GCC 13.3, so the C++ ABI
# differs and the extension's ops never register. Job 57379398, on a venv
# where torch was exactly 2.7.1 as required:
#   AttributeError: '_OpNamespace' '_moe_C' object has no attribute 'topk_softmax'
# Matching version strings is not matching ABI. torch and vLLM must come
# from the same place, so both come from pip and the module tree supplies
# only Python.
#
# CUDA/12.6.0 is loaded for nvcc only -- the wheel carries its own CUDA
# runtime -- because anything that JIT-compiles shells out to a compiler.
# With VLLM_USE_FLASHINFER_SAMPLER=0 nothing should compile, so this is
# insurance rather than a requirement.
# ---------------------------------------------------------------------------

module purge
module load bear-apps/2024a
module load Python/3.12.3-GCCcore-13.3.0
# nvcc only. Do NOT load the PyTorch module here: its source-built torch is
# ABI-incompatible with vLLM's precompiled extensions. See SETUP above.
module load CUDA/12.6.0

export CUDA_HOME="${EBROOTCUDA:-/usr/local/cuda}"
export PATH="${CUDA_HOME}/bin:${PATH}"

# Every JIT/compile cache off $HOME: BlueBEAR home is quota-limited and
# flashinfer/triton/inductor all default to ~/.cache, which is what exhausted
# the quota during install.
export XDG_CACHE_HOME=/rds/projects/a/acharjea-multi-omics/Atharva/.cache
export TRITON_CACHE_DIR="${XDG_CACHE_HOME}/triton"
export FLASHINFER_CACHE_DIR="${XDG_CACHE_HOME}/flashinfer"
export TORCHINDUCTOR_CACHE_DIR="${XDG_CACHE_HOME}/inductor"
export VLLM_CACHE_ROOT="${XDG_CACHE_HOME}/vllm"
mkdir -p "${TRITON_CACHE_DIR}" "${FLASHINFER_CACHE_DIR}" \
         "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}"

# Native sampler, no toolchain. flashinfer is not installed at 0.10.1.1, so
# this is only insurance against it arriving via some other dependency.
export VLLM_USE_FLASHINFER_SAMPLER=0

export PYTHONNOUSERSITE=1
# SLURM sends SIGKILL at the walltime limit and a killed process never flushes
# its stdout buffer, which reads as "it hung" rather than "it was cut off".
export PYTHONUNBUFFERED=1

export HF_HOME=/rds/projects/a/acharjea-multi-omics/Atharva/hf-cache
export HF_HUB_OFFLINE=1          # weights are pre-staged; fail loudly if not

if [ ! -d "${VENV}" ]; then
    echo "No venv at ${VENV} — run the SETUP block in this script first." >&2
    exit 2
fi
if [ ! -d "${MODEL_DIR}" ]; then
    echo "No weights at ${MODEL_DIR} — run the SETUP block in this script first." >&2
    exit 2
fi

source "${VENV}/bin/activate"

# SLURM_SUBMIT_DIR, not $0: slurmd copies the batch script into
# /var/spool/slurmd/job<id>/ before running it, so $0 points at the spool
# copy and dirname $0 is a directory containing nothing but that copy.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
mkdir -p logs

if [ ! -f 007_hpc_vllm_extraction.py ]; then
    echo "007_hpc_vllm_extraction.py not found in $(pwd) — submit from the repo." >&2
    exit 2
fi

nvidia-smi
echo ""
# One line of provenance. If torch is ever not 2.7.1, or vllm not 0.10.1.1,
# the venv has drifted from the module and that is the first thing to check.
python - <<'PY' || echo "provenance check failed — see the traceback above"
for name in ("torch", "vllm", "transformers", "regex"):
    try:
        m = __import__(name)
        print(f"{name}={getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"{name}=IMPORT FAILED: {type(e).__name__}: {e}")
try:
    import torch
    print(f"cuda={torch.version.cuda} sm={torch.cuda.get_device_capability()}")
except Exception as e:
    print(f"cuda=UNAVAILABLE: {e}")
PY
echo ""
echo "model=${MODEL_DIR}"
echo "rows=$( [ -n "${LIMIT:-}" ] && echo "first ${LIMIT}" || echo "all" )"
echo ""

python -u 007_hpc_vllm_extraction.py \
    --model "${MODEL_DIR}" \
    --max-model-len 4096 \
    --gpu-mem-util 0.90 \
    ${LIMIT:+--limit "${LIMIT}"} \
    "$@"

echo ""
echo "done=$(date -Is)"
