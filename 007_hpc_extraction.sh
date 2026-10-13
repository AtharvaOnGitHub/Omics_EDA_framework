#!/bin/bash
#SBATCH --qos=bbgpu
# a100_80, not a100: the bare `a100` constraint resolves to a 40 GB card.
#SBATCH --gres=gpu:a100_80:1
#SBATCH --time=02:00:00
#SBATCH --account=acharjea-multi-omics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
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
# WALLTIME: two hours, not two days. Generation is only ~370k output tokens
# over 914 prompts, which an a100_80 clears in minutes under continuous
# batching; the cost is dominated by loading weights. A short walltime also
# backfills far sooner than the 2-day training jobs in this project.
#
# 16 CORES / 64 G. The a100_80 nodes are 4 GPUs over 72 cores and 512 GB, so
# one GPU's share is 18 cores and 128 GB. Staying under the share lets the
# scheduler co-locate this with three other single-GPU jobs. vLLM is
# GPU-bound here — the cores only matter for tokenisation and weight load.
#
# ONE-TIME SETUP, ON A LOGIN NODE (compute nodes have no outbound network):
# see the SETUP block below. Both the venv and the weights must exist before
# the first sbatch, or the job dies at import.

set -euo pipefail

VENV=/rds/projects/a/acharjea-multi-omics/Atharva/envs/vllm-torch271
MODEL_DIR=/rds/projects/a/acharjea-multi-omics/Atharva/models/gpt-oss-20b

# ---------------------------------------------------------------------------
# SETUP (run these by hand on a login node, once):
#
#   module purge && module load bear-apps/2024a
#   module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
#   export PIP_CACHE_DIR=/rds/projects/a/acharjea-multi-omics/Atharva/.cache/pip
#   export TMPDIR=/rds/projects/a/acharjea-multi-omics/Atharva/tmp
#   mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
#
#   python -m venv --system-site-packages \
#       /rds/projects/a/acharjea-multi-omics/Atharva/envs/vllm-torch271
#   source /rds/projects/a/acharjea-multi-omics/Atharva/envs/vllm-torch271/bin/activate
#   pip install --upgrade pip
#   pip install "vllm==0.10.1.1" "transformers>=4.55,<4.56" pandas openpyxl
#
#   export HF_HOME=/rds/projects/a/acharjea-multi-omics/Atharva/hf-cache
#   huggingface-cli download openai/gpt-oss-20b \
#       --local-dir /rds/projects/a/acharjea-multi-omics/Atharva/models/gpt-oss-20b
#
# WHY 0.10.1.1 AND NOT LATEST. vLLM pins torch with == , not >= . 0.31.0
# requires torch==2.13.0, so against the PyTorch/2.7.1 module pip downloads
# a second torch and you end up with two of them; 0.10.1.1 requires
# torch==2.7.1, which is exactly what the module provides, so pip installs
# no torch at all. --system-site-packages is what lets the venv see it.
#
# That version also makes flashinfer an optional extra rather than a hard
# dependency, which removes two failures seen on 0.31.0: the flashinfer
# sampling kernels JIT-compiling against a non-existent /usr/local/cuda/bin/nvcc
# (job 57360281), and llguidance having no wheel and trying to bootstrap a
# Rust toolchain into the quota-limited home directory.
#
# CUDA comes from the PyTorch module (CUDA-12.6.0), which is the documented
# BlueBEAR route; no separate CUDA module is needed.
#
# WHY transformers IS PINNED TOO. vLLM 0.10.1.1 asks only for
# transformers>=4.55.0, so pip takes the newest -- a 5.x release a year
# younger than this vLLM. Job 57376129 died on it:
#   ImportError: regex>=2025.10.22 is required ... but found regex==2024.5.15
# transformers declares regex loosely at install time and strictly at import,
# so pip saw the module's regex 2024.5.15 as satisfying it and installed
# nothing. 4.55 is the release that added gpt-oss support -- which is why
# that floor exists -- and it predates the strict regex pin, so <4.56 keeps
# the venv consistent with both the module stack and this vLLM.
# ---------------------------------------------------------------------------

module purge
module load bear-apps/2024a
# Supplies torch 2.7.1 AND CUDA 12.6 (so nvcc is on PATH if anything JITs).
# The venv is --system-site-packages over this, and vllm==0.10.1.1 pins
# torch==2.7.1, so this module is the torch the job actually runs on.
module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0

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
python -c "import torch, vllm, transformers, regex; print(f'torch={torch.__version__} vllm={vllm.__version__} transformers={transformers.__version__} regex={regex.__version__} cuda={torch.version.cuda} sm={torch.cuda.get_device_capability()}')"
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
