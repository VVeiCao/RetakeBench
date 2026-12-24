#!/usr/bin/env bash
set -eo pipefail

ENV_NAME="${1:-retakebench-recon}"
PYTHON_VERSION="3.10"
PYTORCH_VERSION="2.4.0"
CUDA_TAG="cu121"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RECON_ROOT="${REPO_ROOT}/reconstruction/retakebench"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found on PATH" >&2
  exit 1
fi

eval "$(conda shell.bash hook)"
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "Conda environment '${ENV_NAME}' already exists."
else
  echo "Creating reconstruction environment: ${ENV_NAME}"
  conda create -n "${ENV_NAME}" "python=${PYTHON_VERSION}" -y
fi
conda activate "${ENV_NAME}"

pip install -U pip "setuptools<81" wheel
pip install --index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
  "torch==${PYTORCH_VERSION}" \
  "torchvision==0.19.0" \
  "torchaudio==${PYTORCH_VERSION}"

pip install --index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
  xformers==0.0.27.post1 --no-deps

# Pin the torch stack for every later pip call. Some downstream installs below
# (notably MoGe and Depth-Anything-3) do not pin torch, so without this they
# pull the newest torch/CUDA wheels and pytorch3d then fails to build against
# the CUDA 12.1 toolkit installed further down.
PIP_CONSTRAINT_FILE="${TMPDIR:-/tmp}/retakebench_recon_torch_constraints.txt"
cat > "${PIP_CONSTRAINT_FILE}" <<EOF
torch==${PYTORCH_VERSION}
torchvision==0.19.0
torchaudio==${PYTORCH_VERSION}
EOF
export PIP_CONSTRAINT="${PIP_CONSTRAINT_FILE}"

conda install -c conda-forge ffmpeg -y
pip install -r "${RECON_ROOT}/requirements.txt"

git -C "${REPO_ROOT}" submodule update --init --recursive

pip install -e "${REPO_ROOT}" --no-deps
pip install -e "${REPO_ROOT}/third_party/DiffSynth-Studio" --no-deps
pip install -e "${REPO_ROOT}/third_party/generative-models" --no-deps

conda install -c "nvidia/label/cuda-12.1.1" cuda-nvcc cuda-cudart-dev cuda-cccl \
  libcusparse-dev libcublas-dev libcusolver-dev libcurand-dev cuda-nvrtc-dev -y
conda install -c conda-forge gxx_linux-64=12 gcc_linux-64=12 -y
export CUDA_HOME="${CONDA_PREFIX}"
export CC="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc"
export CXX="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++"
export NVCC_PREPEND_FLAGS="-ccbin ${CXX}"
pip install -e "${REPO_ROOT}/third_party/vipe" --no-deps --no-build-isolation

# Every git dependency below is pinned to the exact commit this benchmark was
# built and validated against. Do not float these to @main/HEAD: upstream MoGe
# later added a flex-gemm dependency that requires triton>=3.2.0, which cannot
# coexist with the torch ${PYTORCH_VERSION} pin (torch pins triton==3.0.0) and
# breaks the whole environment.
MOGE_COMMIT=07444410f1e33f402353b99d6ccd26bd31e469e8
UTILS3D_COMMIT=3fab839f0be9931dac7c8488eb0e1600c236e183
PIPELINE_COMMIT=866f059d2a05cde05e4a52211ec5051fd5f276d6
DA3_COMMIT=a71e9af4d8afd1a9a3a3b1bf9e01879eff72edb2
CLIP_COMMIT=d05afc436d78f1c48dc0dbf8e5980a9d471f35f6
SAM2_COMMIT=2b90b9f5ceec907a1c18123530e92e794ad901a4
VGGT_COMMIT=44b3afbd1869d8bde4894dd8ea1e293112dd5eba
PYTORCH3D_COMMIT=75ebeeaea0908c5527e7b1e305fbc7681382db47

pip install --no-deps \
  "git+https://github.com/EasternJournalist/utils3d.git@${UTILS3D_COMMIT}" \
  "git+https://github.com/EasternJournalist/pipeline.git@${PIPELINE_COMMIT}"
pip install --no-deps "git+https://github.com/microsoft/MoGe.git@${MOGE_COMMIT}"
# ViPE downloads its DeAOT checkpoint with gdown.download(fuzzy=True), which gdown>=5 no longer accepts.
pip install "gdown<5" rerun-sdk python-pycg OpenEXR click \
  "git+https://github.com/heiwang1997/Depth-Anything-3.git@${DA3_COMMIT}"
pip install --no-deps "git+https://github.com/openai/CLIP.git@${CLIP_COMMIT}"
pip install ftfy regex
pip install "transformers==4.57.6"
pip install accelerate
pip install --no-deps "git+https://github.com/facebookresearch/sam2.git@${SAM2_COMMIT}"
pip install hydra-core iopath
pip install --no-deps "git+https://github.com/facebookresearch/vggt.git@${VGGT_COMMIT}"
pip install webdataset "torchdata<0.8"
pip install --no-deps "git+https://github.com/facebookresearch/pytorch3d.git@${PYTORCH3D_COMMIT}" \
  --no-build-isolation

python - <<PY
import torch
assert torch.__version__.startswith("${PYTORCH_VERSION}"), (
    f"torch was changed to {torch.__version__}; expected ${PYTORCH_VERSION}. "
    "A downstream pip install overrode the pinned torch stack."
)
PY

python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available(), torch.version.cuda)
import xformers
print("xformers:", xformers.__version__)
import open3d
print("Open3D:", open3d.__version__)
import sgm
print("sgm: OK")
import diffsynth
print("diffsynth: OK")
import vipe
print("vipe: OK")
PY

echo
echo "Activate with:"
echo "  conda activate ${ENV_NAME}"
echo
echo "Download reconstruction checkpoints with:"
echo "  bash scripts/models/download_reconstruction_checkpoints.sh required"
