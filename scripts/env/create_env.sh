#!/usr/bin/env bash
# The main RetakeBench environment: data, model inputs, SAM 3 subject masks, the Qwen3-VL recognition judge,
# the object metrics, the viewer and the results. Every command in the README runs in it; the ViPE camera
# step runs in retakebench-recon (create_reconstruction_env.sh), which scripts/evaluate.py calls on its own.
# The pins are the package versions used for the paper's scores.
set -euo pipefail

ENV_NAME="${1:-retakebench}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CUDA_TAG="${CUDA_TAG:-cu128}"
RUN_CHECK="${RUN_CHECK:-1}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found on PATH" >&2
  exit 1
fi
git -C "${REPO_ROOT}" submodule update --init --recursive third_party/sam3

eval "$(conda shell.bash hook)"
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  if conda run -n "${ENV_NAME}" python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    echo "Conda environment '${ENV_NAME}' already exists; updating it."
  else
    echo "Conda environment '${ENV_NAME}' is from an older RetakeBench (not Python 3.12); recreating it."
    conda env remove -n "${ENV_NAME}" -y
    conda env create -n "${ENV_NAME}" -f "${REPO_ROOT}/environment.yml"
  fi
else
  conda env create -n "${ENV_NAME}" -f "${REPO_ROOT}/environment.yml"
fi
set +u  # conda activation scripts may read unset variables
conda activate "${ENV_NAME}"
set -u

# One constraints file for every install below, so no later step can swap torch or pull NumPy 2
# (SAM 3 needs NumPy < 2).
CONSTRAINTS="$(mktemp)"
trap 'rm -f "${CONSTRAINTS}"' EXIT
cat > "${CONSTRAINTS}" <<EOF
torch==2.10.0
torchvision==0.25.0
numpy<2
transformers==4.57.6
accelerate==1.16.0
bitsandbytes==0.50.2
EOF

python -m pip install -U pip "setuptools<81" wheel
python -m pip install -c "${CONSTRAINTS}" torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
python -m pip install -c "${CONSTRAINTS}" \
  -e "${REPO_ROOT}" \
  -e "${REPO_ROOT}/third_party/sam3" opencv-python imageio-ffmpeg einops pycocotools psutil "huggingface_hub[cli]" \
  transformers accelerate bitsandbytes

if [[ "${RUN_CHECK}" != "0" ]]; then
  python "${REPO_ROOT}/scripts/dev/check_environment.py" --profile main
fi

cat <<EOF

Environment '${ENV_NAME}' is ready. Activate it with
  conda activate ${ENV_NAME}
SAM 3 and Qwen/Qwen3-VL-32B-Instruct (about 63 GB, loaded in 4-bit) are downloaded from Hugging Face
on first use; SAM 3 is gated, so run 'hf auth login' once.
EOF
