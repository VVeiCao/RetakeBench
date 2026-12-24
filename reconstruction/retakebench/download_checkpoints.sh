#!/bin/bash
# Checkpoints for the scale-up pipeline (building new cases). Evaluation does not need them.
#
#   bash scripts/models/download_reconstruction_checkpoints.sh [required|sv4d|wan|vggt|qwen|all]
#
#   sv4d   SV4D 2.0 multi-view generation (stabilityai/sv4d2.0, ~12 GB)      -> checkpoints/sv4d/
#   wan    Wan2.2-VACE-Fun-A14B target RGB generation (~76 GB)                -> checkpoints/wan2.2/
#   vggt   VGGT-1B foreground point maps (~4 GB, Hugging Face cache)          optional: fetched on first use
#   qwen   Qwen3-VL-2B prompt captioning (~4 GB, Hugging Face cache)          optional: fetched on first use
#   required = sv4d + wan; all = everything

set -e

CKPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/checkpoints"
TARGET="${1:-required}"
echo "[checkpoints] ${TARGET} -> ${CKPT_DIR}"

download_sv4d() {
    mkdir -p "${CKPT_DIR}/sv4d"
    if [ -f "${CKPT_DIR}/sv4d/sv4d2.safetensors" ]; then
        echo "[sv4d] sv4d2.safetensors exists, skipping"
    else
        hf download stabilityai/sv4d2.0 sv4d2.safetensors --local-dir "${CKPT_DIR}/sv4d"
    fi
}

download_wan() {
    local wan_dir="${CKPT_DIR}/wan2.2"
    mkdir -p "${wan_dir}/tokenizer"
    if [ -f "${wan_dir}/Wan2.1_VAE.pth" ]; then
        echo "[wan] weights exist, skipping"
    else
        hf download alibaba-pai/Wan2.2-VACE-Fun-A14B \
            high_noise_model/diffusion_pytorch_model.safetensors \
            low_noise_model/diffusion_pytorch_model.safetensors \
            models_t5_umt5-xxl-enc-bf16.pth \
            Wan2.1_VAE.pth \
            --local-dir "${wan_dir}"
    fi
    if [ -d "${wan_dir}/tokenizer/umt5-xxl" ]; then
        echo "[wan] tokenizer exists, skipping"
    else
        hf download Wan-AI/Wan2.1-T2V-1.3B \
            google/umt5-xxl/tokenizer.json google/umt5-xxl/tokenizer_config.json \
            --local-dir "${wan_dir}/tokenizer_tmp"
        mv "${wan_dir}/tokenizer_tmp/google/umt5-xxl" "${wan_dir}/tokenizer/umt5-xxl"
        rm -rf "${wan_dir}/tokenizer_tmp"
    fi
}

download_vggt() { hf download facebook/VGGT-1B; }
download_qwen() { hf download Qwen/Qwen3-VL-2B-Instruct; }

case "$TARGET" in
    sv4d) download_sv4d ;;
    wan) download_wan ;;
    vggt) download_vggt ;;
    qwen) download_qwen ;;
    required) download_sv4d; download_wan ;;
    all) download_sv4d; download_wan; download_vggt; download_qwen ;;
    *) echo "usage: bash scripts/models/download_reconstruction_checkpoints.sh [required|sv4d|wan|vggt|qwen|all]"; exit 1 ;;
esac
echo "[checkpoints] done"
