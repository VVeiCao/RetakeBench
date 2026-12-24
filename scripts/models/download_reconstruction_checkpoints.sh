#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RECON_ROOT="${REPO_ROOT}/reconstruction/retakebench"

exec bash "${RECON_ROOT}/download_checkpoints.sh" "${1:-required}"
