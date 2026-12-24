#!/usr/bin/env bash
# Create the two RetakeBench environments, then check them:
#   retakebench        everything you run: data, model inputs, SAM 3 masks, recognition judge, metrics, viewer
#   retakebench-recon  ViPE camera recovery and building new cases; scripts call it on their own
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
git -C "${REPO_ROOT}" submodule update --init --recursive

RUN_CHECK=0 bash "${REPO_ROOT}/scripts/env/create_env.sh" retakebench
bash "${REPO_ROOT}/scripts/env/create_reconstruction_env.sh" retakebench-recon
bash "${REPO_ROOT}/scripts/env/check_all_envs.sh"
