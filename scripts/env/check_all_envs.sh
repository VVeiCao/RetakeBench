#!/usr/bin/env bash
# Import check of the two RetakeBench environments.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CHECK="${REPO_ROOT}/scripts/dev/check_environment.py"

for pair in "retakebench:main" "retakebench-recon:reconstruction"; do
  env_name="${pair%%:*}"
  echo "[check] ${env_name}"
  conda run -n "${env_name}" python "${CHECK}" --profile "${pair##*:}"
  echo
done
echo "[ok] both RetakeBench environments passed the import check"
