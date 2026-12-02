#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=common_env.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common_env.sh"

load_app_env
activate_conda_env "${BACKEND_CONDA_ENV:-pinal}"

python app/backend/workers/saprot_worker.py
