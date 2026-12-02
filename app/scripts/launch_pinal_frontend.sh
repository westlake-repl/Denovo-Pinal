#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=common_env.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common_env.sh"

load_app_env
activate_conda_env "${FRONTEND_CONDA_ENV:-gradio}"

LOCAL_HOST="${PINAL_FRONTEND_HOST:-127.0.0.1}"
LOCAL_PORT="${PINAL_FRONTEND_PORT:-7860}"
REMOTE_PORT="${PINAL_SSH_REMOTE_PORT:-7863}"
FRONTEND_LOG="${LOG_DIR}/pinal_frontend.log"

start_manager_if_needed

nohup python app/frontends/pinal_app.py > "${FRONTEND_LOG}" 2>&1 &
frontend_pid=$!
echo "Started Pinal frontend (PID ${frontend_pid}, log: ${FRONTEND_LOG})."

wait_for_frontend_port "${LOCAL_PORT}" "${frontend_pid}" "${FRONTEND_LOG}" 120
run_ssh_reverse_tunnel "${LOCAL_HOST}" "${LOCAL_PORT}" "${REMOTE_PORT}" "${frontend_pid}"
