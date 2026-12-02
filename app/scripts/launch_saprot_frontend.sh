#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=common_env.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common_env.sh"

load_app_env
activate_conda_env "${FRONTEND_CONDA_ENV:-gradio}"

LOCAL_HOST="${SAPROT_FRONTEND_HOST:-127.0.0.1}"
LOCAL_PORT="${SAPROT_FRONTEND_PORT:-7720}"
REMOTE_PORT="${SAPROT_SSH_REMOTE_PORT:-7866}"
FRONTEND_LOG="${LOG_DIR}/saprot_frontend.log"

start_manager_if_needed

nohup python app/frontends/saprot_app.py > "${FRONTEND_LOG}" 2>&1 &
frontend_pid=$!
echo "Started SaProt-T/O frontend (PID ${frontend_pid}, log: ${FRONTEND_LOG})."

wait_for_frontend_port "${LOCAL_PORT}" "${frontend_pid}" "${FRONTEND_LOG}" 300
run_ssh_reverse_tunnel "${LOCAL_HOST}" "${LOCAL_PORT}" "${REMOTE_PORT}" "${frontend_pid}"
