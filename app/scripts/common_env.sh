#!/usr/bin/env bash
# Shared helper sourced by app/scripts/launch_*.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${APP_DIR}/.." && pwd)"
ENV_FILE="${APP_ENV_FILE:-${APP_DIR}/.env}"
LOG_DIR="${APP_DIR}/logs"

mkdir -p "${LOG_DIR}"
cd "${REPO_ROOT}"

load_app_env() {
    if [[ ! -f "${ENV_FILE}" ]]; then
        echo "Warning: ${ENV_FILE} not found. Using defaults / existing shell environment."
        echo "Hint: cp app/.env.example app/.env"
        return 0
    fi

    while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
        # Strip CR if CRLF
        line="${raw_line%$'\r'}"
        # Skip empty lines and comments
        [[ -z "${line// }" || "${line}" =~ ^[[:space:]]*# ]] && continue
        # Optional leading "export "
        line="${line#export }"
        [[ "${line}" != *"="* ]] && continue

        key="${line%%=*}"
        value="${line#*=}"
        # Trim whitespace around key
        key="${key#"${key%%[![:space:]]*}"}"
        key="${key%"${key##*[![:space:]]}"}"
        # Strip matching surrounding quotes from value
        if [[ ${#value} -ge 2 ]]; then
            if [[ "${value:0:1}" == "'" && "${value: -1}" == "'" ]]; then
                value="${value:1:-1}"
            elif [[ "${value:0:1}" == '"' && "${value: -1}" == '"' ]]; then
                value="${value:1:-1}"
            fi
        fi

        # Preserve already-exported shell environment variables
        if [[ -z "${!key+x}" ]]; then
            export "${key}=${value}"
        fi
    done < "${ENV_FILE}"
}

activate_conda_env() {
    local env_name="$1"
    if [[ -n "${CONDA_SH_PATH:-}" && -f "${CONDA_SH_PATH}" ]]; then
        # shellcheck disable=SC1090
        source "${CONDA_SH_PATH}"
        if [[ -n "${env_name}" ]]; then
            conda activate "${env_name}"
        fi
    fi
}

is_port_listening() {
    local port="$1"
    if command -v ss >/dev/null 2>&1; then
        ss -ltn "sport = :${port}" | grep -q LISTEN
    else
        python3 -c "import socket, sys; s = socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1', int(sys.argv[1]))) == 0 else 1)" "${port}"
    fi
}

wait_for_frontend_port() {
    local port="$1"
    local pid="$2"
    local log_file="$3"
    local timeout_sec="${4:-120}"

    echo "Waiting for local port ${port} to listen (timeout: ${timeout_sec}s)..."
    for ((i = 1; i <= timeout_sec; i++)); do
        if is_port_listening "${port}"; then
            echo "Port ${port} is listening (${i}s)."
            return 0
        fi
        if ! kill -0 "${pid}" 2>/dev/null; then
            wait "${pid}" || true
            echo "Error: frontend process exited unexpectedly. See ${log_file}"
            return 1
        fi
        sleep 1
    done

    echo "Error: timed out after ${timeout_sec}s waiting for port ${port}. See ${log_file}"
    return 1
}

start_manager_if_needed() {
    local manager_port="${MANAGER_PORT:-7861}"
    local manager_log="${LOG_DIR}/server_manager_${manager_port}.log"

    if is_port_listening "${manager_port}"; then
        echo "Server manager already listening on port ${manager_port}; reusing existing instance."
        return 0
    fi

    nohup python app/backend/server_manager.py > "${manager_log}" 2>&1 &
    echo "Started server manager on port ${manager_port} (log: ${manager_log})."
}

run_ssh_reverse_tunnel() {
    local local_host="$1"
    local local_port="$2"
    local remote_port="$3"
    local frontend_pid="$4"

    if [[ -z "${SSH_HOST:-}" ]]; then
        echo "SSH_HOST is not set; running locally on http://${local_host}:${local_port} without SSH tunnel."
        wait "${frontend_pid}"
        return $?
    fi

    local ssh_user="${SSH_USER:-root}"
    local ssh_password="${SSH_PASSWORD:-}"

    if [[ -n "${ssh_password}" ]] && ! command -v sshpass >/dev/null 2>&1; then
        echo "sshpass not found; attempting to install sshpass..."
        apt-get update && apt-get install -y sshpass
    fi

    while kill -0 "${frontend_pid}" 2>/dev/null; do
        echo "Establishing SSH reverse tunnel: ${ssh_user}@${SSH_HOST}:127.0.0.1:${remote_port} -> ${local_host}:${local_port}"
        local ssh_exit_code=0
        if [[ -n "${ssh_password}" ]]; then
            SSHPASS="${ssh_password}" sshpass -e ssh \
                -N -T \
                -o StrictHostKeyChecking=accept-new \
                -o ConnectTimeout=20 \
                -o ServerAliveInterval=20 \
                -o ServerAliveCountMax=6 \
                -o TCPKeepAlive=yes \
                -o ExitOnForwardFailure=yes \
                -R "127.0.0.1:${remote_port}:${local_host}:${local_port}" \
                "${ssh_user}@${SSH_HOST}" || ssh_exit_code=$?
        else
            ssh \
                -N -T \
                -o StrictHostKeyChecking=accept-new \
                -o ConnectTimeout=20 \
                -o ServerAliveInterval=20 \
                -o ServerAliveCountMax=6 \
                -o TCPKeepAlive=yes \
                -o ExitOnForwardFailure=yes \
                -R "127.0.0.1:${remote_port}:${local_host}:${local_port}" \
                "${ssh_user}@${SSH_HOST}" || ssh_exit_code=$?
        fi
        echo "SSH tunnel disconnected (exit code: ${ssh_exit_code}); reconnecting in 5s..."
        sleep 5
    done

    wait "${frontend_pid}"
}
