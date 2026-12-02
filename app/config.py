"""Central configuration loader for Denovo-Pinal Gradio/FastAPI apps.

Reads environment variables from ``app/.env`` (if present) without overwriting
variables already exported in the shell environment.
"""

import os
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
DEFAULT_ENV_PATH = APP_DIR / ".env"


def load_env_file(env_path: Path = DEFAULT_ENV_PATH, override: bool = False) -> None:
    """Parse a simple KEY=VALUE .env file into ``os.environ``."""
    if not env_path.is_file():
        return

    with env_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if override or key not in os.environ:
                os.environ[key] = value


# Load app/.env on import so downstream imports (e.g. utils.design_utils)
# see PINAL_MODEL_ROOT, T2struct_NAME, DEFAULT_MODEL_T2STRUCT, etc.
load_env_file()


def get_env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def get_env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def resolve_repo_path(path_str: str) -> str:
    """Resolve relative paths against the repository root."""
    if not path_str:
        return ""
    p = Path(path_str)
    if p.is_absolute():
        return str(p)
    return str((REPO_ROOT / p).resolve())


# ==================== Model Settings ====================
PINAL_MODEL_ROOT = resolve_repo_path(get_env("PINAL_MODEL_ROOT", "weights/Pinal"))
T2STRUCT_NAME = get_env("T2struct_NAME", "T2struct-15.5B")
DEFAULT_MODEL_T2STRUCT = get_env("DEFAULT_MODEL_T2STRUCT", "pytorch_model.bin")
SAPROT_T_NAME = get_env("SAPROT_T_NAME", "SaProt-T")
SAPROT_O_NAME = get_env("SAPROT_O_NAME", "SaProt-O")

# ==================== Service Ports & URLs ====================
PINAL_FRONTEND_HOST = get_env("PINAL_FRONTEND_HOST", "127.0.0.1")
PINAL_FRONTEND_PORT = get_env_int("PINAL_FRONTEND_PORT", 7860)
SAPROT_FRONTEND_HOST = get_env("SAPROT_FRONTEND_HOST", "127.0.0.1")
SAPROT_FRONTEND_PORT = get_env_int("SAPROT_FRONTEND_PORT", 7720)

MANAGER_HOST = get_env("MANAGER_HOST", "0.0.0.0")
MANAGER_PORT = get_env_int("MANAGER_PORT", 7861)
PINAL_MANAGER_URL = get_env("PINAL_MANAGER_URL", f"http://127.0.0.1:{MANAGER_PORT}").rstrip("/")
SAPROT_MANAGER_URL = get_env("SAPROT_MANAGER_URL", f"http://127.0.0.1:{MANAGER_PORT}").rstrip("/")

PINAL_WORKER_START_PORT = get_env_int("PINAL_WORKER_START_PORT", 7862)
SAPROT_WORKER_START_PORT = get_env_int("SAPROT_WORKER_START_PORT", 7862)

# ==================== Public UI Defaults ====================
CONTACT_EMAILS = get_env(
    "CONTACT_EMAILS",
    "<daifengyuan@westlake.edu.cn> or <yuanfajie@westlake.edu.cn>",
)
ICP_RECORD = get_env("ICP_RECORD", "浙ICP备2024142630号-1")
SAPROT_DEMO_URL = get_env("SAPROT_DEMO_URL", "")

# ==================== ProTrek & Foldseek ====================
PROTREK_MODE = get_env("PROTREK_MODE", "off").lower()
PROTREK_REPO_DIR = resolve_repo_path(get_env("PROTREK_REPO_DIR", ""))
PROTREK_WEIGHT_DIR = resolve_repo_path(get_env("PROTREK_WEIGHT_DIR", ""))
PROTREK_API_URL = get_env("PROTREK_API_URL", "http://search-protrek.com/")

FOLDSEEK_EXEC_PATH = resolve_repo_path(get_env("FOLDSEEK_EXEC_PATH", "assets/bin/foldseek"))
UNIREF50_LMDB_PATH = resolve_repo_path(get_env("UNIREF50_LMDB_PATH", ""))

# ==================== Runtime Directories ====================
SERVERS_DIR = APP_DIR / "backend" / "servers"
PINAL_SERVER_DIR = SERVERS_DIR / "design"
SAPROT_SERVER_DIR = SERVERS_DIR / "SequenceDesign"
