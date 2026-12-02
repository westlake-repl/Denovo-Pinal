"""Networking and worker state helpers shared by the FastAPI manager and workers."""

import os
import socket
from pathlib import Path


def get_ip() -> str:
    """Return the host's preferred outbound IP, falling back to loopback if offline."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def check_port(ip: str, port: int, timeout: float = 1.0) -> bool:
    """Return True if a TCP connection to ``(ip, port)`` succeeds."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((ip, int(port))) == 0
    except OSError:
        return False
    finally:
        sock.close()


def check_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    return check_port(host, port)


def find_free_port(start_port: int, host: str = "127.0.0.1") -> int:
    port = int(start_port)
    while check_port_in_use(port, host=host):
        port += 1
    return port


def set_worker_state(server_list_dir: Path, ip: str, port: int, state: str) -> Path:
    server_list_dir.mkdir(parents=True, exist_ok=True)
    flag_path = server_list_dir / f"{ip}:{port}.flag"
    flag_path.write_text(state, encoding="utf-8")
    return flag_path


def get_idle_node(server_list_dir: Path) -> str:
    """Find the least-recently-updated reachable worker whose flag file says ``idle``."""
    server_list_dir.mkdir(parents=True, exist_ok=True)
    flag_files = [
        name for name in os.listdir(server_list_dir) if name.endswith(".flag")
    ]
    flag_files.sort(key=lambda name: os.path.getmtime(server_list_dir / name))

    for flag_name in flag_files:
        ip_port = flag_name[:-len(".flag")]
        ip, port_str = ip_port.rsplit(":", 1)
        flag_path = server_list_dir / flag_name

        if not check_port(ip, int(port_str)):
            try:
                flag_path.unlink()
            except FileNotFoundError:
                pass
            continue

        state = flag_path.read_text(encoding="utf-8").strip()
        if state == "idle":
            return ip_port

    raise RuntimeError("No idle node available")
