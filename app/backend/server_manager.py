"""Unified FastAPI server manager routing requests to idle GPU workers."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import requests
import uvicorn
from fastapi import FastAPI

from app import config
from app.common.net_utils import get_idle_node, get_ip

app = FastAPI(title="Denovo-Pinal Server Manager")

FUNCTION_MAP = {
    "design": config.PINAL_SERVER_DIR / "server_list",
    "SequenceDesign": config.SAPROT_SERVER_DIR / "server_list",
}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/design")
def design(input: str, designed_num: int):
    """Forward a Pinal de novo protein design request to an idle worker."""
    try:
        ip_port = get_idle_node(FUNCTION_MAP["design"])
    except Exception as exc:
        return {"error": str(exc)}

    url = f"http://{ip_port}/design"
    params = {
        "manager_ip_port": f"{get_ip()}:{config.MANAGER_PORT}",
        "input": input,
        "designed_num": designed_num,
    }
    response = requests.get(url=url, params=params)
    return response.json()


@app.get("/SequenceDesign")
def sequence_design(
    input: str,
    amino_acid_seq: str,
    foldseek_seq: str,
    designed_num: int,
    sample_temperature: float,
    saprot_type: str = "SaProt-T",
):
    """Forward a SaProt-T/SaProt-O sequence design request to an idle worker."""
    try:
        ip_port = get_idle_node(FUNCTION_MAP["SequenceDesign"])
    except Exception as exc:
        return {"error": str(exc)}

    url = f"http://{ip_port}/SequenceDesign"
    params = {
        "manager_ip_port": f"{get_ip()}:{config.MANAGER_PORT}",
        "input": input,
        "amino_acid_seq": amino_acid_seq,
        "foldseek_seq": foldseek_seq,
        "designed_num": designed_num,
        "sample_temperature": sample_temperature,
        "saprot_type": saprot_type,
    }
    response = requests.get(url=url, params=params)
    return response.json()


if __name__ == "__main__":
    uvicorn.run(app, host=config.MANAGER_HOST, port=config.MANAGER_PORT)
