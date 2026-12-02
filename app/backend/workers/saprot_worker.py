"""GPU inference worker serving SaProt-T and SaProt-O sequence design requests."""

import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import config  # noqa: E402, F401 - load app/.env before model imports

import pytz
import uvicorn
from fastapi import FastAPI

from app.common.design_service import SaProtService
from app.common.net_utils import find_free_port, get_ip, set_worker_state
from utils.design_utils import logger

app = FastAPI(title="SaProt Sequence Design Worker")

CACHE_DIR = config.SAPROT_SERVER_DIR / "cache"
SERVER_LIST_DIR = config.SAPROT_SERVER_DIR / "server_list"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SERVER_LIST_DIR.mkdir(parents=True, exist_ok=True)

HOST_IP = get_ip()
PORT = config.SAPROT_WORKER_START_PORT

saprot_service = SaProtService()


@app.get("/SequenceDesign")
def sequence_design(
    manager_ip_port: str,
    input: str,
    amino_acid_seq: str,
    foldseek_seq: str,
    designed_num: int,
    sample_temperature: float,
    saprot_type: str = "SaProt-T",
):
    try:
        if len(foldseek_seq) != len(amino_acid_seq):
            raise ValueError(
                "The length of foldseek_seq and amino_acid_seq should be the same."
            )
        set_worker_state(SERVER_LIST_DIR, HOST_IP, PORT, "busy")

        results = saprot_service.design(
            desc=input,
            foldseek_seq=foldseek_seq,
            amino_acid_seq=amino_acid_seq,
            designed_num=designed_num,
            sample_temperature=sample_temperature,
            saprot_type=saprot_type,
        )

        timezone = pytz.timezone("Asia/Shanghai")
        timestamp = datetime.now(timezone).strftime("%dD_%mM_%YY_%Hh_%Mm_%Ss")
        file_path = CACHE_DIR / f"{timestamp}-{HOST_IP}:{PORT}.json"
        logger.info(
            f"Saved results to {file_path} (designed_num={designed_num}, saprot_type={saprot_type})"
        )

        payload = list(results) + [{"input": input, "saprot_type": saprot_type}]
        with file_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh)

        return {"file_path": str(file_path)}
    except Exception as exc:
        logger.error(f"SequenceDesign error: {exc}\n{traceback.format_exc()}")
        return {"error": str(exc)}
    finally:
        set_worker_state(SERVER_LIST_DIR, HOST_IP, PORT, "idle")


if __name__ == "__main__":
    PORT = find_free_port(config.SAPROT_WORKER_START_PORT)
    logger.info(f"Starting SaProt Sequence Design Worker at {HOST_IP}:{PORT}")

    saprot_service.load()
    set_worker_state(SERVER_LIST_DIR, HOST_IP, PORT, "idle")

    uvicorn.run(app, host="0.0.0.0", port=PORT)
