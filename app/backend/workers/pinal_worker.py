"""GPU inference worker serving Pinal de novo protein design requests."""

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

from app.common.design_service import PinalService
from app.common.evaluate_utils import ProTrekEvaluator
from app.common.net_utils import find_free_port, get_ip, set_worker_state
from utils.design_utils import logger

app = FastAPI(title="Pinal Design Worker")

CACHE_DIR = config.PINAL_SERVER_DIR / "cache"
SERVER_LIST_DIR = config.PINAL_SERVER_DIR / "server_list"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SERVER_LIST_DIR.mkdir(parents=True, exist_ok=True)

HOST_IP = get_ip()
PORT = config.PINAL_WORKER_START_PORT

pinal_service = PinalService()
protrek_evaluator = ProTrekEvaluator()


@app.get("/design")
def design(manager_ip_port: str, input: str, designed_num: int):
    try:
        set_worker_state(SERVER_LIST_DIR, HOST_IP, PORT, "busy")

        results = pinal_service.design(input, designed_num)
        for item in results:
            item["protrek_score"] = protrek_evaluator.score(item["sequence"], input)

        timezone = pytz.timezone("Asia/Shanghai")
        timestamp = datetime.now(timezone).strftime("%dD_%mM_%YY_%Hh_%Mm_%Ss")
        file_path = CACHE_DIR / f"{timestamp}-{HOST_IP}:{PORT}.json"

        payload = list(results) + [{"input": input}]
        with file_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh)

        return {"file_path": str(file_path)}
    except Exception as exc:
        logger.error(f"Design error: {exc}\n{traceback.format_exc()}")
        return {"error": str(exc)}
    finally:
        set_worker_state(SERVER_LIST_DIR, HOST_IP, PORT, "idle")


if __name__ == "__main__":
    PORT = find_free_port(config.PINAL_WORKER_START_PORT)
    logger.info(f"Starting Pinal Design Worker at {HOST_IP}:{PORT}")

    pinal_service.load()
    protrek_evaluator.load()
    set_worker_state(SERVER_LIST_DIR, HOST_IP, PORT, "idle")

    uvicorn.run(app, host="0.0.0.0", port=PORT)
