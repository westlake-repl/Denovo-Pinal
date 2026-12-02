"""Optional ProTrek scoring evaluator (local model, remote API, or disabled)."""

import logging
import os
import sys
from typing import Optional

from app import config

logger = logging.getLogger("rich")


class ProTrekEvaluator:
    """Compute sequence-text alignment score using ProTrek."""

    def __init__(
        self,
        mode: Optional[str] = None,
        repo_dir: Optional[str] = None,
        weight_dir: Optional[str] = None,
        api_url: Optional[str] = None,
    ) -> None:
        self.mode = (mode or config.PROTREK_MODE or "off").lower()
        self.repo_dir = repo_dir if repo_dir is not None else config.PROTREK_REPO_DIR
        self.weight_dir = (
            weight_dir if weight_dir is not None else config.PROTREK_WEIGHT_DIR
        )
        self.api_url = api_url or config.PROTREK_API_URL
        self.model = None
        self.client = None

    def load(self) -> None:
        if self.mode == "off":
            logger.info("ProTrek scoring is disabled (PROTREK_MODE=off).")
            return

        if self.mode == "api":
            logger.info(f"ProTrek scoring configured to use API: {self.api_url}")
            return

        if self.mode != "local":
            raise ValueError(
                f"Unsupported PROTREK_MODE: '{self.mode}'. Expected 'local', 'api', or 'off'."
            )

        if not self.repo_dir or not self.weight_dir:
            raise ValueError(
                "PROTREK_MODE=local requires PROTREK_REPO_DIR and PROTREK_WEIGHT_DIR in app/.env."
            )

        if self.repo_dir not in sys.path:
            sys.path.append(self.repo_dir)

        from model.claprot.claprot_trimodal_model import CLAProtTrimodalModel

        model_config = {
            "protein_config": os.path.join(self.weight_dir, "esm2_t33_650M_UR50D"),
            "text_config": os.path.join(
                self.weight_dir,
                "BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
            ),
            "structure_config": os.path.join(self.weight_dir, "foldseek_t30_150M"),
            "from_checkpoint": os.path.join(
                self.weight_dir, "ProTrek_650M_UniRef50.pt"
            ),
            "load_protein_pretrained": False,
            "load_text_pretrained": False,
        }
        self.model = CLAProtTrimodalModel(**model_config)
        self.model.to("cpu").eval()
        logger.info("ProTrek local model loaded successfully.")

    def _get_api_client(self):
        if self.client is None:
            from gradio_client import Client

            self.client = Client(self.api_url)
        return self.client

    def score(
        self, seq: str, text: str, seq_type: str = "prot"
    ) -> Optional[float]:
        if self.mode == "off":
            return None

        if self.mode == "api":
            try:
                client = self._get_api_client()
                result = client.predict(
                    input_type_1="sequence" if seq_type == "prot" else "structure",
                    input_1=seq,
                    input_type_2="text",
                    input_2=text,
                    api_name="/compute_score",
                )
                return float(result["label"])
            except Exception as exc:
                self.client = None
                logger.warning(f"ProTrek API scoring failed: {exc}")
                return None

        if self.model is None:
            raise RuntimeError("ProTrekEvaluator is not loaded. Call load() first.")

        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.cuda.empty_cache()
        self.model.to(device)

        seq_list = [seq] if not isinstance(seq, list) else seq
        text_list = [text] if not isinstance(text, list) else text

        try:
            with torch.no_grad():
                if seq_type == "prot":
                    seq_repr = self.model.get_protein_repr(seq_list)
                else:
                    seq_repr = self.model.get_structure_repr(seq_list)
                text_repr = self.model.get_text_repr(text_list)

                sim = torch.matmul(text_repr, seq_repr.T) / self.model.temperature
                sim_mask = torch.eye(sim.size(0), device=sim.device)
                sim = sim.masked_fill(sim_mask == 0, -1e9)
                sim = sim.max(dim=1)[0]
                return float(sim.item())
        finally:
            self.model.to("cpu")
