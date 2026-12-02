"""Inference service wrappers over ``utils.design_utils`` for web workers."""

import math
from typing import Dict, List, Optional

from app import config  # noqa: F401 - ensures app/.env is loaded before utils.design_utils
from utils.design_utils import (
    SaProtGeneration,
    SaProtPrepareGenerationInputs,
    T2structDefaultGenerationConfig,
    T2structGeneration,
    T2structPrepareGenerationInputs,
    load_SaProtO_and_tokenizers,
    load_SaProtT_and_tokenizers,
    load_pinal,
    logger,
)


def desc_sanity_check(desc: str) -> str:
    desc = desc.strip()
    if desc and not desc.endswith("."):
        logger.info("Appending trailing period to description.")
        desc += "."
    return desc


def deduplicate_tuples(tuple_list, key_index: int = 0):
    seen = set()
    deduplicated = []
    for item in tuple_list:
        key = item[key_index]
        if key not in seen:
            seen.add(key)
            deduplicated.append(item)
    return deduplicated


class PinalService:
    """Stateful wrapper around ``utils.design_utils`` for the Pinal design worker."""

    def __init__(
        self,
        t2struct_name: Optional[str] = None,
        saprot_name: Optional[str] = None,
    ) -> None:
        self.t2struct_name = t2struct_name or config.T2STRUCT_NAME
        self.saprot_name = saprot_name or config.SAPROT_T_NAME
        self.t2struct = None
        self.text_tokenizer = None
        self.structure_tokenizer = None
        self.saprot = None
        self.saprot_text_tokenizer = None
        self.saprot_tokenizer = None

    def load(self) -> None:
        (
            self.t2struct,
            self.text_tokenizer,
            self.structure_tokenizer,
            self.saprot,
            self.saprot_text_tokenizer,
            self.saprot_tokenizer,
        ) = load_pinal(
            t2struct_name=self.t2struct_name,
            saprot_name=self.saprot_name,
        )

    def design(
        self,
        desc: str,
        num: int,
        temperature: float = 1.0,
        min_length: int = 20,
        batch_size: int = 5,
        max_retry_rounds: int = 10,
    ) -> List[Dict]:
        if self.t2struct is None or self.saprot is None:
            raise RuntimeError("PinalService is not loaded. Call load() first.")

        logger.info("Start designing...")
        desc = desc_sanity_check(desc)
        structures, structures_logp, sequences, sequences_logp = [], [], [], []

        t2struct_inputs = T2structPrepareGenerationInputs(
            self.t2struct, desc, self.text_tokenizer, self.structure_tokenizer
        )
        t2struct_cfg = T2structDefaultGenerationConfig(
            temperature=temperature, min_length=min_length
        )

        num_rounds = max(1, math.ceil(num / batch_size))
        for round_idx in range(num_rounds):
            t2struct_res = T2structGeneration(
                self.t2struct,
                t2struct_inputs,
                t2struct_cfg,
                self.structure_tokenizer,
                num_return_sequences=batch_size,
            )
            structures.extend(t2struct_res["structure"])
            structures_logp.extend(t2struct_res["structure_logp"])

            saprot_inputs = SaProtPrepareGenerationInputs(
                t2struct_res["structure"],
                desc,
                self.saprot_text_tokenizer,
                self.saprot_tokenizer,
                max_prot_length=1536,
                max_text_length=512,
            )
            saprot_res = SaProtGeneration(
                self.saprot,
                saprot_inputs,
                self.saprot_tokenizer,
                saprot_sample_type="argmax",
            )
            sequences.extend(saprot_res["sequence"])
            sequences_logp.extend(saprot_res["sequence_logp"])
            pct = min(100, int((round_idx + 1) * 100 / num_rounds))
            logger.info(f"{pct} % Sequence Design Done")

        # Re-generate if duplicated sequences reduced the unique count below num
        retry_idx = 0
        while len(set(sequences)) < num and retry_idx < max_retry_rounds:
            logger.info(
                f"Some sequences are duplicated, re-generate round {retry_idx}, "
                f"current unique count {len(set(sequences))}..."
            )
            retry_idx += 1
            t2struct_res = T2structGeneration(
                self.t2struct,
                t2struct_inputs,
                t2struct_cfg,
                self.structure_tokenizer,
                num_return_sequences=batch_size,
            )
            structures.extend(t2struct_res["structure"])
            structures_logp.extend(t2struct_res["structure_logp"])

            saprot_inputs = SaProtPrepareGenerationInputs(
                t2struct_res["structure"],
                desc,
                self.saprot_text_tokenizer,
                self.saprot_tokenizer,
                max_prot_length=1536,
                max_text_length=512,
            )
            saprot_res = SaProtGeneration(
                self.saprot,
                saprot_inputs,
                self.saprot_tokenizer,
                saprot_sample_type="argmax",
            )
            sequences.extend(saprot_res["sequence"])
            sequences_logp.extend(saprot_res["sequence_logp"])

        results = list(zip(structures, structures_logp, sequences, sequences_logp))
        results = [item for item in results if len(item[2]) > 0]
        results = deduplicate_tuples(results, key_index=2)
        results = sorted(
            results,
            key=lambda x: (x[1] + x[3]) / len(x[2]),
            reverse=True,
        )
        return [
            {
                "structure": item[0],
                "structure_logp": item[1],
                "sequence": item[2],
                "sequence_logp": item[3],
            }
            for item in results[:num]
        ]


class SaProtService:
    """Stateful wrapper holding SaProt-T and SaProt-O for the sequence design worker."""

    def __init__(
        self,
        saprot_t_name: Optional[str] = None,
        saprot_o_name: Optional[str] = None,
    ) -> None:
        self.saprot_t_name = saprot_t_name or config.SAPROT_T_NAME
        self.saprot_o_name = saprot_o_name or config.SAPROT_O_NAME
        self.saprot_t = None
        self.saprot_o = None
        self.text_tokenizer = None
        self.saprot_tokenizer = None

    def load(self) -> None:
        self.saprot_t, self.text_tokenizer, self.saprot_tokenizer = (
            load_SaProtT_and_tokenizers(self.saprot_t_name)
        )
        self.saprot_o, _, _ = load_SaProtO_and_tokenizers(self.saprot_o_name)
        logger.info("Loaded SaProt-T and SaProt-O successfully.")

    @staticmethod
    def _to_spaced_list(seq: str) -> List[str]:
        return [" ".join(list(seq))]

    def design(
        self,
        desc: str,
        foldseek_seq: str,
        amino_acid_seq: str,
        designed_num: int,
        sample_temperature: float,
        saprot_type: str = "SaProt-T",
    ) -> List[Dict]:
        if saprot_type == "SaProt-T":
            model = self.saprot_t
            max_text_length = 512
        elif saprot_type == "SaProt-O":
            model = self.saprot_o
            max_text_length = 768
        else:
            raise ValueError("saprot_type should be 'SaProt-T' or 'SaProt-O'.")

        if model is None:
            raise RuntimeError("SaProtService is not loaded. Call load() first.")

        if len(foldseek_seq) != len(amino_acid_seq):
            raise ValueError(
                "The length of foldseek_seq and amino_acid_seq should be the same."
            )

        structures = self._to_spaced_list(foldseek_seq)
        sequences = self._to_spaced_list(amino_acid_seq)

        saprot_inputs = SaProtPrepareGenerationInputs(
            structures,
            desc,
            self.text_tokenizer,
            self.saprot_tokenizer,
            sequences=sequences,
            max_prot_length=1536,
            max_text_length=max_text_length,
        )

        results: List[Dict] = []
        for _ in range(designed_num):
            saprot_res = SaProtGeneration(
                model,
                saprot_inputs,
                self.saprot_tokenizer,
                saprot_sample_type="multinomial",
                multinomial_temperature=sample_temperature,
            )
            results.append(saprot_res)
        return results
