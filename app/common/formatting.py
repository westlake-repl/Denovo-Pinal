"""Formatting helpers for Gradio Markdown tables and downloadable TSV files."""

import tempfile
from typing import Dict, List

import pandas as pd


PINAL_ANNOTATIONS = (
    '<p style="margin-top: 0; line-height: 0.;"><small>'
    "<sup>[1]</sup> Log(p) per token can be viewed as a foldability confidence metric. "
    "<sup>[2]</sup> ProTrek Score is viewed as the alignment between protein sequence and textual function. "
    'Additionally, we recommend utilizing <a href="https://golgi.sandbox.google.com/">AlphaFold3</a> '
    "to check the foldability of the designed protein.</small></p>\n"
    '<p style="margin-top: 0; line-height: 0.;"><small>'
    "Empirically, a Log(p) value greater than -1 indicates a very high confidence level in the foldable design, "
    "while a Log(p) value between -1 and -2 indicates that a foldable design may exist. "
    "A ProTrek score over 15 indicates strong sequence-text alignment, while a score above 10 suggests a potential match. "
    "For proteins scoring below 10, we recommend using the sequence-to-text tool on the "
    '<a href="http://search-protrek.com/">ProTrek online demo</a> to verify function, '
    "as this direct check can be more reliable than the score itself.</small></p>\n"
    '<p style="margin-top: 0; line-height: 0.;"><small>'
    'In addition to the ProTrek score, we recommend using <a href="http://www.chat-protein.com/">Evolla</a> '
    "to confirm the desired protein function. More details about evaluation metrics can be found in "
    '<a href="https://github.com/westlake-repl/Denovo-Pinal/wiki/FAQs#q3-i-have-designed-several-proteins-using-pinal-how-should-i-select-which-ones-to-validate-experimentally">'
    "FAQ Q3</a>.</small></p>"
)


def strip_structure_tokens(raw_structure: str) -> str:
    """Convert ``'<cls> d q p p p d w a <eos> <pad>'`` into ``'dqpppdwa'``."""
    return "".join(item for item in raw_structure.split() if len(item) == 1)


def to_pinal_markdown(rows: List[Dict]) -> str:
    df = pd.DataFrame(rows)
    out = (
        df.to_markdown()
        .replace(
            "Log(p) Per Token",
            '<div style="width:150px">Log(p) Per Token<sup>[1]</sup></div>',
        )
        .replace(
            "Protrek Score",
            '<div style="width:150px">Protrek Score<sup>[2]</sup></div>',
        )
    )
    return out + "\n" + PINAL_ANNOTATIONS


def to_saprot_markdown(rows: List[Dict]) -> str:
    df = pd.DataFrame(rows)
    return df.to_markdown()


def write_tsv_temp(rows: List[Dict], prefix: str = "pinal_results_") -> str:
    """Write rows to a unique temporary TSV file and return its path."""
    if not rows:
        raise ValueError("Cannot write empty results to TSV file.")

    keys = list(rows[0].keys())
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=prefix,
        suffix=".tsv",
        delete=False,
    ) as fh:
        fh.write("\t".join(keys) + "\n")
        for row in rows:
            fh.write("\t".join(str(row[k]) for k in keys) + "\n")
        return fh.name
