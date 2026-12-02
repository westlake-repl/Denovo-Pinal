"""Gradio frontend for SaProt-T / SaProt-O protein sequence design and editing."""

import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr
import requests

from app import config
from app.common.formatting import to_saprot_markdown, write_tsv_temp
from utils.foldseek_utils import get_struc_seq

INPUT_INFO = (
    "We accept keywords, short sentences, and long sentences as input. "
    "<a href='https://chatgpt.com/'>ChatGPT</a>, "
    "<a href='https://llama3.replicate.dev/'>Llama</a>, and other "
    "<a href='https://poe.com/'>LLMs</a> are recommended to optimize the description."
)

SAMPLES = [
    ["Actin."],
]

FOLDSEEK_SAMPLES = {
    "Actin.": (
        "dplpfwakewedfqfwifidtfpdqggqdifgqkkwafpdpppcvpppddridgtvrrvvvvvgtdmdgqdalqagpdpvsvlvvvvcvacprvnhqqlr"
        "heyeyegaapydlvrllvvvccscpvsvhqwyayaylqlllcvlvvdqfawefeaalfwtkiwggdrsdtdnqlididrdhnvlllvllqvvvvvvvdhq"
        "ddpnssvvssvcqlpqaaadldlvvqvvclvvdqpskdwdqdpvrdididtssrhvslccqqvvcsvpdpdhhslvsnvsslvsddpvrslvhqchyeya"
        "ydrvphhcpqvnsqvsncvvddvphdgdydydnvrncssvssvsplspdpvnpvlidgsvncvvppssvnvvrhd"
    )
}

AA_SAMPLES = {
    "Actin.": (
        "#D##I#####D#G#####AGFA#D#A###V#P####R###Q#####M######VG##AQ#K#########I###IVT###D###I#H#T##N#L###P#E"
        "###################TQ###########Y############G###G#V#######TH######G####H######L##R#LT######LT######"
        "#######IVR####K#####L##E#EM#T###S####K##E#####V#T###E#########QPS####E#CG####TFN#####D##I##D#Y######"
        "#######G#####Q###T##AP#####K####P####S##I#####A###TFQ####S#QEYDE#GP########"
    )
}

CUSTOM_CSS = """
#submit-button {
    height: 90px;
    line-height: 75px;
}

#custom-radio {
    height: 87px;
}
"""

_protrek_client = None
_ur50_env = None
_ur50_txn = None
_uniprot_id_to_protein: Dict[str, Tuple[str, str]] = {}


def get_protrek_client():
    """Create the ProTrek client lazily so startup does not fail on transient outages."""
    global _protrek_client
    if _protrek_client is None:
        from gradio_client import Client

        _protrek_client = Client(config.PROTREK_API_URL)
    return _protrek_client


def _get_uniref50_txn():
    """Lazily open the local UniRef50 LMDB database when ProTrek search is used."""
    global _ur50_env, _ur50_txn
    if _ur50_txn is not None:
        return _ur50_txn

    if not config.UNIREF50_LMDB_PATH or not os.path.exists(config.UNIREF50_LMDB_PATH):
        raise gr.Error(
            "UniRef50 LMDB path is not configured or does not exist. "
            "Set UNIREF50_LMDB_PATH in app/.env to enable ProTrek structure search."
        )

    import lmdb

    _ur50_env = lmdb.open(config.UNIREF50_LMDB_PATH, readonly=True, lock=False)
    _ur50_txn = _ur50_env.begin()
    return _ur50_txn


def get_foldseek_seq(uniprot_id: str) -> Optional[Tuple[str, str]]:
    txn = _get_uniref50_txn()
    try:
        raw = txn.get(uniprot_id.encode())
        if raw is None:
            return None
        record = json.loads(raw.decode())
        return record["seq"], record["foldseek_seq"]
    except Exception:
        return None


def load_example(example):
    desc = example[0]
    return (
        desc,
        FOLDSEEK_SAMPLES.get(desc, ""),
        AA_SAMPLES.get(desc, ""),
        "amino acid and foldseek 3Di sequence",
    )


def update_structure_input(selected_opt: str):
    if selected_opt == "amino acid and foldseek 3Di sequence":
        return (
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
        )
    if selected_opt == ".pdb/.cif file":
        return (
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
        )
    if selected_opt == "search by ProTrek":
        return (
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=True),
        )
    raise ValueError("Invalid input format")


def parse_pdb_file(file_path: str, chain: str):
    if " " in file_path:
        renamed_path = file_path.replace(" ", "_")
        os.rename(file_path, renamed_path)
        file_path = renamed_path

    try:
        seq_dict = get_struc_seq(
            config.FOLDSEEK_EXEC_PATH, file_path, chains=[chain], process_id=0
        )
        return seq_dict[chain][0].upper(), seq_dict[chain][1].lower()
    except KeyError as exc:
        raise gr.Error(
            f"Chain '{chain}' not found in the PDB/CIF file. Please check the chain ID and try again."
        ) from exc
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def request_saprot_design(
    user_input: str,
    designed_num: int,
    foldseek_seq: str,
    amino_acid_seq: str,
    sample_temperature: float,
    saprot_type: str,
):
    design_params = {
        "input": user_input,
        "designed_num": designed_num,
        "foldseek_seq": foldseek_seq,
        "amino_acid_seq": amino_acid_seq,
        "sample_temperature": sample_temperature,
        "saprot_type": saprot_type,
    }
    try:
        url = f"{config.SAPROT_MANAGER_URL}/SequenceDesign"
        response = requests.get(url=url, params=design_params).json()
        if "error" in response:
            raise gr.Error(response["error"])
        with open(response["file_path"], "r", encoding="utf-8") as fh:
            records = json.load(fh)
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error("The system is busy. Please try again later.") from exc

    display_rows = [
        {"Protein Sequence": item["sequence"][0]}
        for item in records
        if "sequence" in item
    ]
    download_rows = [
        {
            "Protein Sequence": item["sequence"][0],
            "Foldseek 3Di Sequence": foldseek_seq,
        }
        for item in records
        if "sequence" in item
    ]
    if not display_rows:
        raise gr.Error("No valid sequences were generated. Please try again.")

    markdown_out = to_saprot_markdown(display_rows)
    tsv_path = write_tsv_temp(download_rows, prefix="saprot_results_")
    return markdown_out, gr.DownloadButton(
        label="Download results", value=tsv_path, visible=True
    )


def wrap_saprot_sequence_design(
    user_input: str,
    designed_num: int,
    structure_input_opt: str,
    foldseek_input: str,
    amino_acid_input: str,
    pdb_seq: str,
    pdb_struc: str,
    search_result_struc: str,
    search_result_seq: str,
    sample_temperature: float,
    saprot_type: str = "SaProt-T",
):
    if user_input == "":
        gr.Warning(
            "💡Empty description detected. Providing details will improve the design quality!",
            duration=5,
        )

    if structure_input_opt == "amino acid and foldseek 3Di sequence":
        foldseek_seq = foldseek_input
        amino_acid_seq = amino_acid_input
    elif structure_input_opt == ".pdb/.cif file":
        foldseek_seq = pdb_struc
        amino_acid_seq = pdb_seq
    elif structure_input_opt == "search by ProTrek":
        amino_acid_seq = search_result_seq
        foldseek_seq = search_result_struc
    else:
        raise ValueError("Invalid input format")

    if foldseek_seq == "" or amino_acid_seq == "":
        raise gr.Error(
            "The given foldseek 3Di sequence or amino acid sequence is empty!"
        )
    if len(foldseek_seq) != len(amino_acid_seq):
        raise gr.Error(
            "The length of foldseek 3Di sequence and amino acid sequence are not equal!"
        )
    if "#" not in amino_acid_seq:
        raise gr.Error(
            "The amino acid sequence should contain at least one '#' for design!"
        )

    return request_saprot_design(
        user_input,
        designed_num,
        foldseek_seq,
        amino_acid_seq,
        sample_temperature,
        saprot_type,
    )


def clear_results():
    return "", "", gr.update(visible=False), "", "", "", ""


def protrek_search(desc: str):
    global _protrek_client, _uniprot_id_to_protein

    if not desc:
        raise gr.Error("The description is not given!")

    # Verify local LMDB availability before making an outbound ProTrek request
    _get_uniref50_txn()

    try:
        client = get_protrek_client()
        result = client.predict(
            input=desc,
            nprobe=1000,
            topk=10,
            input_type="text",
            query_type="sequence",
            subsection_type="Function",
            db="UniRef50",
            api_name="/search",
        )[-1]["value"]["data"]

        uniprot_id2protein: Dict[str, Tuple[str, str]] = {}
        for row in result:
            uniprot_id = row[0]
            protein = get_foldseek_seq(uniprot_id)
            if protein:
                uniprot_id2protein[uniprot_id] = protein
            if len(uniprot_id2protein) == 5:
                break

        if not uniprot_id2protein:
            raise gr.Error("No matching structures found in local UniRef50 LMDB.")

        _uniprot_id_to_protein = uniprot_id2protein
        uniprot_ids = list(uniprot_id2protein.keys())
        return gr.update(
            choices=uniprot_ids,
            value=uniprot_ids[0],
            visible=True,
            interactive=True,
        )
    except gr.Error:
        raise
    except Exception as exc:
        _protrek_client = None
        raise gr.Error(
            "ProTrek API is temporarily unavailable. Please try again later."
        ) from exc


def display_protein(selected_uniprot_id: str):
    if selected_uniprot_id not in _uniprot_id_to_protein:
        return gr.update(visible=True, value=""), gr.update(visible=True, value="")
    seq, struc = _uniprot_id_to_protein[selected_uniprot_id]
    return gr.update(visible=True, value=seq), gr.update(visible=True, value=struc)


def mask_all_amino_acids(
    structure_input_opt: str,
    pdb_struc: str,
    search_result_struc: str,
    foldseek_input: str,
    pdb_seq: str,
    search_result_seq: str,
    amino_acid_input: str,
):
    if structure_input_opt == ".pdb/.cif file":
        return "#" * len(pdb_struc), search_result_seq, amino_acid_input
    if structure_input_opt == "search by ProTrek":
        return pdb_seq, "#" * len(search_result_struc), amino_acid_input
    return pdb_seq, search_result_seq, "#" * len(foldseek_input)


def build_saprot_ui() -> None:
    if config.CONTACT_EMAILS:
        gr.Markdown(
            f"### <span style='color: red;'>If you have any questions, feel free to contact {config.CONTACT_EMAILS}.</span>"
        )
    gr.Markdown(
        "# De Novo Protein Design from Natural Language (The SaProt-T/SaProt-O module)"
    )
    gr.Markdown(
        "## If you do not know how to use SaProt-T/SaProt-O, see "
        "[tutorial](https://github.com/westlake-repl/Denovo-Pinal/wiki/Tutorial#saprot-tsaprot-o-tutorial)."
    )
    gr.Markdown(
        "> *Note: This online demo allows you to design amino acid sequences using a combination "
        "of partial structural information, specified amino acid inputs, and natural language descriptions. "
        "For optimal results, please ensure that the missing structural components account for less than 30% "
        "of the total sequence.*"
    )

    with gr.Row(equal_height=True):
        with gr.Column():
            with gr.Row():
                input_box = gr.Textbox(
                    label="Input: the description of the desired protein.",
                    scale=3,
                    info=INPUT_INFO,
                )
            with gr.Row():
                saprot_type_choice = gr.Radio(
                    ["SaProt-T", "SaProt-O"],
                    label="Choose the version of SaProt",
                    scale=2,
                    value="SaProt-T",
                )
                designed_num = gr.Slider(
                    minimum=5,
                    maximum=50,
                    value=5,
                    step=5,
                    label="The number of proteins",
                    scale=2,
                )
                sample_temperature = gr.Slider(
                    minimum=0.1,
                    maximum=1.0,
                    value=0.1,
                    step=0.1,
                    label="Multinomial sample temperature (default)",
                    scale=2,
                    interactive=True,
                )

            examples = gr.Dataset(
                samples=SAMPLES, components=[input_box], label="Input examples"
            )
            gr.Markdown(
                "**Please select the input format for the protein. Use '#' to indicate the unknown foldseek tokens and amino acids.**"
            )

            with gr.Row():
                structure_input_opt = gr.Radio(
                    [
                        "amino acid and foldseek 3Di sequence",
                        ".pdb/.cif file",
                        "search by ProTrek",
                    ],
                    label="Input format of the protein",
                    scale=1,
                    value="amino acid and foldseek 3Di sequence",
                    elem_id="custom-radio",
                )
                with gr.Column():
                    with gr.Row():
                        chain_input = gr.Textbox(
                            label="Chain (to be extracted from the pdb file)",
                            scale=1,
                            interactive=True,
                            visible=False,
                            value="A",
                        )
                        pdb_upload_btn = gr.UploadButton(
                            label="Upload .pdb/.cif",
                            elem_id="submit-button",
                            scale=1,
                            visible=False,
                        )
                        search_by_protrek = gr.Button(
                            value="🔍 Search by ProTrek",
                            scale=2,
                            elem_id="submit-button",
                            visible=False,
                        )

            pdb_upload_tips = gr.Markdown(
                "**Upload your .pdb or .cif file to extract protein sequence and structure. "
                "You can manually modify protein details, for example, mask some 3Di tokens or amino acids by replacing them with '#'.**",
                visible=False,
            )
            search_by_protrek_tips = gr.Markdown(
                "**Use ProTrek to search for protein structures in UniRef50 and redesign amino acid sequences. "
                "Alternatively, you can search for proteins using the [ProTrek demo](http://search-protrek.com/), "
                "predict protein structures using [AlphaFold3](https://golgi.sandbox.google.com/), "
                "and then upload the .pdb file for further redesign. For more details on ProTrek, visit the official "
                "[GitHub repository](https://github.com/westlake-repl/ProTrek).**",
                visible=False,
            )

            with gr.Row():
                foldseek_input = gr.Textbox(
                    label="Foldseek 3Di sequence (Set '#' if the structure at this position is unknown or inaccurate)",
                    scale=1,
                    placeholder="Input the foldseek 3Di sequence.",
                    visible=True,
                    interactive=True,
                )
                amino_acid_input = gr.Textbox(
                    label="Amino acid sequence (Set '#' if the amino acid at this position needs to be predicted)",
                    scale=1,
                    placeholder="Input the amino acid sequence.",
                    visible=True,
                    interactive=True,
                )

                pdb_struc = gr.Textbox(
                    label="Foldseek 3Di sequence (Set '#' if the structure at this position is unknown or inaccurate)",
                    scale=1,
                    visible=False,
                    interactive=True,
                )
                pdb_seq = gr.Textbox(
                    label="Amino acid sequence (Set '#' if the amino acid at this position needs to be predicted)",
                    scale=1,
                    visible=False,
                    interactive=True,
                )

                with gr.Column():
                    search_result_opt = gr.Radio(
                        choices=["None"],
                        label="Select one of the UniProt IDs",
                        scale=1,
                        value="None",
                        visible=False,
                    )
                    with gr.Row():
                        search_result_struc = gr.Textbox(
                            label="Foldseek 3Di sequence (Set '#' if the structure at this position is unknown or inaccurate)",
                            scale=1,
                            visible=False,
                            interactive=True,
                        )
                        search_result_seq = gr.Textbox(
                            label="Amino acid sequence (Set '#' if the amino acid at this position needs to be predicted)",
                            scale=1,
                            visible=False,
                            interactive=True,
                        )

            with gr.Accordion("Mask amino acid instruction", open=False):
                gr.Markdown(
                    "As shown below, you can manually mark specific positions with '#', and the model will predict the masked amino acids."
                )
                gr.Markdown(
                    "![saprot_demo_instruction](https://i.miji.bid/2025/04/08/381974fd837b80fbfbaac107e87a17a0.png)"
                )
                gr.Markdown(
                    "If you want to do inverse folding, you can click the button below to automatically mask all amino acids."
                )
                mask_all_btn = gr.Button(
                    value="Mask all amino acids", scale=2, visible=True
                )

            search_by_protrek.click(
                fn=protrek_search,
                inputs=[input_box],
                outputs=[search_result_opt],
                concurrency_limit=1,
            )
            pdb_upload_btn.upload(
                parse_pdb_file,
                inputs=[pdb_upload_btn, chain_input],
                outputs=[pdb_seq, pdb_struc],
            )
            search_result_opt.change(
                fn=display_protein,
                inputs=[search_result_opt],
                outputs=[search_result_seq, search_result_struc],
            )
            structure_input_opt.change(
                fn=update_structure_input,
                inputs=[structure_input_opt],
                outputs=[
                    pdb_upload_tips,
                    chain_input,
                    pdb_upload_btn,
                    pdb_seq,
                    pdb_struc,
                    foldseek_input,
                    amino_acid_input,
                    search_by_protrek,
                    search_by_protrek_tips,
                    search_result_opt,
                    search_result_struc,
                    search_result_seq,
                    mask_all_btn,
                ],
            )
            examples.click(
                fn=load_example,
                inputs=[examples],
                outputs=[
                    input_box,
                    foldseek_input,
                    amino_acid_input,
                    structure_input_opt,
                ],
            )
            mask_all_btn.click(
                fn=mask_all_amino_acids,
                inputs=[
                    structure_input_opt,
                    pdb_struc,
                    search_result_struc,
                    foldseek_input,
                    pdb_seq,
                    search_result_seq,
                    amino_acid_input,
                ],
                outputs=[pdb_seq, search_result_seq, amino_acid_input],
            )

            with gr.Row():
                design_btn = gr.Button(value="✍️ Design")
                clear_btn = gr.Button(value="🧹 Clear")

    with gr.Column():
        results = gr.Markdown(label="results", height=450)
        with gr.Row():
            download_btn = gr.DownloadButton(label="Download results", visible=False)

        design_btn.click(
            fn=wrap_saprot_sequence_design,
            inputs=[
                input_box,
                designed_num,
                structure_input_opt,
                foldseek_input,
                amino_acid_input,
                pdb_seq,
                pdb_struc,
                search_result_struc,
                search_result_seq,
                sample_temperature,
                saprot_type_choice,
            ],
            outputs=[results, download_btn],
            concurrency_limit=1,
        )
        clear_btn.click(
            fn=clear_results,
            outputs=[
                input_box,
                results,
                download_btn,
                foldseek_input,
                amino_acid_input,
                pdb_seq,
                pdb_struc,
            ],
        )


def create_demo() -> gr.Blocks:
    with gr.Blocks(title="Pinal: SaProt-T", css=CUSTOM_CSS) as demo:
        build_saprot_ui()
    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(
        server_name=config.SAPROT_FRONTEND_HOST,
        server_port=config.SAPROT_FRONTEND_PORT,
    )
