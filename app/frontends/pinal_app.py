"""Gradio frontend for Pinal de novo protein design from natural language."""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr
import requests

from app import config
from app.common.formatting import (
    strip_structure_tokens,
    to_pinal_markdown,
    write_tsv_temp,
)

SAMPLES = [
    ["Actin."],
    ["This is the protein's designated term, Malate dehydrogenase."],
    [
        "Catalysis is achieved through this protein's enzymatic function, "
        "facilitating the reaction: (S)-malate + NAD(+) = H(+) + NADH + oxaloacetate."
    ],
    [
        "The cofactor that is vital for the optimal functioning of this protein is zinc ion (Zn(2+)). "
        "This zinc ion binds to each subunit of the protein, contributing to its catalytic activity. "
        "Zinc is well-known for its role in stabilizing the structure of metalloenzymes, which is a "
        "category this protein falls into. The binding of the zinc ion is crucial for the protein to "
        "perform its catalytic function effectively, which involves the hydrolytic deamination of "
        "adenosine and 2'-deoxyadenosine, converting them into inosine and 2'-deoxyinosine, respectively. "
        "Without the zinc ion, the protein would likely be less efficient or unable to perform these "
        "biochemical transformations."
    ],
    [
        "The GO term encompassing ATP hydrolysis activity involves molecular function for this protein. "
        "Part of the ABC transporter complex PstSACB involved in phosphate import In charge of facilitating "
        "the energy coupling required for the transport system. Lactobacillales encompasses the source "
        "organism of this protein in the taxonomic hierarchy. The protein sequence derives from the organism "
        "named Streptococcus agalactiae serotype III (strain NEM316). gbs1950 is the Ordered Locus Name "
        "assigned to the gene associated with this protein. plasma membrane is encompassed by the GO term "
        "associated with this protein regarding cellular component. The GO term of this protein covers "
        "ATPase-coupled phosphate ion transmembrane transporter activity with respect to molecular function. "
        "In regards to molecular function, the GO term associated with this protein integrates inorganic "
        "phosphate transmembrane transporter activity. The specific location of this protein can be found at "
        "Cell membrane. The complex is composed of two ATP-binding proteins (PstB), two transmembrane "
        "proteins (PstC and PstA) and a solute-binding protein (PstS)."
    ],
]

INPUT_INFO = (
    "Pinal accepts keywords, short sentences, and long sentences as input. "
    "<a href='https://chatgpt.com/'>ChatGPT</a>, "
    "<a href='https://llama3.replicate.dev/'>Llama</a>, and other "
    "<a href='https://poe.com/'>LLMs</a> are recommended to optimize the description."
)


def load_example(example):
    return example[0]


def clear_results():
    return "", "", gr.update(visible=False)


def request_pinal_design(user_input: str, designed_num: int):
    if not user_input or not user_input.strip():
        raise gr.Error("Please provide a description of the desired protein.")

    design_params = {
        "input": user_input,
        "designed_num": designed_num,
    }
    try:
        url = f"{config.PINAL_MANAGER_URL}/design"
        response = requests.get(url=url, params=design_params).json()
        if "error" in response:
            raise gr.Error(response["error"])
        with open(response["file_path"], "r", encoding="utf-8") as fh:
            records = json.load(fh)
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error("The system is busy. Please try again later.") from exc

    display_rows = []
    download_rows = []
    for item in records:
        if "sequence" not in item:
            continue
        logp_per_token = (item["sequence_logp"] + item["structure_logp"]) / len(
            item["sequence"]
        )
        protrek_val = item.get("protrek_score")
        protrek_display = "N/A" if protrek_val is None else protrek_val
        display_rows.append(
            {
                "Log(p) Per Token": logp_per_token,
                "Protrek Score": protrek_display,
                "Protein Sequence": item["sequence"],
            }
        )
        download_rows.append(
            {
                "Log(p) Per Token": logp_per_token,
                "Protrek Score": protrek_display,
                "Protein Sequence": item["sequence"],
                "Foldseek 3Di Sequence": strip_structure_tokens(item["structure"]),
            }
        )

    if not display_rows:
        raise gr.Error("No valid protein sequences were generated. Please try again.")

    markdown_out = to_pinal_markdown(display_rows)
    tsv_path = write_tsv_temp(download_rows, prefix="pinal_results_")
    return markdown_out, gr.DownloadButton(
        label="Download results", value=tsv_path, visible=True
    )


def build_pinal_ui() -> None:
    if config.CONTACT_EMAILS:
        gr.Markdown(
            f"### <span style='color: red;'>If you have any questions, feel free to contact {config.CONTACT_EMAILS}.</span>"
        )
    gr.Markdown("# Programmable protein design from natural language")
    gr.Markdown(
        "# >>> Read [FAQs](https://github.com/westlake-repl/Denovo-Pinal/wiki/FAQs)"
    )

    notes = [
        "*Note 1: The online server uses 15.5B T2struct and 760M SaProt-T to design proteins. "
        "For other versions of Pinal, please refer to [GitHub](https://github.com/westlake-repl/Denovo-Pinal).*",
        "*Note 2: The online server has restrictions on protein length (maximum 1024 amino acids) "
        "and does not support viral protein design for security considerations.*",
    ]
    if config.SAPROT_DEMO_URL:
        notes.append(
            "*Note 3: If you want to further edit the protein designed by Pinal, or design a protein "
            f"based on a partial protein sequence and structure, please visit [SaProt-T]({config.SAPROT_DEMO_URL}).*"
        )
    gr.Markdown("\n> \n".join(f"> {note}" for note in notes))

    with gr.Row(equal_height=True):
        with gr.Column():
            with gr.Row():
                input_box = gr.Text(
                    label="Input: the description of the desired protein.",
                    scale=4,
                    lines=5,
                    info=INPUT_INFO,
                )
                designed_num = gr.Slider(
                    minimum=5,
                    maximum=30,
                    value=5,
                    step=5,
                    label="The number of proteins",
                    scale=1,
                )

            examples = gr.Dataset(
                samples=SAMPLES, components=[input_box], label="Input examples"
            )
            examples.click(fn=load_example, inputs=[examples], outputs=input_box)

            with gr.Row():
                design_btn = gr.Button(value="✍️ Design")
                clear_btn = gr.Button(value="🧹 Clear")

    with gr.Column():
        results = gr.Markdown(label="results", height=450)
        with gr.Row():
            download_btn = gr.DownloadButton(label="Download results", visible=False)

        design_btn.click(
            fn=request_pinal_design,
            inputs=[input_box, designed_num],
            outputs=[results, download_btn],
            concurrency_limit=6,
        )
        clear_btn.click(
            fn=clear_results, outputs=[input_box, results, download_btn]
        )

    if config.ICP_RECORD:
        gr.HTML(
            f"""
            <div style="
                text-align: center;
                margin-top: 40px;
                padding: 18px 0;
                color: #666;
                font-size: 14px;
                border-top: 1px solid #eee;
            ">
                <a href="https://beian.miit.gov.cn/"
                   target="_blank"
                   rel="noopener noreferrer"
                   style="color: #666; text-decoration: none;">
                    {config.ICP_RECORD}
                </a>
            </div>
            """
        )


def create_demo() -> gr.Blocks:
    with gr.Blocks(title="Pinal (从头设计蛋白质)") as demo:
        build_pinal_ui()
    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(
        server_name=config.PINAL_FRONTEND_HOST,
        server_port=config.PINAL_FRONTEND_PORT,
    )
