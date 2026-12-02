import torch 
import os
from omegaconf import OmegaConf
from transformers import AutoTokenizer, EsmTokenizer
from collections import OrderedDict
from transformers import GenerationConfig
import torch.nn as nn
import logging
from rich.logging import RichHandler
from tqdm import tqdm
from models import StructureTokenPredictionModel, SaProtIFModel

T2struct_NAMES=["T2struct-1.2B", "T2struct-15.5B"]
SAPROT_NAMES=["SaProt-T", "SaProt-O"]
MODEL_ROOT = os.environ.get("PINAL_MODEL_ROOT", "weights/Pinal")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T2STRUCT = os.environ.get("DEFAULT_MODEL_T2STRUCT", "pytorch_model.bin")
T2struct_NAME = os.environ.get("T2struct_NAME", "T2struct-1.2B")

FORMAT = "%(message)s"
logging.basicConfig(level="INFO", format=FORMAT, datefmt="[%X]", handlers=[RichHandler()])
logger = logging.getLogger("rich")

TO_LIST = lambda seq: [
            seq[i, ...].detach().cpu().numpy().tolist() for i in range(seq.shape[0])
        ]

def load_T2struct(cfg, model_name):
    model =  StructureTokenPredictionModel(cfg.model).to(torch.bfloat16) # Since we train the model with bfloat16

    model_path = os.path.join(MODEL_ROOT, model_name, T2STRUCT)
    if not os.path.exists(model_path):    
        model_dir = os.path.join(MODEL_ROOT, model_name)
        files = [f for f in os.listdir(model_dir) if f.startswith("pytorch_model_part")]
        if len(files) == 12: # since we split the model into 12 parts
            # call os.system cat to merge the parts
            logger.info(f"{model_name} is split into 12 parts, merging...")
            os.system(f"cat {model_dir}/pytorch_model_part* > {model_dir}/pytorch_model.bin")
            logger.info(f"{model_name} merged successfully.")
            os.system(f"rm {model_dir}/pytorch_model_part*")
        else:
            raise FileNotFoundError(f"Model {model_name} not found.")

    model.load_state_dict(torch.load(os.path.join(MODEL_ROOT, model_name, T2STRUCT), map_location='cpu'))

    return model.to(DEVICE)

    
def load_T2struct_tokenizers(cfg):
    text_tokenizer =  AutoTokenizer.from_pretrained(cfg.model["lm"])
    structure_tokenizer = EsmTokenizer.from_pretrained(cfg.model["tokenizer"])
    return text_tokenizer, structure_tokenizer


def load_SaProtT(cfg, SaProt_name="SaProt-T"):
    model = SaProtIFModel(cfg.model).to(torch.bfloat16)
    ckpt = torch.load(os.path.join(MODEL_ROOT, SaProt_name, "pytorch_model.bin"), map_location='cpu')
    ckpt_model = OrderedDict({k[len("module."):]: v for k, v in ckpt["state_dict"].items()})
    model.load_state_dict(ckpt_model, strict=False)
    return model.to(DEVICE)


def load_SaProt_tokenizers(cfg):
    SaProt_tokenizer = EsmTokenizer.from_pretrained("checkpoints/SaProt")
    text_tokenizer = AutoTokenizer.from_pretrained("checkpoints/microsoft-BiomedNLP-PubMedBERT-base-uncased-abstract")
    return SaProt_tokenizer, text_tokenizer
    

def load_T2struct_and_tokenizers(model_name=None):
    name = model_name or T2struct_NAME
    assert name in T2struct_NAMES or os.path.isdir(os.path.join(MODEL_ROOT, name)), f"Unknown T2struct model: {name}"
    logger.info("T2struct Model: " + name)
    cfg = OmegaConf.load(os.path.join(MODEL_ROOT, name, "config.yaml"))
    model = load_T2struct(cfg, name)
    model = model.eval()
    text_tokenizer, structure_tokenizer = load_T2struct_tokenizers(cfg)
    return model, text_tokenizer, structure_tokenizer

def load_SaProtT_and_tokenizers(SaProt_name="SaProt-T"):
    assert SaProt_name in SAPROT_NAMES or os.path.isdir(os.path.join(MODEL_ROOT, SaProt_name)), f"Unknown SaProt model: {SaProt_name}"
    cfg = OmegaConf.load(os.path.join(MODEL_ROOT, SaProt_name, "config.yaml"))
    model = load_SaProtT(cfg, SaProt_name)
    model = model.eval()
    SaProt_tokenizer, text_tokenizer = load_SaProt_tokenizers(cfg)
    return model, text_tokenizer, SaProt_tokenizer


def load_SaProtO_and_tokenizers(SaProt_name="SaProt-O"):
    assert SaProt_name in SAPROT_NAMES or os.path.isdir(os.path.join(MODEL_ROOT, SaProt_name)), f"Unknown SaProt model: {SaProt_name}"
    cfg = OmegaConf.load(os.path.join(MODEL_ROOT, SaProt_name, "config.yaml"))
    model = load_SaProtT(cfg, SaProt_name)
    model = model.eval()
    SaProt_tokenizer, text_tokenizer = load_SaProt_tokenizers(cfg)
    return model, text_tokenizer, SaProt_tokenizer


def load_pinal(t2struct_name=None, saprot_name="SaProt-T"):
    logger.info("Loading Pinal...")
    # global t2struct, text_tokenizer, structure_tokenizer, saprot, saprot_text_tokenizer, saprot_tokenizer
    
    t2struct, text_tokenizer, structure_tokenizer = load_T2struct_and_tokenizers(t2struct_name)
    saprot, saprot_text_tokenizer, saprot_tokenizer = load_SaProtT_and_tokenizers(saprot_name)
    logger.info("Pinal loaded successfully.")
    return t2struct, text_tokenizer, structure_tokenizer, saprot, saprot_text_tokenizer, saprot_tokenizer

def T2structDefaultGenerationConfig(temperature, min_length=64):
    return GenerationConfig(
        temperature=temperature,
        top_k=40,
        top_p=1,
        do_sample=True,
        num_beams=1,
        repetition_penalty=1.0,
        max_length=1024,
        min_length=min_length,
    )

@torch.no_grad()
def T2structPrepareGenerationInputs(t2struct, desc, text_tokenizer, structure_tokenizer):
    batch = {}
    desc_encodings = text_tokenizer(
        desc,
        return_tensors="pt",
        max_length=768,
        truncation=True,
        padding="longest",
    )
    batch["text_ids"] = desc_encodings.input_ids.to(DEVICE)
    batch["text_masks"] = desc_encodings.attention_mask.to(DEVICE)
    text_hidden_states, text_attention_mask = t2struct.infer_text(batch)
    
    start_id = structure_tokenizer.cls_token_id
    stop_id = structure_tokenizer.eos_token_id
    pad_id = structure_tokenizer.pad_token_id
    input_ids = (torch.zeros((1)) + start_id).unsqueeze(0).to(torch.long).to(DEVICE) # create batch dim
    
    return {
        "input_ids": input_ids,
        "bos_token_id": start_id,
        "eos_token_id": stop_id,
        "pad_token_id": pad_id, 
        "encoder_hidden_states": text_hidden_states,
        "encoder_attention_mask": text_attention_mask,
    }
    
def T2structGeneration(t2struct, T2structGenerationDict, T2structGenerationConfig, structure_tokenizer, num_return_sequences=1):
    sample_results = t2struct.plm.generate(
        do_sample=True,
        generation_config=T2structGenerationConfig,
        num_return_sequences=num_return_sequences,
        return_dict_in_generate=True, 
        **T2structGenerationDict
    )
    return {
        "structure": structure_tokenizer.batch_decode(TO_LIST(sample_results.sequences)),
        "structure_logp": torch.sum(sample_results.log_p, dim=-1).cpu().numpy().tolist(),
    }

def SaProtPrepareGenerationInputs(structures, desc, saprot_text_tokenizer, saprot_tokenizer, sequences=None, max_prot_length=1024, max_text_length=512):
    saprot_input = []
    if sequences is not None:
        if len(sequences) != len(structures):
            raise ValueError("The length of sequences and structures should be the same.")
        for sequence, structure in zip(sequences, structures):
            sequence = sequence.split()
            structure = structure.split()
            if len(sequence) != len(structure):
                raise ValueError("The length of sequence and structure should be the same.")
            saprot_input.append("".join(f"{aa.upper() if aa.isalpha() else '#'}{token.lower() if token.isalpha() else '#'}" for aa, token in zip(sequence, structure)))
    else:
        for structure in structures:
            saprot_input.append("#" + "#".join([i for i in structure.split() if i.isalpha() or i == "#"]))
    inputs = saprot_tokenizer(saprot_input, return_tensors="pt", max_length=max_prot_length, truncation=True, padding="max_length")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    encodings = saprot_text_tokenizer(
        desc,
        padding="longest", # max_length,longest
        truncation=True,
        max_length=max_text_length,
        return_tensors="pt",
    )
    saprot_text_ids = encodings["input_ids"].to(DEVICE)
    saprot_text_masks= encodings["attention_mask"].to(DEVICE)
    return {
            "mask_prot_ids": inputs["input_ids"],
            "prot_masks": inputs["attention_mask"],
            'text_ids': saprot_text_ids,
            'text_masks': saprot_text_masks, 
            "prot_ids": None,
            "sequences": sequences
        }

def SaProtGeneration(saprot, SaProtInputDict, saprot_tokenizer, saprot_sample_type="argmax", multinomial_temperature=0.1):
    with torch.no_grad():
        out = saprot(SaProtInputDict)
    logits = out["outputs"].logits
    bs, seq_len, vocab_size = logits.shape
    if saprot_sample_type == "multinomial":
        predicted_token = torch.multinomial(torch.softmax((logits / multinomial_temperature).reshape(-1, vocab_size), dim=-1), 1).squeeze().reshape(bs, seq_len)
    else:
        predicted_token = logits.argmax(-1)
    log_probs = nn.functional.log_softmax(logits.float(), dim=-1)
    predicted_log_probs = torch.gather(log_probs, dim=-1, index=predicted_token.unsqueeze(-1)).squeeze(-1)
    sequence_log_p = torch.sum(predicted_log_probs * SaProtInputDict["prot_masks"], dim=-1).to(torch.float32)
    
    predicted_token_list = list(predicted_token)
    predicted_token_list = [saprot_tokenizer.convert_ids_to_tokens(i) for i in predicted_token_list]
    sequence_token_list = []
    for tokens in predicted_token_list:
        cur_list = []
        for token in tokens[1:]:
            if token[0] == "<":
                break
            cur_list.append(token[0])
        sequence_token_list.append(cur_list)

    if SaProtInputDict.get("sequences") is not None:
        for predicted_seq, original_seq in zip(sequence_token_list, SaProtInputDict["sequences"]):
            original_seq = original_seq.split()
            if len(predicted_seq) != len(original_seq):
                raise ValueError("The predicted sequence length does not match the input sequence.")
            for i, amino_acid in enumerate(original_seq):
                if amino_acid != "#":
                    predicted_seq[i] = amino_acid.upper()

    sequence_token_list = ["".join(sequence_token) for sequence_token in sequence_token_list]

    return {
        "sequence": sequence_token_list,
        "sequence_logp": sequence_log_p.cpu().numpy().tolist(),
    }




def PinalDesign(desc, num, t2struct, text_tokenizer, structure_tokenizer, saprot, saprot_text_tokenizer, saprot_tokenizer, temperature, saprot_sample_type, multinomial_temperature=0.1):
    logger.info("Start designing...")
    # global t2struct, text_tokenizer, structure_tokenizer, saprot, saprot_text_tokenizer, saprot_tokenizer
    assert t2struct and text_tokenizer and structure_tokenizer and saprot and saprot_text_tokenizer and saprot_tokenizer, "Please call load_pinal() to load Pinal first."

    structures, structures_logp, sequences, sequences_logp = [], [], [], []
    
    # prepare input
    T2structGenerationDict = T2structPrepareGenerationInputs(t2struct, desc, text_tokenizer, structure_tokenizer)
    T2structGenerationConfig = T2structDefaultGenerationConfig(temperature)
    for _ in tqdm(range(num), desc="Designing...", total=num):

        ## t2struct generation
        t2struct_res = T2structGeneration(t2struct, T2structGenerationDict, T2structGenerationConfig, structure_tokenizer)
        structures.extend(t2struct_res["structure"])
        structures_logp.extend(t2struct_res["structure_logp"])
        
        ## SaProt-T
        SaProtInputDict = SaProtPrepareGenerationInputs(t2struct_res["structure"], desc, saprot_text_tokenizer, saprot_tokenizer)
        saprot_res = SaProtGeneration(saprot, SaProtInputDict, saprot_tokenizer, saprot_sample_type, multinomial_temperature)
        sequences.extend(saprot_res["sequence"])
        sequences_logp.extend(saprot_res["sequence_logp"])

    res = list(zip(structures, structures_logp, sequences, sequences_logp))
    res = sorted(res, key=lambda x: (x[1] + x[3]) / len(x[2]) , reverse=True)  # sort by normed logp
    
    return res
