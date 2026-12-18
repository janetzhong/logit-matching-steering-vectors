"""Loading the model, formatting chat prompts, and the length of the chat header."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# name -> (Hugging Face id, the exact revision every experiment used)
MODELS = {
    "qwen25_7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "qwen25_0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),   # smoke tests only
}


def load(name="qwen25_7b"):
    """Model in eval mode with frozen weights (bf16 on a GPU, fp32 on CPU) and its tokenizer (left padding)."""
    hf_id, revision = MODELS[name]
    tok = AutoTokenizer.from_pretrained(hf_id, revision=revision)
    tok.padding_side = "left"
    gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(hf_id, revision=revision, dtype=torch.bfloat16 if gpu else torch.float32)
    model = model.to("cuda" if gpu else "cpu").eval()
    model.requires_grad_(False)
    return model, tok


def chat(tok, user, system=None):
    """One user turn in the chat template, ready for the assistant's answer. system=None keeps the template's default
    system prompt (Qwen2.5: "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def header_len(tok, system=None):
    """Number of tokens before the user's text: the chat header, identical for every prompt (24 for Qwen2.5's default)."""
    a, b = chat(tok, "A", system), chat(tok, "B", system)
    prefix = a[: next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)]
    return len(tok(prefix, add_special_tokens=False).input_ids)


def ids(tok, text):
    return tok(text, add_special_tokens=False).input_ids


def batch(seqs, pad_id, device, left=False):
    """Pad token-id lists into (input_ids, attention_mask) tensors."""
    n = max(len(s) for s in seqs)
    x = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        sl = slice(n - len(s), n) if left else slice(0, len(s))
        x[i, sl], att[i, sl] = torch.tensor(s), 1
    return x.to(device), att.to(device)
