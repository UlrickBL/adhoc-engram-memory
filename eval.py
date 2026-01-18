import math
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

from model import MonadWithEngram

model_name = "PleIAs/Monad"
ckpt = "./monad_engram_ntp"

tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def load_base():
    return AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

def load_engram():
    return MonadWithEngram.from_pretrained_with_base(
        ckpt,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

def eval_ppl(model, dataset, n=256):
    model.eval()
    losses = []
    for i in range(n):
        text = dataset[i]["text"]
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**inputs, labels=inputs["input_ids"])
        losses.append(out.loss.item())
    return math.exp(sum(losses) / len(losses))

dataset = load_dataset("wikitext", "wikitext-103-raw-v1")["validation"]

base = load_base()
engram = load_engram()

print("Base PPL:", eval_ppl(base, dataset))
print("Engram PPL:", eval_ppl(engram, dataset))
