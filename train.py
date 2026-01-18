import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from model import MonadWithEngram

model_name = "PleIAs/Monad"
output_dir = "./monad_engram_ntp"

tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = MonadWithEngram.from_pretrained_with_base(
    model_name,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
)

for p in model.parameters():
    p.requires_grad = False

# TODO : ig it is better to unfreeze at least attentions layers too for those 2 layers
for p in model.engram_l2.parameters():
    p.requires_grad = True
for p in model.engram_l6.parameters():
    p.requires_grad = True

def tokenize(example):
    out = tokenizer(
        example["text"],
        truncation=True,
        max_length=1024,
        padding="max_length",
    )
    out["labels"] = out["input_ids"].copy()
    return out

dataset = load_dataset("wikitext", "wikitext-103-raw-v1")
train_ds = dataset["train"].map(tokenize, batched=True, remove_columns=["text"])
eval_ds = dataset["validation"].map(tokenize, batched=True, remove_columns=["text"])

args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    num_train_epochs=1,
    bf16=torch.cuda.is_available(),
    logging_steps=50,
    evaluation_strategy="steps",
    eval_steps=500,
    save_steps=500,
    save_total_limit=2,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
)

trainer.train()
trainer.save_model(output_dir)
