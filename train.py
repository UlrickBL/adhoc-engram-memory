from datasets import load_dataset
from transformers import Trainer, TrainingArguments

model_name = "PleIAs/Monad"

model = add_engram_to_llama(
    model_name=model_name,
    target_layers=(2, 6),
)

freeze_except_engram_and_attention(
    model,
    target_layers=(2, 6),
)

model.train()

tokenizer = AutoTokenizer.from_pretrained("PleIAs/Monad")
qwen_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

dataset = load_dataset("UlrickBL/kpop-entity-specific-content",split="train")

data_collator = EngramFactsCollator(
    tokenizer=tokenizer,
    max_length=2048,
)

training_args = TrainingArguments(
    output_dir="./engram-llama",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    num_train_epochs=1,
    logging_steps=10,
    save_steps=1000,
    fp16=True,
    report_to="none",
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

trainer.train()
trainer.save_model("/kaggle/working/")
