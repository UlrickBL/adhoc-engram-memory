import torch

class EngramFactsCollator:
    def __init__(
        self,
        tokenizer,
        max_length=2048,
        pad_to_multiple_of=8,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, examples):
        texts = [
            f"#{ex['group']}\n## {ex['section']}\n{ex['text']}"
            for ex in examples
        ]

        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        batch["labels"] = batch["input_ids"].clone()

        return batch
