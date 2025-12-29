import json
import torch
from torch.optim import AdamW
from torch.utils.data import TensorDataset, DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"

data = []
with open("data/pharmacy_data.jsonl", 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Error parsing line: {e}")

model_name = "gpt2"
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = GPT2LMHeadModel.from_pretrained(model_name)


def tokenize_data(example):
    full_string = f"{example['prompt']} {example['completion']}{tokenizer.eos_token}"

    enc = tokenizer(
        full_string,
        truncation=True,
        padding="max_length",
        max_length=128
    )

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": enc["input_ids"]
    }


tokenized_data = [tokenize_data(ex) for ex in data]
input_ids = torch.tensor([item['input_ids'] for item in tokenized_data])
attention_mask = torch.tensor([item['attention_mask']
                              for item in tokenized_data])
labels = torch.tensor([item['labels'] for item in tokenized_data])

dataset = TensorDataset(input_ids, attention_mask, labels)
loader = DataLoader(dataset, batch_size=1, shuffle=True)
optimizer = AdamW(model.parameters(), lr=5e-5)

model.to(device)
model.train()

for epoch in range(3):
    for batch in loader:
        input_ids, attention_mask, labels = [x.to(device) for x in batch]

        optimizer.zero_grad()
        output = model(input_ids=input_ids,
                       attention_mask=attention_mask, labels=labels)
        loss = output.loss

        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1} completed. Loss: {loss.item()}")

model.save_pretrained("pharma_model")
tokenizer.save_pretrained("pharma_model")
