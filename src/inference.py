import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


class Colors:
    CUSTOMER = '\033[94m'  # Blue
    PHARMACIST = '\033[92m'  # Green
    RESET = '\033[0m'


model = GPT2LMHeadModel.from_pretrained("model/pharma_model")
tokenizer = GPT2Tokenizer.from_pretrained("model/pharma_model")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

print(f"{Colors.PHARMACIST}💊 Pharmacy GPT-2 Interactive Test{Colors.RESET}")
print(f"Type 'exit' to quit.\n")

while True:
    user_input = input(f"{Colors.CUSTOMER}Customer: {Colors.RESET}")
    if user_input.lower() in ["exit", "quit"]:
        print(f"{Colors.PHARMACIST}Pharmacist: Goodbye! Stay healthy.{Colors.RESET}")
        break

    prompt = f"Customer: {user_input}\nPharmacist:"

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    outputs = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        top_k=30,
        top_p=0.9,
        temperature=0.6,
        pad_token_id=tokenizer.eos_token_id
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = response[len(prompt):].strip()

    print(f"{Colors.PHARMACIST}Pharmacist: {answer}{Colors.RESET}\n")
