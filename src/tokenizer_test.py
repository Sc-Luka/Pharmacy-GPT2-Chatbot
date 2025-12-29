from transformers import GPT2TokenizerFast

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

text = "my test string"
tokens = tokenizer(text)

print(text)
print(tokens)

print(tokenizer.convert_ids_to_tokens(tokens["input_ids"]))
