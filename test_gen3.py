from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

claim = "The Great Wall of China is visible from space."
evidence = "The Great Wall of China is a series of fortifications. It is a common myth that it can be seen from space with the naked eye. It was built to protect against nomadic groups."

prompt = f"""
Task: Fact-check the claim based ONLY on the evidence provided.
Evidence: {evidence}
Claim: {claim}

Based on the evidence, is the claim True, False, or Unverifiable?
Answer:"""

inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=10)
answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"Answer: {answer}")
