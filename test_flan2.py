from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

texts = [
    "The Great Wall of China is visible from space.",
    "Water boils at 100 degrees Celsius.",
    "Python was created by Guido van Rossum in 1991.",
    "The capital of France is Paris.",
    "Albert Einstein won the Nobel Prize in Physics.",
    "The speed of light is approximately 299,792 kilometers per second.",
    "I honestly think pineapple on pizza is the best thing ever.",
    "I hate it when it rains on weekends.",
    "Paris is the most beautiful city in the world.",
    "In my opinion, the last Avengers movie was terrible."
]

for text in texts:
    prompt = f"Is the following statement a verifiable factual claim or an opinion?\nStatement: {text}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=10)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"[{text}] -> {result}")
