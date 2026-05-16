from transformers import pipeline

model_name = "google/flan-t5-small"
print(f"Loading {model_name}...")
classifier = pipeline("text2text-generation", model=model_name)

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
    prompt = f"Classify the following text as either 'factual claim' or 'opinion'. Text: '{text}' Classification:"
    result = classifier(prompt, max_new_tokens=10)
    print(f"[{text}] -> {result[0]['generated_text']}")
