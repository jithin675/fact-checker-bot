from transformers import pipeline

model_name = "cross-encoder/nli-deberta-v3-small"
classifier = pipeline("zero-shot-classification", model=model_name)

labels = ["factual statement", "personal opinion"]

texts = [
    "The Great Wall of China is visible from space.",
    "I honestly think pineapple on pizza is the best thing ever.",
    "Water boils at 100 degrees Celsius.",
    "I hate it when it rains.",
    "Python is the best programming language.",
    "Python was created by Guido van Rossum."
]

print(f"\n--- Testing model: {model_name} ---")
for text in texts:
    res = classifier(text, candidate_labels=labels)
    top = res["labels"][0]
    score = res["scores"][0]
    print(f"[{top}] ({score:.2f}) -> {text}")
