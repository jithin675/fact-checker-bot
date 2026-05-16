from transformers import pipeline

models = [
    "typeform/distilbert-base-uncased-mnli",
    "valhalla/distilbart-mnli-12-3"
]

labels = ["objective statement that can be fact-checked", "subjective opinion or personal feeling"]

texts = [
    "The Great Wall of China is visible from space.",
    "I honestly think pineapple on pizza is the best thing ever.",
    "Water boils at 100 degrees Celsius.",
    "I hate it when it rains.",
    "Python is the best programming language.",
    "Python was created by Guido van Rossum.",
    "The capital of France is Paris.",
    "Paris is the most beautiful city in the world."
]

for model_name in models:
    print(f"\n--- Testing model: {model_name} ---")
    classifier = pipeline("zero-shot-classification", model=model_name)
    for text in texts:
        res = classifier(text, candidate_labels=labels)
        top = res["labels"][0]
        score = res["scores"][0]
        print(f"[{top}] ({score:.2f}) -> {text}")
