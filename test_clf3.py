from transformers import pipeline

print("Loading bart-large-mnli...")
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

texts = [
    "The Great Wall of China is visible from space.",
    "Water boils at 100 degrees Celsius.",
    "I honestly think pineapple on pizza is the best thing ever.",
    "I hate it when it rains.",
    "Paris is the most beautiful city in the world."
]

labels = ["factual claim", "personal opinion"]

for t in texts:
    res = classifier(t, candidate_labels=labels)
    print(f"{t[:20]}... -> {res['labels'][0]} ({res['scores'][0]:.2f})")
