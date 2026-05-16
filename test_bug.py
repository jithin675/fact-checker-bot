from transformers import pipeline

classifier = pipeline("zero-shot-classification", model="cross-encoder/nli-deberta-v3-small")

texts = [
    "The Great Wall of China is visible from space.",
    "Water boils at 100 degrees Celsius.",
    "I honestly think pineapple on pizza is the best thing ever."
]

print("--- Test 1 (Original Labels, No Template) ---")
labels1 = ["factual statement", "personal opinion"]
for t in texts:
    res = classifier(t, candidate_labels=labels1)
    print(f"{t[:20]}... -> {res['labels'][0]}")

print("\n--- Test 2 (New Labels, With Template) ---")
labels2 = ["objective factual statement", "subjective opinion"]
for t in texts:
    res = classifier(t, candidate_labels=labels2, hypothesis_template="The following text is an example of {}.")
    print(f"{t[:20]}... -> {res['labels'][0]}")
