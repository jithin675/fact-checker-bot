from transformers import pipeline

class ClaimDetector:
    def __init__(self):
        print("Loading standard Zero-Shot model (BART)...")
        # We upgraded to facebook/bart-large-mnli. It is the absolute gold standard 
        # for zero-shot text classification and doesn't get confused as easily!
        self.classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
        
        self.labels = ["factual claim", "personal opinion"]
        
        # Heuristics: A list of words that strongly indicate an opinion
        self.opinion_indicators = [
            "i think", "i feel", "i believe", "in my opinion", 
            "best", "worst", "love", "hate", "honestly", "beautiful", "terrible"
        ]

    def detect(self, text):
        text_lower = text.lower()
        
        # 1. Rule-Based Preprocessing
        for indicator in self.opinion_indicators:
            if indicator in text_lower:
                print(f"[{text}] -> (Rule-based: '{indicator}' detected) -> personal opinion")
                return False
                
        # 2. AI Zero-Shot Classification
        result = self.classifier(text, candidate_labels=self.labels)
        
        top_label = result["labels"][0]
        confidence = result["scores"][0]
        print(f"[{text}] -> (AI: {confidence:.2f} confidence) -> {top_label}")
        
        if top_label == "factual claim":
            return True
        return False

if __name__ == "__main__":
    detector = ClaimDetector()
    print("\n--- Testing 10 Examples ---")
    
    test_cases = [
        "The Great Wall of China is visible from space.",
        "I honestly think pineapple on pizza is the best thing ever.",
        "Water boils at 100 degrees Celsius.",
        "Python was created by Guido van Rossum in 1991.",
        "I hate it when it rains on weekends.",
        "The capital of France is Paris.",
        "Paris is the most beautiful city in the world.",
        "Albert Einstein won the Nobel Prize in Physics.",
        "In my opinion, the last Avengers movie was terrible.",
        "The speed of light is approximately 299,792 kilometers per second."
    ]
    
    for tc in test_cases:
        detector.detect(tc)
