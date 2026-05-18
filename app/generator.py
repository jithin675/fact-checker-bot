from transformers import pipeline

class RAGenerator:
    def __init__(self):
        print("Loading Fact-Checking Logic Model...")
        self.logic_model = pipeline("text-classification", model="cross-encoder/nli-deberta-v3-small")

    def analyze_claim(self, claim, evidence_text):
        print("\n[RAG Process Started]")
        
        if "No evidence found" in evidence_text or "Error" in evidence_text:
            return {
                "answer": "Unverifiable",
                "top_evidence": "No valid evidence was found to check this claim.",
                "confidence": 0.0,
                "reasoning": "Fallback: Missing evidence."
            }

        result = self.logic_model({"text": evidence_text, "text_pair": claim})
        label = result['label']
        score = result['score']
        
        if score < 0.50:
            answer = "Unverifiable"
            reasoning = f"Fallback: The AI's confidence ({score:.2f}) was too low to make a firm decision."
        elif label == "entailment":
            answer = "True"
            reasoning = "The evidence strongly supports the claim."
        elif label == "contradiction":
            answer = "False"
            reasoning = "The evidence directly contradicts the claim."
        else:
            answer = "Unverifiable / Mixed"
            reasoning = "The evidence is neutral and doesn't clearly prove or disprove the claim."
            
        return {
            "answer": answer,
            "top_evidence": evidence_text,
            "confidence": score,
            "reasoning": reasoning
        }
