from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

class RAGenerator:
    def __init__(self):
        print("Loading Embedding Model (for Vector Search)...")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        print("Loading Language Model (to generate answers)...")
        model_name = "google/flan-t5-base" # Using base instead of small for better reasoning!
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def analyze_claim(self, claim, evidence_text):
        print("\n[RAG Process Started]")
        
        # --- Step 1: VECTOR SEARCH ---
        sentences = [s.strip() + "." for s in evidence_text.split(".") if len(s.strip()) > 10]
        if not sentences:
            return {"answer": "Unverifiable", "top_evidence": "None", "confidence": 0.0}
            
        sentence_embeddings = self.embedder.encode(sentences)
        claim_embedding = self.embedder.encode([claim])
        
        similarities = cosine_similarity(claim_embedding, sentence_embeddings)[0]
        best_match_idx = similarities.argmax()
        best_sentence = sentences[best_match_idx]
        confidence_score = float(similarities[best_match_idx])
        
        # --- Step 2: LLM GENERATION ---
        # We give the LLM the full context, but point out the best sentence
        prompt = f"""
        Task: Fact-check the claim based ONLY on the evidence.
        Evidence: {evidence_text}
        Claim: {claim}
        Is the claim True, False, or Unverifiable?
        Answer:"""
        
        inputs = self.tokenizer(prompt, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_new_tokens=10)
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return {
            "answer": answer,
            "top_evidence": best_sentence,
            "confidence": confidence_score
        }

if __name__ == "__main__":
    gen = RAGenerator()
    sample_claim = "The Great Wall of China is visible from space."
    sample_evidence = "The Great Wall of China is a series of fortifications. It is a common myth that it can be seen from space with the naked eye. It was built to protect against nomadic groups."
    
    result = gen.analyze_claim(sample_claim, sample_evidence)
    print("\n--- Final Bot Output ---")
    print(f"Assessment: {result['answer']}")
    print(f"Confidence: {result['confidence']:.2f}")
    print(f"Source Evidence: {result['top_evidence']}")
