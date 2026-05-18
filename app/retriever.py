from ddgs import DDGS

class EvidenceRetriever:
    def __init__(self):
        self.ddgs = DDGS()

    def retrieve(self, claim):
        print(f"Searching the Web for: '{claim}'")
        
        try:
            results = list(self.ddgs.text(claim, max_results=3, backend='html'))
            
            if not results:
                return "No evidence found."
                
            evidence = " ".join([res.get("body", "") for res in results])
            
            evidence = evidence.replace("...", ".")
            
            return evidence
            
        except Exception as e:
            print(f"Web Search Error: {e}")
            return "No evidence found."

if __name__ == "__main__":
    retriever = EvidenceRetriever()
    print("\n--- Testing Web Retrieval ---")
    test_claim = "Albert Einstein invented the lightbulb in 1879."
    evidence = retriever.retrieve(test_claim)
    print(f"\n[Retrieved Evidence]:\n{evidence}")
