from ddgs import DDGS

class EvidenceRetriever:
    def __init__(self):
        # We switched to DuckDuckGo Web Search!
        # It is 100% free, requires no API keys, and searches the whole internet 
        # instead of just Wikipedia, making it perfect for full sentences!
        self.ddgs = DDGS()

    def retrieve(self, claim):
        print(f"Searching the Web for: '{claim}'")
        
        try:
            # We use the 'html' backend to bypass bot protections
            results = list(self.ddgs.text(claim, max_results=3, backend='html'))
            
            if not results:
                return "No evidence found."
                
            # Combine the summary text from the top 3 search results
            evidence = " ".join([res.get("body", "") for res in results])
            
            # Clean up the weird character encodings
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
