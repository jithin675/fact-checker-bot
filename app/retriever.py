import requests

class EvidenceRetriever:
    def __init__(self):
        # We will use the official Wikipedia API directly.
        self.search_url = "https://en.wikipedia.org/w/api.php"
        
        # FIX: Wikipedia blocks bots that don't introduce themselves! 
        # We must add a "User-Agent" header to tell Wikipedia who we are.
        self.headers = {
            "User-Agent": "FactCheckBot/1.0 (Student Project)"
        }

    def retrieve(self, query):
        """Takes a search query, searches Wikipedia, and returns a short summary."""
        print(f"Searching Wikipedia for: '{query}'...")
        
        try:
            # Step 1: Search for the most relevant Wikipedia page title
            search_params = {
                "action": "query",
                "format": "json",
                "list": "search",
                "srsearch": query,
                "utf8": 1,
                "srlimit": 1 # We only want the top result
            }
            
            search_response = requests.get(self.search_url, params=search_params, headers=self.headers)
            search_data = search_response.json() # This translates the JSON text into a Python Dictionary
            
            if not search_data.get("query", {}).get("search"):
                return "No evidence found on Wikipedia."
                
            # Get the title of the top page
            top_title = search_data["query"]["search"][0]["title"]
            print(f"Found Wikipedia Page: '{top_title}'")
            
            # Step 2: Fetch the summary of that specific page
            summary_params = {
                "action": "query",
                "format": "json",
                "prop": "extracts",
                "exsentences": 3, # Limit to 3 sentences so we don't overwhelm our LLM later
                "exlimit": 1,
                "titles": top_title,
                "explaintext": 1, # Return plain text, not HTML
                "formatversion": 2
            }
            
            summary_response = requests.get(self.search_url, params=summary_params, headers=self.headers)
            summary_data = summary_response.json()
            
            # Extract the text
            evidence = summary_data["query"]["pages"][0].get("extract", "")
            
            if not evidence:
                return "Could not retrieve summary for the page."
                
            # Remove line breaks so it looks cleaner
            evidence = evidence.replace("\n", " ").strip()
            return evidence
            
        except Exception as e:
            return f"Error retrieving evidence: {str(e)}"

# Quick test!
if __name__ == "__main__":
    retriever = EvidenceRetriever()
    print("\n--- Testing Wikipedia Retrieval ---")
    
    test_query = "The Great Wall of China space visibility"
    evidence = retriever.retrieve(test_query)
    
    print("\n[Retrieved Evidence]:")
    # Using encode/decode to avoid Windows terminal crashing on foreign characters
    print(evidence.encode('ascii', 'ignore').decode('ascii'))
