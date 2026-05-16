import wikipedia
try:
    print(wikipedia.search("The Great Wall of China"))
except Exception as e:
    print(f"Error: {e}")
