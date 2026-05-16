import wikipedia

try:
    print(wikipedia.summary("Great Wall of China", sentences=3))
except Exception as e:
    print(f"Error 1: {e}")

try:
    print(wikipedia.summary("Great Wall of China", sentences=3, auto_suggest=False))
except Exception as e:
    print(f"Error 2: {e}")
