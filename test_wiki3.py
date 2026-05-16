import requests
try:
    search_url = "https://en.wikipedia.org/w/api.php"
    search_params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": "The Great Wall of China space visibility",
        "utf8": 1,
        "srlimit": 1
    }
    
    # We must add a User-Agent, Wikipedia blocks generic requests library headers sometimes!
    headers = {
        "User-Agent": "FactCheckBot/1.0 (https://github.com/yourusername/fact-check-bot; your@email.com)"
    }
    
    r = requests.get(search_url, params=search_params, headers=headers)
    print(r.status_code)
    print(r.text[:200])
except Exception as e:
    print(e)
