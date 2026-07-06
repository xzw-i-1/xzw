import urllib.request, json

# Health
r = urllib.request.urlopen("http://localhost:8000/api/health", timeout=5)
print("SERVICE:", json.dumps(json.loads(r.read()), ensure_ascii=False, indent=2))

# KB status
r = urllib.request.urlopen("http://localhost:8000/api/kb/status", timeout=5)
print("\nKB:", json.dumps(json.loads(r.read()), ensure_ascii=False, indent=2))

# Search
r = urllib.request.urlopen("http://localhost:8000/api/kb/query?query=???????", timeout=5)
data = json.loads(r.read())
print(f"\nRAG Results: {len(data.get('results', []))}")
for d in data.get("results", []):
    print(f"  [{d['category']}] ({d['score']:.3f}) {d['content'][:60]}...")
