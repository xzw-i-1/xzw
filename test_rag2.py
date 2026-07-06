import urllib.request, json

r = urllib.request.urlopen("http://localhost:8000/api/kb/status", timeout=5)
print("KB:", json.loads(r.read()))

r = urllib.request.urlopen("http://localhost:8000/api/kb/query?query=" + urllib.request.quote("????"), timeout=5)
data = json.loads(r.read())
print("\nRAG for '????':")
for d in data.get("results", []):
    cat = d["category"]
    score = d["score"]
    content = d["content"][:60]
    print(f"  [{cat}] ({score:.3f}) {content}...")
