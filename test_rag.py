import urllib.request, json

r = urllib.request.urlopen("http://localhost:8000/api/kb/status", timeout=5)
data = json.loads(r.read())
print("KB Status:", json.dumps(data, ensure_ascii=False, indent=2))

r = urllib.request.urlopen("http://localhost:8000/api/kb/query?query=%E6%89%BE%E5%B7%A5%E4%BD%9C%E7%84%A6%E8%99%91", timeout=5)
data = json.loads(r.read())
print("\nRAG Search Results:")
for doc in data.get("results", []):
    print(f"  [{doc['category']}] score={doc['score']:.3f}")
    print(f"  {doc['content'][:80]}...")
