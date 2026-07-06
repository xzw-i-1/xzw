import urllib.request, json

req = urllib.request.Request(
    "http://localhost:8000/api/chat",
    data=json.dumps({"message": "?????????", "session_id": "test001"}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST"
)
r = urllib.request.urlopen(req, timeout=60)
resp = json.loads(r.read())
print(resp["reply"][:500])
print(f"\nRAG: {resp.get('rag_used')}")
