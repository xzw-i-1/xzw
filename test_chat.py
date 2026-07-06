import urllib.request, json

# Send a chat message
data = json.dumps({"message": "????????????????????", "session_id": "test123"}).encode()
r = urllib.request.urlopen("http://localhost:8000/api/chat", data=data, timeout=30)
resp = json.loads(r.read())
print("Reply preview:")
print(resp["reply"][:300] + "...")
print(f"\nRAG used: {resp.get('rag_used', False)}")
