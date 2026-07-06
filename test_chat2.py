import urllib.request, json

# Chat test
data = json.dumps({"message": "?????????", "session_id": "test001"}).encode()
r = urllib.request.urlopen("http://localhost:8000/api/chat", data=data, timeout=60)
resp = json.loads(r.read())
print("Reply:", resp["reply"][:400])
print(f"\nRAG: {resp.get('rag_used', False)}")
print(f"Session: {resp['session_id']}")
