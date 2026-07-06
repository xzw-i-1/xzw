import urllib.request, json

req = urllib.request.Request(
    "http://localhost:8000/api/chat",
    data=json.dumps({"message": "?????????", "session_id": "test_ds2"}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST"
)
r = urllib.request.urlopen(req, timeout=60)
resp = json.loads(r.read())
reply = resp["reply"]
print(f"Reply length: {len(reply)} chars")
print(f"RAG used: {resp.get('rag_used')}")
print("---")
# Strip emojis for GBK console
import re
clean = re.sub(r'[^\x00-\x7F\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]', '', reply)
print(clean[:500])
