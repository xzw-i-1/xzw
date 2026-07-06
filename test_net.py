import urllib.request, json, ssl

ctx = ssl.create_default_context()
req = urllib.request.Request(
    "https://api.openai.com/v1/models",
    headers={"Authorization": "Bearer sk-b44305f7dd59470fa9311ab9a13cd49e"},
    method="GET"
)
try:
    r = urllib.request.urlopen(req, timeout=10, context=ctx)
    data = json.loads(r.read())
    print(f"Connected! {len(data.get('data', []))} models available")
except Exception as e:
    print(f"OpenAI API unreachable: {type(e).__name__}: {e}")
