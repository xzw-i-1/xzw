import re

with open(r"C:\Users\xzw16\Documents\New project\agentforge\server.py", encoding="utf-8") as f:
    content = f.read()

# Update the provider creation to use DeepSeek
old = """        provider = OpenAIProvider(
            api_key=api_key,
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            temperature=0.7,
        )"""

new = """        provider = OpenAIProvider(
            api_key=api_key,
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
            temperature=0.7,
        )"""

content = content.replace(old, new)
open(r"C:\Users\xzw16\Documents\New project\agentforge\server.py", "w", encoding="utf-8").write(content)
print("Updated to DeepSeek")

# Verify
with open(r"C:\Users\xzw16\Documents\New project\agentforge\server.py") as f:
    for i, line in enumerate(f, 1):
        if "DeepSeek" in content or "deepseek" in content:
            pass
    c = open(r"C:\Users\xzw16\Documents\New project\agentforge\server.py", encoding="utf-8").read()
    if "api.deepseek.com" in c:
        print("Verified: DeepSeek API endpoint configured")
