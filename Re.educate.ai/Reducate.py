import ollama

response = ollama.chat(
    model="qwen3:1.7b",
    messages=[{"role": "user", "content": "What is data science?"}]
)
print(response["message"]["content"])