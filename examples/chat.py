from ollama import chat

messages = [
  {
    'role': 'user',
    'content': 'Why is the sky blue?',
  },
]

response = chat('qwen2.5:1.5b', messages=messages)
print(response['message']['content'])
