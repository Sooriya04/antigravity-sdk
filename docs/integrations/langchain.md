# Connecting LangChain to `agy-bridge`

## 1. Start `agy-bridge`

```bash
AGY_BRIDGE_API_KEY="my-local-key" agy-bridge --port 18790
```

## 2. Usage (`langchain-openai`)

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://127.0.0.1:18790/v1",
    api_key="my-local-key",
    model="gemini-helium-high",
)

print(llm.invoke("Explain this repository in two sentences.").content)
```

> [!NOTE]
> `agy-bridge` ignores OpenAI sampling/tool parameters (`temperature`, `max_tokens`, `tools`) by default, so `.bind_tools()` will not emit OpenAI `tool_calls`.
