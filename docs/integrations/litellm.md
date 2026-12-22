# Connecting LiteLLM to `agy-bridge`

## 1. Start `agy-bridge`

```bash
AGY_BRIDGE_API_KEY="my-local-key" agy-bridge --port 18790
```

## 2. Usage (`litellm`)

```python
import litellm

resp = litellm.completion(
    model="openai/gemini-helium-high",
    api_base="http://127.0.0.1:18790/v1",
    api_key="my-local-key",
    messages=[{"role": "user", "content": "Hello from LiteLLM!"}],
)
print(resp.choices[0].message.content)
```

### Proxy Config (`config.yaml`)

```yaml
model_list:
  - model_name: agy-helium
    litellm_params:
      model: openai/gemini-helium-high
      api_base: http://127.0.0.1:18790/v1
      api_key: my-local-key
```
