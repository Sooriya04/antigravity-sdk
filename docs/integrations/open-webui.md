# Connecting Open WebUI to `agy-bridge`

Because Open WebUI runs in a browser, you must explicitly allow its origin in `AGY_BRIDGE_CORS_ORIGINS` (CORS is disabled by default).

## 1. Start `agy-bridge`

```bash
AGY_BRIDGE_API_KEY="my-local-key" \
AGY_BRIDGE_CORS_ORIGINS="http://localhost:3000" \
agy-bridge --port 18790
```

*(Replace `http://localhost:3000` with your actual Open WebUI URL/port.)*

## 2. Configure Open WebUI

1. Open **Admin Settings → Connections → OpenAI API**.
2. Set **API Base URL** to `http://127.0.0.1:18790/v1`.
3. Set **API Key** to `my-local-key`.
4. Save and refresh models — Open WebUI will pull the live list from `GET /v1/models`.
