# Terms and Conditions & Acceptable Use

**antigravity-sdk** is an independent, open-source Python SDK and OpenAI-compatible bridge licensed under the [MIT License](LICENSE).

## 1. Relationship to Google Antigravity (`agy`)
- This project is a wrapper around the official, unmodified **Antigravity (`agy`) CLI** and is not affiliated with, endorsed by, or maintained by Google.
- You must have your own valid, authenticated `agy` installation to use this SDK.

## 2. Compliance with Antigravity Terms of Service
By using `antigravity-sdk` or `agy-bridge`, **you** are solely responsible for complying with **Google Antigravity's Terms of Service** ([antigravity.google/terms](https://antigravity.google/terms/)). These rules are enforced by Antigravity—not by this repository—and violating them may result in **Antigravity account suspension or ban**. For more details, read [https://antigravity.google/terms/](https://antigravity.google/terms/).

### Permitted Use (under Antigravity's CLI terms)
- Running the unmodified `agy` CLI in headless mode (`agy -p`) from your own Python scripts, applications, or agent orchestration frameworks.
- Using supported `agy` features (MCP servers, skills, rules, plugins, and conversation sessions) under your own account.

### Prohibited Use
Do **not** use this SDK or `agy-bridge` to:
- **Harvest or reuse credentials:** Extract, share, or reuse Antigravity OAuth tokens or credentials outside the official `agy` binary.
- **Pool or resell quota:** Share, pool, or resell a single consumer subscription or rate limit across multiple users.
- **Bypass limits:** Use automated loops, proxies, or wrappers to circumvent Antigravity rate limits or anti-abuse filters.

## 3. No Warranty & Limitation of Liability
This software is provided "as is", without warranty of any kind, as stated in the [MIT License](LICENSE). The authors and contributors are not liable for any account actions, data loss, or damages arising from your use of this software.
