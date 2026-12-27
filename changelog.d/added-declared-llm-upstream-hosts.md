- Telemetry snapshots publish declared upstream HTTP hosts even before the
  process has called them. `declare_http_host` / `declare_llm_endpoint` put
  the model-router host (`openrouter.ai` by default) on `http.hosts` with a
  zero count, which is the Layer 1 signal Pricing Studio already uses for
  operator-to-vendor uses edges. `llm_call.ask` declares the route it just
  used.
- `llm_call.ask` accepts a caller tool list (so a resolve can send
  `web_fetch` beside `web_search`), an optional omitted system prompt, a
  timeout ceiling above the default cap, an unclamped short probe timeout,
  and `http_errors="status"` when the caller classifies refunds from the
  HTTP status rather than from `LlmAnswerError`. A funding probe can also
  set `require_object=False` so an HTTP 200 counts even when the body is
  not a JSON object.
