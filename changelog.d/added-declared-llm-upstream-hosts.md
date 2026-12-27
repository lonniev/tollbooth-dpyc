- Telemetry snapshots publish declared upstream HTTP hosts even before the
  process has called them. `declare_http_host` / `declare_llm_endpoint` put
  the model-router host (`openrouter.ai` by default) on `http.hosts` with a
  zero count, which is the Layer 1 signal Pricing Studio already uses for
  operator-to-vendor uses edges. `llm_call.ask` declares the route it just
  used.
