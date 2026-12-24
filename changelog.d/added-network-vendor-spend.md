- The Authority owner can read fleet vendor spend with `network_vendor_spend`.
  The snapshot prices Horizon, Neon, Cloudflare, OpenRouter, Anthropic, Modal,
  and BTCPay into `vendor_spend_version: 1`, caches for an hour, and treats a
  missing vendor key as `configured: false`.
