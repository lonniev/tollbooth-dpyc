- The `GET /topup` reply to a paid retry is now `status` (`credited` or
  `already_credited`), `invoice_id`, `credits_granted` and `message`. It no
  longer carries `balance_api_sats`. A 503 or 410 from the route, and a failure
  of `request_topup_url`, give an error code and a fixed sentence instead of
  the error text of BTCPay, the vault or the Authority, which now goes to the
  log. A client that reads `balance_api_sats` from the route should call
  `check_balance`.
