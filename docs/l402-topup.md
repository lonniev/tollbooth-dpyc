# L402 top-up: a payable URL for HTTP 402 clients

Design note for the standard `request_topup_url` tool and `GET /topup` route
(`tollbooth/tools/topup.py`, `tollbooth/l402.py`), registered by
`register_standard_tools` like `purchase_credits`, so every Operator gets them.
Status: **prototype**, not released. The code is the authority; every claim below
names the function it rests on.

## 1. Problem

Some clients pay for things the HTTP way: a request answers `402 Payment Required`
with a payment challenge (L402 for Lightning, x402 for stablecoins), the client pays
and retries with proof. A Tollbooth DPYC™ tool call cannot answer that way. It is a
JSON-RPC message inside the MCP connection, so the HTTP status belongs to the
transport. A 402 at that layer just looks like a broken request.

So the tool hands back a **URL**, and a plain GET on that URL is where the 402 lives.

## 2. Hosting: what Horizon actually passes (probed 2026-12-04)

A throwaway `GET /topup` custom route on tollbooth-sample (PR #211, closed), hit on
its Horizon preview deployment:

| Request | Result |
|---|---|
| `GET /topup`, plain or browser-like (`Accept: text/html`, Safari UA), redirects not followed | `402` from our app, with `WWW-Authenticate: L402 …`, `X-Tollbooth-Probe`, `Cache-Control: no-store` intact. No redirect, no auth, no injected header beyond `horizon-*`, `via`, `x-amz-cf-*`. |
| `HEAD /topup` | `405` from Horizon's gateway (`allow: DELETE, GET, PATCH, OPTIONS, PUT, POST`, no `horizon-request-id`). It never reaches the app. |
| unknown path | `404` from the app's own router (production too). |

So the route can live on Horizon. No Cloudflare Worker is needed in front. The
header note in `tollbooth-oauth2-collector/server.py` ("Horizon only proxies `/mcp/`
traffic… browser GET redirects… cannot reach custom_route endpoints") is **stale**
for GET custom routes. That repo's OAuth-callback Worker should be re-tested before
anyone relies on that either way. HEAD being blocked does not matter: L402 clients
GET.

Holder auth (`HolderAuthProvider`) guards `/mcp` only. FastMCP's `http_app` wraps the MCP
endpoint in `RequireAuthMiddleware` and appends custom routes unwrapped
(`fastmcp/server/http.py`, 4.2.4). The route needs no auth of its own, because the
token in the URL is the authorization. An `Authorization: L402 …` header is not a
`Bearer` token, so FastMCP's bearer backend ignores it. That isn't yet tested with
holder auth switched on.

## 3. Flow

```
request_topup_url(npub, amount_sats)            no proof of npub ownership: see 3a
  → URL host from the registry's service_url    before anything is invoiced or certified
  → buy_credits()                               the purchase_credits path, unchanged
  → mint L402 macaroon over the invoice         payment hash from the BOLT11
  ← {topup_url: https://<op>/topup?token=…, expires_at, invoice_id, amount_sats}

GET /topup?token=…
  verify token (signature, caveats, expiry)
  BTCPay: invoice owner == token npub, status New/Processing/Settled
  ← 402  WWW-Authenticate: L402 macaroon="<b64>", invoice="<bolt11>"

client pays the BOLT11, learns the preimage
GET /topup?token=…   Authorization: L402 <b64 macaroon>:<hex preimage>
  presented macaroon == this URL's token?       else: answer this URL's challenge
  sha256(preimage) == payment hash?             else 401, BTCPay is not asked
  → settle_payment()                            the check_payment path, unchanged
  ← 200 {status, credits_granted, invoice_id, message}   no balance: see 3a
```

| Status | When |
|---|---|
| 402 | no proof yet (or proof for a different token): here is the challenge |
| 200 | settled and credited: `status: credited`, or `already_credited` with `credits_granted: 0` |
| 400 | token missing, malformed or forged |
| 401 | preimage does not match the payment hash |
| 403 | the invoice was not created for the token's npub |
| 410 | token past `valid_until`, or invoice `Expired`/`Invalid` at BTCPay |
| 503 | BTCPay or vault unreachable, or paid but not yet `Settled` (`Retry-After`; a retry-later answer, kept on purpose) |

Every response carries `Cache-Control: no-store`.

### 3a. Who may ask, and what comes back

**No proof of npub ownership to get a URL.** `request_topup_url` used to call
`require_caller_or_peer(npub)`, like `purchase_credits`. It no longer does. Anyone
may ask for a URL for any npub, as anyone may ask a Lightning address for an
invoice. That is safe because credits only land on the npub in the macaroon
(`settle_payment` also checks the invoice's owner), and a payer gets nothing back
but a receipt. The npub is still validated (`resolve_npub`).

The proof was enforced in one place: that call at the top of the tool body. There
is no decorator, capability table or exempt list for it, so removing it is the
whole change. The peer-grant machinery stays: `check_balance`, `purchase_credits`,
`check_payment` and `account_statement` still use `require_caller_or_peer`, and
every other patron tool still uses `require_caller_proof`.

**A caller who has proven nothing reads back only the payment.**

| Response | Carries | No longer carries |
|---|---|---|
| 200 | `success`, `status` (`credited` / `already_credited`), `invoice_id`, `credits_granted`, `message` | `balance_api_sats` |
| 402 | `amount_sats`, `invoice_id`, `lightning_invoice`, plus the L402 header (the invoice being paid) | |
| 400, 401, 403, 410, 503 | `success`, `error_code`, one fixed sentence | the cause behind a 503 (BTCPay's, the vault's or the ledger's own error text), and the 410's pointer to `purchase_credits` |
| tool result, success | `topup_url`, `expires_at`, `invoice_id`, `amount_sats`, `message` | |
| tool result, failure | `error_code` and a fixed sentence | `Authority certification failed: …`, `BTCPay error: …`, the Authority's name and npub, `next_steps` |
| tool result, no Lightning invoice yet | `invoice_id`, `amount_sats`, `checkout_link` | the rest of the purchase result |

The cause of a failure goes to the Operator's log instead.

**Checked before a certificate is bought.** The amount (`invoice_amount_error`, the
same check `purchase_credits` makes at invoice time), the registry URL and the
signing key. Without proof these are cheap for anyone to trigger, and in certified
mode the fee is ad valorem: an amount over the cap used to be certified (and
charged) before the invoice refused it.

**No rate limit** (a decision, not an omission). See "Mint spam" in section 7.

### 3b. What an agent is told when the balance is low

A paid tool that succeeds with a low remaining balance appends a
`low_balance_warning` dict to the result (`inject_low_balance_warning`, called
from `paid_tool`). A paid tool that cannot debit returns `INSUFFICIENT_BALANCE`
with `next_steps`. The MCP instructions' troubleshooting bullet covers the same
case. All three now name both usual Tollbooth ways to top up, as equal options:
`purchase_credits` then `check_payment`, or `request_topup_url` (free, no npub
proof) for an L402 URL that funds the named npub. The warning keeps
`purchase_command` and adds `topup_tool` and `topup_command`. Nothing in the
warning or the error mints a URL — each mint can cost the Operator an Authority
fee (see 4b).


## 4. Reuse: no second payment system

To make that true, two tool closures in `tools/credits.register` were lifted,
verbatim, into module functions. The closures now call them:

- **`buy_credits(rt, npub, amount_sats, …)`** is the old `purchase_credits` body:
  `_effective_purchase_mode`, certify-up via `rt._certifier()` and
  `certify_credits`, the Authority-is-broke situation and its self-dunning DM,
  then `purchase_credits_tool` / `direct_purchase_tool` →
  `_create_purchase_invoice`. Same `amount_sats` bounds (`MAX_INVOICE_SATS`), same
  1 sat = 1 api_sat, same tranche TTL from `rt.resolve_expiry()`, same pending-invoice
  record.
- **`settle_payment(rt, npub, invoice_id, …)`** is the old `check_payment` body:
  `check_payment_tool` (BTCPay `get_invoice`, `_invoice_owner` check, `credit_deposit`
  inside `cache.mutate`, idempotent via `credited_invoices`) plus the thank-you DM.

Before the move, `tests/test_credit_closures_characterization.py` pinned the
closures against the old code: certified, direct, Authority broke, certification
failure, credit-once-and-thank-once, owner mismatch, and BTCPay down. The route
also reuses `_invoice_owner` and `_fetch_bolt11`. A top-up credited by the route
and the same invoice checked with `check_payment` share one credit (tested).

## 4a. Where the URL points: the registry's `service_url`

`request_topup_url` asks the Oracle the way `_effective_purchase_mode` does:
`default_oracle_client().resolve_service(npub=<operator npub>)` → `{npub, url, name,
role, purchase_mode}`. `url` is the registry member's first `services[]` entry
(`dpyc-oracle` `registry.py`, `resolve_service`; the registry file is
`dpyc-community/members/**.json`, field `services[].url`). The origin of that URL is
the host of `/topup`. The result is cached per runtime once good (like
`purchase_mode`); a failure is not cached.

What the registry holds today (read-only check, 2026-12-04, registry files and the
live Oracle agree): all 14 active Operators, all 3 Authorities and the Prime list
`https://<name>.fastmcp.app/mcp`, which is the MCP host where custom routes live
(`GET /topup` answers 404 from the app's own router on six hosts sampled, so each
is a live uvicorn app). No entry points at a front end or proxy. Two things to know:

- `thebrain-mcp` is listed at `personal-brain.fastmcp.app` (a rename that kept its old
  repo name). The URL is right; the name is not a guide to the host.
- `tollbooth-fermyon` (status `inactive`) is listed at a Tailscale name,
  `lonnies-mini.tailee8e94.ts.net/mcp`. The Oracle still answers for it by npub
  (`resolve_service` does not filter on status), so a top-up URL would point at a
  private network. It is not active, so nothing is lost today.

The tool refuses what it cannot vouch for, with a clear situation
(`error_code: topup_url_unavailable`, pointing at `purchase_credits`) and **before**
any certificate or invoice, so a URL it cannot name costs nothing: no URL, plain
http, a path other than `/mcp` (a front end or proxy, where the route may not live),
credentials, a query, an unlisted operator, or an Oracle that cannot be reached.

## 4b. What a top-up costs the Operator at its Authority

The route has no Authority logic of its own: `request_topup_url` calls `buy_credits`,
so it inherits `purchase_credits` exactly. Read from the code, not changed:

- An Operator keeps a ledger balance at its Authority (`check_authority_balance`,
  `tools/adoption.py`; README, "pre-funded reserve").
- In certified mode `buy_credits` calls `certifier.certify_credits(amount_sats)`
  (`tools/credits.py`) before any invoice exists. `certify_credits` is a paid tool at
  the Authority (`authority/tools.py`: `@runtime.paid_tool`): the Authority's
  `debit_or_deny` debits **the Operator's** ledger there. The charge is a fee,
  `ceil(amount_sats × 2%)` with a 10-sat minimum by default
  (`authority/tools.py` `pricing_hint_*`, `pricing.py`; the Authority's own pricing
  model can differ). The purchase amount itself is not drawn from that balance; the
  patron pays it by Lightning, and it credits the patron's ledger.
- The debit fails the whole call when the balance is short
  (`runtime.py` `_apply_billing`, `_do_debit`). The Operator then gets
  `authority_insufficient_balance`, the patron sees a be-patient message, and the
  Operator is sent one reminder per ~10 minutes, from a throwaway key to its own npub, and that send finishes before the refusal returns (`_dun_self_low_cert_balance`).
- **Buying more from the Authority is the Operator's own act**: it calls its
  Authority's `purchase_credits`, which buys a tranche (`credit_deposit` makes each
  purchase a tranche). Nothing in the wheel does that automatically; the wheel shows
  the balance, refuses when it is short, and nags.
- **An unpaid invoice does not give the fee back.** The fee is debited when the
  certificate is issued, before the invoice. Nothing reserves or releases it
  afterward: an invoice that expires only has its pending record retired on the
  patron's ledger (`check_payment_tool`, `_retire_invoice`). Refunds exist only when
  the Authority's registry-membership check fails (`authority/tools.py`,
  `rollback_debit`) or the tool body raises (`paid_tool`). The same is true for an
  invoice BTCPay fails to create after certification.

That matches the pre-funded reserve and tranche model, with the details that the
draw is the fee (not the purchase amount), per purchase request, and consumed
whether or not the patron pays. An Authority that buys direct (`purchase_mode:
direct`: the Tollbooth Authority and North America today, per the Oracle) skips certification and
pays no fee.

## 5. The token: a real macaroon

Standard L402 clients do not treat the macaroon as opaque. Lightning Labs' `lnget`
(the client behind lightning-agent-tools) runs `ParseChallenge` on it. That
base64-decodes it, `UnmarshalBinary`s it as a v2 macaroon (`gopkg.in/macaroon.v2`),
and reads the payment hash out of the identifier with Aperture's
`l402.DecodeIdentifier`. An HMAC blob of our own would fail there. So the token is
a genuine v2 macaroon:

- **Identifier:** `uint16 version (0) ‖ payment_hash (32) ‖ token_id (32 random)`,
  Aperture's L402 layout.
- **First-party caveats:** `tollbooth_npub=…`, `tollbooth_invoice_id=…`,
  `tollbooth_amount_sats=…`, `tollbooth_valid_until=<unix>`. Exactly these four are
  required, and a third-party caveat is refused.
- **Signature:** `HMAC(HMAC("macaroons-key-generator", root_key), id)`, then
  `HMAC(sig, caveat)` per caveat. This is the standard chain, so any macaroon
  library holding the root key verifies it.

**Library or not:** the codec is ~100 lines in `tollbooth/l402.py`, with no new
runtime dependency. `pymacaroons` was the Python candidate, but it is unmaintained
since 2018 and pulls PyNaCl and six, for the first-party-only subset we use.
Interop is proven, not assumed. A macaroon baked by `gopkg.in/macaroon.v2` is a test
vector: we verify it, and our encoder reproduces its bytes exactly
(`tests/test_l402.py`). Out of band, a challenge we minted passed lnget's own
`ParseChallenge` (payment hash and amount read correctly). It also passed
`macaroon.v2`'s `Verify` with the root key, and failed it with a wrong key.

The header uses standard base64, as the spec writes it. The URL uses unpadded
URL-safe base64. Both are accepted on the way back, and so is the legacy `LSAT`
scheme.

**`valid_until`** is the BOLT11's own expiry plus `SETTLE_GRACE_SECONDS` (1 h), so a
late paid retry still credits. After that the route answers 410 and points to
`check_payment`, which still credits a settled invoice.

## 6. Keys and secrets

The root key is `HKDF-SHA256(operator nsec)` with its own salt and info
(`l402.derive_root_key`). This is the same pattern as `vault_encryption.VaultCipher`,
so there is **no new secret** to store, deliver or rotate separately. Tokens are
stateless: nothing is written when one is minted. Rotating the nsec invalidates
outstanding URLs, which only means "request a new URL". An operator without an nsec
gets `503 operator_unconfigured`.

## 7. Abuse cases

| Case | Outcome |
|---|---|
| **Replay** of a paid retry | Same 200, `credits_granted: 0`. `credited_invoices` inside the CAS write guarantees once. |
| **Stale cached token** (lnget caches one per host and may send it on the next top-up) | The presented macaroon is not this URL's, so the client gets this URL's 402 and the old invoice isn't touched. |
| **Expired** URL | 410, no BTCPay call, nothing credited. |
| **Forged / tampered** token (e.g. amount 1000 → 9000) | Signature fails, 400. |
| **Wrong npub** (a validly signed token naming someone the invoice was not made for) | 403 on challenge and on retry, via the existing `_invoice_owner` check. |
| **Bad preimage** | 401 before BTCPay is asked, nothing credited. |
| **Someone else pays** | Harmless: it's a gift. Credit goes to the npub in the token, never to the payer. |
| **BTCPay unreachable** | Fails closed: 503 + `Retry-After`, nothing credited. A later retry credits. |
| **Paid but not yet `Settled`** | 503 `settlement_pending`, `Retry-After: 5`. The preimage alone never credits; BTCPay's word does. |
| **URL leak** before payment | The holder can only pay the patron's invoice, so this reduces to a gift. |
| **Mint spam** | Each URL is a real invoice and, in certified mode, a real `certify_credits` at the Authority (see 4b), as `purchase_credits` is. Unlike `purchase_credits`, the URL is not proof-gated and has no rate limit, so anyone can make an Operator spend fee: ceil(2% of `amount_sats`), minimum 10 sats by default, up to 20,000 sats for a 1,000,000-sat invoice, and never refunded when the invoice goes unpaid. Direct-mode Authorities pay no fee. Each invoice also leaves a pending record on the named npub's ledger. A chosen risk. |

## 8. Alternatives (complementary, not competing)

- **x402's MCP transport mapping.** The tool returns an error result whose structured
  content is the payment-required object, and the client retries the *call* with
  payment in `_meta`. It's more native, but needs client support that is still rare.
  It could reuse the same `buy_credits` / `settle_payment` pair later.
- **URL-mode elicitation.** The server asks the MCP client to open a URL for the user.
  It suits a human with a browser wallet, and could open this same `topup_url`.

## 9. x402 / USDC: out of scope for now

Not built and not planned here. The SDK's `x402_client` only **pays** x402 today.
Receiving would add a facilitator or self-verified settlement, a receiving wallet, a
USD→sats rate at mint time (credits are sats), and custody and tax handling. Those are
business decisions, so the same URL offers Lightning only.

## 10. Open questions for Lonnie

1. **`tollbooth-fermyon`:** inactive, but still resolvable by npub and listed at a
   Tailscale name. A top-up URL for it would be unreachable. Should the Oracle's
   `resolve_service` skip inactive members, or is that registry entry just retired?
2. **A front end in front of the MCP host:** the tool refuses any `service_url` whose
   path is not `/mcp`. If an Operator ever lists a proxy or front end there, should
   the registry carry a separate field for the route's host, or should that Operator
   proxy `/topup` too?
3. **Name collisions:** an Operator that already defines its own `request_topup_url`
   tool or `/topup` route would clash with the standard ones. A search of the
   `lonniev` repos found none, but private repos were not searched.
4. **oauth2-collector:** re-test its Cloudflare Worker assumption against Horizon
   now that GET custom routes are known to pass?
