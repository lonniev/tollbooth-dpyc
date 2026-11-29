- A courier request now links to the Courier web client. When
  `open_channel` sends a welcome DM, its result carries `courier_url`, and
  its message tells the agent to give the user that link. The page finds the
  request on its rendezvous relay and answers it in the browser, so the patron
  needs no Nostr client and no hand-edited `@@@` lines. The link's fragment
  holds only hints (`v`, `relay`, `nonce`, `op`, `to`, `svc`, `exp`), never a
  secret, a template field or a reply value; a browser never sends a fragment
  to a server. `TOLLBOOTH_COURIER_WEB_URL` points it elsewhere (default
  `https://courier.tollbooth-dpyc.com`).
