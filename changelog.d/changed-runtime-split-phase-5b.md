- The Secure Courier tools (with the conditional patron-credential pair and its
  registry prune), the npub ownership proof tools and the peer grant tools
  register from `tollbooth/tools/courier.py`, `proof.py` and `peer.py`, instead of
  inline in `register_standard_tools`. Each takes only the keyword-only extras it
  uses (`slug` and/or `service_name`). Names, schemas, descriptions and order are
  unchanged; the tool-surface snapshot is identical.
