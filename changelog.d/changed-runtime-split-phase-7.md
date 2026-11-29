- The Oracle tools (new `tollbooth/tools/oracle.py`, which also builds the
  `<slug>_oracle_` decorator and holds `_call_oracle`), the pricing-model tools
  (`tollbooth/tools/pricing.py`), the Authority tools `check_authority_balance`,
  `request_adoption` and `adoption_status` (new `tollbooth/tools/adoption.py`) and
  `restore_neon_schema` (new `tollbooth/tools/schema.py`) register from their own
  modules instead of inline in `register_standard_tools`.
- `tools/list` order: `check_authority_balance` now follows the pricing-model
  tools, next to `request_adoption`, instead of preceding them. No tool's name,
  schema or description changed.
