- `register_standard_tools` begins moving out of `runtime.py`, one tool group per
  module: each `tollbooth/tools/<area>.py` that owns tools exports
  `register(mcp, rt, tool)`, and `register_standard_tools` calls it where the group
  used to be defined. First to move: `session_status` (to `tools/session.py`) and
  the Constraint Engine tools `check_price` and `list_constraint_types` (to
  `tools/constraints.py`). No tool's name, schema, description, behaviour or order
  changes; a new test pins the whole registered surface so no later step can
  change it unnoticed.
