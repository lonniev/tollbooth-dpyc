- `register_standard_tools` is now its setup (slug decorator, holder auth,
  JSON-argument middleware) plus one ordered list of `tools/*` `register` calls:
  105 lines, down from 2,365, and `runtime.py` is 4,726 lines, down from 7,050.
  The DPYC agent guidance and the holder-auth "Connecting" section move to the
  new `tollbooth/instructions.py` (`append_agent_guidance`). The instructions
  text, every tool and the registration order are unchanged; the tool-surface
  snapshot is identical.
