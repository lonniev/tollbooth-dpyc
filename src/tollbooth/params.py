"""Tool parameters every DPYC operator shares, described once.

Annotate a tool parameter with one of these and its description reaches the
agent in the tool's input schema. One wording for the whole fleet, so a patron
naming an npub reads the same instructions at every operator.

The text repeats on every tool that takes it, so it stays short. How to prove an
npub is said once, in the server instructions (``tollbooth.instructions``).
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

PatronNpub = Annotated[
    str,
    Field(
        description=(
            "The patron's npub (npub1...), which pays any fee. To prove it, "
            "see the server instructions."
        ),
    ),
]
