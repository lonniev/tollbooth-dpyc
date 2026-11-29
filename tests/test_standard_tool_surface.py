"""What ``register_standard_tools`` puts on the wire, pinned exactly.

``register_standard_tools`` is being moved, a group at a time, out of
``runtime.py`` and into ``tollbooth/tools/*``. Each step must change where the
code lives and nothing an MCP client sees. This test is that guarantee: for two
runtimes (every conditional tool on, every one off) it records, in registration
order, each tool's name, title, description, parameter and output schemas and
behaviour hints, plus the instructions the server ends up with and the
capabilities left in the runtime's registry after pruning. Any difference from
``tests/fixtures/standard_tool_surface.json`` fails.

A change that is MEANT to alter the surface regenerates the fixture on purpose::

    UPDATE_TOOL_SURFACE=1 pytest tests/test_standard_tool_surface.py

and the fixture's diff is then part of what gets reviewed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client, FastMCP

from tollbooth.credential_templates import CredentialTemplate, FieldSpec
from tollbooth.properties import llm_model_property
from tollbooth.runtime import OperatorRuntime, register_standard_tools
from tollbooth.tool_identity import STANDARD_IDENTITIES

FIXTURE = Path(__file__).parent / "fixtures" / "standard_tool_surface.json"


def _every_conditional_on() -> OperatorRuntime:
    return OperatorRuntime(
        tool_registry=dict(STANDARD_IDENTITIES),
        nsec_env_var="__UNUSED__",
        ots_enabled=True,
        patron_credential_template=CredentialTemplate(
            service="test-patron", version=1, description="Test.",
            fields={"api_key": FieldSpec(required=True, sensitive=True, description="Key.")},
        ),
        oauth_provider=object(),
        operator_properties={"model": llm_model_property("Model")},
        holder_auth_url="https://op.example",
    )


def _every_conditional_off() -> OperatorRuntime:
    return OperatorRuntime(
        tool_registry=dict(STANDARD_IDENTITIES), nsec_env_var="__UNUSED__", ots_enabled=False,
    )


CONFIGS = {"all_on": _every_conditional_on, "all_off": _every_conditional_off}


async def _surface(make_runtime: Any) -> dict[str, Any]:
    mcp = FastMCP("surface-test", instructions="Operator's own words.")
    registered: list[str] = []
    register = mcp.tool

    def recording_tool(*args: Any, **kwargs: Any) -> Any:
        registered.append(kwargs["name"])
        return register(*args, **kwargs)

    mcp.tool = recording_tool  # type: ignore[method-assign]
    rt = make_runtime()
    tool = register_standard_tools(
        mcp, "x", rt, service_name="surface-test", service_version="0.0.0",
    )

    async with Client(mcp) as client:
        listed = await client.list_tools()
    return {
        "registration_order": registered,
        "tools": [
            {
                "name": t.name,
                "title": t.title,
                "description": t.description,
                "input_schema": _field(t, "input_schema", "inputSchema"),
                "output_schema": _field(t, "output_schema", "outputSchema"),
                "annotations": t.annotations.model_dump(exclude_none=True) if t.annotations else None,
            }
            for t in listed
        ],
        "instructions": mcp.instructions,
        "registry_capabilities": sorted(i.capability for i in rt._tool_registry.values()),
        "returned_decorator_prefixes_slug": _decorator_prefixes_slug(tool, mcp),
    }


def _field(model: Any, name: str, legacy: str) -> Any:
    """A listed tool's field under the name this ``mcp`` release gives it."""
    return getattr(model, name if name in type(model).model_fields else legacy)


def _decorator_prefixes_slug(tool: Any, mcp: Any) -> bool:
    """The returned ``@tool`` registers an operator function under the slug."""
    names: list[str] = []
    register = mcp.tool

    def spy(*args: Any, **kwargs: Any) -> Any:
        names.append(kwargs["name"])
        return lambda fn: fn

    mcp.tool = spy
    try:
        async def check_balance() -> None:  # any declared capability will do
            return None

        tool(check_balance)
    finally:
        mcp.tool = register
    return names == ["x_check_balance"]


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEON_DATABASE_URL", raising=False)


async def _all_surfaces() -> dict[str, Any]:
    return {name: await _surface(make) for name, make in CONFIGS.items()}


async def test_registered_tool_surface_is_unchanged(clean_env: None) -> None:
    actual = json.loads(json.dumps(await _all_surfaces()))
    if os.environ.get("UPDATE_TOOL_SURFACE"):
        FIXTURE.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
    expected = json.loads(FIXTURE.read_text())
    for config in CONFIGS:
        got, want = actual[config], expected[config]
        # Order first, so a reshuffle reads as one, not as 70 field diffs.
        assert got["registration_order"] == want["registration_order"], config
        assert [t["name"] for t in got["tools"]] == [t["name"] for t in want["tools"]], config
        for g, w in zip(got["tools"], want["tools"], strict=True):
            assert g == w, f"{config}: {g['name']}"
        assert got == want, config


async def test_listing_order_is_registration_order(clean_env: None) -> None:
    """``tools/list`` order is the order the code registers in, so pinning one pins both."""
    for make in CONFIGS.values():
        surface = await _surface(make)
        assert [t["name"] for t in surface["tools"]] == surface["registration_order"]


async def test_the_configs_differ_where_tools_are_conditional(clean_env: None) -> None:
    """Both configs are worth pinning: each conditional group is present in one only."""
    on = await _surface(_every_conditional_on)
    off = await _surface(_every_conditional_off)
    conditional = set(on["registration_order"]) - set(off["registration_order"])
    assert conditional == {
        "x_request_patron_credentials", "x_receive_patron_credentials",
        "x_get_operator_properties", "x_set_operator_property",
        "x_begin_oauth", "x_check_oauth_status",
        "x_notarize_ledger", "x_get_notarization_proof", "x_list_notarizations",
    }
    assert "## Connecting" in on["instructions"]
    assert "## Connecting" not in off["instructions"]
