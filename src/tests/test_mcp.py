import sys

import pytest
from fastmcp import FastMCP

from src import mcp_server
from src.models import Response
from src.tools import MCPTools


@pytest.fixture
def server():
    server = FastMCP("test")

    @server.tool()
    def multiply(a: float, b: float) -> float:
        """Multiply two numbers.

        Args:
            a: First number.
        """
        return a * b

    @server.tool()
    def shout(text: str) -> str:
        """Uppercase text."""
        return text.upper()

    return server


def call(tools, name, **kwargs):
    return tools.execute(Response(content="", tool_call={"tool": name, "kwargs": kwargs}))


def test_mcp_tools_registers_server_tools_with_signatures(server):
    tools = MCPTools(server=server)

    assert set(tools.registry) == {"multiply", "shout"}
    assert tools.registry["multiply"]["description"] == "Multiply two numbers. multiply(a: number, b: number)"
    assert tools.registry["shout"]["description"] == "Uppercase text. shout(text: string)"


def test_mcp_tools_execute_returns_structured_result(server):
    tools = MCPTools(server=server)

    assert call(tools, "multiply", a=8, b=2) == 16.0
    assert call(tools, "shout", text="hi") == "HI"


def test_mcp_tools_requires_approval_denied(server, monkeypatch):
    tools = MCPTools(server=server, requires_approval=["multiply"])
    monkeypatch.setattr("builtins.input", lambda _: "n")

    assert call(tools, "multiply", a=8, b=2) == "Tool 'multiply' was denied by the user."


@pytest.mark.parametrize(
    "argv, expected",
    [
        ([], {}),
        (
            ["--transport", "http", "--port", "9000"],
            {"transport": "http", "host": "127.0.0.1", "port": 9000, "show_banner": False},
        ),
    ],
)
def test_mcp_server_main_selects_transport(monkeypatch, argv, expected):
    calls = []
    monkeypatch.setattr(mcp_server.mcp, "run", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["mcp-server", *argv])

    mcp_server.main()

    assert calls == [expected]
