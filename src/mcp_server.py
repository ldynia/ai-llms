import argparse
import urllib.error
import urllib.request
from fastmcp import FastMCP
from pathlib import Path


mcp = FastMCP("MCP Server")


@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers.

    Args:
        a (float): The first number.
        b (float): The second number.

    Returns:
        float: The sum of the two numbers.
    """
    return a + b


@mcp.tool()
def subtract(a: float, b: float) -> float:
    """Subtract two numbers.

    Args:
        a (float): The first number.
        b (float): The second number.

    Returns:
        float: The difference of the two numbers.
    """
    return a - b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers.

    Args:
        a (float): The first number.
        b (float): The second number.

    Returns:
        float: The product of the two numbers.
    """
    return a * b


@mcp.tool()
def read_markdown(path: str) -> str:
    """Read a markdown file from a local path or an http(s) URL.

    Args:
        path (str): Local file path or http(s) URL of the markdown file.
    
    Returns:
        str: The content of the markdown file, or an error message if reading fails.
    """
    try:
        if path.startswith(("http://", "https://")):
            with urllib.request.urlopen(path, timeout=10) as response:
                return response.read().decode("utf-8", errors="replace")
        return Path(path).read_text(encoding="utf-8")
    except (OSError, urllib.error.URLError) as e:
        return f"Error reading {path}: {e}"


def main():
    parser = argparse.ArgumentParser(description="Run the TinyAgent MCP server.")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.transport == "http":
        mcp.run(transport="http", host=args.host, port=args.port, show_banner=False)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
