import datetime
import random
import subprocess
import sys
import urllib
from pathlib import Path


def add(a: str, b: str) -> float:
    """Add two numbers."""
    return float(a) + float(b)


def subtract(a: str, b: str) -> float:
    """Subtract two numbers."""
    return float(a) - float(b)


def multiply(a: str, b: str) -> float:
    """Multiply two numbers represented as strings."""
    return float(a) * float(b)


def today() -> str:
    """Return today's date (YYYY-MM-DD)."""
    return datetime.date.today().isoformat()


def days_between(start: str, end: str) -> int:
    """Days between two ISO dates."""
    return (datetime.date.fromisoformat(end) - datetime.date.fromisoformat(start)).days


def get_weather(location: str) -> str:
    """Get the weather for a given location."""
    temperature = random.randint(10, 30)

    status = random.choice(["Sunny", "Cloudy", "Rainy"])

    return f"Weather in {location}: {status}, {temperature}℃"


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


def read_file(path: str) -> str:
    """Read a file's contents."""
    target = Path(path)
    if not target.exists():
        return f"Error: '{path}' not found."

    return target.read_text(encoding="utf-8")


def list_files(directory: str = ".") -> str:
    """List files in a directory."""
    target = Path(directory)
    if not target.is_dir():
        return f"Error: '{directory}' is not a directory."
    entries = sorted(target.iterdir())

    return "\n".join(p.name + ("/" if p.is_dir() else "") for p in entries) or "(empty)"


def write_file(path: str, content: str) -> str:
    """Write content to a file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

    return f"Written to '{path}'."


def execute_python(code: str) -> str:
    """Execute Python code and return output."""
    try:
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return "Error: Code execution timed out (30s limit)."

    if result.returncode != 0:
        return (
            f"Exit code {result.returncode}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        ).strip()

    return result.stdout.strip() or "(no output)"
