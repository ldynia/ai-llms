import random
import time
import threading

from .models import Response


BOLD = "\033[1m"
DIM = "\033[2m"
ITALIC = "\033[3m"
RESET = "\033[0m"
ORANGE = "\033[38;5;208m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
RED = "\033[31m"
PURPLE = "\033[35m"


class Display:
    """Handles agent events with ANSI-styled terminal output."""

    def __init__(self, pink=False):
        self._pink = pink

    def __call__(self, event: str, data: str | Response = None) -> None:

        # "Thinking" line
        if event == "thinking":
            print(f"  {DIM}Thinking...\n{RESET}")

        # Print THOUGHT
        elif event == "response":
            print(f"{BOLD}{GREEN}{'THOUGHT':<13}{RESET}")
            print(f"{data.reasoning}{RESET}\n")
            if data.content:
                print(f"{BOLD}{PURPLE}{'ANSWER':<13}{RESET}")
                print(f"{data.content}{RESET}\n")

        # Print ACTION
        elif event == "tool_call" and data:
            tool = data.tool_call["tool"]
            kwargs = data.tool_call["kwargs"]
            print(f"{BOLD}{RED}{'ACTION':<13}{RESET}")
            print(f"{tool}({kwargs}){RESET}\n")

        # Print OBSERVATION
        elif event == "observation":
            print(f"{BOLD}{YELLOW}{'OBSERVATION':<13}{RESET}")
            print(f"{data}{RESET}\n")
            print(f"{DIM}{'─' * 80}{RESET}\n")
