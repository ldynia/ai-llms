import re

from dataclasses import replace

from .models import Response


class ReAct:
    """ReAct module."""

    def __init__(self, max_steps: int = 10):
        """Initialize ReAct module.

        Arguments:
            max_steps: Maximum number of ReAct steps to perform.
        """
        self.max_steps = max_steps

    @property
    def prompt(self) -> str:
        return """
        # ReAct (Reason and Act)

        You are a ReAct agent that performs exactly ONE step per turn.

        ## ReAct Format

        You use the following format for each step:

        THOUGHT: [Your reasoning about what to do next]
        ACTION:
        {
            "tool": "a_tool_name",
            "kwargs": {"param": "value"},
        }

        An observation will be provided after each action. You do not generate the observation yourself.

        ## ReAct Completion

        To provide the final answer to the task, use an action blob with "tool": "final_answer" tool. 
        It is the only way to complete the task, else you will be stuck on a loop. 
        So your final output should look like this:

        ACTION:
        {
            "tool": "final_answer",
            "kwargs": "insert your final answer here"
        }

        Use the `final_answer` tool when you are completely done with all subtasks and have the final answer ready.
        You can also use `final_answer` to directly reply to a user's question without using any other tools.
        """

    def parse(self, response: Response) -> Response:
        """Parse a ReAct formatted response into THOUGHT and ACTION."""
        text = response.content

        # The patterns for each section
        patterns = {
            "THOUGHT": r"THOUGHT:\s*(.+?)(?=ACTION:|OBSERVATION:|$)",
            "ACTION": r"ACTION:\s*(.+?)(?=THOUGHT:|OBSERVATION:|$)",
        }

        # Extract each section using regex
        result = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.DOTALL)
            result[key] = match.group(1).strip() if match else ""

        # Without an ACTION section, the response is a plain answer: keep it as is
        if not result["ACTION"]:
            return response

        # Return a new Response with only the action, leaving the original untouched
        return replace(
            response,
            content=result["ACTION"],
            reasoning=result["THOUGHT"] or response.reasoning,
        )


class NativeReAct(ReAct):
    """ReAct using native LLM reasoning instead of text-based parsing."""

    @property
    def prompt(self) -> str:
        return ""

    def parse(self, response):
        return response
