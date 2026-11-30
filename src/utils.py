import json
import html
import inspect
from typing import Callable


try:
    from pygments import highlight
    from pygments.lexers import JsonLexer
    from pygments.formatters import HtmlFormatter

    HAS_NOTEBOOK_DEPS = True
except ImportError:
    HAS_NOTEBOOK_DEPS = False


class Renderable:
    """Base for display helpers used in notebook environments (Jupyter, Marimo, etc.).

    Constructors are dependency-free; only rendering requires `rich` and `pygments`.
    Subclasses override `_render_html`.
    """

    def _repr_html_(self):
        if not HAS_NOTEBOOK_DEPS:
            return (
                f"<i>{type(self).__name__}: install `rich` and `pygments` "
                f"to render this object.</i>"
            )
        return self._render_html()

    def _render_html(self) -> str:
        raise NotImplementedError


class TrajectoryViewer(Renderable):
    STYLE = """
    .trajectory details { margin: 6px 0; border: 1px solid #e4e4e7; border-radius: 6px; }
    .trajectory summary { cursor: pointer; padding: 8px 12px; font-weight: 500; background: #fafafa; }
    .trajectory summary .kind { color: #71717a; font-weight: 400; margin-left: 6px; }
    .trajectory .run > summary { background: #eef2ff; }
    .trajectory .steps { margin-left: 20px; }
    .trajectory .field { padding: 8px 12px; }
    .trajectory .label { color: #52525b; font-size: 0.8em; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 4px; }
    .trajectory pre { margin: 0; white-space: pre-wrap; font-family: ui-monospace, monospace; font-size: 0.9em; }
    .trajectory .highlight { background: transparent; font-size: 0.9em; }
    """

    def __init__(self, trajectory):
        self.trajectory = trajectory

    def _format(self, value):
        if isinstance(value, (dict, list)):
            code = json.dumps(value, indent=2, default=str)
            highlighted = highlight(code, JsonLexer(), HtmlFormatter(nowrap=True))
            return f"<div class='highlight'>{highlighted}</div>"
        return f"<pre>{html.escape(str(value))}</pre>"

    def _render_step(self, step_index, step):
        if step.answer:
            kind = "Final answer"
        elif step.action:
            kind = step.action.get("name", "action")
        else:
            kind = "Thinking"
        fields = "\n".join(
            f"<div class='field'><div class='label'>{label}</div>{self._format(value)}</div>"
            for label, value in vars(step).items()
            if value
        )
        return f"<details><summary>Step {step_index} <span class='kind'>· {kind}</span></summary>{fields}</details>"

    def _render_run(self, run_index, run):
        query = f"<details class='run'><summary>Run {run_index} <span class='kind'>· User query</span></summary><div class='field'>{self._format(run['query'])}</div></details>"
        steps = "\n".join(
            self._render_step(step_index, step) for step_index, step in enumerate(run["steps"], start=1)
        )
        return f"{query}<div class='steps'>{steps}</div>"

    def _render_html(self):
        pygments_css = HtmlFormatter().get_style_defs(".highlight")
        runs = "\n".join(
            self._render_run(run_index, run) for run_index, run in enumerate(self.trajectory.runs, start=1)
        )
        return f"<style>{pygments_css}{self.STYLE}</style><div class='trajectory'>{runs}</div>"


# Convert specific types to string descriptions
TYPE_MAP = {
    str: "string", int: "integer", float: "number", 
    bool: "boolean", list: "array", dict: "object"
}


def tool_to_schema(function: Callable) -> dict:
    """Convert a Python function to an OpenAI-style tool schema."""
    signature = inspect.signature(function)

    # Extract meatadata
    properties, required = {}, []
    for name, parameter in signature.parameters.items():
        properties[name] = {"type": TYPE_MAP.get(parameter.annotation, "string")}
        if parameter.default is inspect.Parameter.empty:
            required.append(name)

    # Fill schema
    schema = {
        "type": "function",
        "function": {
            "name": function.__name__,
            "description": inspect.getdoc(function),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }

    return schema
