import pytest

from src import main
from src.models import Response
from src.toolbox import add
from src.toolbox import multiply
from src.toolbox import subtract


@pytest.mark.parametrize("approval", ["y", "n"])
def test_chapter_10_displays_response_and_actual_tool_result(monkeypatch, capsys, approval):
    executed = []

    def execute_python(code):
        executed.append(code)
        return "actual tool output"

    monkeypatch.setattr(main, "execute_python", execute_python)
    monkeypatch.setattr("builtins.input", lambda prompt: approval)

    main.chapter_10(object())

    output = capsys.readouterr().out
    observation = output.split("OBSERVATION", 1)[1]
    assert "Let's execute some python!" in output
    assert "execute_python({'code':" in output
    if approval == "y":
        assert executed == ["print('Hello World!')"]
        assert "actual tool output" in observation
    else:
        assert executed == []
        assert "Tool 'execute_python' was denied by the user." in observation


def test_chapter_6_native_react_configures_agent_and_writes_trajectory(monkeypatch, tmp_path):
    captured = {}

    class FakeTools:
        def __init__(self):
            self.registrations = []

        def add_tool(self, name, function, description):
            self.registrations.append((name, function, description))

    class FakePlanner:
        def __init__(self, max_steps):
            self.max_steps = max_steps

    class FakeAgent:
        def __init__(self, llm, tools, memory, planner):
            captured["agent_args"] = (llm, tools, memory, planner)
            self.trajectory = type("FakeTrajectory", (), {"runs": ["run"]})()
            captured["trajectory"] = self.trajectory

        def run(self, query):
            captured["query"] = query
            return "answer"

    class FakeTrajectoryViewer:
        def __init__(self, trajectory):
            captured["viewer_trajectory"] = trajectory

        def _repr_html_(self):
            return "<html>trajectory</html>"

    monkeypatch.setattr(main, "NativeTools", FakeTools)
    monkeypatch.setattr(main, "NativeReAct", FakePlanner)
    monkeypatch.setattr(main, "TinyAgent", FakeAgent)
    monkeypatch.setattr(main, "Memory", lambda: "memory")
    monkeypatch.setattr(main, "TrajectoryViewer", FakeTrajectoryViewer)
    printed = []
    monkeypatch.setattr(main, "print", lambda *args: printed.append(args))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "debug").mkdir()

    llm = object()
    main.chapter_6_native_react(llm)

    agent_llm, tools, memory, planner = captured["agent_args"]
    assert agent_llm is llm
    assert tools.registrations == [
        ("add", add, "add(a: str, b: str)"),
        ("subtract", subtract, "subtract(a: str, b: str)"),
        ("multiply", multiply, "multiply(a: str, b: str)"),
    ]
    assert memory == "memory"
    assert planner.max_steps == 10
    assert captured["query"] == (
        "What is (4.6 + 6.685) x 4, and then subtract 3.14 from the result?"
    )
    assert captured["viewer_trajectory"] is captured["trajectory"]
    assert printed == [("answer",), (["run"],)]
    assert (tmp_path / "debug" / "trajectory.html").read_text() == "<html>trajectory</html>"


def test_main_runs_cli_with_reasoning_enabled(monkeypatch):
    llm_instances = []
    chapter_calls = []

    class FakeLLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            llm_instances.append(self)

    monkeypatch.setattr(main, "LLM", FakeLLM)
    monkeypatch.setattr(main, "chapter_10_tiny_agent_cli", chapter_calls.append)

    main.main()

    assert [llm.kwargs for llm in llm_instances] == [{"model": "gemma4:e4b", "think": True}]
    assert chapter_calls == [llm_instances[0]]


def test_chapter_8_delegates_with_question_only_tools(monkeypatch, tmp_path, capsys):
    def tool_call(name, arguments):
        return Response(content="", tool_call={
            "id": name,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        })

    class FakeLLM:
        def __init__(self):
            self.responses = iter([
                tool_call("ask_date_agent", {"question": "Days from 2029-12-29 to 2030-01-01?"}),
                tool_call("days_between", {"start": "2029-12-29", "end": "2030-01-01"}),
                Response(content="3 days"),
                tool_call("ask_math_agent", {"question": "Multiply 3 by 4"}),
                tool_call("multiply", {"a": "3", "b": "4"}),
                Response(content="12 euros"),
                Response(content="You will save 12 euros."),
            ])
            self.calls = []

        def generate(self, messages, tools=None):
            self.calls.append(([message.copy() for message in messages], tools))
            return next(self.responses)

    monkeypatch.chdir(tmp_path)
    (tmp_path / "debug").mkdir()
    llm = FakeLLM()

    main.chapter_8(llm)

    schemas = llm.calls[0][1]
    assert [schema["function"]["name"] for schema in schemas] == [
        "ask_math_agent", "ask_date_agent",
    ]
    for schema in schemas:
        assert schema["function"]["parameters"] == {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        }
    assert [schema["function"]["name"] for schema in llm.calls[1][1]] == [
        "today", "days_between",
    ]
    assert [schema["function"]["name"] for schema in llm.calls[4][1]] == [
        "add", "subtract", "multiply",
    ]
    assert llm.calls[2][0][-1]["content"] == "3"
    assert llm.calls[3][0][-1]["content"] == "3 days"
    assert llm.calls[5][0][-1]["content"] == "12.0"
    assert llm.calls[6][0][-1]["content"] == "12 euros"
    output = capsys.readouterr().out
    assert "You will save 12 euros." in output
    assert "Tool:" in output
    assert "days_between" in output
    assert "Observation: 3 days" in output
    assert (tmp_path / "debug" / "trajectory.html").is_file()


def test_chapter_7_evaluates_with_fresh_agents_and_a_bound_judge(monkeypatch):
    class FakeLLM:
        def __init__(self, responses):
            self.responses = iter(responses)
            self.calls = []

        def generate(self, messages, tools=None):
            self.calls.append([message.copy() for message in messages])
            return Response(content=next(self.responses))

    llm = FakeLLM([
        "cranial cavity", "1000 cc", "good",
        "Sing and play!", " ".join(["photo"] * 151), "Travel to Japan",
        "cranial cavity", "1000 cc", "good",
    ])
    judge = FakeLLM(["0.25", "0.5", "0.75"])
    agents = []
    printed = []
    create_agent = main.create_agent

    def track_agent(model):
        agent = create_agent(model)
        agents.append(agent)
        return agent

    monkeypatch.setattr(main, "create_agent", track_agent)
    monkeypatch.setattr(main, "LLM", lambda **kwargs: judge)
    monkeypatch.setattr(main, "print", printed.append)

    main.chapter_7_evaluate(llm)

    assert len(agents) == 9
    assert len({id(agent.memory) for agent in agents}) == 9
    assert all(agent.llm is llm for agent in agents)
    assert [len(call) for call in llm.calls] == [2] * 9
    assert len(judge.calls) == 3
    assert "Expected: the cranial cavity" in judge.calls[0][0]["content"]
    assert "Response: cranial cavity" in judge.calls[0][0]["content"]
    assert [result["name"] for result in printed] == ["MMLU Pro", "IFeval", "MMLU Pro"]
    assert [result["passed"] for result in printed[1]["results"]] == [True, False, True]
    assert printed[1]["pass_rate"] == 2 / 3
    assert printed[2]["pass_rate"] == 0.5
    assert [result["passed"] for result in printed[2]["results"]] == [0.25, 0.5, 0.75]
