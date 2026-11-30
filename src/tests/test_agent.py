from src.agent import TinyAgent
from src.agent import Trajectory
from src.memory import Memory
from src.models import Response
from src.models import Step


class StubLLM:
    def __init__(self, response: Response):
        self.response = response
        self.calls = []

    def generate(self, messages, tools=None):
        self.calls.append(list(messages))
        return self.response


def test_trajectory_records_answer_step():
    trajectory = Trajectory()
    trajectory.initialize("q")

    trajectory.add(Response(content="a", reasoning="r", metadata={"k": 1}))

    assert trajectory.runs == [
        {"query": "q", "steps": [Step(thought="r", answer="a", metadata={"k": 1})]}
    ]


def test_trajectory_records_action_step_when_observation_given():
    trajectory = Trajectory()
    trajectory.initialize("q")
    tool_call = {"function": {"name": "add"}}

    trajectory.add(Response(content="ignored", tool_call=tool_call), observation="4")

    step = trajectory.runs[-1]["steps"][0]
    assert step.action == tool_call
    assert step.observation == "4"
    assert step.answer is None


def test_agent_run_returns_llm_content_and_records_trajectory():
    llm = StubLLM(Response(content="4"))
    agent = TinyAgent(llm=llm, memory=Memory())

    result = agent.run("What is 2 + 2?")

    assert result == "4"
    assert llm.calls[0][0]["role"] == "system"
    assert llm.calls[0][1:] == [{"role": "user", "content": "What is 2 + 2?"}]
    assert agent.trajectory.runs[0]["query"] == "What is 2 + 2?"
    assert agent.trajectory.runs[0]["steps"][0].answer == "4"


def test_agent_keeps_conversation_in_memory_across_runs():
    llm = StubLLM(Response(content="ok"))
    agent = TinyAgent(llm=llm, memory=Memory())

    agent.run("first")
    agent.run("second")

    assert llm.calls[-1][1:] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "second"},
    ]
    assert agent.memory.get_messages()[-1] == {"role": "assistant", "content": "ok"}
