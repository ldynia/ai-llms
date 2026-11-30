from functools import partial

import pytest

from src.agent import TinyAgent
from src.evaluator import Benchmark
from src.evaluator import Evaluator
from src.evaluator import exact_match_scorer
from src.evaluator import judge_scorer
from src.evaluator import programmatic_scorer
from src.memory import Memory
from src.models import Response
from src.planning import NativeReAct
from src.tools import NativeTools


class StubLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def generate(self, messages, tools=None):
        self.calls.append([message.copy() for message in messages])
        return Response(content=next(self.responses))


def test_evaluator_uses_fresh_agents_and_reports_results():
    llm = StubLLM(["answer: b", "A"])
    benchmark = Benchmark(
        name="choices",
        examples=[
            {"task": "first", "expected": "B"},
            {"task": "second", "expected": "C"},
        ],
        scorer=exact_match_scorer,
    )
    evaluator = Evaluator(
        lambda: TinyAgent(llm=llm, memory=Memory(), tools=NativeTools(), planner=NativeReAct())
    )

    assert evaluator.run(benchmark) == {
        "name": "choices",
        "pass_rate": 0.5,
        "results": [
            {"prediction": "answer: b", "passed": True},
            {"prediction": "A", "passed": False},
        ],
    }
    assert [call[-1]["content"] for call in llm.calls] == ["first", "second"]
    assert all(len(call) == 2 for call in llm.calls)


def test_evaluator_handles_empty_benchmark_and_missing_answer():
    class NoAnswerAgent:
        def run(self, task):
            return None

    evaluator = Evaluator(NoAnswerAgent)
    assert evaluator.run(Benchmark("empty", [], exact_match_scorer)) == {
        "name": "empty", "pass_rate": 0.0, "results": []
    }
    result = evaluator.run(Benchmark("missing", [{"task": "q", "expected": "A"}], exact_match_scorer))
    assert result["results"] == [{"prediction": "", "passed": False}]


@pytest.mark.parametrize(
    ("prediction", "expected", "result"),
    [("j", "J", True), ("Answer: C", "C", True), ("hello", "A", False),
     ("A or B", "B", False), ("K", "A", False)],
)
def test_exact_match_scorer(prediction, expected, result):
    assert exact_match_scorer(prediction, {"expected": expected}) is result


def test_programmatic_scorer_uses_example_check():
    benchmark = Benchmark(
        "format",
        [{"task": "q", "check": lambda text: "," not in text}],
        programmatic_scorer,
    )
    llm = StubLLM(["no commas", "has, comma"])
    evaluator = Evaluator(
        lambda: TinyAgent(llm=llm, memory=Memory(), tools=NativeTools(), planner=NativeReAct())
    )
    assert evaluator.run(benchmark)["pass_rate"] == 1.0
    assert evaluator.run(benchmark)["pass_rate"] == 0.0


def test_judge_scorer_receives_expected_and_prediction_and_aggregates_scores():
    llm = StubLLM(["first", "second"])
    judge = StubLLM(["0.25", "0.75"])
    benchmark = Benchmark(
        "judge",
        [{"task": "q1", "expected": "expected 1"}, {"task": "q2", "expected": "expected 2"}],
        partial(judge_scorer, judge=judge),
    )
    evaluator = Evaluator(
        lambda: TinyAgent(llm=llm, memory=Memory(), tools=NativeTools(), planner=NativeReAct())
    )

    result = evaluator.run(benchmark)

    assert result["pass_rate"] == 0.5
    assert [item["passed"] for item in result["results"]] == [0.25, 0.75]
    assert "Expected: expected 1" in judge.calls[0][0]["content"]
    assert "Response: first" in judge.calls[0][0]["content"]


@pytest.mark.parametrize("response", ["", "not a number", "-0.1", "1.1", "nan"])
def test_judge_scorer_rejects_invalid_scores(response):
    with pytest.raises(ValueError):
        judge_scorer("answer", {"expected": "answer"}, judge=StubLLM([response]))
