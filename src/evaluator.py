import re
from typing import Callable

from .agent import TinyAgent
from .llm import LLM
from .models import Benchmark


Scorer = Callable[[str, dict], bool | float]


class Evaluator:
    """Run each benchmark example with a fresh agent and aggregate scores."""

    def __init__(self, create_agent: Callable[[], TinyAgent]):
        self.create_agent = create_agent

    def run(self, benchmark: Benchmark) -> dict:
        results = []
        for example in benchmark.examples:
            agent = self.create_agent()
            prediction = agent.run(example["task"]) or ""
            score = benchmark.scorer(prediction, example)
            results.append({"prediction": prediction, "passed": score})

        pass_rate = sum(result["passed"] for result in results) / len(results) if results else 0.0
        return {"name": benchmark.name, "pass_rate": pass_rate, "results": results}


def exact_match_scorer(prediction: str, example: dict) -> bool:
    """Compare the first standalone answer letter A-J with the expected letter."""
    match = re.search(r"\b([A-J])\b", prediction.upper())
    return match is not None and match.group(1) == example["expected"]


def programmatic_scorer(prediction: str, example: dict) -> bool:
    """Apply the check supplied by the example."""
    return example["check"](prediction)


def judge_scorer(prediction: str, example: dict, *, judge: LLM) -> float:
    """Ask the supplied judge for a score between zero and one."""
    prompt = (
        "Score the response from 0.0 to 1.0.\n\n"
        f"Expected: {example['expected']}\n"
        f"Response: {prediction}\n\n"
        "Reply with only a single number."
    )
    response = judge.generate([{"role": "user", "content": prompt}])
    words = (response.content or "").split()
    if not words:
        raise ValueError("Judge returned an empty score")
    
    score = float(words[0])

    if not 0.0 <= score <= 1.0:
        raise ValueError(f"Judge score must be between 0 and 1, got {score}")
    
    return score