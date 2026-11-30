from .display import Display
from .llm import LLM
from .memory import Memory
from .memory import MultimodalMemory
from .models import Response
from .models import Step
from .planning import NativeReAct
from .planning import ReAct
from .tools import NativeTools
from .tools import Tools


class Trajectory:
    """Records agent execution as a sequence of runs."""

    def __init__(self) -> None:
        self.runs: list[dict] = []

    def initialize(self, query: str) -> None:
        """Register a new run with the given query."""
        self.runs.append({"query": query, "steps": []})

    def add(self, response: Response, observation: str | None = None) -> None:
        """Record a step from a Response, optionally with an observation."""
        # Add THOUGHT
        step = Step(
            thought=response.reasoning or "",
            metadata=response.metadata,
        )

        # Add ACTION/OBSERVATION or ANSWER
        if observation is not None:
            step.action = response.tool_call
            step.observation = observation
        else:
            step.answer = response.content

        self.runs[-1]["steps"].append(step)


class TinyAgent:
    
    def __init__(self, llm: LLM, memory: Memory, tools: Tools | None = None, planner: ReAct | None = None, display: Display | None = None):
        self.llm = llm
        self.memory = memory
        self.tools = tools or Tools()
        self.planner = planner or ReAct()
        self.display = display or Display()
        self.trajectory = Trajectory()

        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.planner.prompt
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)

    def run(self, task: str, image_data: str | None = None) -> str:
        """Run the agent on a task."""
        
        self.memory.add("user", task)
        if isinstance(self.memory, MultimodalMemory):
            self.memory.add("user", task, image_data=image_data)
        
        self.trajectory.initialize(task)

        # *Autonomy* loop
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result

        return "Max steps reached without completion."

    def _step(self) -> str:
        """Perform a single step."""
        self.display("thinking")
        response = self.llm.generate(self.memory.get_messages(), tools=self.tools.schemas)
        self.memory.add("assistant", response.content, tool_call=response.tool_call)
        self.display("response", response)

        # Tool parsing
        response = self.planner.parse(response)
        response = self.tools.parse(response)
        
        # ANSWER: Stopping mechanism
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content

        return self._execute_action(response)

    def _execute_action(self, response: Response) -> str:
        """Execute a tool action."""
        # ACTION: execute tools
        self.display("tool_call", response)
        result = self.tools.execute(response)

        # OBSERVATION: add tool results to memory and display
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)
        self.display("observation", observation)

        return None


def create_agent(llm: LLM):
    """Create a new instance of TinyAgent"""
    return TinyAgent(
        llm=llm,
        memory=Memory(),
        tools=NativeTools(),
        planner=NativeReAct(),
    )