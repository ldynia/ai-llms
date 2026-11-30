import base64
import inspect
import shutil

from collections import Counter
from functools import partial
from pathlib import Path
from urllib import request

from rich import print
from rich.markdown import Markdown

from .agent import create_agent
from .agent import TinyAgent
from .display import Display
from .evaluator import Benchmark
from .evaluator import Evaluator
from .evaluator import exact_match_scorer
from .evaluator import judge_scorer
from .evaluator import programmatic_scorer
from .llm import LLM
from .memory import Memory
from .memory import MultimodalMemory
from .memory import RAGMemory
from .memory import SummarizationMemory
from .memory import TrimmingMemory
from .models import EmbeddingModel
from .models import Response
from .planning import NativeReAct
from .planning import ReAct
from .toolbox import add
from .toolbox import days_between
from .toolbox import execute_python
from .toolbox import get_weather
from .toolbox import list_files
from .toolbox import multiply
from .toolbox import read_file
from .toolbox import read_markdown
from .toolbox import subtract
from .toolbox import today
from .toolbox import write_file
from .tools import MCPTools
from .tools import NativeTools
from .tools import Skills
from .tools import Tools
from .utils import tool_to_schema
from .utils import TrajectoryViewer

NAME = """
██████ ██ ███  ██ ██  ██   ▄████▄  ▄████  ██████ ███  ██ ██████
  ██   ██ ██ ▀▄██  ▀██▀    ██▄▄██ ██  ▄▄▄ ██▄▄   ██ ▀▄██   ██
  ██   ██ ██   ██   ██     ██  ██  ▀███▀  ██▄▄▄▄ ██   ██   ██
"""

def chapter_2(llm: LLM) -> None:
    """Run a basic agent and save its trajectory."""
    agent = TinyAgent(llm=llm)
    response = agent.run("What is two + two?")
    print(Markdown(response))

    viewer = TrajectoryViewer(agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(viewer._repr_html_())


def chapter_3_chain_of_thought(llm: LLM) -> None:
    """Few-shot prompting with chain-of-thought, then self-consistency."""
    prompt_example = "I saw 6 flamingos. 2 flew away. 1 hid behind a tree. How many can I see?"
    prompt_answer = "You saw 6 flamingos 2 flew away. 6 - 2 = 4. Then, 1 flamingo hid. You see now 4 - 1 = 3."
    query = "I saw 9 penquins. 2 slid in the water and disappeared from sight whilst 4 waddled up from the shore. How many can I see?"

    messages = [
        {"role": "user", "content": prompt_example},
        {"role": "assistant", "content": prompt_answer},
        {"role": "user", "content": query + " Let's think step by step."},
    ]

    response = llm.generate(messages)
    print(Markdown(response.content))
    print(response.metadata)


def chapter_3_self_consistency(llm: LLM) -> None:
    """Self-consistency with sampling diversity."""
    llm = LLM(model=llm.model, base_url=llm.base_url, api_key=llm.api_key, temperature=1)

    query = """Six friends (Maarten, Ilse, Sarah, Jor, Irene, and Chris) are sitting in a row.

    - Sarah is in seat 3.
    - Chris is sitting at one of the ends of the row.
    - Jor is sitting immediately to the right of Chris.
    - Ilse is sitting exactly in the middle of Sarah and Maarten.
    - Irene is not sitting next to Sarah.
    - Maarten is sitting somewhere to the left of Irene.

    In which seat is Maarten sitting?
    Let's think step by step and give back your answer only after 'Answer:'.
    """
    messages = [{"role": "user", "content": query}]

    answers = []
    for _ in range(10):
        response = llm.generate(messages)
        answer = response.content.split("Answer:")[-1].replace("\n", "").strip()
        answers.append(answer)

    print(Markdown("\n".join(f"- {a}" for a in answers) or "No answers generated."))
    print(Counter(answers))


def chapter_3_best_of_n(llm: LLM) -> None:
    """Best-of-n sampling with sampling diversity."""

    test_cases = [
        ("III", 3),
        ("IV", 4),
        ("IX", 9),
        ("LVIII", 58),
        ("MCMXCIV", 1994),
        ("MMMCMXCIX", 3999),
        ("", 0),
        ("IIII", 0),       # invalid: four in a row
        ("VV", 0),         # invalid: V can't repeat
        ("IC", 0),         # invalid: I can only subtract from V or X
        ("ABC", 0),        # invalid: non-Roman characters
        ("MMMM", 0),       # invalid: exceeds 3999
    ]

    def verify(answer):
        try:
            # Extract the function
            namespace = {}
            exec(answer, namespace)
            fn = namespace["roman_to_int"]

            # Evaluate the function on test cases
            score = sum(fn(inp) == expected for inp, expected in test_cases) / len(test_cases)
            return score
        except Exception:
            # Return 0 if the code is not valid Python
            return 0.0

    responses = []
    for _ in range(10):
        # The query we want to ask the model
        query = """Write a Python function `roman_to_int(s)` that converts a Roman numeral 
        string to an integer. The function should:
        - Handle standard Roman numerals from 1 to 3999.
        - Correctly handle subtractive notation (e.g., IV=4, IX=9, XL=40, XC=90, CD=400, CM=900).
        - Return 0 for invalid inputs (empty string, non-Roman characters, or invalid patterns 
        like "IIII" or "VV").

        Give only the function definition, no explanation or markdown formatting."""

        # Generate response
        response = llm.generate([{"role": "user", "content": query}])

        # Verify the response and compute a score
        score = verify(response.content)

        # Store the response and its score
        responses.append((response.content, score))

    # Get highest score and the corresponding answer
    best_answer, best_score = max(responses, key=lambda x: x[1])

    # Show all scores
    [response[1] for response in responses]

    print("Best answer:", best_answer)
    print("Best score:", best_score)


def chapter_3_native_reasoning(llm):
    query = "I saw 9 penquins. 2 slid in the water and disappeared from sight whilst 4 waddled up from the shore. How many can I see?"

    response = llm.generate([{"role": "user", "content": query}])
    print(Markdown(response.content))


def chapter_4_memory(llm):
    memory = Memory()
    agent = TinyAgent(llm=llm, memory=memory)
    response = agent.run("Hi! We are Maarten and Jay, authors of 'An Illustrated Guide to AI Agents'.")

    print(Markdown(response))

    response = agent.run("Hi! What are our names?")

    print(Markdown(response))
    
    viewer = TrajectoryViewer(agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(viewer._repr_html_())


def chapter_4_short_term_memory(llm):
    memory = TrimmingMemory()
    agent = TinyAgent(llm=llm, memory=memory)

    response_1 = agent.run("Hi! I'm reading 'An Illustrated Guide to AI Agents'.")
    response_2 = agent.run("There are many flamingos in this book, why?")
    response_3 = agent.run("What is 1+1?")
    response_4 = agent.run("What is 2+2?")

    print(agent.memory.get_messages())

    viewer = TrajectoryViewer(agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(viewer._repr_html_())


def chapter_4_summarization_memory(llm):
    memory = SummarizationMemory(llm=llm)
    agent = TinyAgent(llm=llm, memory=memory)

    response = agent.run("Tell me about yourself.")
    response = agent.run("What is your favorite color?")
    response = agent.run("Are you fully autonomous?")
    
    print(agent.memory.get_messages())

    viewer = TrajectoryViewer(agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(viewer._repr_html_())


def chapter_4_rag_memory(llm):
    embedding_model = EmbeddingModel(model="embeddinggemma")

    # Create embeddings for some example sentences
    embedding_a = embedding_model.embed("I love flamingos.")
    embedding_b = embedding_model.embed("Dolphins use echolocation.")
    embedding_c = embedding_model.embed("Flamingos are pink birds.")


    # Calculate cosine similarity between A and B
    dot_ab = sum(x * y for x, y in zip(embedding_a, embedding_b))
    norm_a = sum(x * x for x in embedding_a) ** 0.5
    norm_b = sum(x * x for x in embedding_b) ** 0.5
    similarity_ab = dot_ab / (norm_a * norm_b)

    # Calculate cosine similarity between A and C
    dot_ac = sum(x * y for x, y in zip(embedding_a, embedding_c))
    norm_c = sum(x * x for x in embedding_c) ** 0.5
    similarity_ac = dot_ac / (norm_a * norm_c)

    print(f"Similarity between [bold]'I love flamingos.'[/bold] and [bold]'Dolphins use echolocation.'[/bold]: {similarity_ab}")
    print(f"Similarity between [bold]'I love flamingos.'[/bold] and [bold]'Flamingos are pink birds.'[/bold]: {similarity_ac}")

    # RAGMemory with external documents
    documents = [
        "Sarah works as a marine biologist studying coral reefs.",
        "Sarah lives in Lisbon, Portugal.",
        "Sarah's favorite hobby is rock climbing.",
        "Sarah favorite animals are flamingos.",
        "Sarah speaks fluent Spanish and Portuguese.",
        "Ilse is a software engineer at a renewable energy startup.",
        "Ilse lives in Amsterdam, the Netherlands.",
        "Ilse plays the cello in a local string quartet.",
        "Ilse's favorite author is Brandon Sanderson.",
        "Ilse's favorite animals are dolphins.",
    ]
    memory = RAGMemory(documents=documents, embedding_model=embedding_model)

    # Create the Agent and run a query
    agent = TinyAgent(llm=llm, memory=memory)
    response = agent.run("What is Sarah's favorite animal?")

    print(response)
    print(agent.memory.get_messages())

    viewer = TrajectoryViewer(agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(viewer._repr_html_())


def chapter_5_tools(llm: LLM) -> None:
    memory = Memory()
    
    tools = Tools()
    tools.add_tool("multiply", multiply, "Multiplies two numbers: multiply(a: str, b: str)")
    tools.add_tool("weather", get_weather, "Provides weather information: get_weather(location: str)")
    
    response = Response(content='{"tool": "multiply", "kwargs": {"a": "3.1", "b": "6.5"} }')
    response = tools.parse(response)
    result = tools.execute(response)
    print(response, result)

    agent = TinyAgent(llm=llm, memory=memory, tools=tools)
    response = agent.run("What is 5.1 times 7.3?")
    print(response)

    response = agent.run("What is the weather in Lisbon?")
    print(response)

    response = agent.run("Hi! Tell me something about flamingos in two sentences.")
    print(response)

    print("memory", agent.memory.get_messages())
    
    viewer = TrajectoryViewer(agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(viewer._repr_html_())


def chapter_5_mcp_tools(llm):
    memory = Memory()
    tools = MCPTools(server="http://127.0.0.1:8000/mcp")

    agent = TinyAgent(llm=llm, memory=memory, tools=tools)
    response = agent.run("What is 8.2 times 4.5?")
    print(response)

    print("memory", agent.memory.get_messages())

    viewer = TrajectoryViewer(agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(viewer._repr_html_())


def chapter_5_native_tools(llm: LLM) -> None:
    # Extract metadata
    name = multiply.__name__  # Name of a function
    parameters = inspect.signature(multiply).parameters  # Parameters of a function
    docstring = inspect.getdoc(multiply)  # Docstring of a function

    # Show metadata
    print(f"NAME:\n{name}")
    print(f"PARAMETERS:\n{parameters}")
    print(f"DOCSTRING:\n{docstring}")

    # Show schema of the tool
    print(tool_to_schema(multiply))

    tools = NativeTools()
    tools.add_tool("multiply", multiply)
    tools.add_tool("get_weather", get_weather)

    print(tools.descriptions)
    print(tools.schemas)

    memory = Memory()

    agent = TinyAgent(llm=llm, memory=memory, tools=tools)
    response = agent.run("What is 3 times 6?")
    
    print(response)
    print("memory", agent.memory.get_messages())
    
    viewer = TrajectoryViewer(agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(viewer._repr_html_())


def chapter_5_skills(llm: LLM) -> None:
    # We choose the file_analyzer skill as an example
    file_analyzer_path = Path(__file__).parent / "skills" / "file_analyzer"

    # Load the skill
    tools_and_skills = Skills()
    tools_and_skills.add_skill(file_analyzer_path)
    tools_and_skills.add_tool("read_markdown", read_markdown)

    print(tools_and_skills.registry["file_analyzer"]["description"])
    print(tools_and_skills.prompt)

    # Create a response that calls the file_analyzer skill with no arguments
    response = Response(
        content="",
        tool_call={"function": {"name": "file_analyzer", "arguments": {}}},
    )

    # Parse the response using the skill's parser and execute the corresponding tool call
    response = tools_and_skills.parse(response)
    
    # Execute the tool call using the parsed response
    print(tools_and_skills.execute(response))

    agent = TinyAgent(
        llm=llm,
        tools=tools_and_skills,
        memory=Memory(),
    )

    query = "Use the `file_analyzer` skill to summarize https://raw.githubusercontent.com/HandsOnLLM/Hands-On-Large-Language-Models/refs/heads/main/README.md."
    print(agent.run(query))

    trajectory_viewer = TrajectoryViewer(agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(trajectory_viewer._repr_html_())


def chapter_6(llm: LLM) -> None:
    tools = Tools()
    tools.add_tool("add", add, "add(a: str, b: str)")
    tools.add_tool("subtract", subtract, "subtract(a: str, b: str)")
    tools.add_tool("multiply", multiply, "multiply(a: str, b: str)")

    # Memory
    memory = Memory()

    # ReAct
    react = ReAct(max_steps=10)

    # Create agent
    agent = TinyAgent(llm=llm, tools=tools, memory=memory, planner=react)

    # Multi-step task with reasoning
    response = agent.run("What is (4.6 + 6.685) x 4, and then subtract 3.14 from the result?")
    print(response)

    trajectory_viewer = TrajectoryViewer(agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(trajectory_viewer._repr_html_())

    print(agent.trajectory.runs)


def chapter_6_native_react(llm: LLM) -> None:
    tools = NativeTools()
    tools.add_tool("add", add, "add(a: str, b: str)")
    tools.add_tool("subtract", subtract, "subtract(a: str, b: str)")
    tools.add_tool("multiply", multiply, "multiply(a: str, b: str)")

    memory = Memory()
    react = NativeReAct(max_steps=10)

    # Create agent
    agent = TinyAgent(llm=llm, tools=tools, memory=memory, planner=react)

    # Multi-step task with reasoning
    response = agent.run("What is (4.6 + 6.685) x 4, and then subtract 3.14 from the result?")
    print(response)

    print(agent.trajectory.runs)

    trajectory_viewer = TrajectoryViewer(agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(trajectory_viewer._repr_html_())


def chapter_7_evaluate(llm: LLM) -> None:
    mmlu_pro = Benchmark(
        name="MMLU Pro",
        examples=[
            {
                "task": "Which body cavity contains the pituitary gland?",
                "expected": "the cranial cavity",
            },
            {
                "task": "What is the approximate mean cranial capacity of Homo erectus?",
                "expected": "just under 1000 cc",
            },
            {
                "task": "According to Moore's 'ideal utilitarianism,' the right action is the one that brings about the greatest amount of what?",
                "expected": "good",
            },
        ],
        scorer=exact_match_scorer,
    )

    # Evaluate MMLU Pro benchmark
    result = Evaluator(lambda: create_agent(llm)).run(mmlu_pro)
    print(result)

    ifeval = Benchmark(
        name="IFeval",
        examples=[
            {
                "task": "Write me a funny song with less than 10 sentences for a proposal to build a new playground at my local elementary school.",
                "check": lambda text: sum(1 for c in text if c in ".!?") < 10,
            },
            {
                "task": "Write an ad copy for a new product, a digital photo frame that connects to your social media accounts and displays your photos. Respond with at most 150 words.",
                "check": lambda text: len(text.split()) <= 150,
            },
            {
                "task": "I am planning a trip to Japan, and I would like thee to write an itinerary for my journey in a Shakespearean style. You are not allowed to use any commas in your response.",
                "check": lambda text: "," not in text,
            },
        ],
        scorer=programmatic_scorer,
    )

    # Evaluate IFeval benchmark
    result = Evaluator(lambda: create_agent(llm)).run(ifeval)
    print(result)

    # Three examples adapted from MMLU Pro
    # judge = LLM(model="gemma4:e4b", think=True)
    judge = LLM(model="gemma3:1b", think=False)
    
    mmlu_pro = Benchmark(
        name="MMLU Pro",
        examples=[
            {
                "task": "Which body cavity contains the pituitary gland?",
                "expected": "the cranial cavity",
            },
            {
                "task": "What is the approximate mean cranial capacity of Homo erectus?",
                "expected": "just under 1000 cc",
            },
            {
                "task": "According to Moore's 'ideal utilitarianism,' the right action is the one that brings about the greatest amount of what?",
                "expected": "good",
            },
        ],
        scorer=partial(judge_scorer, judge=judge),
    )
    
    # Evaluate MMLU Pro benchmark using the LLM
    result = Evaluator(lambda: create_agent(llm)).run(mmlu_pro)
    print(result)


def chapter_8(llm: LLM):
    # Math specialist
    math_tools = NativeTools()
    math_tools.add_tool("add", add)
    math_tools.add_tool("subtract", subtract)
    math_tools.add_tool("multiply", multiply)

    # Math Agent
    math_agent = TinyAgent(
        llm=llm,
        tools=math_tools,
        memory=Memory(),
        planner=NativeReAct()
    )

    # Date specialist
    date_tools = NativeTools()
    date_tools.add_tool("today", today)
    date_tools.add_tool("days_between", days_between)

    # Date Agent
    date_agent = TinyAgent(
        llm=llm,
        tools=date_tools,
        memory=Memory(),
        planner=NativeReAct()
    )

    def ask_math_agent(question: str) -> str:
        """Delegate to the math specialist."""
        return math_agent.run(question)

    def ask_date_agent(question: str) -> str:
        """Ask queries to a sub-Agent that handles ISO dates."""
        return date_agent.run(question)

    # Tools - Add the Math Agent and Date Agent as tools!
    tools = NativeTools()
    tools.add_tool("ask_math_agent", ask_math_agent)
    tools.add_tool("ask_date_agent", ask_date_agent)

    # Orchestrator Agent
    orchestrator_agent = TinyAgent(
        llm=llm,
        tools=tools,
        memory=Memory(),
        planner=NativeReAct()
    )
    
    response = orchestrator_agent.run("If I save €4 per day until 1 January 2030, how much will I have?")
    print(Markdown(response))

    for index, step in enumerate(orchestrator_agent.trajectory.runs[0]["steps"]):
        print(f"-- Step {index+1} ---")
        if step.action:
            print(f"Tool: {step.action}")
            print(f"Observation: {step.observation}\n")
        else:
            print(f"Answer: {step.answer}\n")

    for index, step in enumerate(date_agent.trajectory.runs[0]["steps"]):
        print(f"-- Step {index+1} ---")
        if step.action:
            print(f"Tool: {step.action}")
            print(f"Observation: {step.observation}\n")
        else:
            print(f"Answer: {step.answer}\n")

    trajectory_viewer = TrajectoryViewer(orchestrator_agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(trajectory_viewer._repr_html_())


def chapter_9(llm: LLM) -> None:
    # Implement the logic for chapter 9 here
    memory = MultimodalMemory()
    agent = TinyAgent(
        llm=llm,
        memory=memory,
        tools=NativeTools(),
        planner=NativeReAct()
    )

    # Download the cover image for the question pass it as base64 encoded string to the agent
    image_url = "https://raw.githubusercontent.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/main/images/cover.webp"
    with request.urlopen(image_url, timeout=10) as image_response:
        image_data = base64.b64encode(image_response.read()).decode("utf-8")

    response = agent.run("Which animal is on the cover?", image_data=image_data)
    print(response)

    trajectory_viewer = TrajectoryViewer(agent.trajectory)
    with open("debug/trajectory.html", "w", encoding="utf-8") as f:
        f.write(trajectory_viewer._repr_html_())


def chapter_10(llm: LLM) -> None:
    tools = NativeTools(requires_approval=["write_file", "execute_python"])
    tools.add_tool("read_file", read_file)
    tools.add_tool("list_files", list_files)
    tools.add_tool("write_file", write_file)
    tools.add_tool("execute_python", execute_python)

    response = Response(
        content="I executed Python.",
        reasoning="Let's execute some python!",
        tool_call={
            "tool": "execute_python",
            "kwargs": {"code": "print('Hello World!')"}
        }
    )
    print(response)

    # Execute Tool
    result = tools.execute(response)
    print(result)

    display = Display()
    display("thinking", response)
    display("response", response)
    display("tool_call", response)
    display("observation", result)


def chapter_10_tiny_agent_cli(llm: LLM) -> None:
    print(f"\n{NAME}\n")
    tools = NativeTools(requires_approval=["write_file", "execute_python"])
    tools.add_tool("read_file", read_file)
    tools.add_tool("list_files", list_files)
    tools.add_tool("write_file", write_file)
    tools.add_tool("execute_python", execute_python)

    # Coding Agent
    agent = TinyAgent(
        llm=llm,
        tools=tools,
        memory=Memory(),
        planner=NativeReAct(),
        display=Display()
    )

    while True:
        try:
            query = input().strip()
            print("\033")
        except (KeyboardInterrupt, EOFError):
            print("\033", end="")
            break
        if not query or query.lower() in ("/exit", "/quit"):
            break
        try:
            agent.run(query)
        except Exception as e:
            print(f"ERROR: {e}\n")


def main() -> None:
    # llm = LLM(model="gemma3:1b", think=False)
    # llm = LLM(model="gemma4:e4b", think=False)
    
    # llm = LLM(
    #     model="google/gemma-4-31b-it",
    #     base_url="https://openrouter.ai/api/v1",
    #     api_key=os.environ["OPENROUTER_API_KEY"],
    #     think=False,
    # )

    # chapter_2(llm)
    
    # llm = LLM(model="gemma3:1b", think=False)
    # chapter_3_chain_of_thought(llm)
    # chapter_3_self_consistency(llm)
    # chapter_3_best_of_n(llm)
    # chapter_3_native_reasoning(LLM(model="gemma4:e4b", think=True))
    
    # llm = LLM(model="gemma3:12b-it-qat", think=False)
    # chapter_4_memory(llm)
    # chapter_4_short_term_memory(llm)
    # chapter_4_summarization_memory(llm)
    # chapter_4_rag_memory(llm)

    # llm = LLM(model="gemma3:12b-it-qat", think=False)
    # chapter_5_tools(llm)
    
    # # You must run first
    # # nohup uv run fastmcp run src/mcp_server.py --transport http --port 8000 --no-banner > debug/mcp-server.log 2>&1 &
    # chapter_5_mcp_tools(llm)

    # # gemma3 does not support native tool calling in Ollama
    # llm = LLM(model="gemma4:e4b", think=False)
    # chapter_5_native_tools(llm=llm)

    # llm = LLM(model="gemma4:e4b", think=False)
    # chapter_5_skills(llm)

    # llm = LLM(model="gemma4:e4b", think=False)
    # # chapter_6(llm)
    # llm = LLM(model="gemma4:e4b", think=True)
    # chapter_6_native_react(llm)

    # llm = LLM(model="gemma4:e4b", think=True)
    # chapter_7_evaluate(llm)
    
    # llm = LLM(model="gemma4:e4b", think=True)
    # chapter_8(llm)

    # llm = LLM(model="gemma4:e4b-it-qat", think=True)
    # chapter_9(llm)

    llm = LLM(model="gemma4:e4b", think=True)
    # chapter_10(llm)
    chapter_10_tiny_agent_cli(llm)


if __name__ == "__main__":
    main()
