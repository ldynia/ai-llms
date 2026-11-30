import json

from src.memory import Memory
from src.memory import RAGMemory
from src.memory import SummarizationMemory
from src.memory import TrimmingMemory
from src.models import EmbeddingModel
from src.models import Response


class StubLLM:
    def __init__(self, content: str):
        self.content = content
        self.calls = []

    def generate(self, messages, tools=None):
        self.calls.append(messages)
        return Response(content=self.content)


class StubEmbeddingModel:
    def __init__(self, vectors: dict[str, list[float]]):
        self.vectors = vectors

    def embed(self, text: str) -> list[float]:
        return self.vectors[text]


def test_memory_adds_tool_call_when_given():
    memory = Memory()
    tool_call = {"id": "1", "function": {"name": "add"}}

    memory.add("user", "hi")
    memory.add("assistant", "", tool_call=tool_call)

    assert memory.get_messages() == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [tool_call]},
    ]


def test_trimming_memory_keeps_system_and_last_two_turns():
    memory = TrimmingMemory()
    memory.add("system", "sys")
    for i in range(3):
        memory.add("user", f"u{i}")
        memory.add("assistant", f"a{i}")

    assert [m["content"] for m in memory.get_messages()] == ["sys", "u1", "a1", "u2", "a2"]


def test_summarization_memory_replaces_turn_with_summary():
    llm = StubLLM("new summary")
    memory = SummarizationMemory(llm=llm)
    memory.messages = [{"role": "system", "content": "old summary"}]

    memory.add("user", "hi")
    assert len(llm.calls) == 0

    memory.add("assistant", "hello")

    prompt = llm.calls[0][0]["content"]
    assert "Summary: old summary" in prompt
    assert "user: hi\nassistant: hello\n" in prompt
    assert memory.get_messages() == [{"role": "system", "content": "new summary"}]


def test_rag_memory_search_returns_top_three_by_cosine_similarity():
    embedding_model = StubEmbeddingModel({
        "a": [1.0, 0.0],
        "b": [0.0, 1.0],
        "c": [1.0, 1.0],
        "d": [-1.0, 0.0],
        "query": [1.0, 0.1],
    })
    memory = RAGMemory(embedding_model=embedding_model, documents=["a", "b", "c", "d"])

    assert memory.search("query") == ["a", "c", "b"]


def test_rag_memory_augments_only_user_messages_with_context():
    embedding_model = StubEmbeddingModel({"doc": [1.0, 0.0], "question": [1.0, 0.0]})
    memory = RAGMemory(embedding_model=embedding_model, documents=["doc"])

    memory.add("user", "question")
    memory.add("assistant", "answer")

    user, assistant = memory.get_messages()
    assert "Context:" in user["content"]
    assert "doc" in user["content"]
    assert "Question: question" in user["content"]
    assert assistant == {"role": "assistant", "content": "answer"}


def test_embedding_model_posts_to_embeddings_endpoint(monkeypatch):
    captured = {}

    class FakeHTTPResponse:
        def read(self):
            return json.dumps({"data": [{"embedding": [0.1, 0.2]}]}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _urlopen(request):
        captured["request"] = request
        return FakeHTTPResponse()

    monkeypatch.setattr("src.models.urllib.request.urlopen", _urlopen)

    embedding = EmbeddingModel(model="embeddinggemma", base_url="http://test/v1").embed("hi")

    assert embedding == [0.1, 0.2]
    assert captured["request"].full_url == "http://test/v1/embeddings"
    assert json.loads(captured["request"].data) == {"model": "embeddinggemma", "input": "hi"}
