# Learning Agentic AI

Learning agentic AI by following [An Illustrated Guide to AI Agents](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents) book.

## Environment

```shell
export $(cat local.env | xargs)
```

## Install

Install llama.cpp

```shell
sudo snap install llama-cpp+cuda
```

Install [Ollama](https://ollama.com/download)

```shell
curl -fsSL https://ollama.com/install.sh | sh
```

Install huggingface-cli

```shell
curl -LsSf https://hf.co/cli/install.sh | bash
```

## Download Models

Download quantized GGUF models from HuggingFace.

```shell
curl -L https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf?download=true -o llms/gemma-3-1b-it-Q4_K_M.gguf
curl -L https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf?download=true -o llms/gemma-4-E4B-it-Q4_K_M.gguf
```

## Run the Model with LLaMA.cpp


Run the model with llama.cpp

```shell
nvidia-smi

llama-cpp cli --list-devices
sudo snap set llama-cpp backend=cuda

llama-cpp cli --model llms/gemma-3-1b-it-Q4_K_M.gguf
llama-cpp cli --model llms/gemma-4-E4B-it-Q4_K_M.gguf

llama-cpp server --model llms/gemma-3-1b-it-Q4_K_M.gguf --port 8888
llama-cpp server --model llms/gemma-4-E4B-it-Q4_K_M.gguf --port 8888
```

[http://localhost:8888](http://localhost:8888)

## Run the Model with Ollama

```shell
ollama list

ollama pull embeddinggemma
ollama pull gemma3:1b
ollama pull gemma4:e4b

ollama run gemma3:1b "Reply with just: OK"

curl http://localhost:11434/v1/models | jq

curl -fsS http://localhost:11434/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma3:1b","prompt":"Reply with just: OK","stream":false}' \
  | jq -r '.response'
```

## Run Models with Docker

Install [nvidia-ctk](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

```shell
# Configure NVIDIA Container Toolkit for Docker, then restart Docker 
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Check if NVIDIA GPU is available
docker run --rm --runtime=nvidia --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi

docker model reinstall-runner --backend llama.cpp --gpu cuda
docker model run hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M
```

## UI

#### OLLAMA WebUI

```shell
sudo snap install ollama-webui
```

[http://127.0.0.1:8080](http://127.0.0.1:8080)

#### OpenWebUI

```shell
docker logout ghcr.io

WEBUI_SECRET_KEY=$(openssl rand -hex 32)

docker run -d -p 3000:8080 --add-host=host.docker.internal:host-gateway -v open-webui:/app/backend/data -e WEBUI_SECRET_KEY=$WEBUI_SECRET_KEY --name open-webui --restart always ghcr.io/open-webui/open-webui:ollama
```

[http://127.0.0.1:3000](http://127.0.0.1:3000)

## Run TinyAgent

```shell
uv run pytest
uv run tinyagent
```

## Evaluate an Agent

Create a fresh agent for every example to keep their memories separate:

```python
from src.agent import TinyAgent
from src.evaluator import Benchmark, Evaluator, exact_match_scorer
from src.llm import LLM
from src.memory import Memory
from src.planning import NativeReAct
from src.tools import NativeTools

llm = LLM(model="gemma4:e4b")
benchmark = Benchmark("example", [{"task": "Reply with A or B: which is first?", "expected": "A"}], exact_match_scorer)
evaluator = Evaluator(lambda: TinyAgent(llm, Memory(), NativeTools(), NativeReAct()))
print(evaluator.run(benchmark))
```

`programmatic_scorer` uses each example's `check` callable. For an LLM judge, use
`functools.partial(judge_scorer, judge=judge_llm)` as the benchmark's scorer.
Scores are averaged as `pass_rate`; boolean and numeric scorers are supported.

## Interact

```shell
uv run python
>>> from src import TinyAgent
>>> TinyAgent().run("Hi")
'Received: Hi'
```

## Run MCP Server

```shell
nohup uv run mcp-server --transport http --port 8000 > debug/mcp-server.log 2>&1 &

nohup uv run fastmcp run src/mcp_server.py --transport http --port 8000 --no-banner > debug/mcp-server.log 2>&1 &
```

Call the multiply tool with curl over HTTP

```shell
# Call the multiply tool over HTTP with curl (server must be running over HTTP)
MCP_HOST=http://127.0.0.1:8000/mcp
HEADERS=(-H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream')

# 1. Initialize and grab the session id from the response headers
SID=$(curl -s -D - -o /dev/null $MCP_HOST "${HEADERS[@]}" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"curl","version":"0"}}}' \
  | grep -i '^mcp-session-id:' | cut -d' ' -f2 | tr -d '\r')

# 2. Confirm initialization
curl -s $MCP_HOST "${HEADERS[@]}" \
  -H "mcp-session-id: $SID" \
  -d '{"jsonrpc":"2.0","method":"notifications/initialized"}'

# 3. Call multiply
curl -s $MCP_HOST "${HEADERS[@]}" \
  -H "mcp-session-id: $SID" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"multiply","arguments":{"a":8,"b":2}}}' \
  | sed -n 's/^data: //p' | jq
```

## Call MCP Server with a MCP Client

```shell
ss -ltnp | grep 8000
pkill -f "mcp-server"

# stdio: the client starts the server itself
fastmcp list --command "uv run mcp-server"
fastmcp call --command "uv run mcp-server" multiply a=8 b=2

# HTTP: server must already be running over HTTP (see above)
fastmcp list http://127.0.0.1:8000/mcp
fastmcp call http://127.0.0.1:8000/mcp multiply a=8 b=2
```

## Scripts

```shell
uv run python scripts/call_openrouter_api.py
```

## Testing

```shell
uv run pytest tests
```
