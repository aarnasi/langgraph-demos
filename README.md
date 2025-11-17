## LangGraph Demos

### Overview
- Small collection of LangGraph experiments that showcase tool-calling, simple routing, and basic graph state transitions.
- All examples live under `foundation/` and are intentionally minimal so you can copy them into larger projects.

### Project Layout
- `foundation/simple_graph.py`: toy state machine that randomly routes between two terminal nodes.
- `foundation/router.py`: single-tool demo where an LLM chooses whether to call `multiply`.
- `foundation/agent.py`: ReAct-style arithmetic agent that loops between an assistant node and tool node.
- `foundation/example.env`: sample environment variables (copy to `.env`).
- `foundation/sample_response.json`: captured output for reference.

### Getting Started
1. **Prereqs**: Python ≥ 3.10 and an OpenAI-compatible key (or Azure equivalent).
2. **Install deps**
   - `python -m venv .venv && source .venv/bin/activate`
   - `pip install -U langgraph langchain-openai python-dotenv`
3. **Env vars**
   - `cp foundation/example.env .env`
   - Edit `.env` so `OPENAI_API_KEY` (or `AZURE_*`) contains valid credentials.

### Running Examples
- Simple graph: `python foundation/simple_graph.py`
- Tool router: `python foundation/router.py`
- Arithmetic agent: `python foundation/agent.py`

Each script prints its final `messages` or graph state to stdout. Adjust prompts or tools directly in the files to experiment with different behaviors.

