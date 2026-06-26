# Agentic AI with Ollama & LLaMA 3.2 — Complete Reference Card
> Local-first, laptop-runnable single-agent and multi-agent architectures
> Stack: Python 3.12 · uv · Ollama · LLaMA 3.2 · Pydantic v2

---

## Table of Contents
1. [Domain Overview & Mental Model](#1-domain-overview--mental-model)
2. [Core Concepts & Terminology](#2-core-concepts--terminology)
3. [Design Patterns Catalogue](#3-design-patterns-catalogue)
4. [Environment Setup](#4-environment-setup)
5. [Project A — Single-Agent: Research Assistant](#5-project-a--single-agent-research-assistant)
6. [Project B — Multi-Agent: Document Processing Pipeline](#6-project-b--multi-agent-document-processing-pipeline)
7. [Shared Utilities & Patterns](#7-shared-utilities--patterns)
8. [Testing Strategy](#8-testing-strategy)
9. [Observability & Debugging](#9-observability--debugging)
10. [Best Practices & Anti-Patterns](#10-best-practices--anti-patterns)
11. [Quick Reference Cheat Sheet](#11-quick-reference-cheat-sheet)

---

## 1. Domain Overview & Mental Model

### What is an "Agent"?
An **agent** is an LLM embedded in a control loop that can:
- **Observe** → perceive state (user input, tool results, memory)
- **Plan** → decide the next action (reason step-by-step)
- **Act** → call tools, write output, spawn sub-agents
- **Reflect** → evaluate result and iterate

```
┌─────────────────────────────────────────────────────┐
│                    AGENT LOOP                        │
│                                                      │
│   ┌──────────┐   Prompt    ┌──────────────────┐     │
│   │  State   │ ──────────► │   LLM (LLaMA)    │     │
│   │ (Memory) │             │  (Ollama local)  │     │
│   └──────────┘             └────────┬─────────┘     │
│        ▲                            │ Response       │
│        │                            ▼                │
│   ┌────┴─────┐  Result    ┌──────────────────┐      │
│   │  Update  │ ◄──────────│  Tool Executor   │      │
│   │   State  │            │  (if tool_call)  │      │
│   └──────────┘            └──────────────────┘      │
│                                                      │
│   Stop when: max_iterations | task_complete signal   │
└─────────────────────────────────────────────────────┘
```

### Single vs. Multi-Agent
| Dimension           | Single Agent              | Multi-Agent                        |
|---------------------|---------------------------|------------------------------------|
| Complexity          | One reasoning loop        | Orchestrator + N specialist agents |
| State               | Single shared context     | Isolated per-agent context         |
| Fault domain        | Monolithic                | Isolated per agent                 |
| Scalability         | Bounded by context window | Parallelizable                     |
| Communication       | Internal only             | Message passing / shared memory    |
| Best for            | Linear tasks, Q&A, CRUD   | Pipelines, parallelism, expertise  |
| LLM calls / task    | N sequential              | N×M (overhead)                     |

---

## 2. Core Concepts & Terminology

### ReAct Pattern (Reason + Act)
The dominant pattern for single agents:
```
Thought: I need to search for X to answer this question.
Action: search("X")
Observation: [results from tool]
Thought: Based on the results, the answer is Y.
Final Answer: Y
```
Each turn the LLM outputs structured text that the framework parses to decide whether to call a tool or return.

### Tool / Function Calling
A **tool** is a Python callable exposed to the agent via a JSON schema descriptor:
```python
{
  "name": "web_search",
  "description": "Search the internet for current information",
  "parameters": {
    "type": "object",
    "properties": {
      "query": {"type": "string", "description": "Search query"}
    },
    "required": ["query"]
  }
}
```
Ollama supports native tool-calling for LLaMA 3.2 via the `tools` parameter in the chat API.

### Memory Types
| Type            | Scope       | Storage          | Use Case                          |
|-----------------|-------------|------------------|-----------------------------------|
| In-context      | One session | LLM prompt       | Conversation history              |
| Episodic        | Cross-session | File / SQLite   | Past task outcomes                |
| Semantic        | Persistent  | Vector DB        | Knowledge retrieval (RAG)         |
| Working memory  | Per-task    | Python dict/list | Intermediate computation results  |

### Agent Roles (Multi-Agent)
| Role         | Responsibility                                  |
|--------------|-------------------------------------------------|
| Orchestrator | Task decomposition, routing, result aggregation |
| Planner      | High-level step generation                      |
| Executor     | Tool calls, low-level actions                   |
| Critic/QA    | Output evaluation and revision                  |
| Specialist   | Domain-specific reasoning                       |
| Summarizer   | Compress intermediate results                   |

---

## 3. Design Patterns Catalogue

### Pattern 1 — ReAct Loop (Single Agent)
```
User Query → Thought → Action → Observation → Thought → ... → Final Answer
```
- LLM generates `Thought:` and `Action:` blocks
- Framework parses action, executes tool
- Result injected as `Observation:` into next prompt

### Pattern 2 — Tool-Use with Structured Output
```
Prompt with tool schemas → LLM returns JSON tool_call → Execute → Append result → Repeat
```
Ollama native: `chat(messages, tools=[...])` returns `tool_calls` in the response.

### Pattern 3 — Orchestrator-Worker
```
                ┌─────────────┐
     Task ─────►│ Orchestrator│
                └──────┬──────┘
          ┌────────────┼────────────┐
          ▼            ▼            ▼
    ┌──────────┐ ┌──────────┐ ┌──────────┐
    │ Worker A │ │ Worker B │ │ Worker C │
    └──────────┘ └──────────┘ └──────────┘
          └────────────┼────────────┘
                       ▼
                   Aggregation
```
Orchestrator decomposes task, routes sub-tasks to specialist workers, aggregates results.

### Pattern 4 — Sequential Pipeline
```
Input → Agent1 → Agent2 → Agent3 → Output
         (Plan)  (Execute) (Review)
```
Each agent processes the previous agent's output. Output is the "message" to the next.

### Pattern 5 — Fan-Out / Fan-In (Parallel)
```
              ┌──► Specialist 1 ──┐
              │                   │
Input ─► Split├──► Specialist 2 ──┼──► Merge ─► Output
              │                   │
              └──► Specialist 3 ──┘
```
Orchestrator fans out independent sub-tasks, runs them concurrently (asyncio), merges results.

### Pattern 6 — Critic Loop (Self-Refinement)
```
Generator → Draft → Critic → Score < threshold → Generator (with critique)
                           → Score ≥ threshold → Accept
```

### Pattern 7 — Handoff / Swarm
Agents can transfer control to each other by emitting a `handoff(agent_name)` signal. The router dynamically dispatches.

---

## 4. Environment Setup

### Prerequisites
```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh     # Linux/macOS
# Windows: download installer from https://ollama.com

# Pull LLaMA 3.2 (3B is laptop-friendly, 8B needs ~8GB VRAM/RAM)
ollama pull llama3.2          # 3B model  (~2 GB)
ollama pull llama3.2:8b       # 8B model  (~5 GB)

# Verify
ollama run llama3.2 "Hello, are you running?"
ollama list
```

### Project Scaffolding with uv
```bash
# Single agent project
uv init single_agent_research
cd single_agent_research
uv add ollama pydantic rich python-dotenv

# Multi agent project
uv init multi_agent_pipeline
cd multi_agent_pipeline
uv add ollama pydantic rich python-dotenv asyncio
```

### Directory Structure — Single Agent
```
single_agent_research/
├── pyproject.toml
├── .env
├── src/
│   └── single_agent_research/
│       ├── __init__.py
│       ├── agent.py          # Core agent loop
│       ├── tools.py          # Tool definitions & implementations
│       ├── memory.py         # Conversation memory management
│       ├── prompts.py        # System & few-shot prompt templates
│       └── main.py           # CLI entrypoint
├── tests/
│   ├── test_agent.py
│   └── test_tools.py
└── README.md
```

### Directory Structure — Multi-Agent
```
multi_agent_pipeline/
├── pyproject.toml
├── .env
├── src/
│   └── multi_agent_pipeline/
│       ├── __init__.py
│       ├── orchestrator.py   # Task decomposition & routing
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── base.py       # BaseAgent ABC
│       │   ├── planner.py    # PlannerAgent
│       │   ├── extractor.py  # ExtractorAgent
│       │   ├── analyzer.py   # AnalyzerAgent
│       │   └── reviewer.py   # ReviewerAgent (critic)
│       ├── tools/
│       │   ├── __init__.py
│       │   ├── registry.py   # Tool registry & schema builder
│       │   └── implementations.py
│       ├── memory/
│       │   ├── __init__.py
│       │   ├── shared.py     # Shared state / blackboard
│       │   └── episodic.py   # Cross-run memory (SQLite)
│       ├── prompts/
│       │   └── templates.py  # All prompt templates
│       ├── models.py         # Pydantic data models
│       └── main.py           # CLI entrypoint
├── tests/
│   ├── test_orchestrator.py
│   ├── test_agents.py
│   └── fixtures/
└── README.md
```

### .env File
```dotenv
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama3.2
OLLAMA_TIMEOUT=120
MAX_ITERATIONS=10
LOG_LEVEL=INFO
```

### pyproject.toml (shared pattern)
```toml
[project]
name = "single-agent-research"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "ollama>=0.4.0",
    "pydantic>=2.0",
    "rich>=13.0",
    "python-dotenv>=1.0",
]

[project.scripts]
agent = "single_agent_research.main:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

---

## 5. Project A — Single-Agent: Research Assistant

### Architecture Overview
```
┌──────────────────────────────────────────────────────────────────┐
│                    ResearchAgent                                   │
│                                                                    │
│  ┌──────────┐   ┌──────────────┐   ┌──────────┐   ┌──────────┐  │
│  │  Memory  │   │PromptBuilder │   │  Tools   │   │  Parser  │  │
│  │(context) │   │  (ReAct fmt) │   │ Registry │   │ (output) │  │
│  └─────┬────┘   └──────┬───────┘   └────┬─────┘   └────┬─────┘  │
│        │               │                │               │         │
│        └───────────────▼────────────────┘               │         │
│                  ┌──────────────┐                        │         │
│                  │  Ollama API  │ ──────────────────────►│         │
│                  │  (LLaMA 3.2) │                        │         │
│                  └──────────────┘                        │         │
│                                                          │         │
│  Control Flow:  ◄─────────────────────────────────────── │         │
│  tool_call? → execute → append observation → loop        │         │
│  done?      → return final answer                        │         │
└──────────────────────────────────────────────────────────────────┘
```

### `models.py` — Data Schemas
```python
# src/single_agent_research/models.py
from pydantic import BaseModel, Field
from typing import Any, Literal
from datetime import datetime


class ToolCall(BaseModel):
    """Represents a parsed tool invocation from LLM output."""
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Result of executing a tool."""
    tool_name: str
    success: bool
    content: str
    error: str | None = None
    execution_time_ms: float = 0.0


class AgentMessage(BaseModel):
    """A single message in the agent conversation."""
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    tool_call_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentStep(BaseModel):
    """One iteration of the agent loop."""
    iteration: int
    thought: str | None = None
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None
    final_answer: str | None = None
    is_terminal: bool = False


class AgentRunResult(BaseModel):
    """Complete result of one agent run."""
    query: str
    final_answer: str
    steps: list[AgentStep]
    total_iterations: int
    success: bool
    error: str | None = None
    duration_seconds: float = 0.0
```

### `prompts.py` — Prompt Templates
```python
# src/single_agent_research/prompts.py

SYSTEM_PROMPT = """You are a helpful research assistant with access to tools.
Use the ReAct pattern to reason step-by-step and take actions.

INSTRUCTIONS:
1. Think carefully before acting. Use "Thought:" to reason.
2. Use "Action:" followed by a tool call in JSON format.
3. After receiving an "Observation:", continue reasoning.
4. When you have enough information, provide "Final Answer:".

TOOL CALL FORMAT:
Action: {"tool": "tool_name", "args": {"param": "value"}}

RULES:
- Always start with a Thought
- Only call one tool per action
- Never fabricate tool results
- Stop when you have a confident answer
- If a tool fails, try an alternative approach

Available tools: {tool_list}
"""

FEW_SHOT_EXAMPLES = """
Example:
User: What is the capital of France and what is its population?

Thought: I need to look up information about France's capital and its population.
Action: {"tool": "search", "args": {"query": "capital of France population 2024"}}
Observation: Paris is the capital of France with a population of approximately 2.1 million in the city proper.
Thought: I now have the information needed to answer the question.
Final Answer: The capital of France is Paris, with a city population of approximately 2.1 million people.
"""


def build_system_prompt(tool_names: list[str]) -> str:
    """Build the system prompt with injected tool list."""
    return SYSTEM_PROMPT.format(tool_list=", ".join(tool_names))


def build_user_message(query: str, include_examples: bool = False) -> str:
    """Wrap user query with optional few-shot examples."""
    if include_examples:
        return f"{FEW_SHOT_EXAMPLES}\n\nUser: {query}"
    return query
```

### `tools.py` — Tool Definitions & Implementations
```python
# src/single_agent_research/tools.py
import json
import time
from typing import Callable, Any
from dataclasses import dataclass, field
from models import ToolResult


@dataclass
class ToolDefinition:
    """Ollama-compatible tool schema + implementation."""
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable
    
    def to_ollama_schema(self) -> dict:
        """Convert to Ollama tool schema format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }


class ToolRegistry:
    """Registry for all agent tools. Supports registration via decorator."""
    
    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}
    
    def register(self, name: str, description: str, parameters: dict):
        """Decorator to register a function as an agent tool."""
        def decorator(fn: Callable) -> Callable:
            self._tools[name] = ToolDefinition(
                name=name,
                description=description,
                parameters=parameters,
                fn=fn
            )
            return fn
        return decorator
    
    def execute(self, name: str, arguments: dict) -> ToolResult:
        """Execute a tool by name with given arguments."""
        if name not in self._tools:
            return ToolResult(
                tool_name=name,
                success=False,
                content="",
                error=f"Tool '{name}' not found. Available: {list(self._tools.keys())}"
            )
        start = time.perf_counter()
        try:
            result = self._tools[name].fn(**arguments)
            elapsed = (time.perf_counter() - start) * 1000
            return ToolResult(
                tool_name=name,
                success=True,
                content=str(result),
                execution_time_ms=elapsed
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return ToolResult(
                tool_name=name,
                success=False,
                content="",
                error=str(e),
                execution_time_ms=elapsed
            )
    
    def get_ollama_schemas(self) -> list[dict]:
        """Get all tool schemas in Ollama format."""
        return [t.to_ollama_schema() for t in self._tools.values()]
    
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())


# ─── Tool Registry Instance ──────────────────────────────────────────────────
registry = ToolRegistry()


@registry.register(
    name="search",
    description="Search for factual information about any topic. Returns a summary.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query string"
            }
        },
        "required": ["query"]
    }
)
def search(query: str) -> str:
    """
    Simulated search tool — replace with real web search (e.g. DuckDuckGo API,
    Tavily, or SerpAPI) in production.
    """
    # Placeholder: returns mock results. Replace with real API call.
    knowledge_base = {
        "paris": "Paris is the capital and most populous city of France. Population: ~2.1M city, ~12M metro.",
        "python": "Python is a high-level, interpreted programming language known for its readability.",
        "ollama": "Ollama is a tool for running large language models locally on consumer hardware.",
        "llama": "LLaMA (Large Language Model Meta AI) is a family of open-weight LLMs by Meta.",
    }
    query_lower = query.lower()
    for key, value in knowledge_base.items():
        if key in query_lower:
            return value
    return f"No specific results found for '{query}'. Please try a more specific search."


@registry.register(
    name="calculate",
    description="Evaluate a mathematical expression. Use Python-style syntax.",
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Math expression to evaluate, e.g. '2 + 2' or '100 * 0.15'"
            }
        },
        "required": ["expression"]
    }
)
def calculate(expression: str) -> str:
    """Safe math evaluator (no exec of arbitrary code)."""
    import ast
    import operator
    
    SAFE_OPS = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg,
    }
    
    def _eval(node):
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            return SAFE_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        elif isinstance(node, ast.UnaryOp):
            return SAFE_OPS[type(node.op)](_eval(node.operand))
        else:
            raise ValueError(f"Unsafe expression: {ast.dump(node)}")
    
    tree = ast.parse(expression, mode='eval')
    result = _eval(tree.body)
    return f"{expression} = {result}"


@registry.register(
    name="read_file",
    description="Read the contents of a local text file.",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the text file"
            }
        },
        "required": ["path"]
    }
)
def read_file(path: str) -> str:
    """Read a local text file and return contents."""
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not p.is_file():
        raise ValueError(f"Not a file: {path}")
    return p.read_text(encoding="utf-8")


@registry.register(
    name="write_file",
    description="Write content to a local text file.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to write to"},
            "content": {"type": "string", "description": "Content to write"}
        },
        "required": ["path", "content"]
    }
)
def write_file(path: str, content: str) -> str:
    """Write text content to a file."""
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(content, encoding="utf-8")
    return f"Successfully wrote {len(content)} characters to {path}"
```

### `memory.py` — Conversation Memory
```python
# src/single_agent_research/memory.py
from collections import deque
from models import AgentMessage
from datetime import datetime


class ConversationMemory:
    """
    Manages in-context conversation history.
    
    Design decision: Fixed sliding window to avoid exceeding context length.
    LLaMA 3.2 supports 128K context, but long histories increase latency.
    Recommended window: 20-50 messages for laptop performance.
    """
    
    def __init__(self, max_messages: int = 30, system_prompt: str = ""):
        self.max_messages = max_messages
        self.system_prompt = system_prompt
        self._messages: deque[AgentMessage] = deque(maxlen=max_messages)
    
    def add(self, role: str, content: str, **kwargs) -> None:
        """Add a message to memory."""
        self._messages.append(
            AgentMessage(role=role, content=content, **kwargs)
        )
    
    def to_ollama_messages(self) -> list[dict]:
        """
        Convert memory to Ollama message format.
        System prompt is always prepended as a separate system message.
        """
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        for msg in self._messages:
            messages.append({"role": msg.role, "content": msg.content})
        return messages
    
    def clear(self) -> None:
        """Reset conversation (keep system prompt)."""
        self._messages.clear()
    
    def __len__(self) -> int:
        return len(self._messages)
    
    def summary_str(self) -> str:
        """Human-readable memory summary for debugging."""
        lines = [f"Memory ({len(self._messages)} messages):"]
        for msg in self._messages:
            preview = msg.content[:60].replace("\n", " ")
            lines.append(f"  [{msg.role}] {preview}...")
        return "\n".join(lines)
```

### `agent.py` — Core Agent Loop
```python
# src/single_agent_research/agent.py
"""
ResearchAgent: Single-agent ReAct implementation using Ollama + LLaMA 3.2.

Architecture:
  - Uses Ollama's native tool-calling API (preferred over text parsing)
  - Falls back to text-based ReAct parsing if tool_calls not in response
  - Maintains sliding-window conversation memory
  - Emits structured AgentStep objects for observability

Key design decisions:
  1. Tool calls via Ollama native API (JSON, reliable)
  2. Iteration limit prevents infinite loops
  3. Terminal condition detected via absence of tool_calls AND non-empty content
  4. All state is immutable per-step (AgentStep is a Pydantic model)
"""

import json
import time
import os
from dotenv import load_dotenv
import ollama
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from models import AgentStep, AgentRunResult, ToolCall
from memory import ConversationMemory
from tools import registry
from prompts import build_system_prompt, build_user_message

load_dotenv()
console = Console()


class ResearchAgent:
    """
    Single-agent research assistant using ReAct pattern.
    
    Parameters
    ----------
    model : str
        Ollama model name (default: llama3.2)
    max_iterations : int
        Hard stop on agent loop (prevents infinite loops)
    verbose : bool
        Print each step to console using Rich
    """
    
    def __init__(
        self,
        model: str = None,
        max_iterations: int = None,
        verbose: bool = True,
    ):
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.max_iterations = max_iterations or int(os.getenv("MAX_ITERATIONS", "10"))
        self.verbose = verbose
        self.tool_registry = registry
        
        system_prompt = build_system_prompt(self.tool_registry.tool_names())
        self.memory = ConversationMemory(
            max_messages=30,
            system_prompt=system_prompt
        )
        self._client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    
    def run(self, query: str) -> AgentRunResult:
        """
        Execute the agent loop for a given query.
        
        Flow:
          1. Add user query to memory
          2. Call LLM with tools
          3. If tool_calls → execute tools → add observations → repeat
          4. If no tool_calls → extract final answer → return
          5. If max_iterations reached → return best effort answer
        """
        start_time = time.perf_counter()
        steps: list[AgentStep] = []
        
        user_msg = build_user_message(query, include_examples=False)
        self.memory.add("user", user_msg)
        
        if self.verbose:
            console.print(Panel(f"[bold cyan]Query:[/] {query}", title="Agent Started"))
        
        for iteration in range(1, self.max_iterations + 1):
            step = AgentStep(iteration=iteration)
            
            # ── Call LLM ─────────────────────────────────────────────────────
            try:
                response = self._client.chat(
                    model=self.model,
                    messages=self.memory.to_ollama_messages(),
                    tools=self.tool_registry.get_ollama_schemas(),
                    options={"temperature": 0.1},   # Low temp for consistent reasoning
                )
            except Exception as e:
                return AgentRunResult(
                    query=query,
                    final_answer="",
                    steps=steps,
                    total_iterations=iteration,
                    success=False,
                    error=f"Ollama API error: {e}",
                    duration_seconds=time.perf_counter() - start_time
                )
            
            message = response.message
            
            # ── Handle Tool Calls ─────────────────────────────────────────────
            if message.tool_calls:
                for tool_call_raw in message.tool_calls:
                    fn = tool_call_raw.function
                    tool_call = ToolCall(
                        name=fn.name,
                        arguments=dict(fn.arguments) if fn.arguments else {}
                    )
                    step.tool_call = tool_call
                    
                    if self.verbose:
                        console.print(
                            f"[yellow]Iter {iteration}[/] → Tool: [bold]{tool_call.name}[/]"
                            f" args={tool_call.arguments}"
                        )
                    
                    # Execute tool
                    tool_result = self.tool_registry.execute(
                        tool_call.name, tool_call.arguments
                    )
                    step.tool_result = tool_result
                    
                    # Append assistant's tool call + result to memory
                    self.memory.add("assistant", message.content or "")
                    self.memory.add(
                        "tool",
                        f"Tool '{tool_call.name}' result: {tool_result.content}"
                        if tool_result.success
                        else f"Tool '{tool_call.name}' error: {tool_result.error}"
                    )
                    
                    if self.verbose:
                        status = "✓" if tool_result.success else "✗"
                        console.print(
                            f"  {status} Result: {tool_result.content[:100]}"
                            f" [{tool_result.execution_time_ms:.0f}ms]"
                        )
            
            # ── Handle Final Answer ───────────────────────────────────────────
            elif message.content:
                final_answer = message.content.strip()
                # Strip ReAct prefix if present
                for prefix in ("Final Answer:", "Answer:", "FINAL ANSWER:"):
                    if final_answer.startswith(prefix):
                        final_answer = final_answer[len(prefix):].strip()
                        break
                
                step.final_answer = final_answer
                step.is_terminal = True
                steps.append(step)
                
                if self.verbose:
                    console.print(Panel(
                        f"[green]{final_answer}[/]",
                        title=f"[bold]Final Answer[/] (iter {iteration})"
                    ))
                
                return AgentRunResult(
                    query=query,
                    final_answer=final_answer,
                    steps=steps,
                    total_iterations=iteration,
                    success=True,
                    duration_seconds=time.perf_counter() - start_time
                )
            
            steps.append(step)
        
        # ── Max iterations reached ────────────────────────────────────────────
        return AgentRunResult(
            query=query,
            final_answer="Max iterations reached without conclusive answer.",
            steps=steps,
            total_iterations=self.max_iterations,
            success=False,
            error="MAX_ITERATIONS_EXCEEDED",
            duration_seconds=time.perf_counter() - start_time
        )
```

### `main.py` — CLI Entrypoint
```python
# src/single_agent_research/main.py
"""CLI for the ResearchAgent."""

import sys
from rich.console import Console
from rich.prompt import Prompt
from agent import ResearchAgent

console = Console()


def main():
    console.print("[bold blue]Research Agent — LLaMA 3.2 + Ollama[/]")
    console.print("Type [italic]'exit'[/] to quit, [italic]'clear'[/] to reset memory.\n")
    
    agent = ResearchAgent(verbose=True)
    
    while True:
        query = Prompt.ask("[bold]You[/]")
        
        if query.lower() == "exit":
            console.print("Goodbye!")
            sys.exit(0)
        
        if query.lower() == "clear":
            agent.memory.clear()
            console.print("[dim]Memory cleared.[/]")
            continue
        
        if not query.strip():
            continue
        
        result = agent.run(query)
        
        if not result.success:
            console.print(f"[red]Error: {result.error}[/]")
        
        console.print(
            f"\n[dim]Completed in {result.duration_seconds:.2f}s"
            f" | {result.total_iterations} iteration(s)[/]\n"
        )


if __name__ == "__main__":
    main()
```

---

## 6. Project B — Multi-Agent: Document Processing Pipeline

### Architecture Overview
```
┌──────────────────────────────────────────────────────────────────────────┐
│                    DOCUMENT PROCESSING PIPELINE                           │
│                                                                            │
│   Input Document                                                           │
│        │                                                                   │
│        ▼                                                                   │
│  ┌─────────────┐      Task Plan       ┌───────────────┐                  │
│  │ Orchestrator│ ─────────────────►   │  SharedMemory │                  │
│  │  (routes,   │ ◄─────────────────   │  (blackboard) │                  │
│  │  aggregates)│      Results         └───────────────┘                  │
│  └──────┬──────┘                                                          │
│         │ dispatch                                                          │
│    ┌────▼────────────────────────────────────────────────┐               │
│    │                  Agent Pool                          │               │
│    │                                                      │               │
│    │  ┌────────────┐  ┌────────────┐  ┌──────────────┐  │               │
│    │  │  Planner   │  │ Extractor  │  │   Analyzer   │  │               │
│    │  │  Agent     │  │  Agent     │  │   Agent      │  │               │
│    │  │(plan steps)│  │(extract    │  │ (summarize,  │  │               │
│    │  │            │  │ entities,  │  │  classify,   │  │               │
│    │  │            │  │ sections)  │  │  insights)   │  │               │
│    │  └────────────┘  └────────────┘  └──────────────┘  │               │
│    │                                                      │               │
│    │  ┌──────────────────────────────────────────────┐   │               │
│    │  │              Reviewer Agent                   │   │               │
│    │  │   (quality check, score, request revisions)   │   │               │
│    │  └──────────────────────────────────────────────┘   │               │
│    └─────────────────────────────────────────────────────┘               │
│                                                                            │
│   Output: Structured Report + Quality Score                                │
└──────────────────────────────────────────────────────────────────────────┘
```

### `models.py` — Multi-Agent Data Models
```python
# src/multi_agent_pipeline/models.py
from pydantic import BaseModel, Field
from typing import Any, Literal
from datetime import datetime
from enum import Enum


class AgentRole(str, Enum):
    ORCHESTRATOR = "orchestrator"
    PLANNER      = "planner"
    EXTRACTOR    = "extractor"
    ANALYZER     = "analyzer"
    REVIEWER     = "reviewer"


class TaskStatus(str, Enum):
    PENDING    = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED  = "completed"
    FAILED     = "failed"
    SKIPPED    = "skipped"


class AgentTask(BaseModel):
    """A unit of work dispatched to an agent."""
    task_id: str
    agent_role: AgentRole
    instruction: str
    input_data: dict[str, Any] = Field(default_factory=dict)
    status: TaskStatus = TaskStatus.PENDING
    created_at: datetime = Field(default_factory=datetime.now)


class AgentResult(BaseModel):
    """Output produced by one agent for one task."""
    task_id: str
    agent_role: AgentRole
    success: bool
    output: dict[str, Any]
    error: str | None = None
    duration_seconds: float = 0.0
    completed_at: datetime = Field(default_factory=datetime.now)


class DocumentPlan(BaseModel):
    """Output of PlannerAgent — step-by-step processing plan."""
    document_type: str
    sections: list[str]
    processing_steps: list[str]
    extraction_targets: list[str]
    analysis_goals: list[str]


class ExtractedContent(BaseModel):
    """Output of ExtractorAgent."""
    title: str | None = None
    sections: dict[str, str] = Field(default_factory=dict)
    entities: list[str] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    word_count: int = 0


class AnalysisResult(BaseModel):
    """Output of AnalyzerAgent."""
    summary: str
    main_topics: list[str]
    sentiment: Literal["positive", "neutral", "negative"] = "neutral"
    complexity_score: float = Field(ge=0.0, le=1.0, default=0.5)
    action_items: list[str] = Field(default_factory=list)
    insights: list[str] = Field(default_factory=list)


class ReviewScore(BaseModel):
    """Output of ReviewerAgent."""
    overall_score: float = Field(ge=0.0, le=10.0)
    completeness: float = Field(ge=0.0, le=10.0)
    accuracy: float = Field(ge=0.0, le=10.0)
    clarity: float = Field(ge=0.0, le=10.0)
    issues: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    approved: bool = False


class PipelineResult(BaseModel):
    """Final aggregated output of the entire pipeline."""
    document_name: str
    plan: DocumentPlan | None = None
    extracted: ExtractedContent | None = None
    analysis: AnalysisResult | None = None
    review: ReviewScore | None = None
    final_report: str = ""
    success: bool = False
    total_duration_seconds: float = 0.0
    agent_results: list[AgentResult] = Field(default_factory=list)
```

### `memory/shared.py` — Shared Blackboard Memory
```python
# src/multi_agent_pipeline/memory/shared.py
"""
Shared Memory (Blackboard Pattern):
  Central mutable store visible to all agents.
  Agents READ from and WRITE to this store.
  The orchestrator controls write access to prevent race conditions.
  
  In production: replace dict with Redis or a DB for true concurrency.
  For laptop/local: dict is sufficient (asyncio is cooperative, not parallel).
"""

from threading import Lock
from typing import Any
from datetime import datetime
from models import AgentRole, AgentResult


class SharedMemory:
    """
    Thread-safe blackboard for inter-agent communication.
    
    Design: simple key-value store with audit trail.
    Each agent has a dedicated namespace: memory["agent_role"]["key"]
    """
    
    def __init__(self):
        self._store: dict[str, Any] = {}
        self._audit_log: list[dict] = []
        self._lock = Lock()
    
    def write(self, namespace: str, key: str, value: Any, agent: AgentRole) -> None:
        """Write a value to the blackboard."""
        with self._lock:
            if namespace not in self._store:
                self._store[namespace] = {}
            self._store[namespace][key] = value
            self._audit_log.append({
                "timestamp": datetime.now().isoformat(),
                "agent": agent.value,
                "action": "WRITE",
                "namespace": namespace,
                "key": key,
            })
    
    def read(self, namespace: str, key: str, default: Any = None) -> Any:
        """Read a value from the blackboard."""
        with self._lock:
            return self._store.get(namespace, {}).get(key, default)
    
    def read_all(self, namespace: str) -> dict[str, Any]:
        """Read entire namespace."""
        with self._lock:
            return dict(self._store.get(namespace, {}))
    
    def add_agent_result(self, result: AgentResult) -> None:
        """Store an agent's result in its namespace."""
        self.write(
            namespace=result.agent_role.value,
            key="last_result",
            value=result.model_dump(),
            agent=result.agent_role
        )
    
    def get_context_for_agent(self, role: AgentRole) -> str:
        """
        Build a context string for an agent, including results from
        all previously completed agents. This is how agents share knowledge.
        """
        parts = [f"=== Shared Context for {role.value} ==="]
        for namespace, data in self._store.items():
            if namespace != role.value:  # Don't include own outputs
                if "last_result" in data:
                    result = data["last_result"]
                    parts.append(f"\n[{namespace.upper()} OUTPUT]\n{result.get('output', {})}")
        return "\n".join(parts) if len(parts) > 1 else "No prior context available."
    
    def audit_trail(self) -> list[dict]:
        """Return immutable copy of audit log."""
        return list(self._audit_log)
    
    def snapshot(self) -> dict:
        """Full memory snapshot for debugging."""
        with self._lock:
            return dict(self._store)
```

### `agents/base.py` — Abstract Base Agent
```python
# src/multi_agent_pipeline/agents/base.py
"""
BaseAgent: Abstract base class for all agents in the pipeline.

Every agent:
  1. Has an assigned role and dedicated system prompt
  2. Calls Ollama to produce structured JSON output
  3. Reads context from shared memory
  4. Writes its result back to shared memory
  5. Returns an AgentResult (always — never raises)
"""

import json
import time
import os
from abc import ABC, abstractmethod
from dotenv import load_dotenv
import ollama
from rich.console import Console

from models import AgentRole, AgentTask, AgentResult, TaskStatus
from memory.shared import SharedMemory

load_dotenv()
console = Console()


class BaseAgent(ABC):
    """
    Abstract base class for all pipeline agents.
    
    Subclasses must implement:
      - system_prompt() → str
      - build_prompt(task, context) → str
      - parse_response(raw_text) → dict
    """
    
    def __init__(self, role: AgentRole, shared_memory: SharedMemory):
        self.role = role
        self.shared_memory = shared_memory
        self.model = os.getenv("OLLAMA_MODEL", "llama3.2")
        self._client = ollama.Client(
            host=os.getenv("OLLAMA_HOST", "http://localhost:11434")
        )
    
    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """Agent-specific system prompt."""
        ...
    
    @abstractmethod
    def build_prompt(self, task: AgentTask, context: str) -> str:
        """Build the user-turn prompt for this specific task."""
        ...
    
    @abstractmethod
    def parse_response(self, raw_text: str) -> dict:
        """Parse LLM text output into a structured dict."""
        ...
    
    def run(self, task: AgentTask) -> AgentResult:
        """
        Execute this agent for the given task.
        
        Template method pattern:
          1. Get context from shared memory
          2. Build prompt
          3. Call LLM
          4. Parse response
          5. Store result in shared memory
          6. Return AgentResult
        """
        start = time.perf_counter()
        context = self.shared_memory.get_context_for_agent(self.role)
        
        if console:
            console.print(f"  [cyan]▶ {self.role.value}[/] starting task '{task.task_id}'")
        
        try:
            prompt = self.build_prompt(task, context)
            
            response = self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt}
                ],
                options={
                    "temperature": 0.2,
                    "num_predict": 1024,
                }
            )
            
            raw_text = response.message.content or ""
            parsed_output = self.parse_response(raw_text)
            
            result = AgentResult(
                task_id=task.task_id,
                agent_role=self.role,
                success=True,
                output=parsed_output,
                duration_seconds=time.perf_counter() - start
            )
            
        except Exception as e:
            result = AgentResult(
                task_id=task.task_id,
                agent_role=self.role,
                success=False,
                output={},
                error=str(e),
                duration_seconds=time.perf_counter() - start
            )
        
        self.shared_memory.add_agent_result(result)
        
        status = "✓" if result.success else "✗"
        console.print(
            f"  {status} {self.role.value} done [{result.duration_seconds:.2f}s]"
        )
        
        return result
    
    def _parse_json_from_response(self, text: str) -> dict:
        """
        Helper: Extract JSON from LLM response.
        LLMs often wrap JSON in markdown code blocks — strip those first.
        """
        import re
        # Remove markdown code fences
        text = re.sub(r"```(?:json)?\s*", "", text)
        text = re.sub(r"```\s*$", "", text, flags=re.MULTILINE)
        
        # Find JSON object
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        
        # Return raw text wrapped in dict as fallback
        return {"raw_output": text.strip()}
```

### `agents/planner.py` — Planner Agent
```python
# src/multi_agent_pipeline/agents/planner.py
from models import AgentRole, AgentTask, DocumentPlan
from agents.base import BaseAgent
from memory.shared import SharedMemory


class PlannerAgent(BaseAgent):
    """
    Analyzes the document and creates a structured processing plan.
    Role: FIRST in the pipeline — all other agents depend on its output.
    
    Output: DocumentPlan (sections, steps, extraction targets, goals)
    """
    
    def __init__(self, shared_memory: SharedMemory):
        super().__init__(AgentRole.PLANNER, shared_memory)
    
    @property
    def system_prompt(self) -> str:
        return """You are a document analysis planner. Your job is to analyze 
a document and create a structured processing plan for downstream agents.

ALWAYS respond with ONLY valid JSON in this exact format:
{
  "document_type": "string (e.g. report, article, email, contract)",
  "sections": ["list of section names found"],
  "processing_steps": ["ordered list of processing steps"],
  "extraction_targets": ["list of entities/data to extract"],
  "analysis_goals": ["list of analysis objectives"]
}

No explanations, no markdown, only the JSON object."""
    
    def build_prompt(self, task: AgentTask, context: str) -> str:
        document = task.input_data.get("document_text", "")
        return f"""Analyze the following document and create a processing plan.

DOCUMENT:
{document[:2000]}  # Truncate to avoid context overflow

Create a JSON plan for processing this document."""
    
    def parse_response(self, raw_text: str) -> dict:
        parsed = self._parse_json_from_response(raw_text)
        try:
            plan = DocumentPlan(**parsed)
            return plan.model_dump()
        except Exception:
            # Graceful degradation
            return {
                "document_type": "unknown",
                "sections": [],
                "processing_steps": ["extract", "analyze", "review"],
                "extraction_targets": ["key facts"],
                "analysis_goals": ["summarize"],
                **parsed
            }
```

### `agents/extractor.py` — Extractor Agent
```python
# src/multi_agent_pipeline/agents/extractor.py
from models import AgentRole, AgentTask, ExtractedContent
from agents.base import BaseAgent
from memory.shared import SharedMemory


class ExtractorAgent(BaseAgent):
    """
    Extracts structured information from the document.
    Reads: document text + plan from PlannerAgent (via shared memory)
    Output: ExtractedContent (sections, entities, key facts)
    """
    
    def __init__(self, shared_memory: SharedMemory):
        super().__init__(AgentRole.EXTRACTOR, shared_memory)
    
    @property
    def system_prompt(self) -> str:
        return """You are a precision data extractor. Extract structured information 
from documents. Always respond with valid JSON only.

JSON format:
{
  "title": "document title or null",
  "sections": {"section_name": "section_content"},
  "entities": ["named entities: people, orgs, places, dates"],
  "key_facts": ["list of important facts as short statements"],
  "word_count": 0
}"""
    
    def build_prompt(self, task: AgentTask, context: str) -> str:
        document = task.input_data.get("document_text", "")
        extraction_targets = task.input_data.get("extraction_targets", [])
        
        return f"""Extract structured information from this document.

PRIOR CONTEXT (from Planner):
{context}

EXTRACTION TARGETS: {extraction_targets}

DOCUMENT:
{document[:3000]}

Return a JSON object with extracted content."""
    
    def parse_response(self, raw_text: str) -> dict:
        parsed = self._parse_json_from_response(raw_text)
        try:
            content = ExtractedContent(**parsed)
            return content.model_dump()
        except Exception:
            return {"raw_output": raw_text, **parsed}
```

### `agents/analyzer.py` — Analyzer Agent
```python
# src/multi_agent_pipeline/agents/analyzer.py
from models import AgentRole, AgentTask, AnalysisResult
from agents.base import BaseAgent
from memory.shared import SharedMemory


class AnalyzerAgent(BaseAgent):
    """
    Performs deep analysis on the document.
    Reads: document + extracted content (from ExtractorAgent)
    Output: AnalysisResult (summary, topics, sentiment, insights)
    """
    
    def __init__(self, shared_memory: SharedMemory):
        super().__init__(AgentRole.ANALYZER, shared_memory)
    
    @property
    def system_prompt(self) -> str:
        return """You are an expert document analyst. Analyze documents deeply and 
provide structured insights. Respond with valid JSON only.

JSON format:
{
  "summary": "2-3 sentence executive summary",
  "main_topics": ["list of main topics"],
  "sentiment": "positive|neutral|negative",
  "complexity_score": 0.0,
  "action_items": ["list of action items if any"],
  "insights": ["list of key insights and observations"]
}

Complexity score: 0.0 = very simple, 1.0 = highly complex."""
    
    def build_prompt(self, task: AgentTask, context: str) -> str:
        document = task.input_data.get("document_text", "")
        analysis_goals = task.input_data.get("analysis_goals", [])
        
        return f"""Analyze this document deeply.

PRIOR CONTEXT (Planner + Extractor results):
{context}

ANALYSIS GOALS: {analysis_goals}

DOCUMENT:
{document[:3000]}

Provide deep analysis as JSON."""
    
    def parse_response(self, raw_text: str) -> dict:
        parsed = self._parse_json_from_response(raw_text)
        try:
            analysis = AnalysisResult(**parsed)
            return analysis.model_dump()
        except Exception:
            return {"summary": "Analysis failed", **parsed}
```

### `agents/reviewer.py` — Reviewer Agent (Critic)
```python
# src/multi_agent_pipeline/agents/reviewer.py
from models import AgentRole, AgentTask, ReviewScore
from agents.base import BaseAgent
from memory.shared import SharedMemory


class ReviewerAgent(BaseAgent):
    """
    Quality control agent — scores the pipeline's output.
    Reads: ALL prior agent outputs (via shared memory context)
    Output: ReviewScore with scores, issues, and approval decision
    
    Pattern: Critic Loop — if score < threshold, orchestrator can
    re-run pipeline or request targeted revisions.
    """
    
    APPROVAL_THRESHOLD = 7.0  # Minimum overall score to approve
    
    def __init__(self, shared_memory: SharedMemory):
        super().__init__(AgentRole.REVIEWER, shared_memory)
    
    @property
    def system_prompt(self) -> str:
        return f"""You are a quality reviewer. Evaluate the completeness and accuracy 
of document processing results from prior agents.

Score each dimension 0-10. overall_score < {self.APPROVAL_THRESHOLD} means NOT approved.

JSON format:
{{
  "overall_score": 0.0,
  "completeness": 0.0,
  "accuracy": 0.0,
  "clarity": 0.0,
  "issues": ["list of identified issues"],
  "recommendations": ["list of improvement suggestions"],
  "approved": false
}}"""
    
    def build_prompt(self, task: AgentTask, context: str) -> str:
        original_document = task.input_data.get("document_text", "")
        
        return f"""Review the quality of the document processing pipeline output.

ORIGINAL DOCUMENT (first 500 chars):
{original_document[:500]}

PIPELINE OUTPUTS TO REVIEW:
{context}

Score the quality of extraction and analysis. Return JSON review."""
    
    def parse_response(self, raw_text: str) -> dict:
        parsed = self._parse_json_from_response(raw_text)
        try:
            score = ReviewScore(**parsed)
            # Auto-set approved based on threshold
            score.approved = score.overall_score >= self.APPROVAL_THRESHOLD
            return score.model_dump()
        except Exception:
            return {
                "overall_score": 5.0,
                "approved": False,
                "issues": ["Review parsing failed"],
                **parsed
            }
```

### `orchestrator.py` — Pipeline Orchestrator
```python
# src/multi_agent_pipeline/orchestrator.py
"""
Orchestrator: Controls the multi-agent pipeline.

Workflow:
  1. Receive document
  2. Create tasks for each agent (in order)
  3. Execute agents sequentially (can be made async for parallelism)
  4. Aggregate results → final report
  5. Optional: critic loop (re-run if review score < threshold)

Design decisions:
  - Sequential execution (safe for LLM latency on laptop)
  - Shared blackboard for inter-agent communication
  - Max 1 revision cycle to prevent infinite loops
  - Final report built by orchestrator (not another LLM call)
"""

import time
import uuid
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from models import (
    AgentRole, AgentTask, AgentResult, PipelineResult,
    DocumentPlan, ExtractedContent, AnalysisResult, ReviewScore
)
from memory.shared import SharedMemory
from agents.planner import PlannerAgent
from agents.extractor import ExtractorAgent
from agents.analyzer import AnalyzerAgent
from agents.reviewer import ReviewerAgent

console = Console()


class DocumentPipelineOrchestrator:
    """
    Orchestrates the 4-agent document processing pipeline.
    
    Agent execution order:
      PlannerAgent → ExtractorAgent → AnalyzerAgent → ReviewerAgent
    
    After review:
      If approved → finalize & return
      If not approved (1 retry max) → re-run Extractor + Analyzer with critique
    """
    
    MAX_REVISION_CYCLES = 1
    
    def __init__(self):
        self.shared_memory = SharedMemory()
        self.agents = {
            AgentRole.PLANNER:   PlannerAgent(self.shared_memory),
            AgentRole.EXTRACTOR: ExtractorAgent(self.shared_memory),
            AgentRole.ANALYZER:  AnalyzerAgent(self.shared_memory),
            AgentRole.REVIEWER:  ReviewerAgent(self.shared_memory),
        }
    
    def run(self, document_text: str, document_name: str = "document") -> PipelineResult:
        """
        Execute the full pipeline for a document.
        Returns a PipelineResult with all intermediate and final outputs.
        """
        start_time = time.perf_counter()
        all_results: list[AgentResult] = []
        
        console.print(Panel(
            f"[bold]Document:[/] {document_name}\n"
            f"[bold]Length:[/] {len(document_text)} chars",
            title="[cyan]Pipeline Started[/]"
        ))
        
        # ── Step 1: Planning ─────────────────────────────────────────────────
        plan_result = self._run_agent(
            role=AgentRole.PLANNER,
            task_id=f"plan-{uuid.uuid4().hex[:8]}",
            instruction="Create a processing plan for this document.",
            input_data={"document_text": document_text}
        )
        all_results.append(plan_result)
        
        if not plan_result.success:
            return self._failure_result(document_name, all_results, start_time, "Planning failed")
        
        plan_data = plan_result.output
        
        # ── Step 2: Extraction ───────────────────────────────────────────────
        extract_result = self._run_agent(
            role=AgentRole.EXTRACTOR,
            task_id=f"extract-{uuid.uuid4().hex[:8]}",
            instruction="Extract structured content from the document.",
            input_data={
                "document_text": document_text,
                "extraction_targets": plan_data.get("extraction_targets", [])
            }
        )
        all_results.append(extract_result)
        
        # ── Step 3: Analysis ─────────────────────────────────────────────────
        analyze_result = self._run_agent(
            role=AgentRole.ANALYZER,
            task_id=f"analyze-{uuid.uuid4().hex[:8]}",
            instruction="Analyze the document content.",
            input_data={
                "document_text": document_text,
                "analysis_goals": plan_data.get("analysis_goals", [])
            }
        )
        all_results.append(analyze_result)
        
        # ── Step 4: Review ───────────────────────────────────────────────────
        review_result = self._run_agent(
            role=AgentRole.REVIEWER,
            task_id=f"review-{uuid.uuid4().hex[:8]}",
            instruction="Review the quality of pipeline outputs.",
            input_data={"document_text": document_text}
        )
        all_results.append(review_result)
        
        review_data = review_result.output
        approved = review_data.get("approved", False)
        
        # ── Optional: Revision Cycle ─────────────────────────────────────────
        if not approved:
            console.print(f"[yellow]Review score below threshold — running revision...[/]")
            
            issues = review_data.get("issues", [])
            revision_note = f"Revision requested. Issues: {'; '.join(issues[:3])}"
            
            # Re-run extractor and analyzer with critique context
            for role in [AgentRole.EXTRACTOR, AgentRole.ANALYZER]:
                revision_result = self._run_agent(
                    role=role,
                    task_id=f"revision-{role.value}-{uuid.uuid4().hex[:8]}",
                    instruction=f"{revision_note}. Improve your previous output.",
                    input_data={
                        "document_text": document_text,
                        "revision_notes": issues
                    }
                )
                all_results.append(revision_result)
            
            # Final re-review
            final_review = self._run_agent(
                role=AgentRole.REVIEWER,
                task_id=f"final-review-{uuid.uuid4().hex[:8]}",
                instruction="Final quality review after revision.",
                input_data={"document_text": document_text}
            )
            all_results.append(final_review)
            review_data = final_review.output
        
        # ── Build Final Report ───────────────────────────────────────────────
        final_report = self._build_report(
            document_name=document_name,
            plan_data=plan_data,
            extract_data=extract_result.output,
            analyze_data=analyze_result.output,
            review_data=review_data
        )
        
        total_duration = time.perf_counter() - start_time
        
        self._print_summary(all_results, review_data, total_duration)
        
        return PipelineResult(
            document_name=document_name,
            plan=DocumentPlan(**plan_data) if plan_data else None,
            extracted=ExtractedContent(**extract_result.output) if extract_result.success else None,
            analysis=AnalysisResult(**analyze_result.output) if analyze_result.success else None,
            review=ReviewScore(**review_data) if review_data else None,
            final_report=final_report,
            success=True,
            total_duration_seconds=total_duration,
            agent_results=all_results
        )
    
    def _run_agent(
        self,
        role: AgentRole,
        task_id: str,
        instruction: str,
        input_data: dict
    ) -> AgentResult:
        """Create a task and run the designated agent."""
        task = AgentTask(
            task_id=task_id,
            agent_role=role,
            instruction=instruction,
            input_data=input_data
        )
        return self.agents[role].run(task)
    
    def _build_report(
        self, document_name, plan_data, extract_data, analyze_data, review_data
    ) -> str:
        """Compile all agent outputs into a final Markdown report."""
        lines = [
            f"# Document Analysis Report: {document_name}",
            "",
            "## Executive Summary",
            analyze_data.get("summary", "N/A"),
            "",
            f"**Document Type:** {plan_data.get('document_type', 'Unknown')}  ",
            f"**Sentiment:** {analyze_data.get('sentiment', 'N/A')}  ",
            f"**Complexity:** {analyze_data.get('complexity_score', 0):.1f}/1.0",
            "",
            "## Main Topics",
            *[f"- {t}" for t in analyze_data.get("main_topics", [])],
            "",
            "## Key Facts",
            *[f"- {f}" for f in extract_data.get("key_facts", [])],
            "",
            "## Entities",
            *[f"- {e}" for e in extract_data.get("entities", [])],
            "",
            "## Insights",
            *[f"- {i}" for i in analyze_data.get("insights", [])],
            "",
            "## Action Items",
            *[f"- [ ] {a}" for a in analyze_data.get("action_items", [])],
            "",
            f"## Quality Review",
            f"**Overall Score:** {review_data.get('overall_score', 0):.1f}/10  ",
            f"**Approved:** {'✓ Yes' if review_data.get('approved') else '✗ No'}",
        ]
        return "\n".join(lines)
    
    def _print_summary(self, results, review_data, duration):
        """Print Rich table summarizing pipeline execution."""
        table = Table(title="Pipeline Execution Summary")
        table.add_column("Agent", style="cyan")
        table.add_column("Status", style="green")
        table.add_column("Duration", style="yellow")
        
        for r in results:
            status = "✓ Success" if r.success else f"✗ {r.error[:30]}"
            table.add_row(
                r.agent_role.value,
                status,
                f"{r.duration_seconds:.2f}s"
            )
        
        console.print(table)
        console.print(
            f"\n[bold]Score:[/] {review_data.get('overall_score', 0):.1f}/10  "
            f"[bold]Total:[/] {duration:.2f}s"
        )
    
    def _failure_result(self, name, results, start, error):
        return PipelineResult(
            document_name=name,
            success=False,
            total_duration_seconds=time.perf_counter() - start,
            agent_results=results,
            final_report=f"Pipeline failed: {error}"
        )
```

### `main.py` — Multi-Agent CLI Entrypoint
```python
# src/multi_agent_pipeline/main.py
"""CLI for the multi-agent document processing pipeline."""

import sys
from pathlib import Path
from rich.console import Console
from rich.prompt import Prompt
from orchestrator import DocumentPipelineOrchestrator

console = Console()


def main():
    console.print("[bold blue]Multi-Agent Document Pipeline — LLaMA 3.2[/]")
    
    orchestrator = DocumentPipelineOrchestrator()
    
    # Accept file path or inline text
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if path.exists():
            document_text = path.read_text(encoding="utf-8")
            document_name = path.name
        else:
            console.print(f"[red]File not found: {path}[/]")
            sys.exit(1)
    else:
        console.print("Paste document text (press Ctrl+D / Ctrl+Z when done):")
        lines = []
        try:
            while True:
                lines.append(input())
        except EOFError:
            pass
        document_text = "\n".join(lines)
        document_name = "stdin_document"
    
    result = orchestrator.run(document_text, document_name)
    
    if result.success:
        output_path = Path(f"{document_name}_report.md")
        output_path.write_text(result.final_report, encoding="utf-8")
        console.print(f"\n[green]Report saved to:[/] {output_path}")
        console.print("\n" + result.final_report)
    else:
        console.print(f"[red]Pipeline failed![/]")
        sys.exit(1)


if __name__ == "__main__":
    main()
```

---

## 7. Shared Utilities & Patterns

### JSON Output Enforcement (Prompt Engineering)
```python
# Pattern: Always demand JSON in system prompt AND user prompt
ENFORCE_JSON = """
CRITICAL: Respond ONLY with a valid JSON object. 
- No explanations before or after
- No markdown code fences
- No "Here is the JSON:" preamble
- Only the raw JSON object { ... }
"""

def force_json_response(prompt: str) -> str:
    return f"{prompt}\n\n{ENFORCE_JSON}"
```

### Retry with Exponential Backoff
```python
import time
import functools

def with_retry(max_retries: int = 3, base_delay: float = 1.0):
    """Decorator: retry Ollama calls on failure with exponential backoff."""
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return fn(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise
                    delay = base_delay * (2 ** attempt)
                    time.sleep(delay)
        return wrapper
    return decorator
```

### Token Budget Guard
```python
def truncate_to_token_budget(text: str, max_chars: int = 4000) -> str:
    """
    Rough token budget guard.
    LLaMA 3.2 averages ~4 chars/token. 4000 chars ≈ 1000 tokens.
    Adjust based on your context window needs.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[... truncated for context window ...]"
```

### Async Pipeline Variant (Fan-Out)
```python
import asyncio
import ollama

async def run_agent_async(agent, task) -> AgentResult:
    """Async wrapper for agent execution (non-blocking IO)."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, agent.run, task)

async def fan_out_agents(agents_and_tasks: list[tuple]) -> list[AgentResult]:
    """
    Run multiple independent agents concurrently.
    Use when agents do NOT depend on each other's output.
    """
    coroutines = [run_agent_async(agent, task) for agent, task in agents_and_tasks]
    return await asyncio.gather(*coroutines)
```

---

## 8. Testing Strategy

### Unit Test — Tool
```python
# tests/test_tools.py
import pytest
from src.single_agent_research.tools import registry


def test_calculate_basic():
    result = registry.execute("calculate", {"expression": "2 + 2"})
    assert result.success
    assert "4" in result.content


def test_calculate_rejects_unsafe():
    result = registry.execute("calculate", {"expression": "__import__('os')"})
    assert not result.success


def test_unknown_tool():
    result = registry.execute("nonexistent_tool", {})
    assert not result.success
    assert "not found" in result.error
```

### Unit Test — Agent Response Parsing
```python
# tests/test_agents.py
import pytest
from unittest.mock import MagicMock, patch
from src.multi_agent_pipeline.agents.planner import PlannerAgent
from src.multi_agent_pipeline.memory.shared import SharedMemory
from src.multi_agent_pipeline.models import AgentRole, AgentTask


@pytest.fixture
def planner():
    memory = SharedMemory()
    return PlannerAgent(memory)


def test_parse_valid_json(planner):
    raw = '{"document_type": "report", "sections": ["intro"], "processing_steps": ["extract"], "extraction_targets": ["entities"], "analysis_goals": ["summarize"]}'
    result = planner.parse_response(raw)
    assert result["document_type"] == "report"


def test_parse_json_in_markdown_fences(planner):
    raw = '```json\n{"document_type": "article", "sections": [], "processing_steps": [], "extraction_targets": [], "analysis_goals": []}\n```'
    result = planner.parse_response(raw)
    assert result["document_type"] == "article"


@patch("ollama.Client.chat")
def test_agent_handles_ollama_failure(mock_chat, planner):
    mock_chat.side_effect = Exception("Connection refused")
    task = AgentTask(
        task_id="test-001",
        agent_role=AgentRole.PLANNER,
        instruction="Plan this doc.",
        input_data={"document_text": "Hello world"}
    )
    result = planner.run(task)
    assert not result.success
    assert "Connection refused" in result.error
```

### Integration Test — Full Pipeline
```python
# tests/test_pipeline_integration.py
import pytest
from src.multi_agent_pipeline.orchestrator import DocumentPipelineOrchestrator

SAMPLE_DOC = """
Project Status Update — Q3 2024

The AI platform project has completed Phase 1 development.
Key achievements include model deployment automation and 
a 40% reduction in inference latency. Next steps involve 
scaling to production workloads in Q4.

Team: Alice (ML), Bob (Infra), Carol (Product)
Budget consumed: €120,000 of €180,000 allocated.
"""

@pytest.mark.integration
def test_full_pipeline_runs(monkeypatch):
    """Requires Ollama running locally."""
    orchestrator = DocumentPipelineOrchestrator()
    result = orchestrator.run(SAMPLE_DOC, "q3_update")
    
    assert result.success
    assert result.final_report
    assert result.plan is not None
    assert result.analysis is not None
```

---

## 9. Observability & Debugging

### Structured Logging
```python
import logging
import json

class JSONFormatter(logging.Formatter):
    """Emit all log records as JSON lines for structured log aggregation."""
    def format(self, record):
        return json.dumps({
            "ts": self.formatTime(record),
            "level": record.levelname,
            "msg": record.getMessage(),
            "agent": getattr(record, "agent", None),
            "task_id": getattr(record, "task_id", None),
        })

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    return logger
```

### Step-by-Step Trace Output (Rich)
```python
from rich.tree import Tree
from rich import print as rprint

def render_agent_trace(pipeline_result: PipelineResult):
    """Print a tree view of pipeline execution for debugging."""
    tree = Tree(f"[bold]Pipeline: {pipeline_result.document_name}[/]")
    
    for r in pipeline_result.agent_results:
        status = "✓" if r.success else "✗"
        branch = tree.add(
            f"{status} [cyan]{r.agent_role.value}[/] ({r.duration_seconds:.2f}s)"
        )
        for k, v in r.output.items():
            branch.add(f"[dim]{k}:[/] {str(v)[:80]}")
    
    rprint(tree)
```

### Prompt Logging
```python
# Wrap Ollama calls to log every prompt for debugging
def logged_chat(client, model, messages, **kwargs):
    """Debug wrapper that logs full prompt before calling Ollama."""
    logger = get_logger("ollama.prompts")
    total_chars = sum(len(m["content"]) for m in messages)
    logger.debug(f"Calling {model} | {len(messages)} msgs | ~{total_chars} chars")
    
    for i, msg in enumerate(messages):
        logger.debug(f"  [{i}] {msg['role']}: {msg['content'][:100]}...")
    
    return client.chat(model=model, messages=messages, **kwargs)
```

---

## 10. Best Practices & Anti-Patterns

### ✅ Best Practices

**Prompt Engineering**
- Always include a **concrete output format** in the system prompt (JSON schema)
- Use **few-shot examples** for complex reasoning tasks
- Set **low temperature** (0.1–0.2) for deterministic tool calling; higher (0.5–0.8) for creative tasks
- **Truncate inputs** to stay within context budget; LLaMA 3.2 3B is most stable at < 4K tokens

**Agent Design**
- **Limit tool count per agent** to ≤ 5 tools; too many confuse smaller models
- **Single responsibility** — each agent does exactly one thing well
- **Always return a result** — never let an agent raise uncaught exceptions
- **Idempotent tools** — tools should be safe to call multiple times

**Memory Management**
- Use **sliding window** for conversation memory (prevents context overflow)
- Store **only essential** information in shared memory; not full documents
- Add **timestamps** to memory entries for chronological reasoning

**Multi-Agent Orchestration**
- **Orchestrator never uses LLM** for routing — use deterministic logic instead
- **Shared memory is the integration point** — not direct agent-to-agent calls
- **Always validate** structured outputs with Pydantic before passing downstream
- **Set revision limits** — max 1–2 revision cycles to prevent infinite loops

**Reliability**
- Implement **retry logic** for all Ollama calls (network hiccups, timeouts)
- Test with **mocked Ollama** in unit tests (don't require running Ollama in CI)
- **Log every LLM call** in debug builds (prompt + response)
- Validate tool arguments **before execution** (Pydantic schemas)

### ❌ Anti-Patterns

| Anti-Pattern | Problem | Fix |
|---|---|---|
| Passing full document to every agent | Context overflow, slow | Summarize / chunk first |
| LLM decides which agent to call next | Unpredictable routing | Deterministic orchestrator |
| No output schema for agents | Fragile text parsing | Enforce JSON in system prompt |
| Agents call each other directly | Hidden coupling, hard to test | Route through orchestrator |
| No iteration limit on agent loop | Infinite loops, runaway cost | Always set MAX_ITERATIONS |
| High temperature for tool calling | Hallucinated tool names/args | Use temp 0.0–0.1 for tools |
| Storing full documents in memory | Context explosion | Store only summaries/keys |
| No retry on Ollama failures | Fails on transient errors | Exponential backoff |
| Parsing LLM output with regex | Brittle, breaks easily | Demand JSON, parse with `json.loads` |
| One massive system prompt | Hard to maintain, confusing | Split by concern per agent |

---

## 11. Quick Reference Cheat Sheet

### Ollama API — Key Calls
```python
import ollama

client = ollama.Client(host="http://localhost:11434")

# ── Basic chat ──────────────────────────────────────────────────────────────
response = client.chat(
    model="llama3.2",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ]
)
text = response.message.content

# ── With tools (native tool calling) ───────────────────────────────────────
response = client.chat(
    model="llama3.2",
    messages=messages,
    tools=[{
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search for info",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        }
    }],
    options={"temperature": 0.1}
)
if response.message.tool_calls:
    for tc in response.message.tool_calls:
        name = tc.function.name
        args = dict(tc.function.arguments)

# ── Streaming ───────────────────────────────────────────────────────────────
stream = client.chat(model="llama3.2", messages=messages, stream=True)
for chunk in stream:
    print(chunk.message.content, end="", flush=True)

# ── List local models ───────────────────────────────────────────────────────
models = client.list()
for m in models.models:
    print(m.model, m.size)

# ── Generate (no chat format) ───────────────────────────────────────────────
response = client.generate(model="llama3.2", prompt="Explain gravity.")
text = response.response
```

### LLaMA 3.2 Model Specs (Laptop)
| Model         | Size  | RAM Needed | Speed (CPU) | Best For                  |
|---------------|-------|------------|-------------|---------------------------|
| llama3.2      | ~2GB  | 4–6GB RAM  | ~5–10 tok/s | Dev, testing, quick tasks |
| llama3.2:8b   | ~5GB  | 8–12GB RAM | ~2–5 tok/s  | Better reasoning           |
| llama3.2:1b   | ~1GB  | 2–4GB RAM  | ~15 tok/s   | Ultra-fast prototyping    |

### Common Ollama CLI Commands
```bash
ollama list                    # List downloaded models
ollama pull llama3.2           # Download a model
ollama rm llama3.2             # Remove a model
ollama run llama3.2            # Interactive chat
ollama ps                      # Show running models
ollama serve                   # Start Ollama server (if not auto-started)
```

### Pydantic v2 Quick Patterns
```python
from pydantic import BaseModel, Field, model_validator

class AgentOutput(BaseModel):
    summary: str
    score: float = Field(ge=0.0, le=10.0)
    tags: list[str] = Field(default_factory=list)
    
    @model_validator(mode="after")
    def check_summary_not_empty(self):
        if not self.summary.strip():
            raise ValueError("Summary cannot be empty")
        return self

# Parse from dict
output = AgentOutput(**{"summary": "Hello", "score": 8.5})

# Parse from JSON string
output = AgentOutput.model_validate_json('{"summary":"Hi","score":7.0}')

# Serialize to dict
data = output.model_dump()

# Serialize to JSON string
json_str = output.model_json_schema()
```

### ReAct Prompt Template (String Format)
```python
REACT_TEMPLATE = """\
{system_prompt}

Tools available:
{tool_descriptions}

Use this format:
Thought: [your reasoning]
Action: {{"tool": "tool_name", "args": {{"key": "value"}}}}
Observation: [tool result — filled by system]
... (repeat as needed)
Final Answer: [your conclusive answer]

Begin!

User: {query}
"""
```

### File Structure Quick Reference
```
project/
├── src/project/
│   ├── agent.py      ← Agent loop + LLM calls
│   ├── tools.py      ← Tool registry + implementations
│   ├── memory.py     ← Conversation / shared memory
│   ├── models.py     ← Pydantic schemas (all data models)
│   ├── prompts.py    ← All prompt templates
│   └── main.py       ← CLI entrypoint
├── tests/
│   ├── test_tools.py
│   └── test_agent.py
├── .env              ← OLLAMA_MODEL, OLLAMA_HOST, MAX_ITERATIONS
└── pyproject.toml    ← uv/hatch config + dependencies
```

### Environment Variables Reference
```bash
OLLAMA_HOST=http://localhost:11434   # Ollama server URL
OLLAMA_MODEL=llama3.2               # Default model name
OLLAMA_TIMEOUT=120                  # Request timeout in seconds
MAX_ITERATIONS=10                   # Agent loop hard limit
LOG_LEVEL=INFO                      # DEBUG | INFO | WARNING | ERROR
```

### Dependency Matrix
```
ollama>=0.4.0      ← Python Ollama client
pydantic>=2.0      ← Data validation + schemas
rich>=13.0         ← Terminal UI (panels, tables, progress)
python-dotenv>=1.0 ← .env file loading
asyncio            ← stdlib, for async fan-out
```

---

*Reference card covers: Python 3.12 · uv · Ollama 0.4+ · LLaMA 3.2 · Pydantic v2 · ReAct · Tool Use · Orchestrator-Worker · Critic Loop · Shared Memory / Blackboard*
