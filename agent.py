"""
coding_agent.py
----------------
A simple coding agent built with LangGraph + Ollama.

It repeatedly asks the user for a natural-language coding request that
also specifies a file path, e.g.:

    "generate a code for finding factorial of a number and save it to
     /home/user/factorial.py"

The query can be phrased in any way you like -- the agent uses the LLM
itself (not regex/keyword matching) to understand what code you want and
which file to save it to. For example, all of these work:

    "generate code for finding factorial of a number in test.py"
    "generate a code for building a fast api application that has an
     endpoint /hello, which returns hello world in response in test2.py file"
    "write a bubble sort implementation, put it in ./scripts/sort.py"

The agent:
    1. Parses the query with the LLM to extract (a) the coding task and
       (b) the target file path, as structured JSON.
    2. Generates the code using a local Ollama model.
    3. Writes the generated code to the specified file path.
    4. Loops back and asks for the next request (until the user types
       'exit' / 'quit' / 'q').

Requirements:
    pip install langgraph langchain-ollama --break-system-packages
    ollama pull qwen2.5-coder:7b        # or any model you prefer, must be pulled locally
    ollama serve                # make sure the Ollama server is running

Usage:
    python coding_agent.py
"""

import json
import os
import re
import sys
from typing import TypedDict, Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)


# --------------------------------------------------------------------------
# State definition
# --------------------------------------------------------------------------

class AgentState(TypedDict):
    query: str                 # raw user query
    task: Optional[str]        # extracted coding task description
    file_path: Optional[str]   # extracted target file path
    code: Optional[str]        # generated code
    error: Optional[str]       # any error message


# --------------------------------------------------------------------------
# Helper: strip ```json fences if the model adds them
# --------------------------------------------------------------------------

def strip_json_fences(text: str) -> str:
    fence_pattern = re.compile(r"^```[a-zA-Z]*\s*\n(.*)\n```$", re.DOTALL)
    match = fence_pattern.match(text.strip())
    if match:
        return match.group(1)
    return text.strip()


# --------------------------------------------------------------------------
# Graph nodes
# --------------------------------------------------------------------------

PARSE_SYSTEM_PROMPT = """You are a request parser for a coding agent.

Given a user's free-form request, extract two things:
1. "task": a clear, self-contained description of the code that needs to be
   generated (what the code should do). Do NOT mention the file name/path
   in this description.
2. "file_path": the file name or path the user wants the code saved to,
   exactly as implied by the request (e.g. "test.py", "./app/test2.py",
   "/home/user/main.py"). If the user did not specify any file name or
   path, set this to null.

Respond with ONLY a single valid JSON object, with exactly these two keys,
and nothing else (no markdown fences, no explanations). Example:

{"task": "Write a function that computes the factorial of a number", "file_path": "test.py"}
"""


def parse_node(state: AgentState) -> AgentState:
    """Use the LLM to extract the file path and the underlying coding task."""
    query = state["query"]

    messages = [
        SystemMessage(content=PARSE_SYSTEM_PROMPT),
        HumanMessage(content=query),
    ]

    try:
        response = llm.invoke(messages)
        raw = strip_json_fences(response.content)
        parsed = json.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return {
            **state,
            "task": None,
            "file_path": None,
            "error": f"Failed to parse your request (LLM/JSON error): {exc}",
        }

    task = (parsed.get("task") or "").strip()
    file_path = parsed.get("file_path")
    file_path = file_path.strip() if isinstance(file_path, str) else None
    if file_path and file_path.lower() in {"null", "none", ""}:
        file_path = None

    if not file_path:
        return {
            **state,
            "task": task or query,
            "file_path": None,
            "error": (
                "Could not figure out a file name/path from your request. "
                "Please mention where to save the code, e.g. 'in test.py'."
            ),
        }

    if not task:
        return {
            **state,
            "task": None,
            "file_path": file_path,
            "error": "Could not figure out what code to generate from your request.",
        }

    return {**state, "task": task, "file_path": file_path, "error": None}


def generate_code_node(state: AgentState) -> AgentState:
    """Ask the LLM to generate code for the requested task."""
    if state.get("error"):
        return state  # skip generation if parsing already failed

    system_prompt = (
        "You are an expert software engineer. Given a coding task, respond "
        "ONLY with the complete, runnable code that fulfills the task. "
        "Do not include explanations, markdown fences, or any text other "
        "than the code itself."
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["task"]),
    ]

    try:
        response = llm.invoke(messages)
        code = response.content.strip()
        code = strip_markdown_fences(code)
    except Exception as exc:  # noqa: BLE001
        return {**state, "error": f"LLM generation failed: {exc}"}

    return {**state, "code": code, "error": None}


def strip_markdown_fences(text: str) -> str:
    """Remove ```python ... ``` fences if the model added them anyway."""
    fence_pattern = re.compile(r"^```[a-zA-Z]*\n(.*)\n```$", re.DOTALL)
    match = fence_pattern.match(text.strip())
    if match:
        return match.group(1)
    return text


def save_file_node(state: AgentState) -> AgentState:
    """Write the generated code to the target file path."""
    if state.get("error"):
        return state

    file_path = state["file_path"]
    code = state["code"]

    try:
        directory = os.path.dirname(file_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(code + "\n")
    except Exception as exc:  # noqa: BLE001
        return {**state, "error": f"Failed to write file: {exc}"}

    return {**state, "error": None}


# --------------------------------------------------------------------------
# Build the LangGraph graph
# --------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("parse", parse_node)
    graph.add_node("generate_code", generate_code_node)
    graph.add_node("save_file", save_file_node)

    graph.set_entry_point("parse")
    graph.add_edge("parse", "generate_code")
    graph.add_edge("generate_code", "save_file")
    graph.add_edge("save_file", END)

    return graph.compile()


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------

def main():
    app = build_graph()

    print("=" * 70)
    print(" Coding Agent (LangGraph + Ollama)")
    print(f" Model: {OLLAMA_MODEL}  |  Ollama URL: {OLLAMA_BASE_URL}")
    print(" Type your request in plain English, e.g.:")
    print("   generate code for finding factorial of a number in test.py")
    print("   generate a fastapi app with a /hello endpoint that returns")
    print("   'hello world' in test2.py")
    print(" Type 'exit', 'quit', or 'q' to stop.")
    print("=" * 70)

    while True:
        try:
            query = input("\n> Your request: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting. Bye!")
            break

        if not query:
            continue

        if query.lower() in {"exit", "quit", "q"}:
            print("Exiting. Bye!")
            break

        initial_state: AgentState = {
            "query": query,
            "task": None,
            "file_path": None,
            "code": None,
            "error": None,
        }

        result = app.invoke(initial_state)

        if result.get("error"):
            print(f"[ERROR] {result['error']}")
            continue

        print(f"[OK] Code generated and written to: {result['file_path']}")


if __name__ == "__main__":
    sys.exit(main())

    