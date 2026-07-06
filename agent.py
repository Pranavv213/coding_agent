"""
coding_agent.py
----------------
A simple coding agent built with LangGraph + Ollama.

It repeatedly asks the user for a natural-language coding request that
also specifies a file path, e.g.:

    "generate a code for finding factorial of a number and save it to
     /home/user/factorial.py"

The query can be phrased in any way you like -- the agent uses the LLM
itself (not regex/keyword matching) to understand what you want and
which file is involved. For example, all of these work:

    "generate code for finding factorial of a number in test.py"
    "generate a code for building a fast api application that has an
     endpoint /hello, which returns hello world in response in test2.py file"
    "write a bubble sort implementation, put it in ./scripts/sort.py"
    "debug test.py"
    "debug test2.py, the /hello endpoint is returning a 500 error"

The agent:
    1. Parses the query with the LLM to extract (a) the intent
       (generate vs. debug), (b) the coding task / debug instructions, and
       (c) the target file path -- as structured JSON.
    2a. If intent = "generate": generates fresh code with a local Ollama
        model and writes it to the file path.
    2b. If intent = "debug": reads the existing file, asks the LLM to find
        and fix bugs in it, and OVERWRITES the file with the corrected code.
    3. Loops back and asks for the next request (until the user types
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
    intent: Optional[str]      # "generate" or "debug"
    task: Optional[str]        # extracted coding task / debug instructions
    file_path: Optional[str]   # extracted target file path
    original_code: Optional[str]  # existing file content (debug mode only)
    code: Optional[str]        # generated / fixed code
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

Given a user's free-form request, extract three things:

1. "intent": either "generate" or "debug".
   - Use "debug" if the user asks to debug, fix, correct, repair, or
     troubleshoot an EXISTING file/code.
   - Use "generate" if the user asks to write/create/generate new code.

2. "task":
   - If intent is "generate": a clear, self-contained description of the
     code that needs to be generated (what the code should do). Do NOT
     mention the file name/path in this description.
   - If intent is "debug": any extra instructions/symptoms the user gave
     about the bug (e.g. "returns a 500 error", "infinite loop on empty
     input"). If the user gave no extra detail, set this to null.

3. "file_path": the file name or path the user is referring to, exactly as
   implied by the request (e.g. "test.py", "./app/test2.py",
   "/home/user/main.py"). If the user did not specify any file name or
   path, set this to null.

Respond with ONLY a single valid JSON object, with exactly these three
keys, and nothing else (no markdown fences, no explanations). Examples:

{"intent": "generate", "task": "Write a function that computes the factorial of a number", "file_path": "test.py"}
{"intent": "debug", "task": null, "file_path": "test.py"}
{"intent": "debug", "task": "the /hello endpoint returns a 500 error", "file_path": "test2.py"}
"""


def parse_node(state: AgentState) -> AgentState:
    """Use the LLM to extract the intent, file path, and task/instructions."""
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
            "intent": None,
            "task": None,
            "file_path": None,
            "error": f"Failed to parse your request (LLM/JSON error): {exc}",
        }

    intent = (parsed.get("intent") or "").strip().lower()
    if intent not in {"generate", "debug"}:
        intent = "generate"  # sensible default

    task = parsed.get("task")
    task = task.strip() if isinstance(task, str) else None
    if task and task.lower() in {"null", "none", ""}:
        task = None

    file_path = parsed.get("file_path")
    file_path = file_path.strip() if isinstance(file_path, str) else None
    if file_path and file_path.lower() in {"null", "none", ""}:
        file_path = None

    if not file_path:
        return {
            **state,
            "intent": intent,
            "task": task or query,
            "file_path": None,
            "error": (
                "Could not figure out a file name/path from your request. "
                "Please mention the file, e.g. 'in test.py' or 'debug test.py'."
            ),
        }

    if intent == "generate" and not task:
        return {
            **state,
            "intent": intent,
            "task": None,
            "file_path": file_path,
            "error": "Could not figure out what code to generate from your request.",
        }

    return {
        **state,
        "intent": intent,
        "task": task,
        "file_path": file_path,
        "error": None,
    }


def route_by_intent(state: AgentState) -> str:
    """Conditional edge: send to the debug branch or the generate branch."""
    if state.get("error"):
        # Either branch's first node checks state["error"] and no-ops, so
        # routing to either is fine; pick generate as the default no-op path.
        return "generate_code"
    return "read_existing_file" if state.get("intent") == "debug" else "generate_code"


def read_existing_file_node(state: AgentState) -> AgentState:
    """Read the target file's current contents (debug mode)."""
    if state.get("error"):
        return state

    file_path = state["file_path"]
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            original_code = f.read()
    except FileNotFoundError:
        return {
            **state,
            "error": f"Cannot debug '{file_path}': file does not exist.",
        }
    except Exception as exc:  # noqa: BLE001
        return {**state, "error": f"Failed to read '{file_path}': {exc}"}

    if not original_code.strip():
        return {
            **state,
            "error": f"Cannot debug '{file_path}': file is empty.",
        }

    return {**state, "original_code": original_code, "error": None}


def debug_code_node(state: AgentState) -> AgentState:
    """Ask the LLM to find and fix bugs in the existing file's code."""
    if state.get("error"):
        return state

    extra_instructions = state.get("task")
    instructions_block = (
        f"\n\nAdditional context from the user about the issue:\n{extra_instructions}"
        if extra_instructions
        else ""
    )

    system_prompt = (
        "You are an expert software engineer performing a code review and "
        "bug fix. You will be given the full contents of a source file. "
        "Find any bugs, errors, or issues in it and fix them. Respond ONLY "
        "with the complete, corrected, runnable code for the entire file. "
        "Do not include explanations, comments about what you changed, "
        "markdown fences, or any text other than the corrected code itself. "
        "If the code has no bugs, return it unchanged."
    )
    user_content = (
        f"File: {state['file_path']}\n\n"
        f"```\n{state['original_code']}\n```"
        f"{instructions_block}"
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ]

    try:
        response = llm.invoke(messages)
        code = response.content.strip()
        code = strip_markdown_fences(code)
    except Exception as exc:  # noqa: BLE001
        return {**state, "error": f"LLM debugging failed: {exc}"}

    return {**state, "code": code, "error": None}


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
    graph.add_node("read_existing_file", read_existing_file_node)
    graph.add_node("debug_code", debug_code_node)
    graph.add_node("save_file", save_file_node)

    graph.set_entry_point("parse")

    graph.add_conditional_edges(
        "parse",
        route_by_intent,
        {
            "generate_code": "generate_code",
            "read_existing_file": "read_existing_file",
        },
    )

    graph.add_edge("generate_code", "save_file")
    graph.add_edge("read_existing_file", "debug_code")
    graph.add_edge("debug_code", "save_file")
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
    print("   debug test.py")
    print("   debug test2.py, the /hello endpoint returns a 500 error")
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
            "intent": None,
            "task": None,
            "file_path": None,
            "original_code": None,
            "code": None,
            "error": None,
        }

        result = app.invoke(initial_state)

        if result.get("error"):
            print(f"[ERROR] {result['error']}")
            continue

        if result.get("intent") == "debug":
            print(f"[OK] Debugged and overwrote: {result['file_path']}")
        else:
            print(f"[OK] Code generated and written to: {result['file_path']}")


if __name__ == "__main__":
    sys.exit(main())