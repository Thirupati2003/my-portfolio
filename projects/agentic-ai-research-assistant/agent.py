"""Tool-using research assistant with a bounded OpenAI function-calling loop.

Run:
  pip install -r requirements.txt
  set OPENAI_API_KEY=...
  python agent.py "Summarize the supplied research notes about battery materials"
"""
import ast
import json
import os
import operator
import sys
from pathlib import Path
from openai import OpenAI

DOCS_DIR = Path(__file__).parent / "knowledge"
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}

def safe_calculate(expression: str) -> str:
    """Evaluate arithmetic only; names, calls, attributes and imports are rejected."""
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.operand))
        raise ValueError("Only basic arithmetic expressions are allowed")
    return str(visit(ast.parse(expression, mode="eval")))

def search_knowledge(query: str) -> str:
    terms = {w.lower() for w in query.split() if len(w) > 2}
    matches = []
    for path in DOCS_DIR.glob("*.txt"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            score = sum(term in line.lower() for term in terms)
            if score:
                matches.append((score, path.name, number, line.strip()))
    matches.sort(reverse=True)
    return "\n".join(f"{name}:{line}: {text}" for _, name, line, text in matches[:8]) or "No matching local notes found."

TOOLS = [
    {"type": "function", "function": {"name": "search_knowledge",
     "description": "Search the local research notes and return matching lines.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                    "required": ["query"]}}},
    {"type": "function", "function": {"name": "calculate",
     "description": "Calculate a basic arithmetic expression safely.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                    "required": ["expression"]}}}
]

def run_agent(question: str, max_steps: int = 6) -> str:
    client = OpenAI()
    messages = [
        {"role": "system", "content": "You are a careful research assistant. Use tools when useful. "
         "Ground claims in tool output, distinguish evidence from assumptions, and say when notes are insufficient."},
        {"role": "user", "content": question}
    ]
    for _ in range(max_steps):
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=messages, tools=TOOLS, tool_choice="auto", temperature=0.1)
        message = response.choices[0].message
        messages.append(message.model_dump(exclude_none=True))
        if not message.tool_calls:
            return message.content or "The model returned no text."
        for call in message.tool_calls:
            args = json.loads(call.function.arguments)
            try:
                result = (search_knowledge(args["query"]) if call.function.name == "search_knowledge"
                          else safe_calculate(args["expression"]))
            except Exception as exc:
                result = f"Tool error: {exc}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "Stopped after the configured tool-call limit; refine the question or raise max_steps."

if __name__ == "__main__":
    prompt = " ".join(sys.argv[1:]) or "What do the local notes say?"
    print(run_agent(prompt))
