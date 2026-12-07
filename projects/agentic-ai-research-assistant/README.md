# Agentic AI Research Assistant

A small tool-using research assistant. The model decides when to call local-note retrieval or a restricted arithmetic tool, receives tool results, and then produces a grounded answer.

## Features
- OpenAI function/tool calling with a bounded execution loop
- Local text retrieval with simple term matching
- Safe arithmetic evaluator based on Python AST (no `eval`)
- Error handling and a configurable model via `OPENAI_MODEL`
- Sample materials-science notes in `knowledge/`

## Run
```bash
python -m venv .venv
# activate the environment, then:
pip install -r requirements.txt
export OPENAI_API_KEY="your-key"
python agent.py "Compare the battery challenges mentioned in the notes"
```
On Windows PowerShell use `$env:OPENAI_API_KEY="your-key"`.

## Design
The agent runs for at most six model turns. Each tool call is dispatched to an allow-listed local function; arbitrary Python or shell execution is not exposed. The sample knowledge base is intentionally small and can be extended with curated notes.

## Limitations
This is a portfolio prototype, not an autonomous fact-checking system. Output quality depends on the selected model and supplied notes. Do not provide confidential documents or treat generated summaries as verified scientific conclusions.
