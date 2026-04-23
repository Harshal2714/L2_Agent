# Weekend Wizard

Weekend Wizard is a local CLI agent that connects to an MCP tools server, decides when to call tools, and then returns a short weekend plan or a focused answer.

The core brief from `L2 Agent.txt` is implemented as requested:

- Local MCP tools server
- Local CLI agent loop
- Free no-key APIs for weather, books, jokes, dog photos, and trivia
- Ollama as the primary local LLM runtime
- One reflection pass before the final answer

## Files

- `server_fun.py`: MCP tools server
- `agent_fun.py`: CLI agent client
- `requirements.txt`: Python dependencies

## Requirements

- Python 3.10+
- Internet access for the public APIs
- Ollama installed and running for the primary agent mode
- A pulled Ollama model such as `llama3.2`

## Setup

Windows PowerShell:

```powershell
cd C:\Users\I01387\L2_Agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.2
```

If `pip` reports that `ollama` is already installed but old, upgrade it:

```powershell
pip install -U ollama
```

## Execution Instructions

Use this exact sequence in Windows PowerShell:

```powershell
cd C:\Users\I01387\L2_Agent

if (-not (Test-Path .venv)) {
    python -m venv .venv
}

.\.venv\Scripts\activate
pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\activate
```

If your network requires a company CA bundle, set it before starting the agent:

```powershell
$env:WEEKEND_WIZARD_CA_BUNDLE="C:\path\to\company-ca.pem"
```

If you do not have the CA bundle yet and only want local testing, use:

```powershell
$env:WEEKEND_WIZARD_INSECURE_SSL="1"
```

Then start the agent:

```powershell
python agent_fun.py
```

If you edit the code or change environment variables, stop the running agent with `Ctrl+C` and start it again.

## Run Modes

Interactive mode:

```powershell
python agent_fun.py
```

One-shot mode:

```powershell
python agent_fun.py --prompt "Plan a cozy Saturday in New York at (40.7128, -74.0060). Include the current weather, 2 book ideas about mystery, one joke, and a dog pic."
```

Verbose mode to show tool calls:

```powershell
python agent_fun.py --verbose
```

Deterministic fallback without Ollama:

```powershell
python agent_fun.py --backend scripted
```

## Example prompts

- `Plan a cozy Saturday in New York at (40.7128, -74.0060). Include the current weather, 2 book ideas about mystery, one joke, and a dog pic.`
- `What's the temperature now at (37.7749, -122.4194)? Keep it brief.`
- `Give me one trivia question.`
- `Plan a chill weekend in Seattle.`

## Brief-to-Implementation Mapping

### Problem statement

The project is a real agent loop: it decides whether to call a tool or finish. It uses MCP over stdio, calls free public APIs, and returns a short final answer.

### Tools

Implemented tools:

- `city_to_coords`
- `get_weather`
- `book_recs`
- `random_joke`
- `random_dog`
- `trivia`

### Reflection

The agent performs a single reflection pass after drafting its final answer.

### Runtime model

Primary mode uses Ollama locally. The model name is configurable with:

```powershell
$env:WEEKEND_WIZARD_MODEL="llama3.2"
python agent_fun.py
```

## Intentional Deviations From The Original Brief

These are deliberate improvements, not accidental changes:

1. Added `city_to_coords` from Open-Meteo geocoding so the agent can handle city-only prompts.
2. Added lightweight retry/backoff in the MCP server for public API reliability.
3. Added `requirements.txt` and this README so setup is reproducible.
4. Added a `--backend scripted` fallback so the project is still runnable if Ollama is not ready yet.
5. Added a `--prompt` one-shot mode for easier testing and transcripts.
6. Added optional SSL configuration for corporate environments that intercept HTTPS traffic.

## Troubleshooting

### Ollama error

If you see an Ollama runtime error:

```powershell
ollama pull llama3.2
python agent_fun.py
```

Also make sure the Ollama app/service is running.

### SSL certificate errors

This machine currently hits HTTPS certificate verification errors against the public APIs.

Preferred fix if your company provides a CA bundle:

```powershell
$env:WEEKEND_WIZARD_CA_BUNDLE="C:\path\to\company-ca.pem"
python agent_fun.py
```

Last resort for local testing only:

```powershell
$env:WEEKEND_WIZARD_INSECURE_SSL="1"
python agent_fun.py
```

### MCP or Python package missing

Reinstall dependencies:

```powershell
pip install -r requirements.txt
```

### Public API failure

The tools return structured errors instead of crashing the whole agent. Retry the prompt after a moment.


