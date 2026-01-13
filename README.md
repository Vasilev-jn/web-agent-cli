# Web Browser AI Agent (CLI)

Goal: a tool-driven browser agent that takes a single-line task, plans, executes steps autonomously, and logs artifacts.

## Install
```
python -m venv .venv
.\\.venv\\Scripts\\activate
pip install -r requirements.txt
python -m playwright install
```

## Run
```
python -m agent "Find 3 Junior Data Engineer jobs in Moscow and output links"
```

## Demo
<video controls width="100%" src="test_video/demo1.mp4"></video>

If the player does not render on GitHub, use the direct link: [Demo video](test_video/demo1.mp4).

## Tests
```
python -m pytest
```

## API keys
Put credentials in a local `.env` file in the repo root (same folder as this README).
```
copy .env.example .env
```
Fill in `OPENROUTER_API_KEY` inside `.env`. This file is gitignored and must not be committed.

## What it does
- Uses a tool-based loop: LLM decides, browser tools execute.
- Planner + executor + self-check + memory summarization.
- Saves logs and screenshots under `runs/<timestamp>/`.

## Config
Env vars (via `.env` or environment):
- `OPENROUTER_API_KEY`
- `OPENAI_BASE_URL`
- `OPENAI_MODEL`
- `HEADLESS=1` (default) or `0`
- `FAST_MODE=1` (lower timeouts, smaller prompts)
- `MAX_STEPS=40`
- `MAX_RUNTIME_SEC=300`

## Artifacts
Each run creates:
- `runs/<timestamp>/log.jsonl`
- `runs/<timestamp>/summary.json`
- `runs/<timestamp>/screenshots/*.png`

## Notes
- The agent prefers visible text, roles, and labels over hardcoded selectors.
- It will ask for clarification only if it cannot continue safely.
