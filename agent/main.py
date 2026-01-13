import argparse
import json
import os
from typing import Any, Dict, List

from dotenv import load_dotenv

from agent.agent import Agent, AgentConfig
from agent.llm import LLMClient
from agent.logger import RunLogger
from browser.controller import BrowserConfig, BrowserController


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip() not in ("0", "false", "False", "")


def _print_table(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    headers = sorted({key for row in rows for key in row.keys()})
    col_widths = {h: len(h) for h in headers}
    for row in rows:
        for h in headers:
            col_widths[h] = max(col_widths[h], len(str(row.get(h, ""))))
    header_line = " | ".join(h.ljust(col_widths[h]) for h in headers)
    sep_line = "-+-".join("-" * col_widths[h] for h in headers)
    print(header_line)
    print(sep_line)
    for row in rows:
        line = " | ".join(str(row.get(h, "")).ljust(col_widths[h]) for h in headers)
        print(line)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Browser AI Agent")
    parser.add_argument("task", type=str, help="Task to execute in the browser")
    parser.add_argument("--headed", action="store_true", help="Show browser window")
    parser.add_argument("--max-steps", type=int, default=int(os.getenv("MAX_STEPS", "40")))
    parser.add_argument("--fast", action="store_true", help="Enable fast mode")
    args = parser.parse_args()

    fast_mode = args.fast or _bool_env("FAST_MODE", False)
    headless = not args.headed and _bool_env("HEADLESS", True)

    browser_config = BrowserConfig(
        headless=headless,
        slow_mo=0 if fast_mode else 50,
        action_timeout_ms=6000 if fast_mode else 9000,
        nav_timeout_ms=12000 if fast_mode else 18000,
        max_elements=30 if fast_mode else 40,
        text_limit=2500 if fast_mode else 3500,
    )
    agent_config = AgentConfig(
        max_steps=args.max_steps,
        max_runtime_sec=int(os.getenv("MAX_RUNTIME_SEC", "300")),
        retry_count=2,
        memory_every=8 if fast_mode else 5,
        fast_mode=fast_mode,
    )

    logger = RunLogger()
    llm = LLMClient(fast_mode=fast_mode)
    browser = BrowserController(browser_config)

    browser.start()
    try:
        agent = Agent(args.task, llm, browser, logger, agent_config)
        state = agent.run()
    finally:
        browser.close()

    summary = {
        "goal": state.goal,
        "status": "ask_user" if state.ask_user else ("done" if state.done else "stopped"),
        "result": state.result,
        "ask_user": state.ask_user,
        "data": state.data,
        "notes": state.notes,
        "steps": len(state.steps),
    }
    logger.save_summary(summary)

    print("\nResult:")
    if state.ask_user:
        print(f"Need input: {state.ask_user}")
    else:
        print(state.result or "Done.")
    if state.data:
        print("\nData:")
        _print_table(state.data)
        print("\nData (json):")
        print(json.dumps(state.data, ensure_ascii=True, indent=2))
    print(f"\nArtifacts: {logger.paths.run_dir}")


if __name__ == "__main__":
    main()
