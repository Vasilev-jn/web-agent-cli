import json
import re
import time
from urllib.parse import urljoin
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from agent.llm import LLMClient
from agent.prompts import load_prompt
from browser.controller import BrowserController


@dataclass
class AgentConfig:
    max_steps: int = 40
    max_runtime_sec: int = 300
    retry_count: int = 2
    memory_every: int = 5
    fast_mode: bool = False


@dataclass
class AgentState:
    goal: str
    plan: List[str] = field(default_factory=list)
    memory_summary: str = ""
    data: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    last_actions: List[Tuple[str, str]] = field(default_factory=list)
    last_input_field: Optional[str] = None
    typed_fields: Dict[str, str] = field(default_factory=dict)
    done: bool = False
    ask_user: Optional[str] = None
    result: Optional[str] = None


class Agent:
    def __init__(
        self,
        goal: str,
        llm: LLMClient,
        browser: BrowserController,
        logger,
        config: AgentConfig,
    ) -> None:
        self.state = AgentState(goal=goal)
        self.llm = llm
        self.browser = browser
        self.logger = logger
        self.config = config
        self.system_prompt = load_prompt("system.md")
        self.plan_prompt = load_prompt("planner.md")
        self.self_check_prompt = load_prompt("self_check.md")
        self.summarize_prompt = load_prompt("summarize.md")

    def run(self) -> AgentState:
        start = time.time()
        observation = self.browser.get_observation()
        self.state.plan = self._make_plan(observation)
        for step_index in range(1, self.config.max_steps + 1):
            if time.time() - start > self.config.max_runtime_sec:
                self.state.result = "Stopped: max runtime exceeded."
                break
            if self.state.done or self.state.ask_user:
                break
            observation = self.browser.get_observation()
            action = self._decide_next_action(observation)
            action = self._maybe_enrich_find_input(action)
            action = self._maybe_force_find_input(action, observation)
            action = self._maybe_use_last_input_field(action, observation)
            action = self._maybe_avoid_contact_field(action)
            action = self._maybe_combine_typed_text(action)
            action = self._maybe_skip_missing_consent(action, observation)
            step_record = {
                "step": step_index,
                "action": action.get("name"),
                "args": action.get("arguments"),
                "timestamp": time.time(),
            }
            tool_result, error = self._execute_action(action, step_index)
            post_observation = self.browser.get_observation()
            if action.get("name") == "find_input" and isinstance(tool_result, dict):
                field = (tool_result.get("field") or "").strip()
                self.state.last_input_field = field or None
            if action.get("name") in ("open_url", "click") and (
                post_observation.get("url") != observation.get("url")
            ):
                self.state.last_input_field = None
                self.state.typed_fields = {}
            if action.get("name") == "type" and error is None:
                args = action.get("arguments") or {}
                field = (args.get("field") or "").strip()
                text = (args.get("text") or "").strip()
                if field and text:
                    self.state.typed_fields[field] = text
            step_record["ok"] = error is None
            step_record["error"] = error
            step_record["tool_result"] = tool_result
            step_record["url"] = observation.get("url")
            self.state.steps.append(step_record)
            self.logger.log_step(step_record)

            self._update_recent_actions(action)
            self._maybe_autostore_links(action, tool_result, post_observation)
            self._maybe_summarize(step_index, post_observation)
            if self._detect_loop():
                self.state.ask_user = (
                    "I am repeating the same action. Please clarify the goal or suggest a new path."
                )
                break

            if self._should_self_check(step_index, error):
                self._self_check(step_index, post_observation)

        if not self.state.result and not self.state.ask_user:
            self.state.result = "Stopped: max steps reached."
        return self.state

    def _decide_next_action(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": self._format_context(observation),
            },
        ]
        response = self.llm.chat(
            messages=messages,
            tools=self._tool_schema(),
            tool_choice="auto",
            temperature=0.2,
            max_tokens=700,
        )
        message = response.choices[0].message
        if message.tool_calls:
            call = message.tool_calls[0]
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            return {
                "name": call.function.name,
                "arguments": arguments,
            }
        content = (message.content or "").strip()
        if content.startswith("{"):
            try:
                parsed = json.loads(content)
                name = parsed.get("tool") or parsed.get("name")
                arguments = parsed.get("args") or parsed.get("arguments") or {}
                if name:
                    return {"name": name, "arguments": arguments}
            except json.JSONDecodeError:
                pass
        return {"name": "finish", "arguments": {"result": content}}

    def _execute_action(self, action: Dict[str, Any], step_index: int):
        name = action.get("name")
        args = action.get("arguments") or {}
        for attempt in range(self.config.retry_count + 1):
            try:
                if name == "open_url":
                    self.browser.open_url(args["url"])
                    self._after_action(step_index, "open_url")
                    return "ok", None
                if name == "click":
                    self.browser.click(args["target"])
                    self._after_action(step_index, "click")
                    return "ok", None
                if name == "type":
                    self.browser.type(args["field"], args["text"], args.get("submit", False))
                    self._after_action(step_index, "type")
                    return "ok", None
                if name == "scroll":
                    self.browser.scroll(args.get("direction", "down"), args.get("amount", 800))
                    self._after_action(step_index, "scroll")
                    return "ok", None
                if name == "wait":
                    self.browser.wait(args.get("seconds"), args.get("target"))
                    self._after_action(step_index, "wait")
                    return "ok", None
                if name == "extract_text":
                    text = self.browser.extract_text(args["target"])
                    return text[:2000], None
                if name == "extract_links":
                    links = self.browser.extract_links(
                        limit=int(args.get("limit", 20)),
                        query=args.get("query"),
                    )
                    return links, None
                if name == "find_input":
                    keywords = args.get("keywords") or []
                    if isinstance(keywords, str):
                        keywords = [keywords]
                    result = self.browser.find_input(list(keywords))
                    return result, None
                if name == "screenshot":
                    path = self.logger.screenshot_path(step_index, args.get("label", "shot"))
                    self.browser.screenshot(path)
                    return path, None
                if name == "remember":
                    items = args.get("items") or []
                    if isinstance(items, dict):
                        items = [items]
                    note = args.get("note")
                    if items:
                        self.state.data.extend(items)
                    if note:
                        self.state.notes.append(str(note))
                    return "stored", None
                if name == "finish":
                    self.state.result = args.get("result") or "Done."
                    data = args.get("data")
                    if isinstance(data, dict):
                        data = [data]
                    if data:
                        self.state.data.extend(data)
                    self.state.done = True
                    return "done", None
                if name == "ask_user":
                    desired = self._extract_goal_count() or 5
                    if self._goal_wants_only_links() and len(self.state.data) >= desired:
                        self.state.done = True
                        if not self.state.result:
                            self.state.result = f"Collected {len(self.state.data)} links."
                        return "done", None
                    self.state.ask_user = args.get("question") or "Need clarification."
                    return "ask_user", None
                return None, f"Unknown tool: {name}"
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                if attempt >= self.config.retry_count:
                    return None, error
                time.sleep(0.5)

    def _after_action(self, step_index: int, label: str) -> None:
        path = self.logger.screenshot_path(step_index, label)
        try:
            self.browser.screenshot(path)
        except Exception:
            pass

    def _self_check(self, step_index: int, observation: Dict[str, Any]) -> None:
        messages = [
            {"role": "system", "content": self.self_check_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "goal": self.state.goal,
                        "plan": self.state.plan,
                        "last_step": self.state.steps[-1] if self.state.steps else None,
                        "observation": self._compact_observation(observation),
                        "memory": self.state.memory_summary,
                    },
                    ensure_ascii=True,
                ),
            },
        ]
        response = self.llm.chat(
            messages=messages,
            tools=None,
            tool_choice=None,
            temperature=0.0,
            max_tokens=200,
        )
        content = (response.choices[0].message.content or "").strip()
        verdict = self._parse_json(content)
        if not isinstance(verdict, dict):
            verdict = {"status": "continue", "reason": "parse_error", "confidence": 0}
        self.logger.log_step(
            {
                "step": step_index,
                "self_check": verdict,
            }
        )
        if verdict.get("status") == "done":
            self.state.done = True
            if not self.state.result:
                self.state.result = "Goal appears complete."
        if verdict.get("status") == "ask_user":
            self.state.ask_user = verdict.get("question") or "Need clarification."

    def _make_plan(self, observation: Dict[str, Any]) -> List[str]:
        messages = [
            {"role": "system", "content": self.plan_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "goal": self.state.goal,
                        "observation": self._compact_observation(observation),
                    },
                    ensure_ascii=True,
                ),
            },
        ]
        response = self.llm.chat(
            messages=messages,
            tools=None,
            tool_choice=None,
            temperature=0.1,
            max_tokens=300,
        )
        content = (response.choices[0].message.content or "").strip()
        plan = []
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            plan.append(stripped.lstrip("0123456789. ").strip())
        self.logger.log_step({"step": 0, "plan": plan})
        return plan

    def _maybe_summarize(self, step_index: int, observation: Dict[str, Any]) -> None:
        if step_index % self.config.memory_every != 0:
            return
        messages = [
            {"role": "system", "content": self.summarize_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "goal": self.state.goal,
                        "plan": self.state.plan,
                        "data": self.state.data,
                        "notes": self.state.notes[-5:],
                        "last_steps": self.state.steps[-5:],
                        "observation": self._compact_observation(observation),
                    },
                    ensure_ascii=True,
                ),
            },
        ]
        response = self.llm.chat(
            messages=messages,
            tools=None,
            tool_choice=None,
            temperature=0.0,
            max_tokens=200,
        )
        content = (response.choices[0].message.content or "").strip()
        parsed = self._parse_json(content)
        if isinstance(parsed, dict):
            summary = str(parsed.get("summary", ""))[:400]
        else:
            summary = self._strip_code_fence(content)[:400]
        self.state.memory_summary = summary
        self.logger.log_step({"step": step_index, "memory_summary": summary})

    def _format_context(self, observation: Dict[str, Any]) -> str:
        recent_steps = self.state.steps[-5:]
        ctx = {
            "goal": self.state.goal,
            "plan": self.state.plan,
            "memory_summary": self.state.memory_summary,
            "recent_steps": recent_steps,
            "last_input_field": self.state.last_input_field,
            "observation": observation,
            "data_count": len(self.state.data),
        }
        return json.dumps(ctx, ensure_ascii=True)

    def _compact_observation(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "url": observation.get("url"),
            "title": observation.get("title"),
            "text": (observation.get("text") or "")[:1200],
            "elements": observation.get("elements", [])[:20],
        }

    def _update_recent_actions(self, action: Dict[str, Any]) -> None:
        name = action.get("name", "")
        args = json.dumps(action.get("arguments") or {}, ensure_ascii=True, sort_keys=True)
        self.state.last_actions.append((name, args))
        self.state.last_actions = self.state.last_actions[-8:]

    def _detect_loop(self) -> bool:
        if len(self.state.last_actions) < 6:
            return False
        last_three = self.state.last_actions[-3:]
        return len(set(last_three)) == 1

    def _tool_schema(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "open_url",
                    "description": "Open a URL in the browser.",
                    "parameters": {
                        "type": "object",
                        "properties": {"url": {"type": "string"}},
                        "required": ["url"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "click",
                    "description": "Click an element by visible text, label, role name, or CSS selector fallback.",
                    "parameters": {
                        "type": "object",
                        "properties": {"target": {"type": "string"}},
                        "required": ["target"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "type",
                    "description": "Type text into a field located by label/placeholder/role.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "field": {"type": "string"},
                            "text": {"type": "string"},
                            "submit": {"type": "boolean"},
                        },
                        "required": ["field", "text"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "scroll",
                    "description": "Scroll the page up or down. Amount is in pixels.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "direction": {"type": "string", "enum": ["up", "down"]},
                            "amount": {"type": "integer"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "wait",
                    "description": "Wait for a target to appear or for a fixed time.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "seconds": {"type": "number"},
                            "target": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "extract_text",
                    "description": "Extract text from a target element or the page.",
                    "parameters": {
                        "type": "object",
                        "properties": {"target": {"type": "string"}},
                        "required": ["target"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "extract_links",
                    "description": "Extract visible links (text + href). Optional query filters results.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "limit": {"type": "integer"},
                            "query": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_input",
                    "description": "Find a likely input field by keywords and return the best human-friendly field text or a CSS fallback.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "keywords": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["keywords"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "screenshot",
                    "description": "Take a screenshot and store it.",
                    "parameters": {
                        "type": "object",
                        "properties": {"label": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "remember",
                    "description": "Store extracted structured data or a note.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "items": {"type": "array", "items": {"type": "object"}},
                            "note": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "finish",
                    "description": "Finish the task with a result and optional data.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "result": {"type": "string"},
                            "data": {"type": "array", "items": {"type": "object"}},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ask_user",
                    "description": "Ask the user for required info.",
                    "parameters": {
                        "type": "object",
                        "properties": {"question": {"type": "string"}},
                    },
                },
            },
        ]

    def _maybe_enrich_find_input(self, action: Dict[str, Any]) -> Dict[str, Any]:
        if action.get("name") != "find_input":
            return action
        args = action.get("arguments") or {}
        keywords = args.get("keywords") or []
        if isinstance(keywords, str):
            keywords = [keywords]
        merged = []
        seen = set()
        for item in (keywords + self._build_search_keywords()):
            cleaned = str(item).strip()
            key = cleaned.lower()
            if not cleaned or key in seen:
                continue
            seen.add(key)
            merged.append(cleaned)
        args["keywords"] = merged
        action["arguments"] = args
        return action

    def _maybe_force_find_input(
        self, action: Dict[str, Any], observation: Dict[str, Any]
    ) -> Dict[str, Any]:
        if action.get("name") != "type":
            return action
        args = action.get("arguments") or {}
        field = (args.get("field") or "").strip().lower()
        generic = {
            "",
            "text",
            "search",
            "input",
            "field",
            "search field",
            "search input",
            "\u043f\u043e\u0438\u0441\u043a",
        }
        if not self.state.last_input_field and (
            field in generic or not self._field_matches_observation(field, observation)
        ):
            return {"name": "find_input", "arguments": {"keywords": self._build_search_keywords()}}
        return action

    def _maybe_use_last_input_field(
        self, action: Dict[str, Any], observation: Dict[str, Any]
    ) -> Dict[str, Any]:
        if action.get("name") != "type":
            return action
        last_field = self.state.last_input_field
        if not last_field:
            return action
        args = action.get("arguments") or {}
        field = (args.get("field") or "").strip()
        if not field:
            args["field"] = last_field
            action["arguments"] = args
            return action
        if not self._is_selector(field) and not self._field_matches_observation(field, observation):
            args["field"] = last_field
            action["arguments"] = args
        return action

    def _maybe_skip_missing_consent(
        self, action: Dict[str, Any], observation: Dict[str, Any]
    ) -> Dict[str, Any]:
        if action.get("name") != "click":
            return action
        target = (action.get("arguments") or {}).get("target", "")
        if not target:
            return action
        consent_labels = {
            "Accept",
            "I agree",
            "Agree",
            "OK",
            "Ok",
            "Okay",
            "Got it",
            "Close",
            "Dismiss",
            "Continue",
            "Allow",
            "Yes",
            "No thanks",
            "Not now",
            "Skip",
            "\u041f\u043e\u043d\u044f\u0442\u043d\u043e",
            "\u0417\u0430\u043a\u0440\u044b\u0442\u044c",
            "\u041f\u0440\u0438\u043d\u044f\u0442\u044c",
            "\u0421\u043e\u0433\u043b\u0430\u0441\u0435\u043d",
            "\u0421\u043e\u0433\u043b\u0430\u0441\u043d\u0430",
            "\u0425\u043e\u0440\u043e\u0448\u043e",
            "\u041d\u0435 \u0441\u0435\u0439\u0447\u0430\u0441",
            "\u041e\u0442\u043c\u0435\u043d\u0430",
        }
        if target not in consent_labels:
            return action
        if self._observation_has_text(observation, target):
            return action
        return {"name": "wait", "arguments": {"seconds": 0.2}}

    def _observation_has_text(self, observation: Dict[str, Any], needle: str) -> bool:
        needle_lower = needle.lower()
        for element in observation.get("elements", []):
            for key in ("text", "aria", "placeholder", "name", "id"):
                value = str(element.get(key) or "").lower()
                if needle_lower in value:
                    return True
        return False

    def _should_self_check(self, step_index: int, error: Optional[str]) -> bool:
        if not self.config.fast_mode:
            return True
        if error:
            return True
        return step_index % 2 == 0

    def _maybe_avoid_contact_field(self, action: Dict[str, Any]) -> Dict[str, Any]:
        if action.get("name") != "type":
            return action
        args = action.get("arguments") or {}
        field = (args.get("field") or "").lower()
        if not field:
            return action
        contact_tokens = (
            "email",
            "e-mail",
            "mail",
            "phone",
            "tel",
            "login",
            "password",
            "\u0442\u0435\u043b\u0435\u0444\u043e\u043d",
            "\u0442\u0435\u043b",
            "\u043f\u043e\u0447\u0442",
            "\u043b\u043e\u0433\u0438\u043d",
            "\u043f\u0430\u0440\u043e\u043b\u044c",
        )
        if any(token in field for token in contact_tokens):
            if self.state.last_input_field:
                args["field"] = self.state.last_input_field
                action["arguments"] = args
                return action
            return {"name": "find_input", "arguments": {"keywords": self._build_search_keywords()}}
        return action

    def _is_selector(self, field: str) -> bool:
        lowered = field.strip().lower()
        return (
            lowered.startswith("css=")
            or lowered.startswith("xpath=")
            or lowered.startswith("//")
            or lowered.startswith("#")
            or lowered.startswith(".")
            or "[" in lowered
        )

    def _field_matches_observation(self, field: str, observation: Dict[str, Any]) -> bool:
        if not field:
            return False
        needle = field.lower()
        for element in observation.get("elements", []):
            for key in ("text", "aria", "placeholder", "name", "id"):
                value = str(element.get(key) or "").lower()
                if needle and needle in value:
                    return True
        return False

    def _maybe_combine_typed_text(self, action: Dict[str, Any]) -> Dict[str, Any]:
        if action.get("name") != "type":
            return action
        args = action.get("arguments") or {}
        field = (args.get("field") or "").strip()
        text = (args.get("text") or "").strip()
        if not field or not text:
            return action
        prev = self._recent_type_text(field)
        if not prev:
            return action
        lower_text = text.lower()
        lower_prev = prev.lower()
        if lower_text in lower_prev or lower_prev in lower_text:
            return action
        if len(text) <= 24:
            args["text"] = f"{prev} {text}".strip()
            action["arguments"] = args
        return action

    def _recent_type_text(self, field: str) -> Optional[str]:
        for step in reversed(self.state.steps[-3:]):
            if step.get("action") != "type":
                continue
            args = step.get("args") or {}
            if (args.get("field") or "").strip() == field:
                return str(args.get("text") or "").strip()
        return self.state.typed_fields.get(field)

    def _has_tool(self, name: str) -> bool:
        for step in reversed(self.state.steps):
            if step.get("action") == name:
                return True
        return False

    def _build_search_keywords(self) -> List[str]:
        base = [
            "\u043f\u0440\u043e\u0444\u0435\u0441\u0441\u0438\u044f",
            "\u0432\u0430\u043a\u0430\u043d\u0441\u0438\u044f",
            "\u0434\u043e\u043b\u0436\u043d\u043e\u0441\u0442\u044c",
            "\u043f\u043e\u0438\u0441\u043a",
            "\u043a\u043b\u044e\u0447\u0435\u0432\u044b\u0435 \u0441\u043b\u043e\u0432\u0430",
            "job",
            "position",
            "vacancy",
            "role",
            "title",
            "keyword",
        ]
        goal = self.state.goal or ""
        phrases = re.findall(r"[\"'](.+?)[\"']", goal)
        keywords = base[:]
        for phrase in phrases:
            cleaned = phrase.strip()
            if 2 <= len(cleaned) <= 60:
                keywords.append(cleaned)
        latin_tokens = re.findall(r"[A-Za-z]{3,}", goal)
        if latin_tokens:
            keywords.append(" ".join(latin_tokens[:3]))
        return keywords

    def _maybe_autostore_links(
        self,
        action: Dict[str, Any],
        tool_result: Any,
        observation: Dict[str, Any],
    ) -> None:
        if action.get("name") != "extract_links":
            return
        if not isinstance(tool_result, list) or not tool_result:
            return
        wanted = self._extract_goal_count() or 5
        links = self._select_links(tool_result, observation.get("url"), wanted)
        if len(links) < wanted:
            try:
                extra_links = self.browser.extract_links(limit=max(60, wanted * 10))
                links = self._select_links(extra_links, observation.get("url"), wanted)
            except Exception:
                pass
        if not links:
            return
        if not self.state.data:
            self.state.data.extend(links[:wanted])
        else:
            existing = {item.get("url") for item in self.state.data if item.get("url")}
            for item in links:
                if item.get("url") in existing:
                    continue
                self.state.data.append(item)
                existing.add(item.get("url"))
                if len(self.state.data) >= wanted:
                    break
        if self._goal_wants_only_links() and len(self.state.data) >= wanted:
            self.state.result = f"Collected {len(self.state.data)} links."
            self.state.done = True

    def _select_links(
        self,
        links: List[Dict[str, str]],
        base_url: Optional[str],
        desired_count: int,
    ) -> List[Dict[str, str]]:
        picked = []
        strict_scored = []
        loose_scored = []
        any_scored = []
        seen = set()
        requires_data_engineer = self._goal_requires_data_engineer()
        wants_only_links = self._goal_wants_only_links()
        for item in links:
            text = (item.get("text") or "").strip()
            href = (item.get("href") or "").strip()
            if len(text) < 2:
                continue
            url = self._normalize_url(href, base_url)
            if not url:
                continue
            if not self._looks_like_detail_link(url):
                continue
            if url in seen:
                continue
            seen.add(url)
            any_scored.append((0, text or url, url))
            score = self._link_relevance_score(text, require_data_engineer=requires_data_engineer)
            if score >= 0:
                strict_scored.append((score, text, url))
                continue
            loose_score = self._link_relevance_score(text, require_data_engineer=False)
            if loose_score >= 0:
                loose_scored.append((loose_score, text, url))
        strict_scored.sort(key=lambda item: (-item[0], -len(item[1])))
        loose_scored.sort(key=lambda item: (-item[0], -len(item[1])))
        if requires_data_engineer:
            chosen = list(strict_scored)
            if len(chosen) < desired_count and loose_scored:
                chosen.extend(loose_scored)
            if len(chosen) < desired_count and wants_only_links and any_scored:
                chosen.extend(any_scored)
        else:
            chosen = strict_scored or loose_scored
            if not chosen and wants_only_links and any_scored:
                chosen = any_scored
        for _, text, url in chosen:
            picked.append({"title": text, "url": url})
        return picked

    def _goal_requires_data_engineer(self) -> bool:
        goal = (self.state.goal or "").lower()
        if "data engineer" in goal:
            return True
        return "data" in goal and "engineer" in goal

    def _goal_wants_junior(self) -> bool:
        goal = (self.state.goal or "").lower()
        return "junior" in goal or "\u043c\u043b\u0430\u0434" in goal

    def _link_relevance_score(self, title: str, require_data_engineer: bool) -> int:
        title_lower = title.lower()
        exclude_tokens = (
            "qa",
            "flutter",
            "ios",
            "android",
            "mobile",
            "frontend",
            "backend",
            "fullstack",
        )
        if any(token in title_lower for token in exclude_tokens):
            return -1
        if require_data_engineer:
            if "data" not in title_lower or "engineer" not in title_lower:
                return -1
        score = 0
        if "data engineer" in title_lower:
            score += 3
        if "data" in title_lower:
            score += 1
        if "engineer" in title_lower:
            score += 1
        if self._goal_wants_junior():
            if "junior" in title_lower or "\u043c\u043b\u0430\u0434" in title_lower:
                score += 1
        return score

    def _normalize_url(self, href: str, base_url: Optional[str]) -> Optional[str]:
        if not href:
            return None
        lowered = href.lower()
        if lowered.startswith("javascript:") or lowered.startswith("mailto:"):
            return None
        if base_url:
            return urljoin(base_url, href)
        return href

    def _looks_like_detail_link(self, url: str) -> bool:
        lowered = url.lower()
        exclude = (
            "vacancy_response",
            "login",
            "signup",
            "account",
            "resume",
            "employer",
            "article",
            "service",
            "services",
            "map",
            "feedback",
            "cookie",
            "search/vacancy",
        )
        if any(token in lowered for token in exclude):
            return False
        include = ("/vacancy/", "/job/", "/position/", "/career/")
        return any(token in lowered for token in include)

    def _goal_wants_only_links(self) -> bool:
        goal = (self.state.goal or "").lower()
        wants_links = ("\u0441\u0441\u044b\u043b\u043a" in goal) or ("link" in goal) or ("url" in goal)
        wants_more = any(
            token in goal
            for token in (
                "\u043a\u043e\u043c\u043f\u0430\u043d",
                "\u043d\u0430\u0437\u0432\u0430\u043d",
                "\u043e\u043f\u0438\u0441\u0430\u043d",
                "\u0437\u0430\u0440\u043f\u043b\u0430\u0442",
                "salary",
                "detail",
                "details",
                "\u043e\u043f\u0438\u0441\u0430\u043d\u0438\u0435",
                "\u0442\u0440\u0435\u0431\u043e\u0432\u0430\u043d",
                "skills",
                "\u043e\u0442\u043a\u0440\u043e\u0439",
                "\u043f\u0435\u0440\u0435\u0439\u0434\u0438",
                "open",
            )
        )
        return wants_links and not wants_more

    def _extract_goal_count(self) -> Optional[int]:
        goal = self.state.goal or ""
        match = re.search(r"(\d{1,2})", goal)
        if not match:
            return None
        try:
            return int(match.group(1))
        except ValueError:
            return None

    def _strip_code_fence(self, text: str) -> str:
        stripped = text.strip()
        if stripped.startswith("```"):
            parts = stripped.split("```")
            if len(parts) >= 3:
                return parts[1].strip()
        return stripped

    def _parse_json(self, text: str):
        cleaned = self._strip_code_fence(text)
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = cleaned[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                return None
        return None
