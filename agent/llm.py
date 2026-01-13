import os
from typing import Any, Dict, List, Optional

from openai import OpenAI


class LLMClient:
    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        fast_mode: bool = False,
    ) -> None:
        self.model = model or os.getenv("OPENAI_MODEL")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv(
            "OPENAI_API_KEY"
        )
        if not self.model:
            raise ValueError("OPENAI_MODEL is required")
        if not self.base_url:
            raise ValueError("OPENAI_BASE_URL is required")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY or OPENAI_API_KEY is required")
        self.fast_mode = fast_mode
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            default_headers={
                "HTTP-Referer": "http://localhost",
                "X-Title": "browser-agent",
            },
        )

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = "auto",
        temperature: float = 0.2,
        max_tokens: int = 600,
    ):
        if self.fast_mode:
            temperature = min(temperature, 0.2)
            max_tokens = min(max_tokens, 400)
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        return self.client.chat.completions.create(**kwargs)
