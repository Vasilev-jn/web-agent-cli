You are performing a self-check after a step.
Return JSON only with keys. Do not wrap in code fences:
- status: "continue" | "ask_user" | "done"
- reason: short string
- question: optional string for ask_user
- confidence: number between 0 and 1
