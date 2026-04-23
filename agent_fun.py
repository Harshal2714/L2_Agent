from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field, ValidationError, model_validator

DEFAULT_MODEL = os.getenv("WEEKEND_WIZARD_MODEL", "llama3.2")
DEFAULT_BACKEND = os.getenv("WEEKEND_WIZARD_BACKEND", "ollama").lower()
DEFAULT_MAX_STEPS = int(os.getenv("WEEKEND_WIZARD_MAX_STEPS", "6"))

COORDS_RE = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")
CITY_RE = re.compile(r"\b(?:in|for|around)\s+([A-Za-z][A-Za-z .'-]+?)(?:\s+at\s+\(|[.!?,]|$)", re.IGNORECASE)


@dataclass
class ToolObservation:
    name: str
    args: dict[str, Any]
    payload: Any


@dataclass
class TurnIntent:
    wants_plan: bool
    wants_weather: bool
    wants_books: bool
    wants_joke: bool
    wants_dog: bool
    wants_trivia: bool
    coords: tuple[float, float] | None
    city: str | None
    topic: str
    book_limit: int


class AgentDecision(BaseModel):
    action: str = Field(description="Either a tool name or 'final'.")
    args: dict[str, Any] = Field(default_factory=dict)
    answer: str | None = None

    @model_validator(mode="after")
    def _validate_answer(self) -> "AgentDecision":
        if self.action == "final" and not (self.answer or "").strip():
            raise ValueError("A final action must include a non-empty answer.")
        return self


class ReflectionVerdict(BaseModel):
    verdict: Literal["looks_good", "revise"]
    answer: str | None = None

    @model_validator(mode="after")
    def _validate_revision(self) -> "ReflectionVerdict":
        if self.verdict == "revise" and not (self.answer or "").strip():
            raise ValueError("A revise verdict must include a corrected answer.")
        return self


def safe_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


def format_final_answer_from_args(args: Any) -> str | None:
    if not isinstance(args, dict) or not args:
        return None

    lines: list[str] = []
    used_keys: set[str] = set()

    weather = args.get("weather")
    if weather:
        lines.append(str(weather))
        used_keys.add("weather")

    books = args.get("book_recommendations") or args.get("books")
    if books:
        if isinstance(books, list):
            lines.append("Book ideas: " + "; ".join(str(item) for item in books[:5]))
        else:
            lines.append(f"Book ideas: {books}")
        used_keys.update({"book_recommendations", "books"})

    joke = args.get("joke")
    if joke:
        lines.append(f"Joke: {joke}")
        used_keys.add("joke")

    dog = args.get("dog_image_url") or args.get("dog_url") or args.get("dog")
    if dog:
        lines.append(f"Dog pic: {dog}")
        used_keys.update({"dog_image_url", "dog_url", "dog"})

    for key, value in args.items():
        if key in used_keys or value in (None, "", [], {}):
            continue
        label = key.replace("_", " ").capitalize()
        if isinstance(value, list):
            lines.append(f"{label}: " + "; ".join(str(item) for item in value[:5]))
        else:
            lines.append(f"{label}: {value}")

    return "\n".join(lines) if lines else None


def parse_agent_decision(raw: str) -> AgentDecision:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Ollama returned non-JSON decision text: {raw}") from exc

    if not isinstance(payload, dict):
        raise RuntimeError(f"Ollama returned a non-object decision payload: {raw}")

    if payload.get("action") == "final" and not str(payload.get("answer") or "").strip():
        fallback_answer = format_final_answer_from_args(payload.get("args"))
        if fallback_answer:
            payload["answer"] = fallback_answer
            payload["args"] = {}

    try:
        return AgentDecision.model_validate(payload)
    except ValidationError as exc:
        raise RuntimeError(f"Ollama returned invalid decision JSON: {raw}") from exc


def parse_reflection_verdict(raw: str) -> ReflectionVerdict:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return ReflectionVerdict(verdict="looks_good")

    if not isinstance(payload, dict):
        return ReflectionVerdict(verdict="looks_good")

    if payload.get("verdict") == "revise" and not str(payload.get("answer") or "").strip():
        return ReflectionVerdict(verdict="looks_good")

    try:
        return ReflectionVerdict.model_validate(payload)
    except ValidationError:
        return ReflectionVerdict(verdict="looks_good")


def build_tool_catalog(tools: list[Any]) -> str:
    entries: list[str] = []
    for tool in tools:
        description = (tool.description or "No description provided.").strip()
        schema = safe_json(getattr(tool, "inputSchema", {}) or {})
        entries.append(f"- {tool.name}: {description} Input schema: {schema}")
    return "\n".join(entries)


def build_system_prompt(tool_catalog: str) -> str:
    return (
        "You are Weekend Wizard, a careful and upbeat weekend-planning CLI agent.\n"
        "You can call one MCP tool at a time. Return JSON only.\n"
        "Use tools when real data is needed. Never invent weather, books, jokes, trivia, or dog URLs.\n"
        "When coordinates are missing but the user names a city, use city_to_coords first.\n"
        "If a tool returns an SSL, certificate, network, or validation error, do not retry repeatedly. Explain the issue and finish.\n"
        "Only call tools that are necessary for the user request. Do not call books, jokes, dog photos, or trivia unless explicitly asked.\n"
        "When action is final, put the complete user-facing reply in answer and keep args empty.\n"
        "When you have enough information, finish with action='final' and a concise helpful answer.\n"
        "Tool catalog:\n"
        f"{tool_catalog}\n"
        "Response schema:\n"
        '{"action":"tool_name_or_final","args":{},"answer":"required only when action is final"}'
    )


def build_policy_messages(
    system_prompt: str,
    user_prompt: str,
    observations: list[ToolObservation],
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    for observation in observations:
        messages.append(
            {
                "role": "assistant",
                "content": safe_json({"action": observation.name, "args": observation.args}),
            }
        )
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Observation from tool {observation.name}:\n"
                    f"{safe_json(observation.payload)}"
                ),
            }
        )
    return messages


def extract_coords(prompt: str) -> tuple[float, float] | None:
    match = COORDS_RE.search(prompt)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def extract_city(prompt: str) -> str | None:
    match = CITY_RE.search(prompt)
    if not match:
        return None
    city = match.group(1).strip()
    return city or None


def extract_topic(prompt: str) -> str:
    patterns = [
        r"(?:\d+\s+)?books?(?:\s+ideas?)?\s+(?:about|on|for)\s+([^.,;]+)",
        r"with\s+(?:a|an)\s+([^.,;]+?)\s+theme",
        r"theme\s+(?:of|is)\s+([^.,;]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, prompt, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return "cozy weekend reads"


def extract_book_limit(prompt: str) -> int:
    match = re.search(r"(\d+)\s+book", prompt, flags=re.IGNORECASE)
    if not match:
        return 3
    return max(1, min(5, int(match.group(1))))


def detect_intent(prompt: str) -> TurnIntent:
    lower_prompt = prompt.lower()
    coords = extract_coords(prompt)
    wants_plan = any(token in lower_prompt for token in ("plan", "weekend", "itinerary", "saturday", "sunday"))
    wants_weather = any(token in lower_prompt for token in ("weather", "temperature", "forecast")) or bool(coords)
    wants_books = any(token in lower_prompt for token in ("book", "books", "read", "reading", "theme"))
    wants_trivia = "trivia" in lower_prompt
    wants_joke = "joke" in lower_prompt
    wants_dog = "dog" in lower_prompt

    return TurnIntent(
        wants_plan=wants_plan,
        wants_weather=wants_weather,
        wants_books=wants_books,
        wants_joke=wants_joke,
        wants_dog=wants_dog,
        wants_trivia=wants_trivia,
        coords=coords,
        city=extract_city(prompt),
        topic=extract_topic(prompt),
        book_limit=extract_book_limit(prompt),
    )


def allowed_tools_for_prompt(prompt: str) -> set[str]:
    intent = detect_intent(prompt)
    allowed: set[str] = set()

    if intent.wants_weather or (intent.wants_plan and (intent.coords or intent.city)):
        allowed.add("get_weather")
        if intent.city and not intent.coords:
            allowed.add("city_to_coords")

    if intent.wants_books:
        allowed.add("book_recs")
    if intent.wants_joke:
        allowed.add("random_joke")
    if intent.wants_dog:
        allowed.add("random_dog")
    if intent.wants_trivia:
        allowed.add("trivia")

    return allowed

def normalize_tool_result(result: Any) -> Any:
    structured = getattr(result, "structuredContent", None)
    payload: Any = structured

    if payload in (None, {}):
        chunks: list[Any] = []
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            if text is not None:
                try:
                    chunks.append(json.loads(text))
                except json.JSONDecodeError:
                    chunks.append(text)
                continue

            model_dump = getattr(item, "model_dump", None)
            chunks.append(model_dump() if callable(model_dump) else str(item))

        if not chunks:
            payload = {}
        elif len(chunks) == 1:
            payload = chunks[0]
        else:
            payload = {"content": chunks}

    if getattr(result, "isError", False):
        return payload if isinstance(payload, dict) and "error" in payload else {"error": payload}
    return payload

def build_tool_error_answer(action: str, payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None

    error_text = str(payload.get("error") or "")
    if not error_text:
        return None

    if "SSLError" in error_text or "CERTIFICATE_VERIFY_FAILED" in error_text:
        return (
            "I couldn't reach the public APIs because HTTPS certificate verification failed on this machine. "
            "Set WEEKEND_WIZARD_CA_BUNDLE to your company CA bundle and retry. "
            "For local testing only, you can set WEEKEND_WIZARD_INSECURE_SSL=1 before starting the agent."
        )

    if action == "get_weather" and "validation errors for get_weatherArguments" in error_text:
        return (
            "I couldn't fetch weather because valid coordinates were not available after the previous lookup failed. "
            "Fix the earlier geocoding/API issue and retry."
        )

    return None


class OllamaPolicy:
    def __init__(self, model: str) -> None:
        self.model = model
        try:
            from ollama import chat
        except ImportError as exc:
            raise RuntimeError(
                "The `ollama` package is not installed. Run `pip install -r requirements.txt` first."
            ) from exc
        self._chat = chat

    def _chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> str:
        try:
            response = self._chat(
                model=self.model,
                messages=messages,
                format=schema,
                options={"temperature": 0},
            )
        except Exception as exc:  # pragma: no cover - depends on local runtime
            raise RuntimeError(
                "Ollama request failed. Ensure the Ollama app/service is running and "
                f"the model '{self.model}' is pulled."
            ) from exc

        message = getattr(response, "message", None)
        if message is not None:
            return message.content
        return response["message"]["content"]

    def decide(self, messages: list[dict[str, str]]) -> AgentDecision:
        raw = self._chat_json(messages, AgentDecision.model_json_schema())
        return parse_agent_decision(raw)

    def reflect(
        self,
        user_prompt: str,
        observations: list[ToolObservation],
        draft_answer: str,
    ) -> ReflectionVerdict:
        tool_summary = [
            {"tool": observation.name, "args": observation.args, "payload": observation.payload}
            for observation in observations
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "Review the draft answer for missing requested items, unsupported claims, or obvious mistakes. "
                    "Return JSON only. Use verdict='looks_good' if the draft is fine. "
                    "Use verdict='revise' only if you also provide a corrected answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original request:\n{user_prompt}\n\n"
                    f"Tool observations:\n{safe_json(tool_summary)}\n\n"
                    f"Draft answer:\n{draft_answer}"
                ),
            },
        ]
        raw = self._chat_json(messages, ReflectionVerdict.model_json_schema())
        return parse_reflection_verdict(raw)


class ScriptedPolicy:
    def decide(self, messages: list[dict[str, str]]) -> AgentDecision:
        prompt, observations = extract_prompt_and_observations(messages)
        intent = detect_intent(prompt)

        if intent.wants_weather and not intent.coords and intent.city and "city_to_coords" not in observations:
            return AgentDecision(action="city_to_coords", args={"city": intent.city, "limit": 1})

        coords = intent.coords
        if not coords and "city_to_coords" in observations:
            matches = (observations["city_to_coords"] or {}).get("matches") or []
            if matches:
                first = matches[0]
                latitude = first.get("latitude")
                longitude = first.get("longitude")
                if latitude is not None and longitude is not None:
                    coords = float(latitude), float(longitude)

        if intent.wants_weather and coords and "get_weather" not in observations:
            return AgentDecision(action="get_weather", args={"latitude": coords[0], "longitude": coords[1]})

        if intent.wants_books and "book_recs" not in observations:
            return AgentDecision(action="book_recs", args={"topic": intent.topic, "limit": intent.book_limit})

        if intent.wants_joke and "random_joke" not in observations:
            return AgentDecision(action="random_joke", args={})

        if intent.wants_dog and "random_dog" not in observations:
            return AgentDecision(action="random_dog", args={})

        if intent.wants_trivia and "trivia" not in observations:
            return AgentDecision(action="trivia", args={})

        answer = build_scripted_answer(prompt, intent, observations)
        return AgentDecision(action="final", answer=answer)

    def reflect(
        self,
        user_prompt: str,
        observations: list[ToolObservation],
        draft_answer: str,
    ) -> ReflectionVerdict:
        prompt_intent = detect_intent(user_prompt)
        observation_map = {item.name: item.payload for item in observations}
        corrected = build_scripted_answer(user_prompt, prompt_intent, observation_map)
        if corrected.strip() == draft_answer.strip():
            return ReflectionVerdict(verdict="looks_good")
        return ReflectionVerdict(verdict="revise", answer=corrected)


def extract_prompt_and_observations(messages: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
    prompt = ""
    observations: dict[str, Any] = {}
    for message in messages:
        content = message["content"]
        if message["role"] == "user" and not content.startswith("Observation from tool "):
            prompt = content
        elif message["role"] == "user" and content.startswith("Observation from tool "):
            header, _, payload_text = content.partition(":\n")
            tool_name = header.removeprefix("Observation from tool ").strip()
            try:
                observations[tool_name] = json.loads(payload_text)
            except json.JSONDecodeError:
                observations[tool_name] = payload_text
    return prompt, observations


def weather_sentence(payload: dict[str, Any]) -> str:
    if payload.get("error"):
        return f"Weather data was unavailable ({payload['error']})."

    summary = payload.get("summary", "unknown conditions")
    temperature = payload.get("temperature")
    unit = payload.get("temperature_unit", "C")
    wind_speed = payload.get("wind_speed")
    wind_unit = payload.get("wind_speed_unit", "km/h")
    if temperature is None:
        return "Weather data was unavailable."
    return (
        f"It is {temperature}{unit} with {summary.lower()} right now"
        + (f" and wind around {wind_speed}{wind_unit}." if wind_speed is not None else ".")
    )


def choose_activity_from_weather(payload: dict[str, Any]) -> str:
    if payload.get("error"):
        return "Start with a low-pressure plan like coffee, a bookstore browse, or a relaxed movie break."

    summary = str(payload.get("summary", "")).lower()
    temperature = payload.get("temperature")
    if "rain" in summary or "storm" in summary or "snow" in summary:
        return "Lean indoor: coffee, a bookstore stop, and a cozy reading block will fit the weather best."
    if isinstance(temperature, (int, float)) and temperature >= 28:
        return "Go out early or late: a short walk, brunch, and a cool indoor stop will feel better than midday plans."
    if isinstance(temperature, (int, float)) and temperature <= 10:
        return "Keep it cozy: cafe time, a museum or bookstore, and a calm evening indoors make the most sense."
    return "A balanced day works well: start with a walk, take a reading break, and keep the evening easy."


def format_books(payload: dict[str, Any]) -> str:
    if payload.get("error"):
        return f"Book recommendations were unavailable ({payload['error']})."

    results = payload.get("results") or []
    if not results:
        return "No book picks came back."

    picks: list[str] = []
    for book in results[:3]:
        title = book.get("title", "Unknown title")
        author = book.get("author", "Unknown author")
        year = book.get("year")
        suffix = f" ({year})" if year else ""
        picks.append(f"{title} by {author}{suffix}")
    return "Reading picks: " + "; ".join(picks) + "."


def format_trivia(payload: dict[str, Any]) -> str:
    if payload.get("error"):
        return f"Trivia was unavailable ({payload['error']})."

    choices = payload.get("choices") or []
    question = payload.get("question", "No question returned.")
    if not choices:
        return question
    return f"Bonus trivia: {question} Choices: {', '.join(str(choice) for choice in choices)}."


def build_scripted_answer(prompt: str, intent: TurnIntent, observations: dict[str, Any]) -> str:
    weather = observations.get("get_weather", {})
    books = observations.get("book_recs", {})
    joke = observations.get("random_joke", {})
    dog = observations.get("random_dog", {})
    trivia_payload = observations.get("trivia", {})

    if intent.wants_trivia and not any(
        [intent.wants_plan, intent.wants_weather, intent.wants_books, intent.wants_joke, intent.wants_dog]
    ):
        return format_trivia(trivia_payload)

    if intent.wants_weather and not intent.wants_plan and not any(
        [intent.wants_books, intent.wants_joke, intent.wants_dog, intent.wants_trivia]
    ):
        return weather_sentence(weather)

    lines: list[str] = []
    if intent.wants_plan:
        lines.append("Here is a relaxed weekend outline.")
        if intent.wants_weather:
            lines.append(weather_sentence(weather))
            lines.append(choose_activity_from_weather(weather))

    if intent.wants_books:
        lines.append(format_books(books))

    if intent.wants_joke:
        if joke.get("error"):
            lines.append(f"Joke unavailable ({joke['error']}).")
        elif joke.get("joke"):
            lines.append(f"Joke break: {joke['joke']}")

    if intent.wants_dog:
        if dog.get("error"):
            lines.append(f"Dog photo unavailable ({dog['error']}).")
        elif dog.get("image_url"):
            lines.append(f"Dog vibes: {dog['image_url']}")

    if intent.wants_trivia:
        lines.append(format_trivia(trivia_payload))

    if not lines:
        lines.append(
            "I can help with weather, books, jokes, dog photos, and trivia. "
            "Try a prompt like: Plan a cozy Saturday in New York at (40.7128, -74.0060)."
        )

    return "\n".join(lines)


def create_policy(name: str, model: str) -> OllamaPolicy | ScriptedPolicy:
    if name == "ollama":
        return OllamaPolicy(model=model)
    if name == "scripted":
        return ScriptedPolicy()
    raise ValueError(f"Unsupported backend: {name}")


async def run_turn(
    session: ClientSession,
    tool_index: dict[str, Any],
    policy: OllamaPolicy | ScriptedPolicy,
    user_prompt: str,
    max_steps: int,
    verbose: bool,
) -> str:
    tool_catalog = build_tool_catalog(list(tool_index.values()))
    system_prompt = build_system_prompt(tool_catalog)
    allowed_tools = allowed_tools_for_prompt(user_prompt)
    if allowed_tools:
        system_prompt += (
            "\nFor this request, only call these tools if needed: "
            + ", ".join(sorted(allowed_tools))
            + ". Do not call any other tool."
        )
    else:
        system_prompt += "\nFor this request, do not call any tool unless the user explicitly asks for it."
    observations: list[ToolObservation] = []

    for _ in range(max_steps):
        messages = build_policy_messages(system_prompt, user_prompt, observations)
        try:
            decision = policy.decide(messages)
        except RuntimeError:
            return "I couldn't parse the model's decision cleanly on this turn. Please retry the prompt."

        if decision.action == "final":
            final_answer = decision.answer or ""
            try:
                reflection = policy.reflect(user_prompt, observations, final_answer)
            except RuntimeError:
                reflection = ReflectionVerdict(verdict="looks_good")
            if reflection.verdict == "revise" and reflection.answer:
                final_answer = reflection.answer
            return final_answer

        if decision.action not in tool_index:
            observations.append(
                ToolObservation(
                    name=decision.action,
                    args=decision.args,
                    payload={"error": f"Unknown tool '{decision.action}'."},
                )
            )
            continue

        if decision.action not in allowed_tools:
            allowed_display = ", ".join(sorted(allowed_tools)) if allowed_tools else "none"
            observations.append(
                ToolObservation(
                    name=decision.action,
                    args=decision.args,
                    payload={
                        "error": (
                            f"Tool '{decision.action}' was not requested for this prompt. "
                            f"Allowed tools for this turn: {allowed_display}."
                        )
                    },
                )
            )
            continue

        if decision.action == "get_weather" and (
            decision.args.get("latitude") is None or decision.args.get("longitude") is None
        ):
            return (
                "I couldn't fetch weather because valid coordinates were not available. "
                "If you're on a corporate network, set WEEKEND_WIZARD_CA_BUNDLE or, for local testing only, "
                "WEEKEND_WIZARD_INSECURE_SSL=1 and retry."
            )

        if verbose:
            print(f"\nTool -> {decision.action}({safe_json(decision.args)})")
        result = await session.call_tool(decision.action, decision.args)
        payload = normalize_tool_result(result)
        if verbose:
            print(f"Tool <- {safe_json(payload)}")
        observations.append(ToolObservation(name=decision.action, args=decision.args, payload=payload))

        direct_error_answer = build_tool_error_answer(decision.action, payload)
        if direct_error_answer:
            return direct_error_answer

    return (
        "I hit the safety step limit before finishing. "
        "Please try a simpler prompt or increase --max-steps."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Weekend Wizard MCP agent")
    parser.add_argument(
        "--server",
        default=str(Path(__file__).with_name("server_fun.py")),
        help="Path to the MCP server script.",
    )
    parser.add_argument(
        "--backend",
        choices=("ollama", "scripted"),
        default=DEFAULT_BACKEND,
        help="LLM backend. 'ollama' is the primary mode; 'scripted' is a deterministic fallback.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Ollama model name to use in ollama mode.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="Maximum agent steps before the turn stops.",
    )
    parser.add_argument(
        "--prompt",
        help="Optional one-shot prompt. If omitted, the agent starts in interactive mode.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show per-tool call traces in the console.",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    policy = create_policy(args.backend, args.model)
    server_path = str(Path(args.server).resolve())

    async with AsyncExitStack() as exit_stack:
        stdio = await exit_stack.enter_async_context(
            stdio_client(
                StdioServerParameters(
                    command=sys.executable,
                    args=[server_path],
                    env=dict(os.environ),
                )
            )
        )
        read_stream, write_stream = stdio
        session = await exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()

        tools = (await session.list_tools()).tools
        tool_index = {tool.name: tool for tool in tools}
        print("Connected tools:", ", ".join(sorted(tool_index)))
        print(f"Backend: {args.backend}" + (f" ({args.model})" if args.backend == "ollama" else ""))

        if args.prompt:
            answer = await run_turn(session, tool_index, policy, args.prompt, args.max_steps, args.verbose)
            print(f"\nAgent: {answer}")
            return

        while True:
            user_prompt = input("\nYou: ").strip()
            if not user_prompt or user_prompt.lower() in {"exit", "quit"}:
                break
            answer = await run_turn(session, tool_index, policy, user_prompt, args.max_steps, args.verbose)
            print(f"\nAgent: {answer}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExiting.")
    except RuntimeError as exc:
        print(f"\nRuntime error: {exc}")
        raise SystemExit(1) from exc






