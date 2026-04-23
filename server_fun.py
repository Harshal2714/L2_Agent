from __future__ import annotations

import html
import logging
import os
import random
import time
from typing import Any

import requests
from mcp.server.fastmcp import FastMCP

logging.getLogger("mcp").setLevel(logging.WARNING)
logging.getLogger("mcp.server").setLevel(logging.WARNING)

mcp = FastMCP("WeekendWizardTools")

DEFAULT_TIMEOUT_SECONDS = 20
DEFAULT_RETRIES = 2
USER_AGENT = "WeekendWizard/1.0"
CA_BUNDLE_PATH = os.getenv("WEEKEND_WIZARD_CA_BUNDLE")
INSECURE_SSL = os.getenv("WEEKEND_WIZARD_INSECURE_SSL", "").strip().lower() in {"1", "true", "yes"}
VERIFY_SETTING: bool | str = CA_BUNDLE_PATH if CA_BUNDLE_PATH else not INSECURE_SSL

if INSECURE_SSL:
    requests.packages.urllib3.disable_warnings()  # type: ignore[attr-defined]

WEATHER_CODE_LABELS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def _clamp(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, value))


def _error(message: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"error": message}
    payload.update(extra)
    return payload


def _has_error(payload: dict[str, Any]) -> bool:
    return bool(payload.get("error"))


def _get_json(url: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
    last_error: Exception | None = None

    for attempt in range(1, DEFAULT_RETRIES + 1):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=DEFAULT_TIMEOUT_SECONDS,
                verify=VERIFY_SETTING,
                headers={
                    "Accept": "application/json",
                    "User-Agent": USER_AGENT,
                },
            )
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict):
                return payload
            return {"result": payload}
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt < DEFAULT_RETRIES:
                time.sleep(0.6 * attempt)

    return _error(f"{type(last_error).__name__}: {last_error}")


@mcp.tool()
def city_to_coords(city: str, limit: int = 3) -> dict[str, Any]:
    """Resolve a city name to latitude and longitude via Open-Meteo geocoding."""
    payload = _get_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={
            "name": city,
            "count": _clamp(limit, 1, 5),
            "language": "en",
            "format": "json",
        },
    )
    if _has_error(payload):
        return payload

    results = payload.get("results") or []
    matches: list[dict[str, Any]] = []
    for result in results:
        matches.append(
            {
                "name": result.get("name"),
                "country": result.get("country"),
                "admin1": result.get("admin1"),
                "latitude": result.get("latitude"),
                "longitude": result.get("longitude"),
            }
        )

    if not matches:
        return _error(f"No coordinates found for city '{city}'.", city=city)

    return {"city": city, "matches": matches}


@mcp.tool()
def get_weather(latitude: float, longitude: float) -> dict[str, Any]:
    """Current weather at coordinates via Open-Meteo."""
    payload = _get_json(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,weather_code,wind_speed_10m",
            "timezone": "auto",
        },
    )
    if _has_error(payload):
        return payload

    current = payload.get("current") or {}
    current_units = payload.get("current_units") or {}
    if not current:
        return _error("Weather API returned no current conditions.")

    weather_code = current.get("weather_code")
    return {
        "latitude": latitude,
        "longitude": longitude,
        "temperature": current.get("temperature_2m"),
        "temperature_unit": current_units.get("temperature_2m", "C"),
        "wind_speed": current.get("wind_speed_10m"),
        "wind_speed_unit": current_units.get("wind_speed_10m", "km/h"),
        "weather_code": weather_code,
        "summary": WEATHER_CODE_LABELS.get(weather_code, "Unknown weather"),
    }


@mcp.tool()
def book_recs(topic: str, limit: int = 5) -> dict[str, Any]:
    """Simple book suggestions for a topic via Open Library search."""
    payload = _get_json(
        "https://openlibrary.org/search.json",
        params={"q": topic, "limit": _clamp(limit, 1, 10)},
    )
    if _has_error(payload):
        return payload

    docs = payload.get("docs") or []
    picks: list[dict[str, Any]] = []
    for doc in docs:
        title = doc.get("title")
        if not title:
            continue

        work_key = doc.get("key")
        picks.append(
            {
                "title": title,
                "author": (doc.get("author_name") or ["Unknown"])[0],
                "year": doc.get("first_publish_year"),
                "work_key": work_key,
                "work_url": f"https://openlibrary.org{work_key}" if work_key else None,
            }
        )

    if not picks:
        return _error(f"No books found for topic '{topic}'.", topic=topic)

    return {"topic": topic, "results": picks[: _clamp(limit, 1, 10)]}


@mcp.tool()
def random_joke() -> dict[str, Any]:
    """Return a safe, single-line joke via JokeAPI."""
    payload = _get_json("https://v2.jokeapi.dev/joke/Any?type=single&safe-mode")
    if _has_error(payload):
        return payload

    joke_text = payload.get("joke")
    if not joke_text:
        return _error("Joke API returned no joke.")

    return {"joke": joke_text}


@mcp.tool()
def random_dog() -> dict[str, Any]:
    """Return a random dog image URL via Dog CEO."""
    payload = _get_json("https://dog.ceo/api/breeds/image/random")
    if _has_error(payload):
        return payload

    image_url = payload.get("message")
    if not image_url:
        return _error("Dog API returned no image URL.")

    return {"image_url": image_url, "status": payload.get("status", "success")}


@mcp.tool()
def trivia() -> dict[str, Any]:
    """Return one multiple-choice trivia question via Open Trivia DB."""
    payload = _get_json("https://opentdb.com/api.php?amount=1&type=multiple")
    if _has_error(payload):
        return payload

    results = payload.get("results") or []
    if not results:
        return _error("Trivia API returned no questions.")

    question = results[0]
    correct_answer = html.unescape(question.get("correct_answer", ""))
    choices = [correct_answer, *[html.unescape(item) for item in question.get("incorrect_answers", [])]]
    random.shuffle(choices)

    return {
        "category": html.unescape(question.get("category", "Trivia")),
        "question": html.unescape(question.get("question", "")),
        "choices": choices,
        "answer": correct_answer,
    }


if __name__ == "__main__":
    mcp.run()
