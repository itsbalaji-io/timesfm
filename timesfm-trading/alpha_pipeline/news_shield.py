"""Fail-safe news catalyst shield using SearXNG + FreeLLMAPI with disk caching."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

import requests

CACHE_PATH = Path("/root/timesfm-trading/alpha_pipeline/news_cache.json")
DOCKER_ENV_PATH = Path("/docker/tradingagents/.env")
DEFAULT_SEARXNG_URL = "http://127.0.0.1:8888"
DEFAULT_FREELLMAPI_URL = "http://127.0.0.1:3001/v1"

CACHE_TTL_SECONDS = 7200
CACHE_PRUNE_SECONDS = 86400
SEARXNG_TIMEOUT_SECONDS = 6
LLM_TIMEOUT_SECONDS = 12
VALID_VERDICTS = frozenset({"BULL_CATALYST", "BEAR_CATALYST", "NEWS_TRAP", "NEUTRAL"})


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Read key=value pairs from a dotenv file without external dependencies."""
    parsed: dict[str, str] = {}
    if not path.is_file():
        return parsed
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


def _resolve_api_key(env: dict[str, str]) -> str:
    """Resolve FreeLLMAPI key from env or fallback tradingagents dotenv."""
    key = (env.get("FREELLMAPI_KEY") or "").strip()
    if key:
        return key
    docker_env = _parse_dotenv(DOCKER_ENV_PATH)
    return (docker_env.get("OPENAI_COMPATIBLE_API_KEY") or "").strip()


def _load_cache(path: Path = CACHE_PATH) -> dict[str, dict[str, Any]]:
    """Load JSON disk cache safely, returning empty dict on missing or corrupt files."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_cache(cache: dict[str, dict[str, Any]], path: Path = CACHE_PATH) -> None:
    """Prune entries older than 24h and persist cache atomically."""
    now = time.time()
    pruned = {
        k: v
        for k, v in cache.items()
        if isinstance(v, dict)
        and isinstance(v.get("ts"), (int, float))
        and (now - float(v["ts"])) <= CACHE_PRUNE_SECONDS
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(pruned, ensure_ascii=True, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        pass


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Strip markdown fences if present and parse the first JSON object substring."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned, idx)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    raise ValueError("No JSON object found in LLM response")


def _fetch_headlines(symbol: str, searxng_url: str) -> list[str]:
    """Fetch up to 5 recent NSE stock news snippets from SearXNG."""
    url = f"{searxng_url.rstrip('/')}/search"
    params = {
        "q": f"{symbol} NSE stock news",
        "format": "json",
        "time_range": "day",
    }
    resp = requests.get(url, params=params, timeout=SEARXNG_TIMEOUT_SECONDS)
    resp.raise_for_status()
    payload = resp.json()
    results = payload.get("results") or []
    snippets: list[str] = []
    for item in results[:5]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        content = str(item.get("content") or "").strip()
        combined = f"{title}: {content}".strip(": ").strip()
        if combined:
            snippets.append(combined[:200])
    return snippets


def _classify_headlines(
    symbol: str,
    action: str,
    snippets: list[str],
    llm_url: str,
    api_key: str,
) -> tuple[str, str]:
    """Ask FreeLLMAPI to classify intraday news impact into a strict JSON verdict."""
    news_block = "\n".join(f"- {s}" for s in snippets)
    prompt = (
        f"You are an NSE intraday trading risk filter. Stock: {symbol}. Planned intraday action: {action}.\n"
        f"Today's news snippets:\n{news_block}\n\n"
        "Judge whether today's news creates a trap/adverse shock or a supportive catalyst for this intraday trade.\n"
        'Return STRICT JSON ONLY with no extra text: '
        '{"verdict": "BULL_CATALYST"|"BEAR_CATALYST"|"NEWS_TRAP"|"NEUTRAL", "reason": "short summary"}'
    )
    url = f"{llm_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": "auto:fastest",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 120,
        "temperature": 0,
    }
    resp = requests.post(url, headers=headers, json=body, timeout=LLM_TIMEOUT_SECONDS)
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    parsed = _extract_json_object(str(content))
    verdict = str(parsed.get("verdict") or "NEUTRAL").strip().upper()
    if verdict not in VALID_VERDICTS:
        verdict = "NEUTRAL"
    reason = str(parsed.get("reason") or "classified").strip()[:160]
    return verdict, reason


def check_news_catalyst(symbol: str, action: str, env: dict[str, str]) -> dict[str, Any]:
    """Check today's news for trap/catalyst signals with 2h disk cache and fail-open safety."""
    try:
        symbol_clean = symbol.strip().upper()
        action_clean = action.strip().upper()
        today = date.today().isoformat()
        cache_key = f"{today}:{symbol_clean}:{action_clean}"

        cache = _load_cache()
        entry = cache.get(cache_key)
        if isinstance(entry, dict):
            ts = entry.get("ts")
            cached_res = entry.get("result")
            if isinstance(ts, (int, float)) and (time.time() - float(ts)) < CACHE_TTL_SECONDS and isinstance(cached_res, dict):
                out = dict(cached_res)
                out["cached"] = True
                return out

        searxng_url = (env.get("SEARXNG_URL") or DEFAULT_SEARXNG_URL).strip()
        llm_url = (env.get("FREELLMAPI_URL") or DEFAULT_FREELLMAPI_URL).strip()
        api_key = _resolve_api_key(env)

        snippets = _fetch_headlines(symbol_clean, searxng_url)
        if not snippets:
            result = {
                "verdict": "NEUTRAL",
                "block": False,
                "score_bonus": 0.0,
                "reason": "no_recent_news",
                "headlines": 0,
                "cached": False,
            }
            cache[cache_key] = {"ts": time.time(), "result": result}
            _save_cache(cache)
            return result

        if not api_key:
            raise ValueError("Missing FREELLMAPI_KEY / OPENAI_COMPATIBLE_API_KEY")

        verdict, reason = _classify_headlines(symbol_clean, action_clean, snippets, llm_url, api_key)
        block = (
            (verdict == "NEWS_TRAP")
            or (action_clean == "BUY" and verdict == "BEAR_CATALYST")
            or (action_clean == "SELL" and verdict == "BULL_CATALYST")
        )
        score_bonus = (
            1.5
            if (
                (action_clean == "BUY" and verdict == "BULL_CATALYST")
                or (action_clean == "SELL" and verdict == "BEAR_CATALYST")
            )
            else 0.0
        )
        result = {
            "verdict": verdict,
            "block": block,
            "score_bonus": score_bonus,
            "reason": reason,
            "headlines": len(snippets),
            "cached": False,
        }
        cache[cache_key] = {"ts": time.time(), "result": result}
        _save_cache(cache)
        return result
    except Exception as exc:
        return {
            "verdict": "NEUTRAL",
            "block": False,
            "score_bonus": 0.0,
            "reason": f"fail_open:{type(exc).__name__}",
            "headlines": 0,
            "cached": False,
        }


if __name__ == "__main__":
    trading_env = _parse_dotenv(Path("/root/timesfm-trading/.env"))
    first = check_news_catalyst("RELIANCE", "BUY", trading_env)
    print("Call 1:", json.dumps(first, ensure_ascii=True))
    second = check_news_catalyst("RELIANCE", "BUY", trading_env)
    print("Call 2:", json.dumps(second, ensure_ascii=True))
    if not str(first.get("reason", "")).startswith("fail_open:"):
        assert second.get("cached") is True, f"Expected cache hit on second call, got {second}"
        print("Cache hit verified: True")
    else:
        print("Fail-open path triggered (service unavailable); cache hit skipped as expected.")
