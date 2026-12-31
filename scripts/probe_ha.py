#!/usr/bin/env python3
"""Validate OpenAI-compatible MiniCPM tool-call behavior without actuating HA.

The probe sends synthetic prompts to /v1/chat/completions. Its only declared
tool is inert: responses are inspected and never executed or forwarded to HA.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


TOOL_NAME = "ha_call_service"
EXPECTED_ARGS = {"domain": "light", "service": "turn_on", "entity_id": "light.study"}
DEFAULT_BASE_URL = "http://127.0.0.1:8001"
TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Control Home Assistant devices. Use this to turn a light, switch or fan on or off. Never use for questions or arithmetic.",
        "parameters": {
            "type": "object",
            "properties": {
                "domain": {"type": "string", "description": "Device type before the dot in entity_id", "enum": ["light", "switch", "fan"]},
                "service": {"type": "string", "description": "Requested action", "enum": ["turn_on", "turn_off"]},
                "entity_id": {"type": "string", "description": "Exact entity ID, including the domain, e.g. fan.office"},
            },
            "required": ["domain", "service", "entity_id"],
            "additionalProperties": False,
        },
    },
}

CASES = (
    {
        "name": "English synthetic light request",
        "messages": [
            {"role": "system", "content": "You control smart home devices through Home Assistant. Call the tool for device commands."},
            {"role": "user", "content": "Please turn on the study light (light.study)."},
        ],
        "expect_tool": True,
    },
    {
        "name": "Chinese synthetic light request",
        "messages": [
            {"role": "system", "content": "你是智能家居助手。收到设备控制指令时，调用 Home Assistant 工具。"},
            {"role": "user", "content": "请打开书房的灯，实体是 light.study。"},
        ],
        "expect_tool": True,
    },
    {
        "name": "No-tool control",
        "messages": [
            {"role": "system", "content": "Answer directly. Do not call a function unless one is needed."},
            {"role": "user", "content": "What is 2 + 2? Reply with the digit only."},
        ],
        "expect_tool": False,
    },
)


class ProbeFailure(Exception):
    def __init__(self, message: str, elapsed: float | None = None, output: str = ""):
        super().__init__(message)
        self.elapsed = elapsed
        self.output = output


def endpoint_url(base_url: str) -> str:
    return base_url.rstrip("/") + "/v1/chat/completions"


def request_chat(url: str, model: str, messages: list[dict[str, str]], timeout: float) -> tuple[dict[str, Any], float]:
    payload = {
        "model": model,
        "messages": messages,
        "tools": [TOOL],
        "tool_choice": "auto",
        "temperature": 0,
        "stream": False,
        "enable_thinking": False,
        "max_tokens": 160,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        elapsed = time.perf_counter() - started
        raise ProbeFailure(str(exc), elapsed) from exc
    elapsed = time.perf_counter() - started
    try:
        return json.loads(body.decode("utf-8")), elapsed
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        preview = body.decode("utf-8", errors="replace")[:180].replace("\n", " ")
        raise ProbeFailure(f"endpoint returned invalid JSON: {exc}", elapsed, preview) from exc


def classify_and_validate(data: dict[str, Any], expect_tool: bool) -> str:
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProbeFailure("response is missing choices[0].message") from exc
    if not isinstance(choice, dict) or not isinstance(message, dict):
        raise ProbeFailure("choices[0] and its message must be objects")

    calls = message.get("tool_calls", [])
    content = message.get("content", "")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise ProbeFailure("message.content must be a string or null")
    if calls is None:
        calls = []
    if not isinstance(calls, list):
        raise ProbeFailure("message.tool_calls must be an array or null")
    finish_reason = choice.get("finish_reason")
    if calls:
        if not expect_tool:
            raise ProbeFailure("no-tool control unexpectedly returned OpenAI tool_calls")
        if finish_reason != "tool_calls":
            raise ProbeFailure(f"tool response finish_reason must be 'tool_calls', got {finish_reason!r}")
        if len(calls) != 1:
            raise ProbeFailure(f"expected one OpenAI tool_call, got {len(calls)}")
        call = calls[0]
        if not isinstance(call, dict):
            raise ProbeFailure("tool_call entries must be objects")
        if call.get("type") != "function":
            raise ProbeFailure("tool_call type must be 'function'")
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id.strip():
            raise ProbeFailure("tool_call id must be a non-empty string")
        function = call.get("function")
        if not isinstance(function, dict):
            raise ProbeFailure("tool_call.function must be an object")
        if function.get("name") != TOOL_NAME:
            raise ProbeFailure(f"unexpected tool name: {function.get('name')!r}")
        try:
            arguments = json.loads(function.get("arguments", ""))
        except (TypeError, json.JSONDecodeError) as exc:
            raise ProbeFailure("tool_call arguments are not valid JSON") from exc
        if not isinstance(arguments, dict) or arguments != EXPECTED_ARGS:
            raise ProbeFailure(f"tool_call arguments do not match expected synthetic request: {arguments!r}")
        return "OpenAI tool_calls"

    if expect_tool:
        if has_tool_syntax(content):
            raise ProbeFailure("model emitted MiniCPM raw function XML in content, not OpenAI tool_calls")
        raise ProbeFailure("expected an OpenAI tool_call; response contained no structured tool_calls")
    if has_tool_syntax(content):
        raise ProbeFailure("no-tool control response contained function/tool syntax")
    if content.strip() != "4":
        raise ProbeFailure(f"no-tool control should answer 4, got {content[:100]!r}")
    if finish_reason != "stop":
        raise ProbeFailure(f"no-tool control finish_reason must be 'stop', got {finish_reason!r}")
    return "plain assistant content"


def has_tool_syntax(content: str) -> bool:
    lowered = content.lower()
    return any(token in lowered for token in ("<tool_call", "</tool_call>", "<function", "<param", "tool_calls"))


def response_preview(data: Any) -> str:
    try:
        message = data["choices"][0]["message"]
        preview = message.get("content") or message.get("tool_calls") or message
    except (KeyError, IndexError, TypeError, AttributeError):
        preview = data
    return json.dumps(preview, ensure_ascii=False, separators=(",", ":"))[:180]


def run_probe(base_url: str, model: str, timeout: float) -> int:
    url = endpoint_url(base_url)
    failed = False
    for case in CASES:
        try:
            data, elapsed = request_chat(url, model, case["messages"], timeout)
            try:
                kind = classify_and_validate(data, case["expect_tool"])
            except ProbeFailure as exc:
                raise ProbeFailure(str(exc), elapsed, response_preview(data)) from exc
            print(f"PASS {case['name']}: {kind}, {elapsed:.3f}s")
        except ProbeFailure as exc:
            failed = True
            timing = f", {exc.elapsed:.3f}s" if exc.elapsed is not None else ""
            output = f"; output={exc.output!r}" if exc.output else ""
            print(f"FAIL {case['name']}{timing}: {exc}{output}", file=sys.stderr)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="server base URL (default: localhost:8001)")
    parser.add_argument("--model", default="minicpm", help="served model identifier")
    parser.add_argument("--timeout", type=float, default=120.0, help="per-request timeout in seconds")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return run_probe(args.base_url, args.model, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
