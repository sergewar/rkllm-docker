#!/usr/bin/env python3
"""Smoke test for native OpenAI tool_calls on the patched rkllm server."""

import json
import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://10.10.30.197:8001/v1"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "my-llm"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"],
            },
        },
    }
]


def post(payload):
    req = urllib.request.Request(
        f"{BASE}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)


def main():
    first = post(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
            "tools": TOOLS,
            "tool_choice": "auto",
            "stream": False,
            "max_tokens": 512,
            "temperature": 0.2,
        }
    )
    message = first["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    print("first response:", json.dumps(message, indent=2, ensure_ascii=False))

    if not calls:
        print("FAIL: no native tool_calls returned")
        return 1

    call = calls[0]
    name = call["function"]["name"]
    args = json.loads(call["function"]["arguments"])
    if name != "get_weather" or "city" not in args:
        print("FAIL: malformed tool call")
        return 1

    second = post(
        {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "What is the weather in Paris?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [call],
                },
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps({"city": "Paris", "weather": "sunny, 22C"}),
                },
            ],
            "tools": TOOLS,
            "stream": False,
            "max_tokens": 256,
            "temperature": 0.2,
        }
    )
    followup = second["choices"][0]
    print("second response:", json.dumps(followup, indent=2, ensure_ascii=False))

    text = followup["message"].get("content") or ""
    if "sunny" not in text.lower() and not (followup["message"].get("tool_calls") or []):
        print("FAIL: tool result was not used")
        return 1

    print("PASS: native tool call and tool-result round trip work")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
