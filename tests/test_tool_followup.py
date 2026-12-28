#!/usr/bin/env python3
"""Check that prior-turn tool results do not suppress follow-up tool calls."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SERVERS = ("app/fastapi_server_vlm.py", "app/fastapi_server_llm.py")


class StubThinkingParser:
    def __init__(self):
        self.text = ""

    def feed(self, text):
        self.text += text
        return [SimpleNamespace(channel="content", text=text)]

    def finish(self):
        return []


def load_server(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    namespace = {
        "re": __import__("re"),
        "json": json,
        "Any": object,
        "Dict": dict,
        "List": list,
        "Optional": object,
        "Tuple": tuple,
        "ChatMessage": object,
        "Message": object,
        "Tool": object,
        "OutputDelta": SimpleNamespace,
        "ThinkingStreamParser": StubThinkingParser,
        "message_text": lambda content: content if isinstance(content, str) else "",
        "message_parts": lambda msg: (msg.content, None, None),
        "config": SimpleNamespace(model_family="qwen", llm_model_path="qwen3-vl-2b-instruct"),
        "is_qwen35": lambda path: False,
        "format_gemma4_chat": lambda turns: "",
    }
    names = {
        "_partial_suffix_len",
        "parse_tool_call_payload",
        "ToolCallStreamParser",
        "collect_tool_names",
        "strip_code_mode_catalog",
        "compact_tool_definitions",
        "extra_tool_rules",
        "forced_tool_name",
        "tool_mode",
        "tool_prompt_instruction",
        "build_prompt",
    }
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def msg(role, content="", **kwargs):
    fields = {"role": role, "content": content, "tool_calls": None, "name": None, "tool_call_id": None}
    fields.update(kwargs)
    return SimpleNamespace(**fields)


def test_stream_parser(ns, rel):
    parser_cls = ns["ToolCallStreamParser"]
    tool = {"type": "function", "function": {"name": "search_web", "parameters": {}}}
    allowed = ns["collect_tool_names"]([tool])

    def run(chunks):
        parser = parser_cls(StubThinkingParser(), allowed)
        deltas = []
        for chunk in chunks:
            deltas.extend(parser.feed(chunk))
        tail, tools = parser.finish()
        deltas.extend(tail)
        text = "".join(delta.text for delta in deltas)
        return text, tools

    cases = [
        (
            "<tool_call>{\"name\":\"search_web\",\"arguments\":{\"query\":\"a\"}}</tool_call>",
            '<tool_call>{"name":"search_web","arguments":{"query":"a"}}</tool_call>',
        ),
        (
            '{"name": "search_web", "arguments": {"query": "weather in talsi"}}',
            '{"name": "search_web", "arguments": {"query": "weather in talsi"}}',
        ),
    ]
    for expected, full in cases:
        text, tools = run([full[i : i + 3] for i in range(0, len(full), 3)])
        assert text == "", (rel, repr(text))
        assert len(tools) == 1 and tools[0]["name"] == "search_web", (rel, tools)
        assert tools[0]["arguments"].get("query"), (rel, tools)

    text, tools = run(["The weather ", "is sunny."])
    assert text == "The weather is sunny." and not tools, (rel, text, tools)
    text, tools = run(['{"note": ', '"not a tool"}'])
    assert text == '{"note": "not a tool"}' and not tools, (rel, text, tools)


def test_followup_instruction(ns, rel):
    tools = [
        SimpleNamespace(
            model_dump=lambda name=name, **kw: {
                "type": "function",
                "function": {"name": name, "description": "Tool " + name, "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
            }
        )
        for name in ("search_web", "fetch_url")
    ]
    prior_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "search_web", "arguments": '{"query": "weather in Vilnius"}'},
    }
    messages = [
        msg("user", "weather in Vilnius"),
        msg("assistant", "", tool_calls=[prior_call]),
        msg("tool", '[{"title": "Vilnius"}]', name="search_web", tool_call_id="call_1"),
        msg("assistant", "Around 4°C."),
        msg("user", "weather in Talsi"),
    ]
    def build(ms):
        out = ns["build_prompt"](ms, tools=tools)
        return out[0] if isinstance(out, tuple) else out

    prompt = build(messages)
    assert "A tool result has already been provided" not in prompt, rel
    assert "TOOL CALLING IS REQUIRED" in prompt, rel
    assert "search_web first" in prompt, rel

    current_turn = messages + [msg("tool", "result", name="search_web", tool_call_id="call_1")]
    prompt = build(current_turn)
    assert "A tool result has already been provided" in prompt, rel


def main():
    for rel in SERVERS:
        ns = load_server(ROOT / rel)
        test_stream_parser(ns, rel)
        test_followup_instruction(ns, rel)
        print(f"PASS: {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
