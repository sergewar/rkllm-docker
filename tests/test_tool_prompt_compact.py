#!/usr/bin/env python3
"""Check that OpenCode's Code Mode catalog is stripped and tool lists stay compact."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVERS = ("app/fastapi_server_vlm.py", "app/fastapi_server_llm.py")


def load_helpers(path):
    source = path.read_text()
    tree = ast.parse(source, filename=str(path))
    namespace = {
        "re": __import__("re"),
        "json": json,
        "Any": object,
        "Dict": dict,
        "List": list,
        "Optional": object,
    }
    names = {
        "strip_code_mode_catalog",
        "compact_tool_definitions",
        "extra_tool_rules",
        "normalize_tool_call_arguments",
        "tool_prompt_instruction",
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id.endswith("_PATTERN")
            for target in node.targets
        ):
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def main():
    catalog = (
        "<system-update>\n"
        "# Code Mode\n\n"
        "The tools and namespaces below, and `search`, cannot be called directly.\n"
        "- tools.generate_image({ prompt: string }): Promise&lt;string&gt;\n"
        "</system-update>\n"
    )
    definitions = [
        {
            "name": "websearch",
            "description": "Search the web for current information.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
    ]
    web_definitions = definitions + [
        {"name": "search_web", "description": "Search the public web."},
        {"name": "fetch_url", "description": "Fetch a web page URL."},
    ]
    for rel in SERVERS:
        helpers = load_helpers(ROOT / rel)
        strip = helpers["strip_code_mode_catalog"]
        compact = helpers["compact_tool_definitions"]
        rules = helpers["extra_tool_rules"]
        combined = "System: base prompt\n" + catalog + "System: keep me\n"
        cleaned = strip(combined)
        assert "# Code Mode" not in cleaned, rel
        assert "keep me" in cleaned, rel
        assert "<system-update>" not in cleaned, rel
        line = compact(definitions)
        assert line == "- websearch(query: string): Search the web for current information.", (rel, line)
        assert len(line) < 120, (rel, line)
        assert "literal key 'param'" in rules(definitions), rel
        assert "search_web first" not in rules(definitions), rel
        web_rules = rules(web_definitions)
        assert "search_web first" in web_rules and "never invent or guess a URL" in web_rules, rel
        normalize = helpers["normalize_tool_call_arguments"]
        assert normalize("search_web", {"query": "weather in Vilnius"}) == {
            "query": "weather in Vilnius in Celsius"
        }, rel
        assert normalize("search_web", {"query": "weather in Talsi Latvia"}) == {
            "query": "weather in Talsi Latvia in Celsius"
        }, rel
        assert normalize("search_web", {"query": "weather in Riga in Fahrenheit"}) == {
            "query": "weather in Riga in Fahrenheit"
        }, rel
        assert normalize("search_web", {"query": "weather in Riga in F"}) == {
            "query": "weather in Riga in F"
        }, rel
        assert normalize("search_web", {"query": "temperature in Omsk in Celsius"}) == {
            "query": "temperature in Omsk in Celsius"
        }, rel
        assert normalize("search_web", {"query": "what is 32C in Fahrenheit"}) == {
            "query": "what is 32C in Fahrenheit"
        }, rel
        assert normalize("search_web", {"query": "how hot is it in Dubai?"}) == {
            "query": "how hot is it in Dubai in Celsius?"
        }, rel
        assert normalize("search_web", {"query": "погода в Риге"}) == {
            "query": "погода в Риге °C"
        }, rel
        assert normalize("search_web", {"query": "температура в Омске в Цельсиях"}) == {
            "query": "температура в Омске в Цельсиях"
        }, rel
        assert normalize("search_web", {"query": "latest news in Riga"}) == {
            "query": "latest news in Riga"
        }, rel
        assert normalize("fetch_url", {"url": "https://example.com"}) == {
            "url": "https://example.com"
        }, rel
        result_prompt = (
            helpers["tool_prompt_instruction"](None, None, True)
            if "tool_prompt_instruction" in helpers
            else (ROOT / rel).read_text()
        )
        assert "Never copy temperatures, cities, or forecasts" in result_prompt, rel
        assert "reliable data for that city" in result_prompt, rel
        print(f"PASS: {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
