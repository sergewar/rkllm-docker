"""MiniCPM5 ChatML and inert, single-call OpenAI translation."""
import json
import uuid
from xml.etree import ElementTree
from xml.sax.saxutils import escape, quoteattr


def enabled(path):
    return "minicpm5" in str(path).lower()


def definitions(request):
    return request.tools if request.tool_choice != "none" else None


def history_call(call):
    function = call["function"]
    args = json.loads(function["arguments"])
    params = "".join(
        f'<param name={quoteattr(key)}>{escape(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))}</param>'
        for key, value in args.items()
    )
    return f'<function name={quoteattr(function["name"])}>{params}</function>'


def prompt(request, message_text, thinking=False):
    messages = list(request.messages)
    system = ""
    if messages and messages[0].role == "system":
        system = message_text(messages.pop(0).content or "")
    tools = definitions(request)
    if tools:
        specs = "\n".join(t.model_dump_json(exclude_none=True, ensure_ascii=False) for t in tools)
        system += (
            "\n\n# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n" + specs +
            '\n</tools>\nTool usage guidelines:\n- If no function is needed, answer normally without any function tags.\n- When calling a function, return an XML object using:\n'
            '<function name="function-name"><param name="param-name">param-value</param></function>. '
            'Include each argument once. Use CDATA for values containing < or &.'
        )
    parts = [f"<|im_start|>system\n{system.strip()}<|im_end|>\n"] if system else []
    for message in messages:
        role = message.role
        content = message_text(message.content or "")
        if role == "tool":
            role = "user"
            content = f"<tool_response>\n{content}\n</tool_response>"
        elif role == "assistant" and message.tool_calls:
            content += "".join(history_call(call) for call in message.tool_calls)
        elif role not in ("user", "assistant", "system"):
            raise ValueError("Invalid chat role")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n" + ("<think>\n" if thinking else "<think>\n\n</think>\n\n"))
    return "<s>" + "".join(parts)


def tool_call(text, tools):
    """Leave incomplete, ambiguous, or undeclared actions as plain text."""
    text = text.strip()
    if not tools or not text.startswith("<function ") or "<!" in text.replace("<![CDATA[", ""):
        return None
    try:
        root = ElementTree.fromstring(text)
        name = root.get("name")
        matches = [t.function for t in tools if t.type == "function" and t.function and t.function.name == name]
        if len(matches) != 1 or root.tag != "function" or len(root.attrib) != 1 or (root.text or "").strip():
            return None
        schema = matches[0].parameters or {}
        props = schema.get("properties", {})
        args = {}
        for param in root:
            key = param.get("name")
            if (param.tag != "param" or len(param.attrib) != 1 or key not in props
                    or key in args or len(param) or (param.tail or "").strip()):
                return None
            spec = props[key]
            value = param.text or ""
            kind = spec.get("type", "string")
            if kind != "string":
                value = json.loads(value)
                types = {"integer": (int,), "boolean": (bool,), "number": (float, int)}
                if type(value) not in types.get(kind, ()):
                    return None
            if "enum" in spec and value not in spec["enum"]:
                return None
            args[key] = value
        if not set(schema.get("required", [])).issubset(args):
            return None
        return {"id": "call_" + uuid.uuid4().hex, "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False, allow_nan=False)}}
    except (ElementTree.ParseError, ValueError, TypeError, AttributeError, RecursionError):
        return None
