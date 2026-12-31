import io
import json
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from scripts import probe_ha


def response(tool_calls=None, content="4", finish_reason=None):
    calls = [] if tool_calls is None else tool_calls
    if finish_reason is None:
        finish_reason = "tool_calls" if calls else "stop"
    return {"choices": [{"finish_reason": finish_reason,
                         "message": {"content": content, "tool_calls": calls}}]}


def good_call(arguments=None):
    return [{"id": "call_test", "type": "function", "function": {
        "name": probe_ha.TOOL_NAME,
        "arguments": json.dumps(probe_ha.EXPECTED_ARGS if arguments is None else arguments),
    }}]


class MockHTTPResponse:
    def __init__(self, value):
        self.value = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.value


class ProbeTests(unittest.TestCase):
    def test_structured_tool_call_is_accepted(self):
        self.assertEqual(probe_ha.classify_and_validate(response(good_call()), True), "OpenAI tool_calls")

    def test_null_content_is_valid_for_tool_calls(self):
        data = response(good_call(), content=None)
        self.assertEqual(probe_ha.classify_and_validate(data, True), "OpenAI tool_calls")

    def test_minicpm_raw_function_xml_is_distinguished(self):
        xml = '<function name="ha_call_service"><param name="domain">light</param></function>'
        with self.assertRaisesRegex(probe_ha.ProbeFailure, "raw function XML"):
            probe_ha.classify_and_validate(response(content=xml), True)

    def test_malformed_arguments_fail(self):
        calls = [{"id": "x", "type": "function", "function": {"name": probe_ha.TOOL_NAME, "arguments": "{bad"}}]
        with self.assertRaisesRegex(probe_ha.ProbeFailure, "not valid JSON"):
            probe_ha.classify_and_validate(response(calls), True)

    def test_wrong_and_extra_tool_arguments_fail(self):
        for arguments in ({"domain": "switch"}, dict(probe_ha.EXPECTED_ARGS, extra="x")):
            with self.subTest(arguments=arguments), self.assertRaisesRegex(probe_ha.ProbeFailure, "do not match"):
                probe_ha.classify_and_validate(response(good_call(arguments)), True)

    def test_tool_call_requires_valid_type_id_and_finish_reason(self):
        for key, value, message in (("type", "other", "type must"), ("id", "", "id must")):
            calls = good_call()
            calls[0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(probe_ha.ProbeFailure, message):
                probe_ha.classify_and_validate(response(calls), True)
        with self.assertRaisesRegex(probe_ha.ProbeFailure, "finish_reason"):
            probe_ha.classify_and_validate(response(good_call(), finish_reason="stop"), True)

    def test_malformed_response_object_types_fail_cleanly(self):
        for malformed in ([], {"choices": "bad"}, {"choices": [None]}, {"choices": [{"message": []}]}):
            with self.subTest(malformed=malformed), self.assertRaises(probe_ha.ProbeFailure):
                probe_ha.classify_and_validate(malformed, True)

    def test_no_tool_control_requires_four_and_no_tool_syntax(self):
        self.assertEqual(probe_ha.classify_and_validate(response(content="4"), False), "plain assistant content")
        with self.assertRaisesRegex(probe_ha.ProbeFailure, "unexpectedly returned"):
            probe_ha.classify_and_validate(response(good_call()), False)
        with self.assertRaisesRegex(probe_ha.ProbeFailure, "should answer 4"):
            probe_ha.classify_and_validate(response(content="Four"), False)
        with self.assertRaisesRegex(probe_ha.ProbeFailure, "function/tool syntax"):
            probe_ha.classify_and_validate(response(content="4 <function name='x'>"), False)

    def test_probe_uses_mock_http_only_and_returns_success(self):
        with patch.object(probe_ha.urllib.request, "urlopen", side_effect=[
            MockHTTPResponse(response(good_call())),
            MockHTTPResponse(response(good_call())),
            MockHTTPResponse(response(content="4")),
        ]) as mock_open:
            with patch("builtins.print"):
                result = probe_ha.run_probe("http://localhost:8765/", "test-model", 2)
        self.assertEqual(result, 0)
        self.assertEqual(mock_open.call_count, 3)
        request = mock_open.call_args_list[0].args[0]
        self.assertEqual(request.full_url, "http://localhost:8765/v1/chat/completions")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "test-model")
        self.assertFalse(payload["stream"])
        self.assertFalse(payload["enable_thinking"])
        self.assertEqual(payload["max_tokens"], 160)

    def test_intent_probe_requires_exact_device_and_action(self):
        def intent(action, device):
            call = good_call({"name": device})
            call[0]["function"]["name"] = action
            return MockHTTPResponse(response(call))

        for action, device, expected in (
            ("HassTurnOff", "卧室风扇", 0),
            ("HassTurnOn", "卧室风扇", 1),
            ("HassTurnOff", "Desk Lamp", 1),
        ):
            with self.subTest(action=action, device=device), patch.object(probe_ha.urllib.request, "urlopen", side_effect=[
                intent("HassTurnOn", "Desk Lamp"),
                intent(action, device),
                MockHTTPResponse(response(content="4")),
            ]) as mock_open, patch("builtins.print"):
                self.assertEqual(probe_ha.main(["--intents"]), expected)
                payload = json.loads(mock_open.call_args_list[0].args[0].data)
                self.assertEqual([t["function"]["name"] for t in payload["tools"]], ["HassTurnOn", "HassTurnOff"])
                self.assertNotIn("tool_choice", payload)

    def test_failed_response_reports_timing_and_short_output(self):
        stderr = io.StringIO()
        with patch.object(probe_ha.urllib.request, "urlopen", side_effect=[
            MockHTTPResponse(response(good_call())),
            MockHTTPResponse(response(good_call())),
            MockHTTPResponse(response(content="not four")),
        ]):
            with redirect_stderr(stderr):
                result = probe_ha.run_probe("http://localhost:8765", "test-model", 2)
        self.assertEqual(result, 1)
        self.assertIn("No-tool control, 0.", stderr.getvalue())
        self.assertIn('output=\'"not four"\'', stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
