"""Mocked API coverage for the MiniCPM5 prompt and tool-call adapter."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from app import fastapi_server_llm as server


TOOL = {
    "type": "function",
    "function": {
        "name": "ha_call_service",
        "description": "Describe an inert HA service call",
        "parameters": {
            "type": "object",
            "properties": {
                "domain": {"type": "string"},
                "service": {"type": "string"},
                "entity_id": {"type": "string"},
            },
            "required": ["domain", "service", "entity_id"],
            "additionalProperties": False,
        },
    },
}
VALID_XML = (
    '<function name="ha_call_service">'
    '<param name="domain">light</param>'
    '<param name="service">turn_on</param>'
    '<param name="entity_id">light.study</param>'
    '</function>'
)


class FakeModel:
    model_path = "/models/MiniCPM5-1B.rkllm"

    def __init__(self):
        self.prompts = []

    def generate(self, prompt, request_id, **_kwargs):
        self.prompts.append(prompt)
        state = server.request_states[request_id]
        state.append_runtime_text(self.output)
        state.finish_output()
        state.completed.set()
        return 0


class MiniCPMApiTests(unittest.TestCase):
    def setUp(self):
        self.previous_model = server.rkllm_model
        self.previous_executor = server.executor
        self.previous_active = server.active_requests
        self.previous_states = dict(server.request_states)
        self.model = FakeModel()
        self.model.output = VALID_XML
        server.rkllm_model = self.model
        server.executor = ThreadPoolExecutor(max_workers=2)
        server.active_requests = 0
        server.request_states.clear()
        self.client = TestClient(server.app)

    def tearDown(self):
        self.client.close()
        server.executor.shutdown(wait=True)
        server.rkllm_model = self.previous_model
        server.executor = self.previous_executor
        server.active_requests = self.previous_active
        server.request_states.clear()
        server.request_states.update(self.previous_states)

    @staticmethod
    def payload(output=None, stream=False, tool_choice="auto", messages=None):
        return {
            "model": "minicpm5-test",
            "messages": messages or [{"role": "user", "content": "Turn on light.study"}],
            "tools": [TOOL],
            "tool_choice": tool_choice,
            "stream": stream,
            "max_tokens": 160,
            "enable_thinking": False,
        }

    def test_nonstream_valid_minicpm_xml_becomes_openai_tool_call(self):
        response = self.client.post("/v1/chat/completions", json=self.payload())
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["content"], "")
        call = choice["message"]["tool_calls"][0]
        self.assertEqual(call["type"], "function")
        self.assertTrue(call["id"])
        self.assertEqual(call["function"]["name"], "ha_call_service")
        self.assertEqual(json.loads(call["function"]["arguments"]), {
            "domain": "light", "service": "turn_on", "entity_id": "light.study",
        })

    def test_stream_valid_minicpm_xml_becomes_openai_tool_call_chunks(self):
        response = self.client.post("/v1/chat/completions", json=self.payload(stream=True))
        self.assertEqual(response.status_code, 200, response.text)
        chunks = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
        self.assertEqual(chunks[-1], "[DONE]")
        events = [json.loads(chunk) for chunk in chunks[:-1]]
        tool_events = [event for event in events if event["choices"][0]["delta"].get("tool_calls")]
        self.assertEqual(len(tool_events), 1)
        call = tool_events[0]["choices"][0]["delta"]["tool_calls"][0]
        self.assertEqual(call["index"], 0)
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "ha_call_service")
        self.assertEqual(json.loads(call["function"]["arguments"]), {
            "domain": "light", "service": "turn_on", "entity_id": "light.study",
        })
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_malformed_or_undeclared_actions_remain_plain_text(self):
        invalid_outputs = (
            '<function name="ha_call_service"><param name="domain">light</function>',
            '<function name="unknown"><param name="domain">light</param></function>',
            '<function name="ha_call_service"><param name="domain">light</param>'
            '<param name="service">turn_on</param><param name="entity_id">light.study</param>'
            '<param name="unexpected">x</param></function>',
        )
        for output in invalid_outputs:
            with self.subTest(output=output):
                self.model.output = output
                body = self.client.post("/v1/chat/completions", json=self.payload()).json()
                choice = body["choices"][0]
                self.assertEqual(choice["finish_reason"], "stop")
                self.assertEqual(choice["message"]["content"], output)
                self.assertNotIn("tool_calls", choice["message"])

    def test_plain_answer_and_no_tool_choice(self):
        self.model.output = "The light is already on."
        body = self.client.post("/v1/chat/completions", json=self.payload()).json()
        self.assertEqual(body["choices"][0]["message"]["content"], "The light is already on.")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")

        self.model.output = "4"
        no_tool = self.client.post(
            "/v1/chat/completions", json=self.payload(tool_choice="none")
        ).json()
        self.assertEqual(no_tool["choices"][0]["message"]["content"], "4")
        self.assertEqual(no_tool["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("# Tools", self.model.prompts[-1])

    def test_conversation_history_and_prior_tool_call_are_in_prompt(self):
        history = [
            {"role": "system", "content": "Use tools when needed."},
            {"role": "user", "content": "Turn on light.study."},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_prior", "type": "function", "function": {
                    "name": "ha_call_service",
                    "arguments": json.dumps({"domain": "light", "service": "turn_on", "entity_id": "light.study"}),
                },
            }]},
            {"role": "tool", "tool_call_id": "call_prior", "content": "Service executed."},
            {"role": "user", "content": "Is it on now?"},
        ]
        self.model.output = "The service response says it is on."
        response = self.client.post(
            "/v1/chat/completions", json=self.payload(messages=history)
        )
        self.assertEqual(response.status_code, 200, response.text)
        prompt = self.model.prompts[-1]
        self.assertTrue(prompt.startswith("<s><|im_start|>system\n"))
        self.assertIn("Use tools when needed.", prompt)
        self.assertIn("Turn on light.study.", prompt)
        self.assertIn('<function name="ha_call_service">', prompt)
        self.assertIn('<tool_response>\nService executed.\n</tool_response>', prompt)
        self.assertIn("Is it on now?", prompt)

    def test_probe_tool_schema_alignment(self):
        from scripts import probe_ha

        self.assertEqual(TOOL["function"]["name"], probe_ha.TOOL_NAME)
        self.assertEqual(probe_ha.EXPECTED_ARGS, {
            "domain": "light", "service": "turn_on", "entity_id": "light.study",
        })
        request = server.ChatCompletionRequest(**self.payload())
        prompt = server.minicpm.prompt(request, server.message_text, thinking=False)
        self.assertIn('"name":"ha_call_service"', prompt)
        self.assertIn('<function name="function-name"><param name="param-name">param-value</param></function>', prompt)

    def test_invalid_tool_choice_is_rejected_without_generation(self):
        response = self.client.post(
            "/v1/chat/completions", json=self.payload(tool_choice="required")
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.model.prompts, [])


if __name__ == "__main__":
    unittest.main()
