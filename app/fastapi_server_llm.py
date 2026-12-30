#!/usr/bin/env python3
"""
RKLLM OpenAI and Ollama API compatible server.

The server exposes the OpenAI-compatible API used by existing clients and a
small Ollama-compatible API for tools which expect ``/api/chat`` or
``/api/generate``.  When started directly it also opens a simple terminal chat
so the device can be demonstrated without configuring a separate client.
"""

import ctypes
import sys
import os
import threading
import time
import uuid
import json
import re
import asyncio
import logging
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Dict, Any, Generator, Union
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
import argparse
from dataclasses import dataclass

if __package__:
    from . import minicpm
else:
    import minicpm


@dataclass(frozen=True)
class OutputDelta:
    """One protocol-visible piece of generated output."""
    channel: str
    text: str


class ThinkingStreamParser:
    """Separate reasoning from the answer across arbitrary callback chunks."""

    START_MARKERS = (
        "<thinking>",
        "<think>",
        "Thinking Process:",
        "Okay, so I need",
        "Okay, I need",
        "Let me think",
        "Let's think",
        "The user wants",
        "I need to",
        "Let's analyze",
        "We need to",
    )
    UNMARKED_START_MARKERS = (
        "Okay, so I need",
        "Okay, I need",
        "Let me think",
        "Let's think",
        "The user wants",
        "I need to",
        "Let's analyze",
        "We need to",
    )
    END_MARKERS = (
        "</thinking>",
        "</think>",
        "Final Answer:",
        "Final answer:",
        "*Drafting the response:*",
        "Drafting the response:",
    )

    def __init__(self, enabled: bool = False):
        self.enabled = bool(enabled)
        self.in_thinking = False
        self._buffer = ""

    @staticmethod
    def _marker_at(text: str, start: int, markers: tuple[str, ...]) -> Optional[str]:
        matches = [marker for marker in markers if text.startswith(marker, start)]
        return max(matches, key=len) if matches else None

    @staticmethod
    def _partial_suffix(text: str, markers: tuple[str, ...]) -> str:
        for size in range(min(len(text), max(map(len, markers))), 0, -1):
            suffix = text[-size:]
            if any(marker.startswith(suffix) for marker in markers):
                return suffix
        return ""

    def feed(self, text: str) -> List[OutputDelta]:
        if not text:
            return []
        self._buffer += text
        deltas: List[OutputDelta] = []
        while self._buffer:
            markers = self.END_MARKERS if self.in_thinking else self.START_MARKERS + self.END_MARKERS
            found = None
            for index in range(len(self._buffer)):
                marker = self._marker_at(self._buffer, index, markers)
                if marker:
                    found = (index, marker)
                    break
            if found:
                index, marker = found
                orphan_end = not self.in_thinking and marker in self.END_MARKERS
                unmarked_start = not self.in_thinking and marker in self.UNMARKED_START_MARKERS
                channel = (
                    "reasoning_content"
                    if self.in_thinking or orphan_end or unmarked_start
                    else "content"
                )
                value = self._buffer[:index]
                if unmarked_start:
                    value = marker + value
                if value and (channel == "content" or self.enabled):
                    deltas.append(OutputDelta(channel, value))
                self._buffer = self._buffer[index + len(marker):]
                self.in_thinking = False if orphan_end else True if unmarked_start else not self.in_thinking
                continue
            markers_suffix = self._partial_suffix(self._buffer, markers)
            value = self._buffer[:-len(markers_suffix)] if markers_suffix else self._buffer
            channel = "reasoning_content" if self.in_thinking else "content"
            if value and (channel == "content" or self.enabled):
                deltas.append(OutputDelta(channel, value))
            self._buffer = markers_suffix
            break
        return deltas

    def finish(self) -> List[OutputDelta]:
        if not self._buffer:
            return []
        channel = "reasoning_content" if self.in_thinking else "content"
        value = self._buffer
        self._buffer = ""
        if channel == "reasoning_content" and not self.enabled:
            return []
        return [OutputDelta(channel, value)]


def _partial_suffix_len(text: str, marker: str) -> int:
    """Return the length of a trailing prefix of ``marker`` in ``text``."""
    for size in range(min(len(text), len(marker) - 1), 0, -1):
        if marker.startswith(text[-size:]):
            return size
    return 0


def parse_tool_call_payload(text: str) -> Optional[Dict[str, Any]]:
    """Parse one ``<tool_call>`` body into OpenAI function-call arguments."""
    payload = text.strip()
    if not payload:
        return None

    data = None
    try:
        data = json.loads(payload)
    except Exception:
        data = None

    if isinstance(data, dict):
        function = data.get("function") if isinstance(data.get("function"), dict) else {}
        name = data.get("name") or function.get("name")
        arguments = data.get("arguments", function.get("arguments", {}))
        if name:
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            return {"name": str(name), "arguments": arguments}

    # Rockchip's demo also emits an XML-like form.
    match = re.search(r"<function=([^\s>]+)>(.*?)</function>", payload, re.S)
    if match:
        arguments: Dict[str, Any] = {}
        for key, value in re.findall(
            r"<parameter=([^\s>]+)>(.*?)</parameter>", match.group(2), re.S
        ):
            arguments[key.strip()] = value.strip()
        return {"name": match.group(1).strip(), "arguments": arguments}

    return None


class ToolCallStreamParser:
    """Hold back ``<tool_call>`` blocks (or bare tool-call JSON) while streaming."""

    START = "<tool_call"
    END = "</tool_call>"

    def __init__(self, text_parser: ThinkingStreamParser, allowed_names=None):
        self.text_parser = text_parser
        self.allowed_names = set(allowed_names or ())
        self._buffer = ""
        self._in_tool = False
        self._tool_text = ""
        self._json_probe = bool(self.allowed_names)
        self._json_complete = False

    def _emit(self, text: str, deltas: List[OutputDelta]) -> None:
        if text:
            deltas.extend(self.text_parser.feed(text))

    def _resolve_json_probe(self, deltas: List[OutputDelta]) -> bool:
        """Return True once buffered leading text turned out to be normal prose."""
        candidate = self._buffer.lstrip()
        if not candidate.startswith("{"):
            self._json_probe = False
            return True
        try:
            data = json.loads(candidate)
        except Exception:
            if len(candidate) > 2048:
                self._json_probe = False
                return True
            return False
        function = data.get("function") if isinstance(data, dict) and isinstance(data.get("function"), dict) else {}
        name = (data.get("name") or function.get("name")) if isinstance(data, dict) else None
        if name in self.allowed_names:
            self._json_probe = False
            self._in_tool = True
            self._json_complete = True
            self._tool_text = candidate
            self._buffer = ""
            return False
        self._json_probe = False
        return True

    def feed(self, text: str) -> List[OutputDelta]:
        if not text:
            return []
        self._buffer += text
        deltas: List[OutputDelta] = []

        while self._buffer:
            if self._in_tool and not self._json_complete:
                end = self._buffer.find(self.END)
                if end < 0:
                    keep = _partial_suffix_len(self._buffer, self.END)
                    emit = self._buffer[:-keep] if keep else self._buffer
                    self._tool_text += emit
                    self._buffer = self._buffer[-keep:] if keep else ""
                    return deltas
                self._tool_text += self._buffer[:end]
                self._buffer = self._buffer[end + len(self.END):]
                self._in_tool = False
                if self._buffer.startswith("\n"):
                    self._buffer = self._buffer[1:]
                continue

            start = self._buffer.find(self.START)
            if start < 0:
                if self._json_probe and self._resolve_json_probe(deltas):
                    keep = _partial_suffix_len(self._buffer, self.START)
                    emit = self._buffer[:-keep] if keep else self._buffer
                    self._emit(emit, deltas)
                    self._buffer = self._buffer[-keep:] if keep else ""
                elif not self._json_probe:
                    keep = _partial_suffix_len(self._buffer, self.START)
                    emit = self._buffer[:-keep] if keep else self._buffer
                    self._emit(emit, deltas)
                    self._buffer = self._buffer[-keep:] if keep else ""
                return deltas

            self._json_probe = False
            self._emit(self._buffer[:start], deltas)
            self._buffer = self._buffer[start + len(self.START):]
            self._in_tool = True
            if self._buffer.startswith(">"):
                self._buffer = self._buffer[1:]
        return deltas

    def finish(self) -> tuple[List[OutputDelta], List[Dict[str, Any]]]:
        deltas: List[OutputDelta] = []
        tools: List[Dict[str, Any]] = []

        if self._tool_text.strip():
            parsed = parse_tool_call_payload(self._tool_text)
            if parsed:
                tools.append(parsed)
        self._in_tool = False
        self._json_complete = False
        self._tool_text = ""
        self._json_probe = False

        self._emit(self._buffer, deltas)
        self._buffer = ""
        deltas.extend(self.text_parser.finish())
        return deltas, tools


def tool_calling_available() -> bool:
    return str(os.environ.get("RKLLM_TOOL_CALLING", "true")).lower() not in {
        "0", "false", "no", "off"
    }


def thinking_enabled(
    enable_thinking: Optional[bool] = None,
    thinking: Optional[Union[bool, Dict[str, Any]]] = None,
    reasoning_effort: Optional[str] = None,
) -> bool:
    if enable_thinking is not None:
        return bool(enable_thinking)
    if isinstance(thinking, bool):
        return thinking
    if isinstance(thinking, dict):
        return str(thinking.get("type", "enabled")).lower() not in {
            "disabled", "disable", "off", "none", "false"
        }
    if reasoning_effort is not None:
        return str(reasoning_effort).lower() not in {"none", "off", "disabled", "false"}
    return False


def model_supports_reasoning(model_name: str) -> bool:
    name = str(model_name).lower()
    return any(family in name for family in ("qwen3", "qwen-3", "deepseek-r1", "deepseek_r1"))


def model_supports_thinking(model_name: str) -> bool:
    """Return whether RKLLM can switch thinking on/off for this model family."""
    name = str(model_name).lower()
    # RKLLM v1.3.0 documents enable_thinking for Qwen3. DeepSeek-R1
    # artifacts may emit reasoning, but the tested RK3576 artifact ignores
    # this switch, so it is not advertised as controllable thinking.
    return any(family in name for family in ("qwen3", "qwen-3"))


def runtime_max_tokens(model_name: str, requested: int, thinking: bool) -> int:
    """Reserve hidden generation room for reasoning-only model artifacts."""
    if model_supports_reasoning(model_name) and (thinking or not model_supports_thinking(model_name)):
        # Reasoning tokens must not consume the visible answer budget. This
        # also covers DeepSeek-R1 conversions that ignore enable_thinking.
        return min(4096, requested + max(512, requested * 2))
    return requested


LOG_LEVELS = ("critical", "error", "warning", "info", "debug")


def normalize_log_level(value: str) -> str:
    """Return a logging level accepted by both Python logging and Uvicorn."""
    level = str(value).strip().lower()
    if level == "warn":
        level = "warning"
    if level not in LOG_LEVELS:
        valid_levels = ", ".join(LOG_LEVELS)
        raise ValueError(f"invalid log level {value!r}; use one of: {valid_levels}")
    return level


try:
    initial_log_level = normalize_log_level(os.environ.get("LOG_LEVEL", "info"))
except ValueError:
    initial_log_level = "info"

logging.basicConfig(
    level=getattr(logging, initial_log_level.upper()),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("rkllm")

# ==================== System Library Preloading ====================
def preload_libraries():
    """Preload necessary system libraries to fix OpenCL issues"""
    try:
        # Set environment variables
        os.environ['LD_LIBRARY_PATH'] = '/usr/lib/aarch64-linux-gnu:/usr/lib:' + os.environ.get('LD_LIBRARY_PATH', '')

        # Preload libraries
        libs = [
            'librknnrt.so',
            '/usr/lib/librkllmrt.so'
        ]

        for lib in libs:
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                logger.info("Loaded %s", lib)
            except Exception as e:
                logger.warning("Could not preload %s: %s", lib, e)
    except Exception as e:
        logger.warning("Library preloading failed: %s", e)

logger.info("Preloading RKNN/RKLLM system libraries")
preload_libraries()

# ==================== Load RKLLM Library ====================
try:
    rkllm_lib = ctypes.CDLL('/usr/lib/librkllmrt.so')
    logger.info("Loaded librkllmrt.so")
except Exception as e:
    rkllm_lib = None
    logger.error("Failed to load librkllmrt.so: %s", e)
    logger.error("Ensure the RKLLM runtime is installed in the container before starting inference")

# ==================== RKLLM Structure Definitions ====================
RKLLM_Handle_t = ctypes.c_void_p

# Enum definitions
class LLMCallState:
    RKLLM_RUN_NORMAL = 0
    RKLLM_RUN_WAITING = 1
    RKLLM_RUN_FINISH = 2
    RKLLM_RUN_ERROR = 3

class RKLLMInputType:
    RKLLM_INPUT_PROMPT = 0
    RKLLM_INPUT_TOKEN = 1
    RKLLM_INPUT_EMBED = 2
    RKLLM_INPUT_MULTIMODAL = 3

class RKLLMInferMode:
    RKLLM_INFER_GENERATE = 0

class RKLLMExtendParam(ctypes.Structure):
    _fields_ = [
        ("base_domain_id", ctypes.c_int32),
        ("embed_flash", ctypes.c_int8),
        ("enabled_cpus_num", ctypes.c_int8),
        ("enabled_cpus_mask", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint8),
        ("use_cross_attn", ctypes.c_int8),
        ("enabled_cpus_order", ctypes.c_uint8 * 8),
        ("reserved", ctypes.c_uint8 * 96),
    ]

class RKLLMParam(ctypes.Structure):
    """RKLLMParam from the airockchip/rknn-llm v2.0.0 header.

    v1.3.0 removed the image marker strings from this structure.  Leaving
    those v1.2.x fields in place shifts ``extend_param`` and makes the runtime
    read pointer bytes as ``n_batch`` and ``enabled_cpus_num``.
    """
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("max_context_len", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("n_keep", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
        ("skip_special_token", ctypes.c_bool),
        ("ignore_eos_token", ctypes.c_bool),
        ("is_async", ctypes.c_bool),
        ("extend_param", RKLLMExtendParam),
    ]

class RKLLMEmbedInput(ctypes.Structure):
    _fields_ = [
        ("embed", ctypes.POINTER(ctypes.c_float)),
        ("n_tokens", ctypes.c_size_t),
    ]

class RKLLMTokenInput(ctypes.Structure):
    _fields_ = [
        ("input_ids", ctypes.POINTER(ctypes.c_int32)),
        ("n_tokens", ctypes.c_size_t),
    ]

class RKLLMImageInput(ctypes.Structure):
    _fields_ = [
        ("image_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_image_tokens", ctypes.c_size_t),
        ("n_image", ctypes.c_size_t),
        ("image_start", ctypes.c_char_p),
        ("image_end", ctypes.c_char_p),
        ("image_content", ctypes.c_char_p),
        ("image_width", ctypes.c_size_t),
        ("image_height", ctypes.c_size_t),
    ]

class RKLLMVideoInput(ctypes.Structure):
    _fields_ = [
        ("video_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_frame_tokens", ctypes.c_size_t),
        ("n_frame_per_video", ctypes.c_size_t),
        ("n_video", ctypes.c_size_t),
        ("video_start", ctypes.c_char_p),
        ("video_end", ctypes.c_char_p),
        ("video_content", ctypes.c_char_p),
        ("frame_width", ctypes.c_size_t),
        ("frame_height", ctypes.c_size_t),
    ]

class RKLLMAudioInput(ctypes.Structure):
    # Required by the 2.0.0 input ABI, including for text/image-only models.
    _fields_ = [
        ("audio_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_audio_tokens", ctypes.c_size_t),
        ("n_audio", ctypes.c_size_t),
        ("audio_start", ctypes.c_char_p),
        ("audio_end", ctypes.c_char_p),
        ("audio_content", ctypes.c_char_p),
    ]


class RKLLMMultiModalInput(ctypes.Structure):
    _fields_ = [
        ("prompt", ctypes.c_char_p),
        ("image", RKLLMImageInput),
        ("video", RKLLMVideoInput),
        ("audio", RKLLMAudioInput),
    ]

class RKLLMInputUnion(ctypes.Union):
    _fields_ = [
        ("prompt_input", ctypes.c_char_p),
        ("embed_input", RKLLMEmbedInput),
        ("token_input", RKLLMTokenInput),
        ("multimodal_input", RKLLMMultiModalInput),
    ]

class RKLLMInput(ctypes.Structure):
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("enable_thinking", ctypes.c_bool),
        ("input_type", ctypes.c_int),
        ("input_data", RKLLMInputUnion),
        ("position_ids", ctypes.POINTER(ctypes.c_int32)),
        ("n_position_ids", ctypes.c_size_t),
    ]

class RKLLMSamplingParam(ctypes.Structure):
    """Per-request sampling override introduced by RKLLM v1.3.0."""
    _fields_ = [
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
    ]

class RKLLMCheckpointParam(ctypes.Structure):
    """In-memory checkpoint prefix reuse policy introduced by RKLLM v2.0.0."""
    _fields_ = [
        ("checkpoint_start_pos", ctypes.c_int64),
        ("checkpoint_interval", ctypes.c_int64),
        ("max_checkpoint_count", ctypes.c_int64),
        ("checkpoint_tail_overwrite", ctypes.c_bool),
    ]

class RKLLMInferParam(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("lora_params", ctypes.c_void_p),
        ("prompt_cache_params", ctypes.c_void_p),
        ("sampling_params", ctypes.POINTER(RKLLMSamplingParam)),
        ("save_checkpoint", ctypes.POINTER(RKLLMCheckpointParam)),
        ("keep_history", ctypes.c_int),
        ("max_new_tokens", ctypes.c_int32),
    ]

class RKLLMResultLastHiddenLayer(ctypes.Structure):
    _fields_ = [
        ("hidden_states", ctypes.POINTER(ctypes.c_float)),
        ("embd_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]

class RKLLMResultLogits(ctypes.Structure):
    _fields_ = [
        ("logits", ctypes.POINTER(ctypes.c_float)),
        ("vocab_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]

class RKLLMPerfStat(ctypes.Structure):
    _fields_ = [
        ("prefill_time_ms", ctypes.c_float),
        ("prefill_tokens", ctypes.c_int),
        ("generate_time_ms", ctypes.c_float),
        ("generate_tokens", ctypes.c_int),
        ("memory_usage_mb", ctypes.c_float),
    ]

class RKLLMResult(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("token_id", ctypes.c_int32),
        ("last_hidden_layer", RKLLMResultLastHiddenLayer),
        ("logits", RKLLMResultLogits),
        ("perf", RKLLMPerfStat),
    ]

callback_type = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.POINTER(RKLLMResult),
    ctypes.c_void_p,
    ctypes.c_int,
)

class RKLLMCallback(ctypes.Structure):
    _fields_ = [
        ("result_callback", callback_type),
        ("result_userdata", ctypes.c_void_p),
        ("tokenizer_callback", ctypes.c_void_p),
        ("tokenizer_userdata", ctypes.c_void_p),
        ("embed_callback", ctypes.c_void_p),
        ("embed_userdata", ctypes.c_void_p),
    ]

# ==================== Pydantic Model Definitions ====================
class ChatMessage(BaseModel):
    role: str = Field(..., description="Message role: system, user, assistant, tool")
    content: Optional[Union[str, List[Dict[str, Any]]]] = Field(
        None, description="Message content"
    )
    name: Optional[str] = Field(None, description="Tool name for tool-result messages")
    tool_call_id: Optional[str] = Field(None, description="Tool call id for tool-result messages")
    tool_calls: Optional[List[Dict[str, Any]]] = Field(None, description="Assistant tool calls")

class Function(BaseModel):
    name: str = Field(..., description="Function name")
    description: Optional[str] = Field(None, description="Function description")
    parameters: Optional[Dict[str, Any]] = Field(None, description="Function parameters")

class Tool(BaseModel):
    type: str = Field(default="function", description="Tool type")
    function: Optional[Function] = Field(None, description="Function definition")

class ChatCompletionRequest(BaseModel):
    model: str = Field(default="rkllm-model", description="Model name")
    messages: List[ChatMessage] = Field(..., description="List of messages")
    temperature: Optional[float] = Field(default=0.8, ge=0.0, le=2.0, description="Temperature parameter (0.0-2.0)")
    top_p: Optional[float] = Field(default=0.9, ge=0.0, le=1.0, description="Top-p sampling parameter (0.0-1.0)")
    top_k: Optional[int] = Field(default=None, ge=1, le=100, description="Top-k sampling parameter (1-100)")
    n: Optional[int] = Field(default=1, ge=1, le=10, description="Number of completions to generate")
    stream: Optional[bool] = Field(default=False, description="Whether to stream the response")
    max_tokens: Optional[int] = Field(default=512, ge=1, le=8192, description="Maximum tokens to generate")
    max_completion_tokens: Optional[int] = Field(default=None, ge=1, le=8192)
    presence_penalty: Optional[float] = Field(default=0.0, ge=-2.0, le=2.0, description="Presence penalty")
    frequency_penalty: Optional[float] = Field(default=0.0, ge=-2.0, le=2.0, description="Frequency penalty")
    logit_bias: Optional[Dict[str, float]] = Field(None, description="Logit bias")
    user: Optional[str] = Field(None, description="User identifier")
    stop: Optional[List[str]] = Field(None, description="Stop sequences")
    tools: Optional[List[Tool]] = Field(None, description="List of tools")
    tool_choice: Optional[str] = Field(None, description="Tool choice")
    repeat_penalty: Optional[float] = Field(default=1.1, ge=0.0, le=2.0)
    enable_thinking: Optional[bool] = Field(default=None)
    reasoning_effort: Optional[str] = Field(default=None)
    thinking: Optional[Union[bool, Dict[str, Any]]] = Field(default=None)

class UsageInfo(BaseModel):
    prompt_tokens: int = Field(default=0, description="Prompt tokens")
    completion_tokens: int = Field(default=0, description="Completion tokens")
    total_tokens: int = Field(default=0, description="Total tokens")

class ToolCallFunction(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: str = "function"
    function: ToolCallFunction


class AssistantMessage(BaseModel):
    tool_calls: Optional[List[Dict[str, Any]]] = None
    role: str = "assistant"
    content: Optional[str] = ""
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None


class ChatCompletionResponseChoice(BaseModel):
    index: int = Field(..., description="Choice index")
    message: AssistantMessage = Field(..., description="Message")
    finish_reason: Optional[str] = Field(default="stop", description="Finish reason")

class ChatCompletionResponse(BaseModel):
    id: str = Field(..., description="Request ID")
    object: str = Field(default="chat.completion", description="Object type")
    created: int = Field(..., description="Creation timestamp")
    model: str = Field(..., description="Model name")
    choices: List[ChatCompletionResponseChoice] = Field(..., description="List of choices")
    usage: UsageInfo = Field(..., description="Usage information")
    system_fingerprint: Optional[str] = Field(default="fp_rkllm", description="System fingerprint")

class DeltaToolCall(BaseModel):
    index: int
    id: Optional[str] = None
    type: Optional[str] = None
    function: Optional[Dict[str, Any]] = None


class DeltaMessage(BaseModel):
    tool_calls: Optional[List[Dict[str, Any]]] = None
    role: Optional[str] = Field(None, description="Role")
    content: Optional[str] = Field(None, description="Content")
    reasoning_content: Optional[str] = Field(None, description="Reasoning content")
    tool_calls: Optional[List[DeltaToolCall]] = Field(None, description="Tool call deltas")

class ChatCompletionStreamResponseChoice(BaseModel):
    index: int = Field(..., description="Choice index")
    delta: DeltaMessage = Field(..., description="Delta message")
    finish_reason: Optional[str] = Field(None, description="Finish reason")

class ChatCompletionStreamResponse(BaseModel):
    id: str = Field(..., description="Request ID")
    object: str = Field(default="chat.completion.chunk", description="Object type")
    created: int = Field(..., description="Creation timestamp")
    model: str = Field(..., description="Model name")
    choices: List[ChatCompletionStreamResponseChoice] = Field(..., description="List of choices")
    system_fingerprint: Optional[str] = Field(default="fp_rkllm", description="System fingerprint")

class ModelInfo(BaseModel):
    id: str = Field(..., description="Model ID")
    object: str = Field(default="model", description="Object type")
    created: int = Field(..., description="Creation time")
    owned_by: str = Field(default="rkllm", description="Owner")
    capabilities: List[str] = Field(default_factory=lambda: ["text"])
    input_modalities: List[str] = Field(default_factory=lambda: ["text"])
    output_modalities: List[str] = Field(default_factory=lambda: ["text"])
    reasoning: Dict[str, Any] = Field(default_factory=lambda: {"supported": False})

class ModelsListResponse(BaseModel):
    object: str = Field(default="list", description="Object type")
    data: List[ModelInfo] = Field(..., description="List of models")

class OllamaChatRequest(BaseModel):
    """Request shape accepted by Ollama's /api/chat endpoint."""
    model: str = Field(default="rkllm-model")
    messages: List[ChatMessage] = Field(...)
    stream: bool = Field(default=True)
    options: Optional[Dict[str, Any]] = Field(default=None)
    keep_alive: Optional[Union[str, int]] = Field(default=None)

class OllamaGenerateRequest(BaseModel):
    """Request shape accepted by Ollama's /api/generate endpoint."""
    model: str = Field(default="rkllm-model")
    prompt: str = Field(default="")
    system: Optional[str] = Field(default=None)
    stream: bool = Field(default=True)
    options: Optional[Dict[str, Any]] = Field(default=None)
    keep_alive: Optional[Union[str, int]] = Field(default=None)

# ==================== Global State Management ====================
class RequestState:
    """State management for individual requests"""
    def __init__(self, request_id: str, thinking: bool = False, tools_enabled: bool = False, tool_definitions=None):
        self.request_id = request_id
        self.text_queue: List[OutputDelta] = []
        self.state = -1
        self.completed = threading.Event()
        self.lock = threading.Lock()
        self.full_response = ""
        self.reasoning_response = ""
        self.finish_reason = "stop"
        self.parser = ThinkingStreamParser(thinking)
        self.tool_parser = (
            ToolCallStreamParser(self.parser, collect_tool_names(tool_definitions)) if tools_enabled else None
        )
        self.tool_calls: List[Dict[str, Any]] = []
        self.error = None
        self.start_time = time.time()

    def _record(self, delta: OutputDelta) -> None:
        self.text_queue.append(delta)
        if delta.channel == "reasoning_content":
            self.reasoning_response += delta.text
        else:
            self.full_response += delta.text

    def append_runtime_text(self, text: str) -> None:
        # v1.3.0 returns EOS tokens when skip_special_token is disabled.
        # They are runtime sentinels, not assistant-visible content.
        for marker in ("<｜end▁of▁sentence｜>", "<|endoftext|>", "<|im_end|>"):
            text = text.replace(marker, "")
        deltas = (
            self.tool_parser.feed(text) if self.tool_parser else self.parser.feed(text)
        )
        for delta in deltas:
            self._record(delta)

    def finish_output(self) -> None:
        if self.parser.in_thinking:
            self.finish_reason = "length"
        if self.tool_parser:
            deltas, tools = self.tool_parser.finish()
            self.tool_calls.extend(tools)
        else:
            deltas = self.parser.finish()
        for delta in deltas:
            self._record(delta)

# Global variables
request_lock = threading.Lock()
active_requests = 0
request_states: Dict[str, RequestState] = {}
rkllm_model = None
executor = None
api_model_name = "rkllm-model"

# Server configuration
class ServerConfig:
    def __init__(self):
        self.max_context_len = 2048  # Default context length
        self.default_temperature = 0.8  # Default temperature
        self.default_top_p = 0.9  # Default top_p
        self.default_top_k = 1  # Default top_k
        self.default_max_tokens = 512  # Default max tokens
        self.max_concurrent_requests = 2  # Max concurrent requests
        self.timeout_seconds = 120  # Timeout in seconds

config = ServerConfig()

# ==================== RKLLM Callback Function ====================
def callback_impl(result, userdata, state):
    """RKLLM callback function implementation"""
    if not userdata:
        return 0

    try:
        request_id = ctypes.cast(userdata, ctypes.c_char_p).value.decode('utf-8')

        if request_id not in request_states:
            return 0

        req_state = request_states[request_id]

        with req_state.lock:
            if state == LLMCallState.RKLLM_RUN_FINISH:
                req_state.state = state
                req_state.finish_output()
                req_state.completed.set()
            elif state == LLMCallState.RKLLM_RUN_ERROR:
                req_state.state = state
                req_state.error = "RKLLM runtime error"
                req_state.completed.set()
            elif state == LLMCallState.RKLLM_RUN_NORMAL:
                req_state.state = state
                if result and result.contents.text:
                    try:
                        text = result.contents.text.decode('utf-8', errors='ignore')
                        req_state.append_runtime_text(text)
                    except Exception as e:
                        logger.exception("[%s] callback decoding failed", request_id)

        return 0
    except Exception as e:
        logger.exception("RKLLM callback failed")
        return -1

callback = callback_type(callback_impl)
rkllm_callback = RKLLMCallback()
rkllm_callback.result_callback = callback
rkllm_callback.result_userdata = None
rkllm_callback.tokenizer_callback = None
rkllm_callback.tokenizer_userdata = None
rkllm_callback.embed_callback = None
rkllm_callback.embed_userdata = None

# ==================== RKLLM Model Manager ====================
class RKLLMModel:
    """RKLLM model manager class"""
    def __init__(self, model_path: str, platform: str = "rk3588"):
        self.model_path = model_path
        self.platform = platform
        self.handle = ctypes.c_void_p()
        self.initialized = False
        self.model_lock = threading.Lock()

        # Configuration parameters
        self.max_context_len = config.max_context_len
        self.default_temperature = config.default_temperature
        self.default_top_p = config.default_top_p
        self.default_top_k = config.default_top_k
        self.default_max_tokens = config.default_max_tokens

    def initialize(self):
        """Initialize the model"""
        with self.model_lock:
            try:
                if rkllm_lib is None:
                    raise RuntimeError("librkllmrt.so is not available")
                logger.info("Initializing LLM model: %s", self.model_path)

                # Prepare model parameters
                rkllm_param = RKLLMParam()
                rkllm_param.model_path = ctypes.c_char_p(self.model_path.encode('utf-8'))
                rkllm_param.max_context_len = self.max_context_len
                rkllm_param.max_new_tokens = self.default_max_tokens
                rkllm_param.n_keep = 0
                rkllm_param.top_k = self.default_top_k  # Use default top_k
                rkllm_param.top_p = self.default_top_p
                rkllm_param.temperature = self.default_temperature
                rkllm_param.repeat_penalty = 1.1
                rkllm_param.frequency_penalty = 0.0
                rkllm_param.presence_penalty = 0.0
                rkllm_param.mirostat = 0
                rkllm_param.mirostat_tau = 5.0
                rkllm_param.mirostat_eta = 0.1
                # Keep <think>/</think> markers visible to the protocol parser.
                # If RKLLM strips them here, reasoning becomes indistinguishable
                # from the answer and is returned in message.content.
                rkllm_param.skip_special_token = False
                rkllm_param.ignore_eos_token = False
                rkllm_param.is_async = False

                # Extended parameters - critical settings to avoid GGML errors
                # RKLLM v1.3.0 uses the NPU domain for RK3576/RK3588 and the
                # default domain for RK3562/RV1126B.
                rkllm_param.extend_param.base_domain_id = (
                    1 if self.platform.lower() in {"rk3576", "rk3588", "rk3588s"} else 0
                )
                rkllm_param.extend_param.embed_flash = 0  # Set to 0 to avoid GGML assertion error
                rkllm_param.extend_param.n_batch = 1
                rkllm_param.extend_param.use_cross_attn = 0

                # Set CPU mask based on platform
                if self.platform.lower() in ["rk3576", "rk3588", "rk3588s"]:
                    cpu_mask = 0xF0  # CPU 4-7 (big cores)
                else:
                    cpu_mask = 0x0F  # CPU 0-3
                rkllm_param.extend_param.enabled_cpus_mask = cpu_mask
                rkllm_param.extend_param.enabled_cpus_num = cpu_mask.bit_count()

                # Set function prototypes
                rkllm_init = rkllm_lib.rkllm_init
                rkllm_init.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(RKLLMParam),
                    ctypes.POINTER(RKLLMCallback),
                ]
                rkllm_init.restype = ctypes.c_int
                rkllm_lib.rkllm_clear_kv_cache.argtypes = [
                    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
                ]
                rkllm_lib.rkllm_clear_kv_cache.restype = ctypes.c_int

                # Call initialization
                ret = rkllm_init(
                    ctypes.byref(self.handle),
                    ctypes.byref(rkllm_param),
                    ctypes.byref(rkllm_callback),
                )

                if ret != 0:
                    raise RuntimeError(f"RKLLM initialization failed with error code: {ret}")

                if minicpm.enabled(self.model_path):
                    # MiniCPM5 gets the full formatted conversation from the adapter.
                    template = rkllm_lib.rkllm_set_chat_template
                    template.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
                    template.restype = ctypes.c_int
                    if template(self.handle, b"", b"", b"") != 0:
                        raise RuntimeError("Could not configure MiniCPM5 chat template")
                self.initialized = True
                logger.info("LLM model initialized")
                return True

            except Exception as e:
                logger.exception("LLM model initialization failed")
                return False

    def generate(
        self,
        prompt: str,
        request_id: str,
        temperature: float = None,
        top_p: float = None,
        top_k: int = None,
        max_tokens: int = None,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        repeat_penalty: float = 1.1,
        enable_thinking: bool = False,
    ) -> int:
        """Generate text with the model"""
        with self.model_lock:
            if not self.initialized:
                raise RuntimeError("Model not initialized")

            try:
                # Prepare input
                # Each API call supplies the full conversation, so reset native
                # history under the same lock as generation.
                ret = rkllm_lib.rkllm_clear_kv_cache(self.handle, 0, None, None)
                if ret != 0:
                    raise RuntimeError(f"RKLLM cache reset failed with error code: {ret}")
                rkllm_input = RKLLMInput()
                rkllm_input.role = ctypes.c_char_p(b"user")
                rkllm_input.enable_thinking = bool(enable_thinking)
                rkllm_input.input_type = RKLLMInputType.RKLLM_INPUT_PROMPT
                rkllm_input.input_data.prompt_input = ctypes.c_char_p(prompt.encode('utf-8'))

                sampling_params = RKLLMSamplingParam()
                sampling_params.top_k = top_k or self.default_top_k
                sampling_params.top_p = top_p if top_p is not None else self.default_top_p
                sampling_params.temperature = (
                    temperature if temperature is not None else self.default_temperature
                )
                sampling_params.repeat_penalty = repeat_penalty
                sampling_params.frequency_penalty = frequency_penalty
                sampling_params.presence_penalty = presence_penalty
                sampling_params.mirostat = 0
                sampling_params.mirostat_tau = 5.0
                sampling_params.mirostat_eta = 0.1

                # Prepare inference parameters
                infer_param = RKLLMInferParam()
                infer_param.mode = RKLLMInferMode.RKLLM_INFER_GENERATE
                infer_param.lora_params = None
                infer_param.prompt_cache_params = None
                infer_param.sampling_params = ctypes.pointer(sampling_params)
                infer_param.save_checkpoint = None
                infer_param.keep_history = 0
                infer_param.max_new_tokens = max_tokens if max_tokens else 0

                # Prepare user data
                userdata_ptr = None
                if request_id:
                    userdata_ptr = ctypes.c_char_p(request_id.encode('utf-8'))

                # Set up run function
                rkllm_run = rkllm_lib.rkllm_run
                rkllm_run.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(RKLLMInput),
                    ctypes.POINTER(RKLLMInferParam),
                    ctypes.c_void_p
                ]
                rkllm_run.restype = ctypes.c_int

                # Call run function
                ret = rkllm_run(self.handle, ctypes.byref(rkllm_input),
                              ctypes.byref(infer_param), userdata_ptr)

                return ret

            except Exception as e:
                logger.exception("[%s] generation failed", request_id)
                return -1

    def release(self):
        """Release model resources"""
        with self.model_lock:
            if self.initialized and self.handle:
                try:
                    rkllm_destroy = rkllm_lib.rkllm_destroy
                    rkllm_destroy.argtypes = [ctypes.c_void_p]
                    rkllm_destroy.restype = ctypes.c_int

                    ret = rkllm_destroy(self.handle)
                    if ret != 0:
                        logger.warning("rkllm_destroy returned error code: %s", ret)

                    self.initialized = False
                    self.handle = None
                    logger.info("LLM model resources released")

                except Exception as e:
                    logger.exception("Error releasing LLM model resources")

# ==================== Helper Functions ====================
def message_text(content: Optional[Union[str, List[Dict[str, Any]]]]) -> str:
    """Convert OpenAI/Ollama text or content-part messages to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content

    parts = []
    for part in content or []:
        if isinstance(part, dict) and part.get("type") == "text":
            parts.append(str(part.get("text", "")))
    return "".join(parts)


def tool_mode(tool_choice: Any) -> str:
    if isinstance(tool_choice, dict):
        return "required"
    if isinstance(tool_choice, str):
        mode = tool_choice.lower()
        if mode in {"none", "required", "auto"}:
            return mode
    return "auto"


def forced_tool_name(tool_choice: Any) -> Optional[str]:
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function") or {}
        if isinstance(function, dict):
            return function.get("name")
    return None


def tool_calling_requested(request: "ChatCompletionRequest") -> bool:
    return bool(request.tools) and tool_calling_available() and tool_mode(request.tool_choice) != "none"


def collect_tool_names(definitions) -> set:
    names = set()
    for tool in definitions or []:
        data = (
            tool.model_dump(exclude_none=True)
            if hasattr(tool, "model_dump")
            else tool.dict(exclude_none=True) if hasattr(tool, "dict") else tool
        )
        function = data.get("function") if isinstance(data, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if name:
            names.add(str(name))
    return names


WEATHER_QUERY_PATTERN = re.compile(
    r"\b(weather|temperature|temp|forecast|degrees?|°|how\s+(hot|cold)|current\s+conditions?|"
    r"погод\w*|температур\w*|градус\w*|прогноз)\b",
    re.I,
)
FAHRENHEIT_PATTERN = re.compile(
    r"\b(fahrenheit|фаренгейт\w*|°\s*f|f\s*°|in\s+f\b|\d+\s*°?\s*f\b)", re.I
)
CELSIUS_PATTERN = re.compile(
    r"\b(celsius|centigrade|цельси\w*|°\s*c|c\s*°|in\s+c\b|\d+\s*°?\s*c\b)", re.I
)


def normalize_tool_call_arguments(name: str, arguments: Any) -> Any:
    """Bias weather searches toward Celsius-labelled results for the requested city.

    SearXNG's top AccuWeather snippets often contain bare Fahrenheit numbers
    (e.g. "1 AM 45°"), which small models read as Celsius. Adding "in Celsius"
    (or "°C") promotes sources that state the unit explicitly without forcing
    big-city-only sites (BBC/Met Office), which would lose small towns.
    """
    if name != "search_web" or not isinstance(arguments, dict):
        return arguments
    query = arguments.get("query")
    if not isinstance(query, str):
        return arguments
    query = query.strip()
    if (
        not query
        or FAHRENHEIT_PATTERN.search(query)
        or CELSIUS_PATTERN.search(query)
        or not WEATHER_QUERY_PATTERN.search(query)
    ):
        return arguments
    suffix = " °C" if any("\u0400" <= ch <= "\u04ff" for ch in query) else " in Celsius"
    if suffix.strip() in query:
        return arguments
    trailing = re.search(r"[?!.]+$", query)
    base = (query[: trailing.start()] if trailing else query).rstrip()
    arguments = dict(arguments)
    arguments["query"] = base + suffix + (trailing.group(0) if trailing else "")
    return arguments


def make_response_tool_calls(raw_calls: List[Dict[str, Any]]) -> List[ToolCall]:
    calls: List[ToolCall] = []
    for item in raw_calls:
        name = str(item.get("name", ""))
        arguments = normalize_tool_call_arguments(name, item.get("arguments", {}))
        calls.append(
            ToolCall(
                id="call_" + uuid.uuid4().hex[:24],
                type="function",
                function=ToolCallFunction(
                    name=name,
                    arguments=json.dumps(arguments, ensure_ascii=False),
                ),
            )
        )
    return calls


def strip_code_mode_catalog(text: str) -> str:
    """Remove OpenCode's Code Mode JS catalog from system text."""
    if not text:
        return text
    cleaned = re.sub(
        r"<system-update>\s*(?:(?!</system-update>).)*?# Code Mode\b.*?</system-update>\s*",
        "",
        text,
        flags=re.DOTALL,
    )
    marker = "# Code Mode\n\nThe tools and namespaces below"
    if marker in cleaned:
        start = cleaned.index(marker)
        end = cleaned.find("\n<system-update>", start)
        cleaned = cleaned[:start] + (cleaned[end + 1:] if end != -1 else "")
    cleaned = re.sub(r"<system-update>\s*</system-update>\s*", "", cleaned)
    return cleaned.strip()


def compact_tool_definitions(definitions: List[Dict[str, Any]]) -> str:
    """Render short one-line signatures instead of full JSON tool schemas."""
    lines = []
    for function in definitions:
        name = str(function.get("name") or "")
        if not name:
            continue
        description = " ".join(str(function.get("description") or "").split())[:100]
        params = function.get("parameters") if isinstance(function.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        required = set(params.get("required") or []) if isinstance(params.get("required"), list) else set()
        args = ", ".join(
            f"{key}{'' if key in required else '?'}: "
            f"{(prop.get('type') if isinstance(prop, dict) else None) or 'any'}"
            for key, prop in list(props.items())[:8]
        )
        line = f"- {name}({args})"
        if description:
            line += f": {description}"
        lines.append(line)
    return "\n".join(lines)


def extra_tool_rules(definitions: List[Dict[str, Any]]) -> str:
    """Short rules that stop 2B models from copying placeholder args or inventing URLs."""
    names = {str(function.get("name") or "") for function in definitions}
    rules = ["Never use the literal key 'param'; use the exact argument names listed after each tool."]
    if {"search_web", "fetch_url"} <= names:
        rules.append(
            "For current or external facts (weather, time, news, prices), call search_web first. "
            "Use fetch_url only with an exact URL returned by search_web or given by the user; "
            "never invent or guess a URL."
        )
    return "\n".join(rules) + "\n"


def build_prompt(
    messages: List[ChatMessage],
    tools: Optional[List[Tool]] = None,
    tool_choice: Any = None,
) -> str:
    """Build prompt from messages, optionally with tool-calling instructions."""
    prompt = ""

    for msg in messages:
        content = message_text(msg.content)
        if msg.role == 'system':
            content = strip_code_mode_catalog(content)
            prompt += f"System: {content}\n\n"
        elif msg.role == 'user':
            prompt += f"Human: {content}\n"
        elif msg.role == 'assistant':
            tool_lines = []
            for call in msg.tool_calls or []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") if isinstance(call.get("function"), dict) else {}
                name = function.get("name") or call.get("name")
                arguments = function.get("arguments", call.get("arguments", {}))
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except Exception:
                        arguments = {"raw": arguments}
                if name:
                    tool_lines.append(
                        "<tool_call>"
                        + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
                        + "</tool_call>"
                    )
            if tool_lines:
                prompt += "Assistant: " + "\n".join(tool_lines) + "\n"
            if content:
                prompt += f"Assistant: {content}\n"
            elif not tool_lines:
                prompt += "Assistant: \n"
        elif msg.role == 'tool':
            label = msg.name or msg.tool_call_id or "tool"
            prompt += f"Tool result ({label}): {content}\n"

    if tools:
        instruction = ""
        # Only tool results from the current turn should suppress new calls.
        last_user = max((i for i, msg in enumerate(messages) if msg.role == 'user'), default=-1)
        has_tool_results = any(msg.role == 'tool' for msg in messages[last_user + 1:])
        if has_tool_results:
            instruction = (
                "A tool result has already been provided for the current user request. "
                "Use it to answer the user now. Respond in normal prose. "
                "Do not emit another <tool_call> unless the user asked for a new action "
                "that needs a different tool.\n"
                "Answer ONLY using facts from the tool result immediately above. "
                "Never copy temperatures, cities, or forecasts from earlier messages "
                "in the conversation. If the result does not give the temperature for "
                "the requested city or has no temperature numbers, say you do not have "
                "reliable data for that city instead of guessing."
            )
        else:
            definitions = []
            for tool in tools:
                data = tool.model_dump(exclude_none=True) if hasattr(tool, "model_dump") else tool.dict(exclude_none=True)
                if data.get("type", "function") == "function" and data.get("function"):
                    function = dict(data["function"])
                    function.pop("strict", None)
                    definitions.append(function)
            if definitions:
                instruction = (
                    "TOOL CALLING IS REQUIRED WHEN A TOOL CAN ANSWER THE USER. "
                    "Call only the tools listed below. Respond with ONLY one line in exactly this format:\n"
                    '<tool_call>{"name":"tool_name","arguments":{"param":"value"}}</tool_call>\n'
                    'Replace "param" and "value" with the actual argument names and values from '
                    "the tool list. The arguments value must be a non-empty JSON object "
                    "whenever the tool has parameters. Do not answer in prose instead of calling "
                    "a tool.\n"
                    + extra_tool_rules(definitions)
                    + "Tools:\n"
                    + compact_tool_definitions(definitions)
                )
                forced = forced_tool_name(tool_choice)
                if forced:
                    instruction += f" You must call the tool {forced!r} now."
                elif tool_mode(tool_choice) == "required":
                    instruction += " You must call at least one tool now."
        if instruction:
            prompt += f"System: {instruction}\n\n"

    # Ensure it ends with Assistant:
    if not prompt.strip().endswith("Assistant:"):
        prompt += "Assistant:"

    return prompt

def estimate_tokens(text: str) -> int:
    """Estimate token count (rough approximation)"""
    if not text:
        return 0

    # Simple estimation: Chinese characters ~1.5 tokens, others ~0.3 tokens
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    other_chars = len(text) - chinese_chars

    return int(chinese_chars * 1.5 + other_chars * 0.3)

def reserve_request_slot() -> None:
    """Reserve one inference slot or raise an API-compatible 429 error."""
    global active_requests
    with request_lock:
        if active_requests >= config.max_concurrent_requests:
            raise HTTPException(
                status_code=429,
                detail={
                    "error": {
                        "message": "Too many requests, please try again later",
                        "type": "rate_limit_error",
                        "code": "rate_limit_exceeded"
                    }
                }
            )
        active_requests += 1

def release_request_slot() -> None:
    """Release a previously reserved inference slot."""
    global active_requests
    with request_lock:
        active_requests = max(0, active_requests - 1)

def ollama_request_from_chat(request: OllamaChatRequest) -> ChatCompletionRequest:
    """Translate Ollama options into the common internal request format."""
    options = request.options or {}

    def positive_int(name: str, default: int) -> int:
        value = options.get(name, default)
        return value if isinstance(value, int) and value > 0 else default

    top_k = options.get("top_k")
    if not isinstance(top_k, int) or top_k < 1:
        top_k = None

    stop = options.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    elif not isinstance(stop, list):
        stop = None

    return ChatCompletionRequest(
        model=request.model,
        messages=request.messages,
        temperature=options.get("temperature", config.default_temperature),
        top_p=options.get("top_p", config.default_top_p),
        top_k=top_k,
        max_tokens=positive_int("num_predict", config.default_max_tokens),
        stop=stop,
        stream=request.stream,
        enable_thinking=options.get("think") if isinstance(options.get("think"), bool) else None,
    )

def ollama_request_from_generate(request: OllamaGenerateRequest) -> ChatCompletionRequest:
    messages = []
    if request.system:
        messages.append(ChatMessage(role="system", content=request.system))
    messages.append(ChatMessage(role="user", content=request.prompt))
    return ollama_request_from_chat(
        OllamaChatRequest(
            model=request.model,
            messages=messages,
            stream=request.stream,
            options=request.options,
            keep_alive=request.keep_alive,
        )
    )

def ollama_created_at() -> str:
    """Return Ollama's RFC3339-style timestamp without an extra dependency."""
    return time.strftime("%Y-%m-%dT%H:%M:%S.000000000Z", time.gmtime())

def ollama_chunk(
    model: str,
    content: str = "",
    done: bool = False,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    thinking: str = "",
) -> str:
    payload = {
        "model": model,
        "created_at": ollama_created_at(),
        "message": {"role": "assistant", "content": content},
        "done": done,
    }
    if thinking:
        payload["message"]["thinking"] = thinking
    if done:
        payload.update({
            "done_reason": "stop",
            "prompt_eval_count": prompt_tokens,
            "eval_count": completion_tokens,
        })
    return json.dumps(payload, ensure_ascii=False) + "\n"

def process_chat_completion(request: ChatCompletionRequest, request_id: str) -> RequestState:
    """Process chat completion request"""
    global rkllm_model

    # Create request state
    enable_thinking = thinking_enabled(
        request.enable_thinking, request.thinking, request.reasoning_effort
    )
    if (
        request.enable_thinking is None
        and request.thinking is None
        and request.reasoning_effort is None
        and rkllm_model
        and model_supports_reasoning(rkllm_model.model_path)
    ):
        enable_thinking = True
    active_tools = request.tools if tool_calling_requested(request) else None
    req_state = RequestState(
        request_id, thinking=enable_thinking, tools_enabled=bool(active_tools), tool_definitions=active_tools
    )
    request_states[request_id] = req_state

    try:
        # Build prompt
        if minicpm.enabled(rkllm_model.model_path):
            prompt = minicpm.prompt(request, message_text, enable_thinking)
        else:
            prompt = build_prompt(request.messages, active_tools, request.tool_choice)
        req_state.prompt_tokens = estimate_tokens(prompt)

        logger.info(
            "[%s] request started: stream=%s messages=%s prompt_chars=%s max_tokens=%s",
            request_id,
            request.stream,
            len(request.messages),
            len(prompt),
            request.max_tokens,
        )
        logger.debug(
            "[%s] sampling: temperature=%s top_p=%s top_k=%s",
            request_id,
            request.temperature,
            request.top_p,
            request.top_k,
        )

        # Run model inference
        ret = rkllm_model.generate(
            prompt=prompt,
            request_id=request_id,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            max_tokens=runtime_max_tokens(
                rkllm_model.model_path,
                request.max_completion_tokens or request.max_tokens,
                enable_thinking,
            ),
            frequency_penalty=request.frequency_penalty or 0.0,
            presence_penalty=request.presence_penalty or 0.0,
            repeat_penalty=request.repeat_penalty or 1.1,
            enable_thinking=enable_thinking,
        )

        if ret != 0:
            req_state.error = f"Model inference failed with code: {ret}"
            req_state.completed.set()
            return req_state

        # Wait for completion
        timeout = config.timeout_seconds
        logger.debug("[%s] waiting for inference completion (timeout=%ss)", request_id, timeout)

        if not req_state.completed.wait(timeout=timeout):
            req_state.error = f"Inference timeout ({timeout}s)"
            logger.error("[%s] %s", request_id, req_state.error)
        else:
            elapsed = time.time() - req_state.start_time
            logger.info("[%s] request completed in %.2fs", request_id, elapsed)

        return req_state

    except Exception as e:
        error_msg = f"Error processing request {request_id}: {str(e)}"
        logger.exception("[%s] request failed", request_id)
        req_state.error = error_msg
        req_state.completed.set()
        return req_state

# ==================== Application Lifecycle Management ====================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context manager"""
    global rkllm_model, executor

    # Startup
    logger.info("Starting RKLLM LLM API server")

    # Initialize thread pool
    executor = ThreadPoolExecutor(
        max_workers=config.max_concurrent_requests + 2,
        thread_name_prefix="rkllm_worker"
    )
    logger.info("Inference worker pool ready: max_concurrent=%s", config.max_concurrent_requests)

    # Initialize model
    try:
        rkllm_model = RKLLMModel(args.rkllm_model_path, args.target_platform)

        # Apply configuration parameters
        if args.max_context_len:
            config.max_context_len = args.max_context_len
            rkllm_model.max_context_len = args.max_context_len

        if args.default_temperature:
            config.default_temperature = args.default_temperature
            rkllm_model.default_temperature = args.default_temperature

        if args.default_top_p:
            config.default_top_p = args.default_top_p
            rkllm_model.default_top_p = args.default_top_p

        if args.default_top_k:
            config.default_top_k = args.default_top_k
            rkllm_model.default_top_k = args.default_top_k

        if args.default_max_tokens:
            config.default_max_tokens = args.default_max_tokens
            rkllm_model.default_max_tokens = args.default_max_tokens

        if args.max_concurrent:
            config.max_concurrent_requests = args.max_concurrent

        rkllm_model.initialize()

        if not rkllm_model.initialized:
            raise RuntimeError("RKLLM model did not initialize")

        # Show the bind address in startup logs.  For Docker this is normally
        # 0.0.0.0, which makes it clear the service listens on all interfaces.
        display_host = args.host
        logger.info("API ready: model=%s platform=%s", api_model_name, args.target_platform)
        logger.info("OpenAI API: http://%s:%s/v1", display_host, args.port)
        logger.info("Ollama API: http://%s:%s/api", display_host, args.port)
        logger.info("API docs: http://%s:%s/docs", display_host, args.port)
        logger.info("Terminal chat: %s", "disabled" if args.no_chat else "enabled (/help for commands)")

    except Exception as e:
        logger.exception("Failed to initialize LLM server")
        logger.error("Check the model file, RKLLM runtime, and device drivers")
        raise

    yield

    # Shutdown
    logger.info("Shutting down LLM server")

    # Clean up request states
    request_states.clear()

    # Shutdown thread pool
    if executor:
        executor.shutdown(wait=False)
        logger.info("Inference worker pool stopped")

    # Release model
    if rkllm_model:
        rkllm_model.release()

# ==================== FastAPI Application ====================
app = FastAPI(
    title="RKLLM OpenAI API Server",
    version="1.0.0",
    description="OpenAI API compatible server for RKLLM models",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== API Endpoints ====================
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "RKLLM OpenAI API Server",
        "status": "running",
        "model": api_model_name,
        "platform": args.target_platform,
        "version": "1.0.0",
        "endpoints": {
            "GET /": "Server information",
            "GET /health": "Health check",
            "GET /v1/models": "List models",
            "POST /v1/chat/completions": "Chat completion"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if rkllm_model and rkllm_model.initialized else "unhealthy",
        "model_initialized": rkllm_model.initialized if rkllm_model else False,
        "active_requests": active_requests,
        "max_concurrent": config.max_concurrent_requests,
        "timestamp": int(time.time())
    }

@app.get("/v1/models", response_model=ModelsListResponse)
async def list_models():
    """List available models"""
    model_path = rkllm_model.model_path if rkllm_model else api_model_name
    reasoning_supported = model_supports_reasoning(model_path)
    thinking_supported = model_supports_thinking(model_path)
    return ModelsListResponse(
        data=[
            ModelInfo(
                id=api_model_name,
                created=int(time.time()),
                owned_by="rkllm",
                capabilities=(
                    ["text"]
                    + (["reasoning"] if reasoning_supported else [])
                    + (["thinking"] if thinking_supported else [])
                    + (["tools"] if tool_calling_available() else [])
                ),
                reasoning={
                    "supported": reasoning_supported,
                    "thinking_control": thinking_supported,
                },
            )
        ]
    )

@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    response_model_exclude_none=True,
)
async def create_chat_completion(request: ChatCompletionRequest):
    """Create an OpenAI-compatible chat completion."""
    use_minicpm = rkllm_model and minicpm.enabled(rkllm_model.model_path)
    adapt_tools = use_minicpm and bool(minicpm.definitions(request))
    if use_minicpm:
        try:
            for message in request.messages:
                for call in message.tool_calls or []:
                    minicpm.history_call(call)
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
            raise HTTPException(status_code=400, detail="Invalid function call history")
    if adapt_tools and (request.tool_choice not in (None, "auto") or
                        any(t.type != "function" or not t.function for t in request.tools)):
        raise HTTPException(status_code=400, detail="MiniCPM5 supports automatic function selection or none")
    reserve_request_slot()

    try:
        request_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        logger.info(
            "[%s] request accepted: stream=%s messages=%s model=%s",
            request_id,
            request.stream,
            len(request.messages),
            request.model,
        )

        if request.stream:
            # Streaming response
            async def generate_stream():
                nonlocal request_id

                try:
                    # Submit task to thread pool
                    future = executor.submit(process_chat_completion, request, request_id)

                    # Send initial message - FIXED: use model_dump_json() instead of json()
                    initial_chunk = ChatCompletionStreamResponse(
                        id=request_id,
                        created=created,
                        model=request.model,
                        choices=[
                            ChatCompletionStreamResponseChoice(
                                index=0,
                                delta=DeltaMessage(role="assistant"),
                                finish_reason=None
                            )
                        ]
                    )
                    yield f"data: {initial_chunk.model_dump_json(exclude_unset=True, ensure_ascii=False)}\n\n"

                    # A function call can span many callbacks. Never emit partial XML as an action.
                    if adapt_tools:
                        state = await asyncio.wrap_future(future)
                        if state.error:
                            raise RuntimeError(state.error)
                        call = minicpm.tool_call(state.full_response, request.tools) if state.finish_reason == "stop" else None
                        delta = {"tool_calls": [dict(call, index=0)]} if call else {"content": state.full_response}
                        for payload, reason in [(delta, None), ({}, "tool_calls" if call else state.finish_reason)]:
                            chunk = {"id": request_id, "created": created, "model": request.model,
                                     "object": "chat.completion.chunk",
                                     "choices": [{"index": 0, "delta": payload, "finish_reason": reason}]}
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        return

                    # Stream results
                    start_time = time.time()
                    last_activity = start_time
                    stream_error = None

                    while True:
                        if request_id in request_states:
                            req_state = request_states[request_id]

                            with req_state.lock:
                                if req_state.text_queue:
                                    pending = list(req_state.text_queue)
                                    req_state.text_queue.clear()
                                    for delta in pending:
                                        chunk = ChatCompletionStreamResponse(
                                            id=request_id,
                                            created=created,
                                            model=request.model,
                                            choices=[
                                                ChatCompletionStreamResponseChoice(
                                                    index=0,
                                                    delta=DeltaMessage(**{delta.channel: delta.text}),
                                                    finish_reason=None
                                                )
                                            ]
                                        )
                                        # FIXED: use model_dump_json() instead of json()
                                        yield f"data: {chunk.model_dump_json(exclude_unset=True, ensure_ascii=False)}\n\n"
                                        last_activity = time.time()

                            # Check if completed
                            if req_state.completed.is_set():
                                if req_state.error:
                                    stream_error = req_state.error
                                    error_data = {
                                        "error": {
                                            "message": req_state.error,
                                            "type": "server_error"
                                        }
                                    }
                                    yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"
                                break

                        # Check timeout
                        if time.time() - last_activity > config.timeout_seconds:
                            stream_error = f"Inference timeout ({config.timeout_seconds}s)"
                            logger.error("[%s] streaming response timeout", request_id)
                            yield f"data: {json.dumps({'error': {'message': stream_error}}, ensure_ascii=False)}\n\n"
                            break

                        # Brief wait
                        await asyncio.sleep(0.05)

                    if stream_error is None:
                        req_state = request_states.get(request_id)
                        tool_calls = (
                            make_response_tool_calls(req_state.tool_calls) if req_state else []
                        )
                        for index, call in enumerate(tool_calls):
                            tool_chunk = ChatCompletionStreamResponse(
                                id=request_id,
                                created=created,
                                model=request.model,
                                choices=[
                                    ChatCompletionStreamResponseChoice(
                                        index=0,
                                        delta=DeltaMessage(
                                            tool_calls=[
                                                DeltaToolCall(
                                                    index=index,
                                                    id=call.id,
                                                    type=call.type,
                                                    function=call.function.model_dump(),
                                                )
                                            ]
                                        ),
                                        finish_reason=None,
                                    )
                                ]
                            )
                            yield f"data: {tool_chunk.model_dump_json(exclude_unset=True, ensure_ascii=False)}\n\n"

                        done_chunk = ChatCompletionStreamResponse(
                            id=request_id,
                            created=created,
                            model=request.model,
                            choices=[
                                ChatCompletionStreamResponseChoice(
                                    index=0,
                                    delta=DeltaMessage(),
                                    finish_reason=(
                                        "tool_calls" if tool_calls else getattr(req_state, "finish_reason", "stop")
                                    ),
                                )
                            ]
                        )
                        yield f"data: {done_chunk.model_dump_json(exclude_unset=True, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"

                except Exception as e:
                    logger.exception("[%s] stream generation failed", request_id)
                    error_data = {
                        "error": {
                            "message": str(e),
                            "type": "server_error"
                        }
                    }
                    yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    # Clean up request state
                    if request_id in request_states:
                        del request_states[request_id]
                    release_request_slot()

            return StreamingResponse(
                generate_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no"
                }
            )

        else:
            # Non-streaming response
            def process_non_stream():
                nonlocal request_id

                try:
                    req_state = process_chat_completion(request, request_id)

                    if req_state.error:
                        raise HTTPException(status_code=500, detail=req_state.error)

                    # Estimate token usage
                    prompt_tokens = estimate_tokens(
                        build_prompt(
                            request.messages,
                            request.tools if tool_calling_requested(request) else None,
                            request.tool_choice,
                        )
                    )
                    completion_tokens = estimate_tokens(
                        req_state.full_response + req_state.reasoning_response
                    )

                    # Build response
                    tool_calls = make_response_tool_calls(req_state.tool_calls)
                    call = (minicpm.tool_call(req_state.full_response, request.tools)
                            if adapt_tools and req_state.finish_reason == "stop" else None)
                    if call:
                        tool_calls = [call]
                    response = ChatCompletionResponse(
                        id=request_id,
                        created=created,
                        model=request.model,
                        choices=[
                            ChatCompletionResponseChoice(
                                index=0,
                                message=AssistantMessage(
                                    content="" if tool_calls else req_state.full_response,
                                    **(
                                        {"reasoning_content": req_state.reasoning_response}
                                        if req_state.reasoning_response
                                        else {}
                                    ),
                                    **({"tool_calls": tool_calls} if tool_calls else {}),
                                ),
                                finish_reason="tool_calls" if tool_calls else req_state.finish_reason
                            )
                        ],
                        usage=UsageInfo(
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=prompt_tokens + completion_tokens
                        )
                    )

                    return response
                finally:
                    # Clean up request state
                    if request_id in request_states:
                        del request_states[request_id]

            # Execute in thread pool
            try:
                response = await asyncio.get_event_loop().run_in_executor(
                    executor, process_non_stream
                )
                return response
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Chat completion failed")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Streaming requests release their slot when the generator exits.
        if not request.stream:
            release_request_slot()

async def generate_ollama_stream(request: ChatCompletionRequest, request_id: str):
    """Stream newline-delimited Ollama messages from the common RKLLM state."""
    try:
        executor.submit(process_chat_completion, request, request_id)
        last_activity = time.time()

        while True:
            req_state = request_states.get(request_id)
            if req_state:
                with req_state.lock:
                    pending = list(req_state.text_queue)
                    req_state.text_queue.clear()
                    completed = req_state.completed.is_set()
                    error = req_state.error
                    full_response = req_state.full_response

                for delta in pending:
                    yield ollama_chunk(
                        request.model,
                        content=delta.text if delta.channel == "content" else "",
                        thinking=delta.text if delta.channel == "reasoning_content" else "",
                    )
                    last_activity = time.time()

                if completed:
                    if error:
                        yield json.dumps({"error": error}, ensure_ascii=False) + "\n"
                    else:
                        yield ollama_chunk(
                            request.model,
                            "",
                            done=True,
                            prompt_tokens=estimate_tokens(build_prompt(request.messages)),
                            completion_tokens=estimate_tokens(
                                full_response + req_state.reasoning_response
                            ),
                        )
                    break

            if time.time() - last_activity > config.timeout_seconds:
                yield json.dumps({"error": "Inference timeout"}, ensure_ascii=False) + "\n"
                break
            await asyncio.sleep(0.05)
    except Exception as error:
        yield json.dumps({"error": str(error)}, ensure_ascii=False) + "\n"
    finally:
        request_states.pop(request_id, None)
        release_request_slot()

@app.post("/api/chat")
async def ollama_chat(request: OllamaChatRequest):
    """Ollama-compatible chat endpoint backed by the RKLLM model."""
    internal_request = ollama_request_from_chat(request)
    reserve_request_slot()
    request_id = f"ollama-{uuid.uuid4().hex[:24]}"

    if request.stream:
        return StreamingResponse(
            generate_ollama_stream(internal_request, request_id),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache"},
        )

    try:
        req_state = await asyncio.get_event_loop().run_in_executor(
            executor, process_chat_completion, internal_request, request_id
        )
        if req_state.error:
            raise HTTPException(status_code=500, detail=req_state.error)
        return {
            "model": request.model,
            "created_at": ollama_created_at(),
            "message": {
                "role": "assistant",
                "content": req_state.full_response,
                **({"thinking": req_state.reasoning_response} if req_state.reasoning_response else {}),
            },
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": estimate_tokens(build_prompt(request.messages)),
            "eval_count": estimate_tokens(req_state.full_response + req_state.reasoning_response),
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
    finally:
        request_states.pop(request_id, None)
        release_request_slot()

@app.post("/api/generate")
async def ollama_generate(request: OllamaGenerateRequest):
    """Ollama-compatible single-prompt generation endpoint."""
    internal_request = ollama_request_from_generate(request)
    # /api/generate has the same response contract as /api/chat, but receives
    # one prompt instead of a messages array.
    chat_request = OllamaChatRequest(
        model=request.model,
        messages=internal_request.messages,
        stream=request.stream,
        options=request.options,
        keep_alive=request.keep_alive,
    )
    if request.stream:
        reserve_request_slot()
        request_id = f"ollama-{uuid.uuid4().hex[:24]}"

        async def generate_stream():
            async for line in generate_ollama_stream(internal_request, request_id):
                payload = json.loads(line)
                if "message" in payload:
                    payload["response"] = payload["message"].get("content", "")
                    payload.pop("message", None)
                yield json.dumps(payload, ensure_ascii=False) + "\n"

        return StreamingResponse(
            generate_stream(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache"},
        )

    response = await ollama_chat(chat_request)

    # Ollama's generate response uses "response" instead of "message".
    payload = response
    payload["response"] = payload["message"].pop("content")
    payload.pop("message", None)
    return payload

@app.get("/api/tags")
async def ollama_tags():
    """List the local model using Ollama's model discovery shape."""
    model_name = api_model_name
    return {
        "models": [{
            "name": model_name,
            "model": model_name,
            "modified_at": ollama_created_at(),
            "size": 0,
            "digest": "rkllm",
            "details": {"family": "rkllm", "parameter_size": "device"},
        }]
    }

def run_interactive_chat(base_url: str, model: str) -> None:
    """Run a persistent, history-aware terminal chat for local demonstrations."""
    try:
        import requests
    except ImportError:
        print("⚠ Terminal chat is unavailable because the 'requests' package is missing.")
        print("  Install it with: pip install requests")
        return

    messages: List[Dict[str, str]] = []
    print("\n💬 Chat demo ready")
    print("   This is one continuous conversation: previous turns are sent with each request.")
    print("   Commands: /reset starts a new conversation, /help shows commands, /exit quits.\n")

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Leaving chat")
            return

        if not user_text:
            continue
        if user_text in ("/exit", "/quit"):
            print("👋 Leaving chat")
            return
        if user_text == "/help":
            print("Commands: /reset, /help, /exit")
            continue
        if user_text == "/reset":
            messages.clear()
            print("↻ Conversation reset")
            continue

        messages.append({"role": "user", "content": user_text})
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": config.default_temperature,
            "top_p": config.default_top_p,
            "max_tokens": config.default_max_tokens,
        }

        answer_parts = []
        print("Assistant: ", end="", flush=True)
        try:
            with requests.post(
                f"{base_url}/v1/chat/completions",
                json=payload,
                stream=True,
                timeout=(10, config.timeout_seconds + 30),
            ) as response:
                response.raise_for_status()
                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = raw_line[5:].strip() if raw_line.startswith("data:") else raw_line
                    if line == "[DONE]":
                        break
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    error = chunk.get("error")
                    if error:
                        raise RuntimeError(error.get("message", str(error)))
                    choices = chunk.get("choices", [])
                    content = choices[0].get("delta", {}).get("content") if choices else None
                    if content:
                        answer_parts.append(content)
                        print(content, end="", flush=True)
            print()
            messages.append({"role": "assistant", "content": "".join(answer_parts)})
        except Exception as error:
            # Do not leave a failed user turn in the persistent conversation.
            messages.pop()
            print(f"\n✗ Chat request failed: {error}")

# ==================== Main Program ====================
if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="RKLLM OpenAI and Ollama API Compatible Server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python rkllm_server.py --rkllm_model_path ../model/model.rkllm --target_platform rk3588
  python rkllm_server.py --rkllm_model_path ../model/model.rkllm --target_platform rk3588 \\
                         --port 8001 --max_concurrent 2 --default_temperature 0.7 --default_top_k 50
        """
    )

    # Required arguments
    parser.add_argument('--rkllm_model_path', type=str, required=True,
                       help='Path to RKLLM model file (absolute path)')
    parser.add_argument('--target_platform', type=str, required=True,
                       choices=['rk3588', 'rk3576', 'rk3588s'],
                       help='Target platform: rk3588, rk3576, rk3588s')

    # Server parameters
    parser.add_argument('--port', type=int, default=8001,
                       help='Server port (default: 8001)')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Server host (default: 0.0.0.0)')
    parser.add_argument('--model_name', type=str, default='rkllm-model',
                       help='Model name returned by the OpenAI/Ollama APIs (default: rkllm-model)')
    parser.add_argument('--no_chat', action='store_true',
                       help='Start the API server without opening the terminal chat')

    # Model parameters
    parser.add_argument('--max_context_len', type=int, default=2048,
                       help='Maximum context length (default: 2048)')
    parser.add_argument('--default_temperature', type=float, default=0.8,
                       help='Default temperature parameter (default: 0.8)')
    parser.add_argument('--default_top_p', type=float, default=0.9,
                       help='Default top_p parameter (default: 0.9)')
    parser.add_argument('--default_top_k', type=int, default=1,
                       help='Default top_k parameter (default: 1, range: 1-100)')
    parser.add_argument('--default_max_tokens', type=int, default=512,
                       help='Default maximum tokens to generate (default: 512)')

    # Performance parameters
    parser.add_argument('--max_concurrent', type=int, default=2,
                       help='Maximum concurrent requests (default: 2)')
    parser.add_argument('--timeout', type=int, default=120,
                       help='Request timeout in seconds (default: 120)')

    # Debug parameters
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode')
    parser.add_argument('--log_level', type=str,
                       default=initial_log_level,
                       choices=LOG_LEVELS,
                       help='Log level (default: LOG_LEVEL or info)')

    args = parser.parse_args()
    effective_log_level = "debug" if args.debug else normalize_log_level(args.log_level)
    numeric_log_level = getattr(logging, effective_log_level.upper())
    logging.getLogger().setLevel(numeric_log_level)
    logger.setLevel(numeric_log_level)

    # Validate model file
    if not os.path.exists(args.rkllm_model_path):
        logger.error("Model file not found: %s", args.rkllm_model_path)
        sys.exit(1)

    # Validate top_k range
    if args.default_top_k < 1 or args.default_top_k > 100:
        logger.warning("default_top_k should be between 1 and 100, got %s", args.default_top_k)
        args.default_top_k = max(1, min(100, args.default_top_k))
        logger.info("Adjusted default_top_k to %s", args.default_top_k)

    # Convert to absolute path
    args.rkllm_model_path = os.path.abspath(args.rkllm_model_path)

    # Apply configuration
    api_model_name = os.environ.get('API_MODEL_NAME') or args.model_name
    config.max_context_len = args.max_context_len
    config.default_temperature = args.default_temperature
    config.default_top_p = args.default_top_p
    config.default_top_k = args.default_top_k
    config.default_max_tokens = args.default_max_tokens
    config.max_concurrent_requests = args.max_concurrent
    config.timeout_seconds = args.timeout

    logger.info(
        "Configuration: model=%s platform=%s host=%s port=%s api_model=%s "
        "context=%s temperature=%s top_p=%s top_k=%s max_tokens=%s timeout=%ss log_level=%s",
        args.rkllm_model_path,
        args.target_platform,
        args.host,
        args.port,
        api_model_name,
        config.max_context_len,
        config.default_temperature,
        config.default_top_p,
        config.default_top_k,
        config.default_max_tokens,
        config.timeout_seconds,
        effective_log_level,
    )

    # Start server. Running Uvicorn in a background thread lets this process
    # keep the API available while the main thread owns the terminal chat.
    server = None
    server_thread = None
    try:
        uvicorn_config = uvicorn.Config(
            app,
            host=args.host,
            port=args.port,
            log_level=effective_log_level,
            # Access logs share stdout with the terminal chat. Keep them off
            # while chat owns the interactive terminal.
            access_log=args.no_chat,
            timeout_keep_alive=30,
            server_header=False,
        )
        server = uvicorn.Server(uvicorn_config)
        # Signal handlers can only be installed by the main thread. The main
        # thread is intentionally reserved for input(), so disable Uvicorn's
        # signal installation and handle Ctrl-C around the chat loop instead.
        server.install_signal_handlers = lambda: None
        server_thread = threading.Thread(target=server.run, name="uvicorn", daemon=True)
        server_thread.start()

        deadline = time.time() + max(30, config.timeout_seconds)
        while not server.started and server_thread.is_alive() and time.time() < deadline:
            time.sleep(0.1)

        if not server.started:
            raise RuntimeError("API server did not finish starting")

        display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        if not args.no_chat:
            run_interactive_chat(f"http://{display_host}:{args.port}", api_model_name)
        else:
            logger.info("API server is running; press Ctrl-C to stop it")
            while server_thread.is_alive():
                time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Server interrupted by user")
    except Exception as e:
        logger.exception("Server error")
        sys.exit(1)
    finally:
        if server is not None:
            server.should_exit = True
        if server_thread is not None:
            server_thread.join(timeout=10)
