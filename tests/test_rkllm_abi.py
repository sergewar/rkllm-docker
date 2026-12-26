#!/usr/bin/env python3
"""Verify the ctypes ABI layout in both servers against RKLLM v2.0.0 rkllm.h.

Offsets/sizes below are from the airockchip/rknn-llm release-v2.0.0 header on
LP64 (linux/arm64). Run on any Python 3 host; no RKLLM library or hardware is
needed.
"""

import ast
import ctypes
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SERVERS = [ROOT / "app/fastapi_server_llm.py", ROOT / "app/fastapi_server_vlm.py"]

EXPECTED = {
    "RKLLMExtendParam": (120, {"enabled_cpus_order": 14, "reserved": 22}),
    "RKLLMParam": (184, {"extend_param": 60}),
    "RKLLMInput": (224, {"input_type": 12, "input_data": 16, "position_ids": 208, "n_position_ids": 216}),
    "RKLLMCheckpointParam": (32, {}),
    "RKLLMInferParam": (48, {"sampling_params": 24, "save_checkpoint": 32, "keep_history": 40, "max_new_tokens": 44}),
    "RKLLMResult": (72, {"perf": 48}),
}


def load_ctypes_definitions(path: pathlib.Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = [ast.unparse(base) for base in node.bases]
            if any(base in {"ctypes.Structure", "ctypes.Union"} for base in bases):
                selected.append(node)
        elif isinstance(node, ast.Assign) and "ctypes.CFUNCTYPE" in ast.unparse(node.value):
            selected.append(node)
    namespace = {"ctypes": ctypes}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def main() -> int:
    failures = 0
    for path in SERVERS:
        ns = load_ctypes_definitions(path)
        for name, (size, offsets) in EXPECTED.items():
            cls = ns[name]
            actual_size = ctypes.sizeof(cls)
            if actual_size != size:
                print(f"FAIL {path.name}: sizeof({name})={actual_size}, expected {size}")
                failures += 1
            for field, expected_offset in offsets.items():
                actual_offset = getattr(cls, field).offset
                if actual_offset != expected_offset:
                    print(
                        f"FAIL {path.name}: offsetof({name}.{field})={actual_offset}, "
                        f"expected {expected_offset}"
                    )
                    failures += 1
        print(f"Checked {path.name}")
    if failures:
        print(f"FAIL: {failures} ABI mismatch(es)")
        return 1
    print("PASS: both servers match the RKLLM v2.0.0 C ABI")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
