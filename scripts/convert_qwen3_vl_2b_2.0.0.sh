#!/usr/bin/env bash
# Reconvert Qwen3-VL-2B-Instruct for RKLLM Runtime 2.0.0 on RK3576.
#
# RKLLM 2.0.0 refuses models exported with older toolkits:
#   "Incompatible model (rkllm-toolkit version: 1.3.1). Please reconvert
#    the model with rkllm-toolkit 2.0.0 or later."
#
# Requirements: x86-64 Linux, Python 3.11 (3.10/3.12 also work),
# ~16 GB RAM, ~15 GB free disk. The vision encoder .rknn does not need
# reconversion: RKNN runtime stays at 2.5.0 and the RKNN file format is unchanged.
set -euo pipefail

WORKDIR="${WORKDIR:-$PWD/.convert-qwen3-vl-2b}"
UPSTREAM_REF="${UPSTREAM_REF:-release-v2.0.0}"
HF_MODEL="${HF_MODEL:-Qwen/Qwen3-VL-2B-Instruct}"
TARGET_PLATFORM="${TARGET_PLATFORM:-rk3576}"
QUANTIZED_DTYPE="${QUANTIZED_DTYPE:-w4a16_g128}"
NUM_NPU_CORE="${NUM_NPU_CORE:-2}"
OUTPUT_NAME="${OUTPUT_NAME:-Qwen3-VL-2B-Instruct_RK3576_w4a16_g128.rkllm}"
OUTPUT_DIR="${OUTPUT_DIR:-$WORKDIR/output}"

mkdir -p "$WORKDIR" "$OUTPUT_DIR"
WORKDIR="$(cd "$WORKDIR" && pwd)"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
UPSTREAM="$WORKDIR/rknn-llm"

if [[ ! -d "$UPSTREAM/.git" ]]; then
    git clone --depth 1 --filter=blob:none --sparse \
        --branch "$UPSTREAM_REF" https://github.com/airockchip/rknn-llm.git "$UPSTREAM"
    git -C "$UPSTREAM" sparse-checkout set examples/multimodal_model_demo rkllm-toolkit/packages
else
    git -C "$UPSTREAM" fetch --depth 1 origin "$UPSTREAM_REF"
    git -C "$UPSTREAM" checkout FETCH_HEAD
fi

PYTHON="${PYTHON:-python3}"
HVENV="$WORKDIR/venv"
if [[ ! -x "$HVENV/bin/python" ]]; then
    "$PYTHON" -m venv "$HVENV"
fi
"$HVENV/bin/python" -m pip install --disable-pip-version-check --upgrade pip
"$HVENV/bin/python" -m pip install --disable-pip-version-check \
    -r "$UPSTREAM/rkllm-toolkit/packages/requirements.txt" \
    "$UPSTREAM/rkllm-toolkit/packages/rkllm_toolkit-2.0.0-cp311-cp311-linux_x86_64.whl"

HF_DIR="$WORKDIR/hf-model"
"$HVENV/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download('$HF_MODEL', local_dir='$HF_DIR')
"

# Calibration embeddings are generated on the host with PyTorch/Transformers
# (no NPU or RKNN encoder needed). Must run from the multimodal demo directory
# because the script writes to relative data/llm_inputs* paths.
DEMO="$UPSTREAM/examples/multimodal_model_demo"
(
    cd "$DEMO"
    "$HVENV/bin/python" data/make_input_embeds_for_quantize.py \
        --path "$HF_DIR" --model_type qwen3vl
    "$HVENV/bin/python" -c "
from pathlib import Path
from rkllm.api import RKLLM

output = Path('$OUTPUT_DIR') / '$OUTPUT_NAME'
llm = RKLLM()
if llm.load_huggingface(model='$HF_DIR', device='cpu') != 0:
    raise SystemExit('Failed to load HF model')
ret = llm.build(
    do_quantization=True,
    optimization_level=1,
    quantized_dtype='$QUANTIZED_DTYPE',
    quantized_algorithm='normal',
    target_platform='$TARGET_PLATFORM',
    num_npu_core=$NUM_NPU_CORE,
    dataset='data/llm_inputs.json',
)
if ret != 0:
    raise SystemExit('Failed to build RKLLM model')
if llm.export_rkllm(str(output)) != 0:
    raise SystemExit('Failed to export RKLLM model')
print('Saved', output)
"
)

MODEL_FILE="$OUTPUT_DIR/$OUTPUT_NAME"
shasum -a 256 "$MODEL_FILE" | tee "$MODEL_FILE.sha256"
ls -lh "$MODEL_FILE"
