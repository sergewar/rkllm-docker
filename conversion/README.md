# MiniCPM conversion and offline voice checks

These experimental recipes use the official Apache-2.0 checkpoints
[MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B/tree/ac83f813ba7da263c51a9f3ec37c2072597e54af),
[MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B/tree/d51d4c66ed6602a87bb6db31e61f0517e04cac22)
and [MiniCPM-V-4.7-1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B/tree/ad9bf379feb71204c888b22923d63322452407f9).
Each wrapper checks weight hashes. Run from a new, dedicated x86 Linux work
directory outside the Docker build context. Use absolute paths for dependencies.
The checkpoint directory name is significant. Keep generated pickle files local
and use only configuration files produced by your own export.

| Target | Text conversion | Runtime to test |
| --- | --- | --- |
| RK3576 | RKLLM 1.3.1 W8A8 | RKLLM 1.3.1 |
| RK3588 onboard NPU | RKLLM 1.3.1 W8A8 | RKLLM 1.3.1 |
| RK3572 | RKNN3 1.2.0 W4A16 group32, 1B only | RKNN3 native 1.2.0 |
| RK1820 or RK1828 | RKNN3 1.2.0 W4A16 group32, exact card target | RKNN3 1.2.0 proxy and card runtime |

These are conversion candidates. Check hardware results before distributing.
RK182x DRAM is separate from the host. Verify SKU and card memory first.
The 2B RKNN3 exporter uses eight cores. The VLM uses two towers and a
separate 1.2.0 toolchain. Keep it out of the text-only image catalog.

## Text

Install the appropriate vendor wheel and dependencies separately for each
toolchain. For RKLLM use Python 3.11, Torch 2.6.0, Transformers 5.8.0 and
[the converter fork](https://github.com/Hanzo-Huang/rknn-llm/tree/d011b306acf10e99879b10565afdfb57dc55ad54).
The wrapper reads the committed converter without altering the checkout.
Normal CPU quantization uses 24 synthetic Chinese and English examples.

```bash
recipe=/absolute/path/to/rkllm-docker/conversion
export RKLLM_REPO=/absolute/path/to/rknn-llm
bash "$recipe/minicpm.sh" 1B fetch
bash "$recipe/minicpm.sh" 1B rk3576
bash "$recipe/minicpm.sh" 1B rk3588
(cd out/MiniCPM5-1B/rk3576 && sha256sum -c SHA256SUMS)
```

For RKNN3 text use Python 3.12, Torch 2.7.0, Toolkit 1.2.0 and
[the pinned Model Zoo](https://github.com/airockchip/rknn3-model-zoo/tree/7f8c7d848448fa14cf16ba359ca98405c8bb94b5).
In the RKNN3 environment, prepare the 1B exporter overlay separately.

```bash
export ZOO=/absolute/path/to/rknn3-model-zoo
export EXPORT_DEPS="$PWD/export-deps" TOOLKIT_DEPS="$PWD/kit12"
python -m pip install --no-deps --target "$TOOLKIT_DEPS" /path/to/rknn3_toolkit-1.2.0-cp312-cp312-manylinux2014_x86_64.whl
python -m pip install --no-deps --target "$EXPORT_DEPS" transformers==4.51.3 tokenizers==0.21.4 huggingface-hub==0.34.4
bash "$recipe/minicpm.sh" 1B rk3572
```

For RK182x text, substitute the verified card target for rk3572.
The 1.1 RK3572 build failed during decode. RK3576 W4A16 G128 produced incorrect answers in basic text checks. To reproduce the latter experiment in a separate work directory set RK3576_DTYPE=w4a16_g128.

## Vision

Use a separate installation of the official RKNN3 1.2.0 wheel and the same
Model Zoo revision. The first command downloads the model. Subsequent export
and compilation run offline. Use a fresh directory if source or settings change.

```bash
export TOOLKIT_DEPS="$PWD/kit12" VLM_DEPS="$PWD/vlm-deps"
python -m pip install --no-deps --target "$TOOLKIT_DEPS" /path/to/rknn3_toolkit-1.2.0-cp312-cp312-manylinux2014_x86_64.whl
python -m pip install --no-deps --target "$VLM_DEPS" transformers==5.18.0 torchvision==0.22.0 huggingface-hub==1.31.0 safetensors==0.8.0
bash "$recipe/minicpm-v.sh" fetch
bash "$recipe/minicpm-v.sh" rk3572
```

## Home Assistant checks

For RKLLM, mount a file with MiniCPM5 in its basename using the main
README's custom-model instructions. Set TARGET_PLATFORM explicitly and
RUN_FREQ_FIX=false for non-disruptive tests. The OpenAI endpoint supports
one automatic function call with scalar arguments. Tool requests buffer the
answer before emitting a streaming delta. The adapter never executes calls.
Always validate intent, entity permissions and the full schema in the client.

```bash
python3 scripts/probe_ha.py --base-url http://127.0.0.1:8001 --model MiniCPM5-1B
```

The probe sends two synthetic light commands and an arithmetic control.
It checks the structured function name, arguments and finish reason, and
reports elapsed HTTP time. Raw XML fails the check. Measure memory and NPU
activity separately. Test RKNN3 through its own server and port.

## 中文说明

请在独立的 Linux x86 工作目录中运行脚本。先用 fetch 下载指定版本的官方权重，
再选择目标芯片。RK3576 和 RK3588 使用 RKLLM，RK3572 使用原生 RKNN3，
RK182x 使用主机代理。请先核实加速卡型号、板载内存和运行时版本。
转换成功后仍需在真机上验证。测试脚本仅检查中英文模拟请求和返回格式，
不会控制真实设备。发布时请保留 Apache 2.0 许可、原作者信息、修改说明和文件校验值。

Build the native vision demo on x86 Linux with the ARM64 cross compiler
using `bash "$recipe/build-vision-demo.sh" rk3572`, or use rk3588 for the
RK1820 host. Use a fresh work directory. The RK3572 version disables RGA
preprocessing, closes the thinking prefix and sets repetition penalty to 1.0.
Use Ubuntu 24.04 or compatible glibc with the cross-built binary. The
original RK3572 demo described both red and blue controls as monochrome.
The adjusted version named each correctly. This is a two-image sanity
check, not evidence of general vision quality. The runtime still warned
about chat template initialization. Use matching 1.2 runtime libraries.

For MiniCPM5-2B on RK1820, use REASONING=off and REASONING_FORMAT=deepseek.
In the local test this removed empty thinking markers from control answers.
The bilingual service probe passed on that combination. Real devices and
voice input were not connected. MiniCPM5-1B was unreliable for tool use.

Run the same probe a second time with `--intents` to offer separate
HassTurnOn and HassTurnOff functions. This checks exact English and
Chinese device names and an arithmetic question with both tools available.
On RK3576 and RK3588 the 2B model passed the single-service probe but
failed the Chinese fan command and the arithmetic control in this test.
Keep automatic control disabled during evaluation.

## Build a local model image

Use Python 3.9 or newer and Docker BuildKit. Keep both Docker repositories
side by side, or pass `--rkllm3-dir /path/to/rkllm3-docker` for RKNN3.
The model directory must end in the exact checkpoint name and chip.
Allow space in TMPDIR for a copy of the runtime files and in Docker for
the resulting ARM64 image. No Hub write access is needed.

```bash
python3 conversion/package_text.py /work/out/MiniCPM5-2B/rk1820 --verify-only
python3 conversion/package_text.py /work/out/MiniCPM5-2B/rk1820
```

This builds `minicpm5-2b:rk1820-local`. For RK1820 use the runtime mounts,
DMA heap and host network in the RKLLM3 Docker guide, omitting the model
directory mount. RK3572 needs its native runtime and core mask 0x1.
RK3576 and RK3588 use the RKLLM server and the matching NPU devices.

The script checks the exact hashes in `board-tested.json` before building.
A new export can differ. Test it with read-only model mounts first and
update the matching hashes only after hardware validation. Keep new files
out of shared catalogs until they have a verified public revision.

After publication, generate the catalog files in a new staging directory.
Supply the actual commit ID from that specific Hugging Face repository.
For example, run `python3 conversion/catalog_text.py MiniCPM5-2B RKNN3 "$HF_COMMIT" /tmp/verified-2b-rknn3`.
The command checks public metadata and all hashes before writing any definitions.
Review and copy the generated models/ tree to rkllm3-docker for RKNN3 or
rkllm-docker for RKLLM. The RK1820 2B variant uses w4a16-1.2.0 to preserve
the existing w4a16 catalog entry. RK3572 uses its dedicated publishing workflow.
Use the RKLLM base tag from package_text.py for the RK3576 and RK3588 builds.
