#!/usr/bin/env bash
# Run in a dedicated work directory on the Linux x86 conversion host.
set -euo pipefail
root=$PWD
scripts=$(cd "$(dirname "$0")" && pwd)
size=${1:?expected 1B or 2B}
target=${2:?expected fetch, rk3576, rk3588, rk3572, rk1820 or rk1828}
case "$size" in
  1B) revision=ac83f813ba7da263c51a9f3ec37c2072597e54af
      digest=7ab8fd86563125929be78aeec8cb3969c7ed2ead3be1ab9d3ec0a9fa69c8660d ;;
  2B) revision=d51d4c66ed6602a87bb6db31e61f0517e04cac22
      digest=14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c ;;
  *) exit 2 ;;
esac
name=MiniCPM5-$size
src=$root/$name
shard=model-00000-of-00001.safetensors
if [[ $target == fetch ]]; then
  hf download "openbmb/$name" --revision "$revision" --local-dir "$src"
fi
echo "$digest  $src/$shard" | sha256sum -c -
[[ $target != fetch ]] || exit 0
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
out=$root/out/$name/$target
mkdir -p "$out"
cd "$out"
check_version() {
  python -c 'from importlib.metadata import version; import sys; v=version(sys.argv[1]); print(sys.argv[1],v); sys.exit(v!=sys.argv[2])' "$1" "$2"
}
case "$target" in
  rk3576|rk3588)
    check_version rkllm-toolkit 1.3.1
    rev=d011b306acf10e99879b10565afdfb57dc55ad54
    mkdir -p converter
    git -C "${RKLLM_REPO:?set RKLLM_REPO}" archive "$rev" tools/custom_export.py examples/rkllm_api_demo/export | tar -x -C converter
    dtype=w8a8
    if [[ $target == rk3576 ]]; then dtype=w4a16_g128; fi
    file=${name}_${target^^}_$dtype.rkllm
    python "$scripts/calibration.py" "$src" "$out/calibration.json"
    python -u converter/tools/custom_export.py -m "$src" -p "${target^^}" -q "$dtype" \
      --device cpu --quantized-algorithm normal --dataset "$out/calibration.json" --output-dir "$out" -o "$out/$file"
    artifacts=("$file")
    ;;
  rk3572|rk1820|rk1828)
    if [[ $target == rk3572 ]]; then
      check_version rknn3-toolkit 1.1.0
    else
      export PYTHONPATH="${TOOLKIT_DEPS:?path to isolated RKNN3 1.2.0 installation}"
      check_version rknn3-toolkit 1.2.0
    fi
    rev=7f8c7d848448fa14cf16ba359ca98405c8bb94b5
    zoo=${ZOO:?set ZOO to the RKNN3 model zoo checkout}
    [[ $(git -C "$zoo" rev-parse HEAD) == "$rev" ]]
    git -C "$zoo" diff --quiet HEAD -- examples/MiniCPM5 examples/MiniCPM5_2B py_utils tokenizer
    base=$out/$name
    if [[ $size == 1B ]]; then
      example=$zoo/examples/MiniCPM5/python
      PYTHONPATH="${EXPORT_DEPS:?set EXPORT_DEPS for Transformers 4.51.3}:${PYTHONPATH:-}" \
        python -u "$example/export_llm.py" --model_path "$src" --export_llm_path "$base.onnx"
      python -u "$example/export_rknn.py" --platform "$target" --onnx_path "$base.onnx" \
        --config "$base.config.pkl" --rknn_path "$base.rknn"
    else
      [[ $target != rk3572 ]] || { echo "2B exporter requires eight cores" >&2; exit 2; }
      example=$zoo/examples/MiniCPM5_2B/python
      python -u "$example/export_onnx.py" --no-quant --model_path "$src" --output_path "$base.onnx"
      python -u "$example/export_rknn.py" --target "$target" --onnx_path "$base.onnx" --output_path "$base.rknn"
    fi
    artifacts=("$name".{rknn,weight,tokenizer.gguf,embed.bin})
    ;;
  *) exit 2 ;;
esac
for file in "${artifacts[@]}"; do test -s "$file"; done
sha256sum "${artifacts[@]}" > SHA256SUMS
printf '%s\n' "$name $revision" "$target $rev" > provenance.txt
