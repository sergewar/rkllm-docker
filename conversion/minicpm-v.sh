#!/usr/bin/env bash
# Linux x86_64, RKNN3 Toolkit 1.2.0 and the matching Model Zoo.
set -euo pipefail
target=${1:?expected fetch, rk3572, rk1820 or rk1828}
name=MiniCPM-V-4.7-1B
revision=ad9bf379feb71204c888b22923d63322452407f9
src=$PWD/$name
case "$target" in
  fetch) hf download "openbmb/$name" --revision "$revision" --local-dir "$src" ;;
  rk3572) cores=1 ;;
  rk1820|rk1828) cores=8 ;;
  *) exit 2 ;;
esac
echo "8c4921ac83182c85190ad10c3aeb118d51e385d2d98ec13b88b514bbf6cac002  $src/model.safetensors" | sha256sum -c -
echo "33861e37bb955af1e3f3061182b820f347eba2b9c2c1011c82794bf0d6e77b54  $src/tokenizer.json" | sha256sum -c -
[[ $target != fetch ]] || exit 0
zoo=${ZOO:?set ZOO to the RKNN3 Model Zoo checkout}
rev=7f8c7d848448fa14cf16ba359ca98405c8bb94b5
[[ $(git -C "$zoo" rev-parse HEAD) == "$rev" ]]
git -C "$zoo" diff --quiet HEAD -- examples/MiniCPM_V_4.7_1B py_utils tokenizer
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export PYTHONPATH="${TOOLKIT_DEPS:?path to isolated RKNN3 1.2.0 installation}"
python -c 'from importlib.metadata import version; import sys; sys.exit(version("rknn3-toolkit") != "1.2.0")'
example=$zoo/examples/MiniCPM_V_4.7_1B/python
out=$PWD/out/$name/$target
mkdir -p "$out"/{llm,vision}
for part in vision llm; do
  cd "$out/$part"
  base=$out/$name-$part
  if [[ ! -f exported ]]; then
    PYTHONPATH="${VLM_DEPS:?path to Transformers 5.18.0}:$TOOLKIT_DEPS" \
      python -u "$example/$part/export_$part.py" --model_path "$src" "--export_${part}_path" "$base.onnx"
    test -s "$base.onnx"
    touch exported
  fi
  if [[ $part == vision ]]; then
    extra=(--core_num "$cores")
  else
    extra=(--config "$base.config.pkl")
  fi
  python -u "$example/$part/export_rknn.py" --platform "$target" --onnx_path "$base.onnx" \
    --rknn_path "$base.rknn" "${extra[@]}"
done
cd "$out"
files=("$name"-{vision,llm}.{rknn,weight} "$name"-llm.{tokenizer.gguf,embed.bin})
for file in "${files[@]}"; do test -s "$file"; done
sha256sum "${files[@]}" > SHA256SUMS
printf '%s\n' "$name $revision" "$target $rev" > provenance.txt
