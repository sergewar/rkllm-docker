#!/usr/bin/env python3
"""Build a local ARM64 MiniCPM5 image from an isolated conversion directory."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RKLLM = "ghcr.io/hanzo-huang/rkllm-docker:env-f0e09daa96b0ea4f39f9193fb0c4728d2315f725"
RKNN3 = "ghcr.io/hanzo-huang/rkllm3-docker:env-{}-host-1.2.0-b068b67f1ab33b7a5e52e738acd65e8ec1cd5e6f"


def stage(source, context, model, chip):
    """Stage only the named runtime files. Never include source or intermediate files."""
    tested = json.loads((ROOT / "conversion/board-tested.json").read_text())
    target = tested[model][chip]
    config = {"MODEL_ID": model.lower(), "TARGET_PLATFORM": chip}
    dest = context / "models/.build"
    if chip in ("rk3576", "rk3588"):
        config.update(BASE_IMAGE=RKLLM, RKLLM_TOOLKIT_VERSION="1.3.1",
                      MODEL_FILE=f"{model}_{chip.upper()}_w8a8.rkllm")
        for part in ("audio", "vision"):
            (dest / part).mkdir(parents=True)
        dest = dest / "language/app/models"
    else:
        family = "rk3572" if chip == "rk3572" else "rk182x"
        config.update(BASE_IMAGE=RKNN3.format(family), RKNN3_TOOLKIT_VERSION="1.2.0",
                      MODEL_ALIAS=model, QUANTIZATION="w4a16", MODEL_FILE=model + ".rknn",
                      WEIGHT_FILE=model + ".weight", VOCAB_FILE=model + ".tokenizer.gguf",
                      EMBED_FILE=model + ".embed.bin", EMBED_MMAP="1" if chip == "rk3572" else "0")
    dest.mkdir(parents=True)
    files = {v for k, v in config.items() if k.endswith("_FILE")}
    if set(target) != files:
        raise ValueError("Unexpected runtime files")
    for filename in sorted(files):
        src = source / filename
        if src.is_symlink() or not src.is_file():
            raise ValueError(f"Missing or linked artifact {filename}")
        out = dest / filename
        shutil.copyfile(src, out)
        with out.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            if digest.hexdigest() != target[filename]:
                raise ValueError(f"Untested artifact {filename}")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="out/MiniCPM5-{1B,2B}/<chip>")
    parser.add_argument("--rkllm3-dir", type=Path, default=ROOT.parent / "rkllm3-docker")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    model, chip = source.parent.name, source.name
    if model not in ("MiniCPM5-1B", "MiniCPM5-2B") or chip not in ("rk3576", "rk3588", "rk3572", "rk1820"):
        parser.error("Expected a MiniCPM5 model and board directory")
    if chip == "rk3572" and model == "MiniCPM5-2B":
        parser.error("The 2B RKNN3 exporter requires eight cores")
    repo = ROOT if chip in ("rk3576", "rk3588") else args.rkllm3_dir
    with tempfile.TemporaryDirectory() as temp:
        config = stage(source, Path(temp), model, chip)
        print("Verified", model, chip, config["BASE_IMAGE"], flush=True)
        if args.verify_only:
            return
        image = f"{model.lower()}:{chip}-local"
        command = ["docker", "build", "--platform=linux/arm64", "--network=none", "-t", image]
        for key, value in config.items():
            command.extend(["--build-arg", f"{key}={value}"])
        subprocess.run([*command, "-f", str(repo / "docker/Dockerfile.model"), temp], check=True)


if __name__ == "__main__":
    main()
